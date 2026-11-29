"""
agents.veterans.briefs
──────────────────────
Deterministic quant briefs the veterans argue from. Computed once per cycle per
squad (cached on the MarketContext), then handed to the squad's LLM huddle —
the agents interpret and debate, the numbers come from here.

Inputs the War Room loop may place in ctx.extra (all optional; briefs degrade
gracefully when missing):
  payouts      {"DIGITOVER:4": {"payout_ratio": 1.95, ...}, "CALL:5t": {...}}
  intel        external_intel.ExternalIntel.snapshot()
  regimes      external_intel.synthetic_regimes()
  history      {"similar": {...}, "rules": [...], "by_hour": {...}}
  scorecards   {agent_id: memory_db.agent_scorecard()}
  credibility  {agent_id: weight}
  performance  autopilot PerformanceMemory.brief()
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

from agents.schemas import AgentDecision, MarketContext
from core.contracts import CATALOGUE, format_offset, is_allowed, offered, selected_contracts
from quant import digits_and_options_math as qm


def _r(x: Any, nd: int = 4) -> Any:
    if isinstance(x, float):
        return None if math.isnan(x) or math.isinf(x) else round(x, nd)
    return x


def _cache(ctx: MarketContext, key: str, fn):
    store = ctx.extra.setdefault("_briefs", {})
    if key not in store:
        store[key] = fn()
    return store[key]


# ══════════════════════════════════════════════════════════════════════════════
#  Situational awareness (every veteran gets this)
# ══════════════════════════════════════════════════════════════════════════════
def session_for(hour: int) -> str:
    if 0 <= hour < 7:
        return "Asia"
    if 7 <= hour < 12:
        return "London"
    if 12 <= hour < 16:
        return "London/New York overlap"
    if 16 <= hour < 21:
        return "New York"
    return "late New York / pre-Asia"


def awareness(ctx: MarketContext) -> Dict[str, Any]:
    now = time.gmtime(ctx.timestamp or time.time())
    perf = (ctx.extra.get("performance") or {}).get("recent_20") or {}
    return {
        "utc_time": time.strftime("%Y-%m-%d %H:%M UTC", now),
        "session": session_for(now.tm_hour),
        "note": "Deriv synthetic indices trade 24/7 and are RNG-driven; sessions matter "
                "for real-market symbols and for our own behavioural patterns.",
        "symbol": ctx.focus_symbol,
        "balance": _r(ctx.account_balance, 2), "currency": ctx.currency,
        "recent_record": {k: perf.get(k) for k in ("trades", "wins", "losses", "win_rate", "pnl", "streak")},
        "open_positions": len(ctx.open_positions),
        "contracts_allowed_by_owner": selected_contracts() or "all",
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Squad 6 — Digits brief
# ══════════════════════════════════════════════════════════════════════════════
def _digits(ctx: MarketContext) -> Tuple[List[int], int]:
    quotes = ctx.focus_ticks()
    dec = ctx.pip()
    return [qm.last_digit(q, dec) for q in quotes], dec


def _payout(ctx: MarketContext, key: str) -> Optional[float]:
    row = (ctx.extra.get("payouts") or {}).get(key) or {}
    v = row.get("payout_ratio")
    return float(v) if v else None


def digit_candidates(ctx: MarketContext, digits: List[int]) -> List[Dict[str, Any]]:
    """EV table for every sensible digit contract, using live payouts when probed."""
    if not digits:
        return []
    w200 = qm.digit_counts(digits[-200:])
    hot = max(range(10), key=lambda d: w200[d])
    cold = min(range(10), key=lambda d: w200[d])
    cands: List[Tuple[str, Optional[int]]] = [("DIGITEVEN", None), ("DIGITODD", None)]
    cands += [("DIGITOVER", b) for b in range(0, 9)] + [("DIGITUNDER", b) for b in range(1, 10)]
    cands += [("DIGITMATCH", hot), ("DIGITMATCH", cold), ("DIGITDIFF", hot), ("DIGITDIFF", cold)]
    rows = []
    for ct, b in dict.fromkeys(cands):
        if not is_allowed(ct):
            continue
        key = f"{ct}:{b}" if b is not None else ct
        payout = _payout(ctx, key)
        ev = qm.digit_ev(ct, b, 1.0, payout or 1.0, digits=digits[-1000:])
        row = {"key": key, "contract": ct, "prediction": b, "p_uniform": ev["p_uniform"],
               "p_estimate": ev["p_estimate"], "p_sd": ev["p_estimate_sd"],
               "observed": ev["hit_rate_observed"], "z_vs_uniform": ev["z_vs_uniform"],
               "payout_ratio": payout}
        if payout:
            row.update({"breakeven_p": ev["breakeven_prob"],
                        "ev_per_1": ev["ev_estimate"], "ev_uniform_per_1": ev["ev_uniform"],
                        "ev_lower_bound_per_1": round((ev["p_estimate"] - 2 * ev["p_estimate_sd"])
                                                      * payout - 1.0, 4)})
        rows.append(row)
    rows.sort(key=lambda r: (r.get("ev_per_1") if r.get("ev_per_1") is not None else -9,
                             (r["p_estimate"] or 0) - (r["p_uniform"] or 0)), reverse=True)
    return rows


def digits_brief(ctx: MarketContext) -> Dict[str, Any]:
    def build():
        digits, dec = _digits(ctx)
        if len(digits) < 50:
            return {"available": False, "reason": f"only {len(digits)} ticks loaded"}
        rep = qm.digit_report(digits, windows=(50, 200, 1000))
        cands = digit_candidates(ctx, digits)
        priced = [c for c in cands if c.get("ev_per_1") is not None]
        return {
            "available": True, "decimals": dec, "ticks": len(digits),
            "last_20_digits": digits[-20:],
            "verdict": rep["verdict"], "tests_run": rep["tests_run"],
            "min_p_value": _r(rep["min_p_value"], 6),
            "corrected_significance_level": _r(rep["significance_level_corrected"], 6),
            "windows": {w: {k: v for k, v in d.items() if k in (
                "n", "chi2_p", "entropy_bits", "hot_digit", "cold_digit", "even_pct", "over4_pct")}
                | {"parity_runs": {"z": d["parity_runs"]["z"], "p": _r(d["parity_runs"]["p_value"], 4),
                                   "verdict": d["parity_runs"]["verdict"]}}
                for w, d in rep["windows"].items()},
            "markov_next": {k: {kk: v[kk] for kk in ("state", "samples", "most_likely", "least_likely")}
                            | {"p_most": max(v["probs"])} for k, v in (rep.get("markov_next") or {}).items()},
            "markov_independence_p": _r((rep.get("markov_independence") or {}).get("p_value"), 5),
            "parity_streak": rep["parity_streak"], "high_low_streak": rep["high_low_streak"],
            "best_candidates": cands[:6],
            "priced_candidates": len(priced),
            "positive_ev_candidates": [c for c in priced if c["ev_per_1"] > 0][:3],
            "matrix_search_best": [g for g in (ctx.extra.get("grid_board") or [])
                                   if str(g["contract"]).startswith("DIGIT")][:6],
            "honesty_rule": ("Deriv's digits come from an audited CSPRNG. Approve a digit trade only "
                             "if a priced candidate has positive EV AND the pattern survives the "
                             "multiple-testing-corrected significance level. Otherwise say so."),
        }
    return _cache(ctx, "digits", build)


# ══════════════════════════════════════════════════════════════════════════════
#  Squad 7 — Options brief
# ══════════════════════════════════════════════════════════════════════════════
HORIZONS = [(5, "t"), (10, "t"), (1, "m"), (5, "m")]


def options_candidates(ctx: MarketContext, horizons: Optional[List[Tuple[int, str]]] = None,
                       n_paths: int = 8000) -> Dict[str, Any]:
    key = f"optc:{horizons}:{n_paths}"
    return _cache(ctx, key, lambda: _options_candidates(ctx, horizons or HORIZONS, n_paths))


def _options_candidates(ctx: MarketContext, horizons: List[Tuple[int, str]],
                        n_paths: int) -> Dict[str, Any]:
    sym = ctx.focus_symbol or ""
    quotes = ctx.focus_ticks()
    if not quotes:
        return {"available": False, "reason": "no ticks"}
    S = float(quotes[-1])
    design = qm.synthetic_sigma(sym)
    realized = qm.realized_sigma(quotes[-300:], qm.seconds_per_tick(sym))
    sigma = design or realized or 0.5
    dec = ctx.pip()
    avail = {c for c in (set(offered(ctx.focus_contracts())) or set(CATALOGUE)) if is_allowed(c)}
    rows: List[Dict[str, Any]] = []

    def off(x: float) -> str:
        return format_offset(round(x, dec))

    def add(ct: str, horizon: Tuple[int, str], p: float, params: Dict[str, Any], key: str):
        if ct not in avail:
            return
        payout = _payout(ctx, key)
        row = {"key": key, "contract": ct, "horizon": f"{horizon[0]}{horizon[1]}", "p_model": _r(p, 4),
               "fair_payout_ratio": _r(1 / p, 3) if p > 0 else None,
               "params": params, "payout_ratio": payout}
        if payout:
            row["ev_per_1"] = _r(p * payout - 1.0, 4)
        rows.append(row)

    for dur, unit in horizons:
        T = qm.duration_to_years(dur, unit, sym)
        one_sd = S * sigma * math.sqrt(T)
        base = {"duration": dur, "duration_unit": unit}
        h = (dur, unit)
        tag = f"{dur}{unit}"
        for ct, up in (("CALL", True), ("PUT", False)):
            add(ct, h, qm.rise_fall_probability(sigma, T, rise=up), base, f"{ct}:{tag}")
        hb = 0.5 * one_sd
        add("HIGHER", h, qm.digital_probability(S, S + hb, sigma, T, True), {**base, "barrier": off(hb)}, f"HIGHER:{tag}")
        add("LOWER", h, qm.digital_probability(S, S - hb, sigma, T, False), {**base, "barrier": off(-hb)}, f"LOWER:{tag}")
        # Barrier contracts are checked on each tick, not continuously: price
        # them on simulated discrete ticks (continuous formulas overstate touches).
        n_ticks = max(1, int(round(dur if unit == "t" else
                                   T * qm.SECONDS_PER_YEAR / qm.seconds_per_tick(sym))))
        tb = 1.0 * one_sd
        pt = qm.discrete_barrier_probabilities(S, sigma, n_ticks, sym, upper=S + tb,
                                               n_paths=n_paths)["touch_upper"]
        add("ONETOUCH", h, pt, {**base, "barrier": off(tb)}, f"ONETOUCH:{tag}")
        add("NOTOUCH", h, 1 - pt, {**base, "barrier": off(tb)}, f"NOTOUCH:{tag}")
        eb = 1.0 * one_sd
        pin = qm.expiry_range_probability(S, S - eb, S + eb, sigma, T)
        band = {**base, "barrier": off(eb), "barrier2": off(-eb)}
        add("EXPIRYRANGE", h, pin, band, f"EXPIRYRANGE:{tag}")
        add("EXPIRYMISS", h, 1 - pin, band, f"EXPIRYMISS:{tag}")
        rb = 1.5 * one_sd
        stay = qm.discrete_barrier_probabilities(S, sigma, n_ticks, sym, upper=S + rb,
                                                 lower=S - rb, n_paths=n_paths)["stay_inside"]
        band2 = {**base, "barrier": off(rb), "barrier2": off(-rb)}
        add("RANGE", h, stay, band2, f"RANGE:{tag}")
        add("UPORDOWN", h, 1 - stay, band2, f"UPORDOWN:{tag}")
    # tick exotics (Monte Carlo, 5 ticks)
    for ct, extra in (("RUNHIGH", {"duration": 3}), ("RUNLOW", {"duration": 3}),
                      ("ASIANU", {"duration": 5}), ("ASIAND", {"duration": 5}),
                      ("RESETCALL", {"duration": 5}), ("RESETPUT", {"duration": 5}),
                      ("TICKHIGH", {"duration": 5, "selected_tick": 5}),
                      ("TICKLOW", {"duration": 5, "selected_tick": 1})):
        if ct not in avail:
            continue
        mc = qm.mc_contract_probability(ct, S, sigma, extra["duration"], sym,
                                        selected_tick=extra.get("selected_tick"),
                                        n_paths=min(6000, n_paths))
        params = {**extra, "duration_unit": "t"}
        add(ct, (extra["duration"], "t"), mc["prob"], params,
            f"{ct}:{extra['duration']}t" + (f":{extra['selected_tick']}" if "selected_tick" in extra else ""))
    rows.sort(key=lambda r: (r.get("ev_per_1") if r.get("ev_per_1") is not None else -9), reverse=True)
    T5 = qm.duration_to_years(5, "m", sym)
    return {"available": True, "spot": S, "sigma_used": _r(sigma, 4), "sigma_design": design,
            "sigma_realized": _r(realized, 4) if realized else None,
            "offered_contracts": sorted(avail), "candidates": rows,
            "turbo_5m_knockout_at_1sd": qm.turbo_knockout_probability(S, S - S * sigma * math.sqrt(T5),
                                                                       sigma, T5),
            "vanilla_5m_atm_call": {k: _r(v, 6) for k, v in qm.bs_vanilla(S, S, sigma, T5, True).items()}}


def options_brief(ctx: MarketContext) -> Dict[str, Any]:
    def build():
        c = options_candidates(ctx)
        if not c.get("available"):
            return c
        ind = ctx.focus_indicators(300) or {}
        priced = [r for r in c["candidates"] if r.get("ev_per_1") is not None]
        return {**{k: v for k, v in c.items() if k != "candidates"},
                "best_candidates": c["candidates"][:8], "priced_candidates": len(priced),
                "positive_ev_candidates": [r for r in priced if r["ev_per_1"] > 0][:3],
                "matrix_search_best": [g for g in (ctx.extra.get("grid_board") or [])
                                       if not str(g["contract"]).startswith("DIGIT")][:8],
                "matrix_search_stats": ctx.extra.get("grid_stats"),
                "m5_indicators": {k: ind.get(k) for k in ("rsi", "macd_hist", "bb_pct_b", "bb_bandwidth",
                                                           "atr", "zscore20", "cloud_position")},
                "model_note": ("Probabilities assume the index follows its design volatility with no "
                               "drift — exactly how Deriv's synthetics are built. So the model price ≈ "
                               "Deriv's price; an edge exists only where the EV column is positive.")}
    return _cache(ctx, "options", build)


# ══════════════════════════════════════════════════════════════════════════════
#  Squad 8 — Intelligence & memory brief
# ══════════════════════════════════════════════════════════════════════════════
def intel_brief(ctx: MarketContext) -> Dict[str, Any]:
    def build():
        ex = ctx.extra
        intel = ex.get("intel") or {}
        news = intel.get("news") or {}
        regimes = ex.get("regimes") or {}
        sym_reg = (regimes.get("symbols") or {}).get(ctx.focus_symbol or "", {})
        hist = ex.get("history") or {}
        best_digits = digits_brief(ctx).get("best_candidates", [])[:3]
        best_opts = options_brief(ctx).get("best_candidates", [])[:3]
        hour = time.gmtime(ctx.timestamp or time.time()).tm_hour
        return {
            "macro_risk": intel.get("macro_risk") or "no intel this cycle",
            "headlines": [{"t": h["title"][:120], "src": h["source"], "s": h["sentiment"]["score"]}
                          for h in (news.get("headlines") or [])[:6]],
            "shock_headlines": [h["title"][:120] for h in (news.get("shock_headlines") or [])[:3]],
            "fear_greed": intel.get("fear_greed"),
            "cross_assets": {k: {kk: v.get(kk) for kk in ("last", "chg_24h_pct")}
                             for k, v in (intel.get("cross_assets") or {}).items() if isinstance(v, dict)},
            "next_high_impact_event": (intel.get("calendar") or {}).get("next_high_impact"),
            "symbol_regime": sym_reg or "no regime data",
            "broad_vol_expansion": regimes.get("broad_expansion"),
            "history_similar": {k: hist.get("similar", {}).get(k) for k in ("trades", "wins", "losses", "win_rate", "pnl")}
                               if hist.get("similar") else "no similar past trades yet",
            "evolution_rules": [{"rule": r.get("rule_text"), "action": r.get("action"),
                                 "confidence": r.get("confidence")} for r in (hist.get("rules") or [])[:6]],
            "this_hour_utc": hour,
            "our_record_this_hour": (hist.get("by_hour") or {}).get(str(hour), "no data"),
            "digits_leader": best_digits[:1], "options_leader": best_opts[:1],
            "ev_leaderboard": ev_leaderboard(ctx)[:5],
        }
    return _cache(ctx, "intel", build)


def ev_leaderboard(ctx: MarketContext) -> List[Dict[str, Any]]:
    """Every priced Digits + Options candidate, ranked by EV per 1 unit staked."""
    rows: List[Dict[str, Any]] = []
    for c in digits_brief(ctx).get("best_candidates", []) or []:
        if c.get("ev_per_1") is not None:
            params = {"duration": 1, "duration_unit": "t"}
            if c["prediction"] is not None:
                params["barrier"] = c["prediction"]
            rows.append({"key": c["key"], "contract": c["contract"], "params": params, "ev_per_1": c["ev_per_1"],
                         "ev_lower_bound_per_1": c.get("ev_lower_bound_per_1"),
                         "p": c["p_estimate"], "payout_ratio": c["payout_ratio"], "source": "digits"})
    for c in options_brief(ctx).get("best_candidates", []) or []:
        if c.get("ev_per_1") is not None:
            rows.append({"key": c["key"], "contract": c["contract"], "params": c["params"], "ev_per_1": c["ev_per_1"],
                         "ev_lower_bound_per_1": c["ev_per_1"], "p": c["p_model"],
                         "payout_ratio": c["payout_ratio"], "source": "options"})
    rows.sort(key=lambda r: r["ev_per_1"], reverse=True)
    return rows


# ══════════════════════════════════════════════════════════════════════════════
#  Squad 9 — War-room psychology brief
# ══════════════════════════════════════════════════════════════════════════════
def room_favourite(ctx: MarketContext) -> Optional[Dict[str, Any]]:
    """The idea the room is leaning to: the EV arbitrageur's pick, else the most
    confident approving proposal from the strategist squads (3, 6, 7)."""
    cred = ctx.extra.get("credibility") or {}
    final = ctx.extra.get("final_proposal")
    if final:                                   # the War Room's floor decision wins
        return dict(final)
    for d in ctx.prior_decisions:
        if d.agent_id == "intel_ev_arbitrageur" and d.extra.get("chosen"):
            return {"by": d.agent_id, **d.extra["chosen"]}
    best, score = None, -1.0
    for d in ctx.prior_decisions:
        if d.squad in (3, 6, 7) and d.approval and d.recommended_contract and not d.is_veto:
            s = d.confidence * float(cred.get(d.agent_id, 1.0))
            if s > score:
                best, score = d, s
    if best is None:
        return None
    return {"by": best.agent_id, "contract": best.recommended_contract.upper(),
            "params": (best.extra or {}).get("parameters") or {}, "confidence": best.confidence,
            "reasoning": best.reasoning[:200]}


def psych_brief(ctx: MarketContext) -> Dict[str, Any]:
    def build():
        fav = room_favourite(ctx)
        dig = digits_brief(ctx)
        proposals = [{"agent": d.agent_id, "approve": d.approval, "conf": round(d.confidence),
                      "contract": d.recommended_contract, "why": d.reasoning[:140],
                      "quip": (d.extra or {}).get("quip", "")[:120]}
                     for d in ctx.prior_decisions if d.squad in (3, 6, 7, 8)][:24]
        fav_row = None
        if fav and str(fav.get("contract", "")).startswith("DIGIT"):
            b = (fav.get("params") or {}).get("barrier")
            fav_row = next((c for c in dig.get("best_candidates", [])
                            if c["contract"] == fav["contract"] and
                            (c["prediction"] == (int(b) if b is not None else None))), None)
        return {
            "room_favourite": fav, "favourite_stats": fav_row,
            "digits_verdict": dig.get("verdict"),
            "parity_streak": dig.get("parity_streak"),
            "parity_runs_200": (dig.get("windows") or {}).get("200", {}).get("parity_runs"),
            "proposals": proposals,
            "credibility": ctx.extra.get("credibility") or "all agents at 1.0 (no history yet)",
            "risk_asymmetry_note": ("DIGITDIFF risks the whole stake to win ~5–10% of it; one loss "
                                    "erases ~10–20 wins. DIGITMATCH is the reverse lottery. Demand a "
                                    "positive EV lower bound, not a hunch."),
            "lessons": (ctx.extra.get("history") or {}).get("rules", [])[:6],
        }
    return _cache(ctx, "psych", build)
