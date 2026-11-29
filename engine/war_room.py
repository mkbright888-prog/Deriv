"""
engine.war_room
───────────────
The 40-agent War Room: one cycle of the "conscious" floor.

    prepare   payout probe for every priced Digits/Options candidate, external
              intel, synthetic regimes, the trade memory (history, lessons,
              credibility, each agent's own record) and the entry indicators
    huddles   squads 6/7/8 run concurrently with the original analysts (2/3)
    shortlist each priced candidate gets an evidence-adjusted win probability
              and passes (or fails) the trading policy:
                p_eff = p_model + Σ(win − p_model) / (n + k)
              i.e. the honest model, nudged by OUR real results on that exact
              contract, shrunk hard while evidence is thin (k = 100 for digits,
              whose RNG is audited fair; k = 30 for options).
                PAPER  may explore down to −exploration_band EV at minimum stake
                LIVE   needs EV_eff ≥ live_min_ev (on indices the model fits; elsewhere
                       our own trades must prove it:
                       a one-sided z ≥ 1.645 that the excess wins aren't luck —
                       or a pure payout mispricing on digits (no history needed)
    debate    #40 moderates a floor debate (one LLM call): agents reply to each
              other by name and the room picks a shortlisted candidate or NONE
    judge     squad 9 cross-examines the pick; then a credibility-weighted
              vote over the whole floor, every veto, and the Supreme Judge (#19)

The numbers are deterministic; the LLMs interpret, argue and can say no — they
can never invent an edge the maths doesn't show.
"""
from __future__ import annotations

import asyncio
import json
import math
import time
from typing import Any, Dict, List, Optional, Tuple

from config import TaskClass, TradingMode, settings
from core.llm_router import LLMRouterError
from utils.logger import get_logger

from agents.schemas import AgentDecision, MarketContext
from agents.veterans import briefs
from agents.veterans.huddle import DESK_RULES
from agents.veterans.personas import BY_ID as PERSONA_BY_ID
from core.contracts import is_allowed, offered, selected_contracts
from engine.consensus import ConsensusResult
from engine.events import bus
from quant import digits_and_options_math as qm

log = get_logger(__name__)

K_DIGITS, K_OPTIONS = 100.0, 30.0
Z_PROVEN = 1.645
UNTRUSTED_EVIDENCE = 20      # trades needed where the pricing model doesn't fit
SHORTLIST = 5
VETERAN_FRONT = (6, 7, 8)
DIGIT_TYPES = {"DIGITEVEN", "DIGITODD", "DIGITOVER", "DIGITUNDER", "DIGITMATCH", "DIGITDIFF"}
COMPACT_BARRIERS = {"DIGITOVER": (1, 4, 7), "DIGITUNDER": (2, 5, 8)}
SWEEP_HORIZONS_SYN = [(5, "t"), (1, "m")]
SWEEP_HORIZONS_REAL = [(5, "m"), (15, "m"), (1, "h")]
SWEEP_SYMBOLS_AT_ONCE = 3      # whole markets finish sooner under the shared quote pace
PRICEABLE = DIGIT_TYPES | {"CALL", "PUT", "HIGHER", "LOWER", "ONETOUCH", "NOTOUCH", "EXPIRYRANGE",
                           "EXPIRYMISS", "RANGE", "UPORDOWN", "RUNHIGH", "RUNLOW", "ASIANU",
                           "ASIAND", "RESETCALL", "RESETPUT", "TICKHIGH", "TICKLOW"}
SWEEP_TIMEOUT_S = 300
QUOTE_BATCH = 5
GRID_BUDGET = 8               # new grid points quoted per market per sweep (adaptive)
QUOTE_TTL_S = 3 * 3600      # payouts barely move — reuse a price 3 h (Deriv rate-limits quotes)
UP = {"CALL", "HIGHER", "ONETOUCH", "RUNHIGH", "ASIANU", "RESETCALL", "TICKHIGH",
      "MULTUP", "TURBOSLONG", "VANILLALONGCALL", "DIGITOVER", "DIGITEVEN"}
DOWN = {"PUT", "LOWER", "NOTOUCH", "RUNLOW", "ASIAND", "RESETPUT", "TICKLOW",
        "MULTDOWN", "TURBOSSHORT", "VANILLALONGPUT", "DIGITUNDER", "DIGITODD"}

DEBATE_SCHEMA = {
    "transcript": ("array of 6-10 objects {speaker: handle exactly as in the roster, "
                   "agent_id: string, to: handle being replied to or '', text: string "
                   "(max 220 chars, cites at least one number)}"),
    "choice": "one candidate id from the shortlist (e.g. 'C1') or 'NONE'",
    "rationale": "string, 1-2 sentences, why the floor chose it (or passed)",
    "search_focus": ("array of up to 3 objects {contract: Deriv contract type, duration: e.g. "
                     "'3t', '5t', '2m', '5m' or '', why: string} — where in the contract matrix "
                     "the price search should look next for a thinner Deriv margin"),
}


def _side(ct: str) -> str:
    ct = (ct or "").upper()
    return "UP" if ct in UP else "DOWN" if ct in DOWN else ct


def _f(v: Any) -> Optional[float]:
    try:
        x = float(v)
        return None if math.isnan(x) or math.isinf(x) else x
    except (TypeError, ValueError):
        return None


class WarRoom:
    REGIME_EVERY = 6                         # cycles between regime sweeps
    REGIME_SYMBOLS = ("R_10", "R_25", "R_50", "R_75", "R_100", "1HZ100V")

    def __init__(self, swarm, deriv, router, memory=None, intel=None) -> None:
        self.swarm = swarm
        self.deriv = deriv
        self.router = router
        self.memory = memory                 # core.memory_db.MemoryDB
        self.intel = intel                   # intel.external_intel.ExternalIntel
        self.cycles = 0
        self._regimes: Optional[Dict[str, Any]] = None
        self._intel: Optional[Dict[str, Any]] = None
        self._intel_at = 0.0
        self.last: Dict[str, Any] = {}       # most recently started session
        self.sessions: Dict[str, Dict[str, Any]] = {}   # symbol → latest session
        self.sweep_state: Dict[str, Any] = {}
        self._cf_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._probe_sem = asyncio.Semaphore(16)          # proposals in flight, all markets
        self._cpu_sem = asyncio.Semaphore(1)             # maths one market at a time (RAM)
        self._quotes: Dict[Tuple[str, str], Tuple[float, Dict[str, Any]]] = {}
        self._scanned_at: Dict[str, float] = {}          # rotation: oldest first
        self.boards: Dict[str, List[Dict[str, Any]]] = {}  # symbol → every priced candidate
        from engine.param_search import ParamSearch
        self.search = ParamSearch()                        # full parameter-matrix search
        self._numbers = self._agent_numbers()

    # ── roster helpers ───────────────────────────────────────────────────────
    def _agent_numbers(self) -> Dict[str, int]:
        nums: Dict[str, int] = {}
        for i, a in enumerate(self.swarm.all, start=1):
            p = PERSONA_BY_ID.get(a.agent_id)
            nums[a.agent_id] = p.number if p else i
        return nums

    def handle(self, agent_id: str) -> str:
        p = PERSONA_BY_ID.get(agent_id)
        if p:
            return p.handle
        a = self.swarm.get(agent_id)
        return f"#{self._numbers.get(agent_id, 0)} {getattr(a, 'name', agent_id)}"

    # ══════════════════════════════════════════════════════════════════════════
    #  1) Prepare the room
    # ══════════════════════════════════════════════════════════════════════════
    @staticmethod
    def candidate_rows(ctx: MarketContext, compact: bool = False) -> List[Dict[str, Any]]:
        """
        Every Digits + Options candidate the briefs can price, with its params —
        only contract types this symbol actually offers. `compact` (the all-market
        sweep) keeps a representative subset so ~100 markets can be priced at once.
        """
        rows: List[Dict[str, Any]] = []
        sym = ctx.focus_symbol or ""
        offered_set = set(offered(ctx.focus_contracts()))
        synthetic = qm.synthetic_sigma(sym) is not None or sym.startswith(("1HZ", "R_"))
        digits, _ = briefs._digits(ctx)
        if len(digits) >= 50 and (not offered_set or offered_set & DIGIT_TYPES):
            for c in briefs.digit_candidates(ctx, digits[-1000:]):
                if offered_set and c["contract"] not in offered_set:
                    continue
                if compact and c["contract"] in ("DIGITOVER", "DIGITUNDER") and \
                        c["prediction"] not in COMPACT_BARRIERS[c["contract"]]:
                    continue
                params: Dict[str, Any] = {"duration": 1, "duration_unit": "t"}
                if c["prediction"] is not None:
                    params["barrier"] = c["prediction"]
                rows.append({"key": c["key"], "contract": c["contract"], "params": params,
                             "family": "digits", "row": c})
        if compact:
            horizons = SWEEP_HORIZONS_SYN if synthetic else SWEEP_HORIZONS_REAL
            opts = briefs.options_candidates(ctx, horizons=horizons, n_paths=3000)
        else:
            opts = briefs.options_candidates(ctx)
        for c in opts.get("candidates", []) if opts.get("available") else []:
            rows.append({"key": c["key"], "contract": c["contract"], "params": dict(c["params"]),
                         "family": "options", "row": c})
        seen, out = set(), []
        for r in rows:
            if not is_allowed(r["contract"]):
                continue
            if r["key"] not in seen:
                seen.add(r["key"])
                out.append(r)
        return out

    async def prepare(self, ctx: MarketContext, payouts: Optional[Dict[str, Any]] = None,
                      candidates: Optional[List[Dict[str, Any]]] = None) -> None:
        """Get the room ready. A market found by the sweep passes its live prices in."""
        self.cycles += 1
        sym = ctx.focus_symbol or ""
        cands = candidates if candidates is not None else self.candidate_rows(ctx)
        ctx.extra["_wr_candidates"] = cands

        async def probe():
            if payouts is not None:
                return payouts
            if not cands:
                return {}
            try:
                rows = await asyncio.wait_for(self.deriv.quote_many(
                    sym, [{"contract_type": c["contract"], "params": c["params"]} for c in cands],
                    stake=1.0, concurrency=6), timeout=60)
            except Exception as exc:  # noqa: BLE001
                log.warning("War Room payout probe failed: %s", exc)
                return {}
            return {c["key"]: r for c, r in zip(cands, rows) if r.get("ok") and r.get("payout_ratio")}

        async def intel():
            if self.intel is None:
                return None
            if self._intel and time.time() - self._intel_at < 900:
                return self._intel
            try:
                self._intel = await asyncio.wait_for(self.intel.snapshot(), timeout=25)
                self._intel_at = time.time()
            except Exception as exc:  # noqa: BLE001
                log.info("External intel unavailable this cycle: %s", exc)
            return self._intel

        async def regimes():
            if self._regimes is not None and (self.cycles - 1) % self.REGIME_EVERY:
                return self._regimes
            from intel.external_intel import synthetic_regimes
            syms = list(dict.fromkeys([sym, *self.REGIME_SYMBOLS]))
            try:
                self._regimes = await asyncio.wait_for(synthetic_regimes(self.deriv, syms), timeout=40)
            except Exception as exc:  # noqa: BLE001
                log.info("Regime sweep failed: %s", exc)
            return self._regimes

        payouts, intel_snap, reg, mem = await asyncio.gather(
            probe(), intel(), regimes(), self._memory_context(sym))
        payouts = payouts or {}
        ctx.extra["payouts"] = payouts
        ctx.extra.pop("_briefs", None)       # rebuild briefs with live payouts
        if intel_snap:
            ctx.extra["intel"] = intel_snap
        if reg:
            ctx.extra["regimes"] = reg
        ctx.extra.update(mem)
        ctx.extra["entry_indicators"] = self.entry_indicators(ctx)
        board = sorted(self.boards.get(sym) or [], key=lambda c: c["ev_eff"], reverse=True)
        ctx.extra["grid_board"] = [{k: c.get(k) for k in ("contract", "params", "payout_ratio",
                                                           "p_model", "ev_eff")} for c in board[:10]]
        ctx.extra["grid_stats"] = {"priced_here": len(board), "learned_all_markets":
                                   self.search.stats["learned"]}
        sess = {"cycle": self.cycles, "symbol": sym, "time": time.time(),
                "probed": len(cands), "priced": len(payouts),
                "macro_risk": (intel_snap or {}).get("macro_risk"),
                "regime": ((reg or {}).get("symbols") or {}).get(sym)}
        ctx.extra["_wr_session"] = sess
        self.sessions[sym] = sess
        self.last = sess
        bus.emit("cycle", f"⚔️ War Room opens on {sym}: {len(payouts)} live prices, "
                          f"{len(ctx.extra.get('history', {}).get('rules') or [])} lessons in memory",
                 symbol=sym)

    async def _memory_context(self, sym: str) -> Dict[str, Any]:
        if self.memory is None:
            return {}
        try:
            await self.memory.ensure_agents(a.agent_id for a in self.swarm.all)
            cred_rows = await self.memory.credibility()
            trades = await self.memory.query_trades(symbol=sym, limit=500)
            by_ct = await self.memory.performance(group_by="contract_type", symbol=sym)
            by_hour = await self.memory.performance(group_by="hour_utc")
            rules = await self.memory.active_rules(sym)
            cards = {}
            for a in self.swarm.all:
                r = cred_rows.get(a.agent_id) or {}
                n = int(r.get("correct_calls") or 0) + int(r.get("wrong_calls") or 0)
                cards[a.agent_id] = {"weight": round(float(r.get("weight") or 1.0), 3),
                                     "accuracy": round(r["correct_calls"] / n, 3) if n else None,
                                     "calls": n}
        except Exception as exc:  # noqa: BLE001
            log.warning("Trade memory unavailable this cycle: %s", exc)
            return {}
        return {"credibility": {k: v["weight"] for k, v in cards.items()},
                "scorecards": cards,
                "history": {"by_contract": by_ct, "by_hour": by_hour, "rules": rules,
                            "similar": _summary_rows(trades)},
                "_wr_evidence": _evidence(trades)}

    @staticmethod
    def entry_indicators(ctx: MarketContext) -> Dict[str, Any]:
        """Flat numeric snapshot at entry — the keys autopsy rules may condition on."""
        out: Dict[str, Any] = {"hour_utc": time.gmtime(ctx.timestamp or time.time()).tm_hour}
        dig = briefs.digits_brief(ctx)
        for w, d in (dig.get("windows") or {}).items():
            for k_src, k_dst in (("entropy_bits", "entropy"), ("chi2_p", "chi2_p"),
                                 ("even_pct", "even_pct"), ("over4_pct", "over4_pct")):
                v = _f(d.get(k_src))
                if v is not None:
                    out[f"{k_dst}_{w}"] = round(v, 5)
        for k in ("parity_streak", "high_low_streak"):
            v = _f((dig.get(k) or {}).get("length"))
            if v is not None:
                out[k] = v
        mp = _f(dig.get("markov_independence_p"))
        if mp is not None:
            out["markov_p"] = mp
        opt = briefs.options_brief(ctx)
        for k in ("sigma_realized", "sigma_used"):
            v = _f(opt.get(k))
            if v is not None:
                out[k] = v
        for k, v in (opt.get("m5_indicators") or {}).items():
            v = _f(v)
            if v is not None:
                out[f"{k}_m5"] = round(v, 5)
        return out

    # ══════════════════════════════════════════════════════════════════════════
    #  0) Sweep EVERY open market at once (no AI) — who has a signal?
    # ══════════════════════════════════════════════════════════════════════════
    async def sweep(self, base: MarketContext,
                    only: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        t0 = time.time()
        syms = [s for s in base.active_symbols if s.get("exchange_is_open") == 1
                and (not only or s.get("symbol") in only)]
        syms.sort(key=lambda s: self._scanned_at.get(s.get("symbol"), 0.0))   # stalest first
        trades: List[Dict[str, Any]] = []
        rules: List[Dict[str, Any]] = []
        if self.memory is not None:
            try:
                trades = await self.memory.query_trades(limit=5000)
                rules = [r for r in await self.memory.recent_rules(300) if r.get("active")]
            except Exception as exc:  # noqa: BLE001
                log.warning("Sweep couldn't read trade memory: %s", exc)
        sem = asyncio.Semaphore(SWEEP_SYMBOLS_AT_ONCE)
        bus.emit("sweep", f"🌐 Sweeping {len(syms)} open markets at once…")

        async def one(s):
            async with sem:
                try:
                    return await self._scan_symbol(s, base, trades, rules)
                except Exception as exc:  # noqa: BLE001
                    return {"symbol": s.get("symbol"), "skipped": f"error: {str(exc)[:100]}"}

        tasks = [asyncio.ensure_future(one(s)) for s in syms]
        done, pending = await asyncio.wait(tasks, timeout=SWEEP_TIMEOUT_S) if tasks else (set(), set())
        for t in pending:
            t.cancel()
        rows = [t.result() for t in tasks if t in done and not t.cancelled()]
        rows += [{"symbol": s.get("symbol"), "skipped": "sweep time limit"}
                 for s, t in zip(syms, tasks) if t in pending]
        scanned = [r for r in rows if not r.get("skipped")]
        self.sweep_state = {
            "time": time.time(), "seconds": round(time.time() - t0, 1),
            "markets_open": len(syms), "markets_priced": sum(1 for r in scanned if r["priced"]),
            "quotes": sum(r.get("priced", 0) for r in scanned),
            "from_memory": sum(r.get("cached", 0) for r in scanned),
            "quote_rate_per_s": getattr(self.deriv, "quote_rate", None),
            "rate_limited": sum(r.get("rate_limited", 0) for r in scanned),
            "grid_points": sum(r.get("probed", 0) for r in scanned if r.get("grid")),
            "learned_prices": self.search.stats["learned"],
            "rows": sorted(({k: v for k, v in r.items() if k not in ("payouts", "candidates", "shortlist", "board")}
                            for r in rows), key=lambda r: (not r.get("signal"),
                                                           -((r.get("best") or {}).get("ev_eff") or -9))),
        }
        n_sig = sum(1 for r in scanned if r.get("signal") == "edge")
        bus.emit("sweep", f"🌐 Sweep done in {self.sweep_state['seconds']}s — "
                          f"{self.sweep_state['markets_priced']}/{len(syms)} markets priced, "
                          f"{self.sweep_state['quotes']} prices, {n_sig} edge signal(s)")
        log.info("Market sweep: %d open markets, %d priced, %d quotes in %.0fs.",
                 len(syms), self.sweep_state["markets_priced"], self.sweep_state["quotes"],
                 self.sweep_state["seconds"])
        return scanned

    async def _scan_symbol(self, s: Dict[str, Any], base: MarketContext,
                           trades: List[Dict[str, Any]], rules: List[Dict[str, Any]]) -> Dict[str, Any]:
        sym = s["symbol"]
        info = {"symbol": sym, "name": s.get("display_name") or sym, "market": s.get("market")}
        ctx = MarketContext(timestamp=base.timestamp, focus_symbol=sym, currency=base.currency,
                            account_balance=base.account_balance)
        ctx.active_symbols = base.active_symbols
        try:
            ctx.pip_decimals[sym] = max(0, int(round(-math.log10(float(s.get("pip") or 0.01)))))
        except (TypeError, ValueError):
            ctx.pip_decimals[sym] = 2
        cf = self._cf_cache.get(sym)
        if not cf or time.time() - cf[0] > 3600:
            cf = (time.time(), await self.deriv.contracts_for(sym))
            self._cf_cache[sym] = cf
        ctx.contracts_for[sym] = cf[1]
        offered_set = set(offered(cf[1]))
        if offered_set and not (offered_set & PRICEABLE):
            return {**info, "skipped": "no Digits/Options contracts here"}
        sel = set(selected_contracts())
        if sel and offered_set and not (offered_set & sel & PRICEABLE):
            return {**info, "skipped": "none of your selected contracts offered here"}
        resp = await self.deriv.ticks_history(sym, count=1000, style="ticks")
        h = resp.get("history") or {}
        prices = [float(p) for p in h.get("prices") or []]
        times = [float(t) for t in h.get("times") or []]
        if len(prices) < 60:
            return {**info, "skipped": f"only {len(prices)} ticks"}
        if len(times) == len(prices) and len(times) > 10:
            gaps = sorted(b - a for a, b in zip(times, times[1:]) if b > a)
            if gaps:
                qm.TICK_SECONDS[sym] = min(60.0, max(0.5, gaps[len(gaps) // 2]))
        ctx.ticks[sym] = prices
        sigma = qm.synthetic_sigma(sym)
        grid_mode = sigma is not None                    # the model fits → search the matrix
        async with self._cpu_sem:
            if grid_mode:
                cands = await asyncio.to_thread(
                    self.search.grid, sym, prices[-1], sigma, ctx.pip_decimals[sym],
                    (cf[1] or {}).get("available", []) or [], offered_set)
            else:
                cands = await asyncio.to_thread(self.candidate_rows, ctx, True)
        payouts: Dict[str, Any] = {}
        now = time.time()
        for c in cands:                                  # remembered prices
            hit = self._quotes.get((sym, c["key"]))
            if hit and now - hit[0] < QUOTE_TTL_S:
                payouts[c["key"]] = hit[1]
        if grid_mode:
            # Adaptive: quote the points with the best predicted EV (+ exploration).
            stale = self.search.select(sym, cands, set(payouts), GRID_BUDGET)
        else:
            stale = [c for c in cands if c["key"] not in payouts]
        info["cached"] = len(payouts)
        if stale:
            async with self._probe_sem:
                try:
                    rows = []
                    # Small batches, saved as they arrive: if the sweep's time runs
                    # out, the prices already collected are kept for the next sweep.
                    for i in range(0, len(stale), QUOTE_BATCH):
                        batch = stale[i:i + QUOTE_BATCH]
                        got = await self.deriv.quote_many(
                            sym, [{"contract_type": c["contract"], "params": c["params"]} for c in batch],
                            stake=1.0, concurrency=4)
                        for c, r in zip(batch, got):
                            if r.get("ok") and r.get("payout_ratio"):
                                payouts[c["key"]] = r
                                self._quotes[(sym, c["key"])] = (time.time(), r)
                                if grid_mode:
                                    self.search.observe(sym, c, float(r["payout_ratio"]))
                            elif grid_mode and not r.get("rate_limited"):
                                self.search.mark_failed(sym, c["key"])     # not offered — skip it
                        rows.extend(got)
                    errs = [str(r.get("error")) for r in rows if not r.get("ok") and r.get("error")
                            and not r.get("rate_limited")]
                    info["rate_limited"] = sum(1 for r in rows if r.get("rate_limited"))
                    if errs:
                        from collections import Counter
                        info["probe_errors"] = [f"{n}× {e[:110]}" for e, n in
                                                Counter(errs).most_common(3)]
                except Exception as exc:  # noqa: BLE001
                    return {**info, "skipped": f"pricing failed: {str(exc)[:90]}"}
        if not info.get("rate_limited"):
            self._scanned_at[sym] = time.time()
        ctx.extra.update({"payouts": payouts, "_wr_candidates": cands,
                          "_wr_evidence": _evidence([t for t in trades if t.get("symbol") == sym]),
                          "history": {"rules": [r for r in rules if r.get("symbol") in (None, sym)]}})
        async with self._cpu_sem:
            if any(r.get("condition") for r in ctx.extra["history"]["rules"]):
                ctx.extra["entry_indicators"] = await asyncio.to_thread(self.entry_indicators, ctx)
            short, rejected = await asyncio.to_thread(self.shortlist, ctx)
        board = [{**c, "pip": ctx.pip_decimals.get(sym, 2)} for c in ctx.extra.get("_wr_board") or []]
        if board:
            self.boards[sym] = board
        min_ev = settings.live_min_ev_pct / 100.0
        edge = [c for c in short if c["proven"] or (c.get("model_ok") and c["ev_eff"] >= min_ev)]
        best = short[0] if short else (rejected[0] if rejected else None)
        trusted = [c for c in board if c.get("model_ok") is not False]
        top = max(trusted or board, key=lambda c: c["ev_eff"]) if board else None
        new_q = len(payouts) - info.get("cached", 0)
        bus.emit("market", (f"🔎 {sym}: {len(cands):,} setups in the matrix · {len(payouts)} priced"
                            + (f" (+{new_q} new)" if new_q > 0 else "")
                            + (f" ({info.get('cached', 0)} remembered)" if info.get("cached") else "")
                            + (f" · best {top['contract']} {top['payout_ratio']}x × p {top['p_eff']} → "
                               f"EV {top['ev_eff']:+.2%}" + ("" if trusted else
                                                              " (maths doesn't fit this index — not trusted)")
                               if top else " · nothing priceable")
                            + (" · 🎯 EDGE" if edge else " · explore-only" if short else " · no signal")),
                 symbol=sym)
        return {**info, "probed": len(cands), "priced": len(payouts), "shortlist": short,
                "grid": grid_mode,
                "best_trusted": ({k: top[k] for k in ("contract", "params", "payout_ratio", "ev_eff")}
                                 if top and trusted else None),
                "payouts": payouts, "candidates": cands,
                "signal": "edge" if edge else ("explore" if short else None),
                "best": {k: best[k] for k in ("contract", "params", "payout_ratio", "p_eff", "ev_eff",
                                               "evidence_n", "proven", "exploration")}
                if best else None}

    @staticmethod
    def pick_signals(rows: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
        """Markets to debate: every edge signal (best first, up to `limit`); with
        none, the single best paper exploration across ALL markets."""
        edge = [r for r in rows if r.get("signal") == "edge"]
        edge.sort(key=lambda r: r["shortlist"][0]["score"], reverse=True)
        if edge:
            return edge[:max(1, limit)]
        explore = [r for r in rows if r.get("signal") == "explore"]
        explore.sort(key=lambda r: r["shortlist"][0]["score"], reverse=True)
        if explore:
            return explore[:1]
        # Nothing tradeable: the room still convenes on the market closest to
        # profit — to reason about it and steer the matrix search.
        review = [r for r in rows if r.get("best_trusted")]
        review.sort(key=lambda r: r["best_trusted"]["ev_eff"], reverse=True)
        return review[:1]

    # ══════════════════════════════════════════════════════════════════════════
    #  2) The trading policy + shortlist
    # ══════════════════════════════════════════════════════════════════════════
    def shortlist(self, ctx: MarketContext) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Returns (shortlist, rejected) — each candidate fully priced and judged."""
        live = settings.trading_mode is TradingMode.LIVE
        band = max(0.0, settings.exploration_band_pct) / 100.0
        min_ev = settings.live_min_ev_pct / 100.0
        min_n = UNTRUSTED_EVIDENCE
        payouts = ctx.extra.get("payouts") or {}
        evidence = ctx.extra.get("_wr_evidence") or {}
        rules = (ctx.extra.get("history") or {}).get("rules") or []
        ind = ctx.extra.get("entry_indicators") or {}
        dig_verdict = briefs.digits_brief(ctx).get("verdict", "")
        backers = self._backers(ctx)
        keep, rejected = [], []
        for c in ctx.extra.get("_wr_candidates") or []:
            q = payouts.get(c["key"])
            if not q:
                continue
            payout = float(q["payout_ratio"])
            r = c["row"]
            if c["family"] == "digits":
                p_model = r["p_estimate"] if dig_verdict.startswith("non-random") else r["p_uniform"]
                k = K_DIGITS
            else:
                p_model, k = r["p_model"], K_OPTIONS
            if not p_model:
                continue
            ev_model = p_model * payout - 1.0
            n, excess, var = evidence.get(c["key"], (0, 0.0, 0.0))
            p_eff = min(0.999, max(0.001, p_model + excess / (n + k)))
            ev_eff = p_eff * payout - 1.0
            z = excess / math.sqrt(var) if var > 0 else 0.0
            mispriced = c["family"] == "digits" and r["p_uniform"] * payout - 1.0 >= min_ev
            # The options model (fixed volatility, no drift) is only right for the
            # Volatility indices. On Bull/Bear (drift), Crash/Boom/Jump (jumps),
            # Step and real markets its EV is not trustworthy — edge needs evidence.
            model_ok = c["family"] == "digits" or qm.synthetic_sigma(ctx.focus_symbol or "") is not None
            # A tradeable edge: a digit mispricing, a positive EV where the model fits,
            # or (where it doesn't fit) a positive EV our own trades have confirmed.
            proven = mispriced or (ev_eff >= min_ev and (
                model_ok or (n >= min_n and z >= Z_PROVEN)))
            cand = {"key": c["key"], "contract": c["contract"], "params": c["params"],
                    "family": c["family"], "payout_ratio": round(payout, 4),
                    "p_model": round(p_model, 4), "p_eff": round(p_eff, 4),
                    "ev_model": round(ev_model, 4), "ev_eff": round(ev_eff, 4),
                    "evidence_n": n, "evidence_z": round(z, 2), "proven": proven,
                    "mispriced": mispriced, "model_ok": model_ok, "exploration": not proven,
                    "required_ev": round(min_ev if proven else -band, 4),
                    "backers": backers.get(c["contract"], [])}
            why = None
            if not proven and not model_ok:
                why = "pricing model doesn't fit this index — no exploring blind"
            elif not proven and ev_eff < -band:
                why = f"EV_eff {ev_eff:+.2%} is outside the {band:.0%} exploration band"
            bonus = 0.0
            for rule in rules:
                if rule.get("contract_type") and rule["contract_type"] != c["contract"]:
                    continue
                if rule.get("condition") and not _rule_matches(rule, ind):
                    continue
                if rule.get("action") == "avoid" and float(rule.get("confidence") or 0) >= 0.3:
                    why = why or f"matches lesson #{rule.get('id')}: {rule.get('rule_text')}"
                    cand["matched_rule"] = rule.get("id")
                elif rule.get("action") == "prefer":
                    bonus += 0.01 * float(rule.get("confidence") or 0.5)
                    cand["matched_rule"] = rule.get("id")
            cand["score"] = round(ev_eff + bonus + (0.0 if proven else 0.02 / math.sqrt(1 + n))
                                  + 0.002 * len(cand["backers"]), 5)
            if why:
                cand["rejected"] = why
                rejected.append(cand)
            else:
                keep.append(cand)
        ctx.extra["_wr_board"] = [dict(c) for c in keep + rejected]
        keep.sort(key=lambda x: x["score"], reverse=True)
        rejected.sort(key=lambda x: x["ev_eff"], reverse=True)
        top = keep[:SHORTLIST]
        for i, cnd in enumerate(top, start=1):
            cnd["id"] = f"C{i}"
        return top, rejected[:8]

    @staticmethod
    def _backers(ctx: MarketContext) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        for d in ctx.prior_decisions:
            if d.approval and d.recommended_contract and not d.is_veto and d.error is None:
                out.setdefault(d.recommended_contract.upper(), []).append(d.agent_id)
        return out

    # ══════════════════════════════════════════════════════════════════════════
    #  3) Floor debate (#40 moderates; one LLM call)
    # ══════════════════════════════════════════════════════════════════════════
    async def debate(self, ctx: MarketContext, shortlist: List[Dict[str, Any]],
                     review: bool = False) -> Dict[str, Any]:
        if not shortlist:
            return {"choice": None, "transcript": [], "source": "none",
                    "rationale": "Nothing priced passes the trading policy this cycle."}
        floor = [d for d in ctx.prior_decisions if d.squad in (2, 3, 6, 7, 8) and d.error is None]
        roster = [{"handle": self.handle(a.agent_id), "agent_id": a.agent_id, "squad": a.squad}
                  for a in self.swarm.all if a.squad in (2, 3, 6, 7, 8, 9)]
        votes = [{"handle": self.handle(d.agent_id), "approve": d.approval,
                  "conf": round(d.confidence), "contract": d.recommended_contract,
                  "why": d.reasoning[:160], "quip": (d.extra or {}).get("quip", "")[:120]}
                 for d in floor][:30]
        mode = settings.trading_mode.value.upper()
        system = (
            "You are #40 “The Floor Boss”, moderating the War Room of a 40-agent prop desk "
            "trading Deriv Options and Digits. Write the live floor debate: veterans from the "
            "roster speak in character, reply to each other BY HANDLE, challenge weak numbers "
            "and settle on one candidate. " + DESK_RULES +
            " You may only choose a candidate id from the shortlist, or NONE. You cannot change "
            "any number. Candidates marked exploration=true are learning trades at the minimum "
            "stake (slightly negative EV) that the account owner has explicitly authorised, in "
            "paper AND live — that is how the desk trades and builds evidence while no positive "
            "edge exists. Pick the best of them unless there is a concrete reason not to (a "
            "matched lesson, a shock headline, a broken payload); being negative-EV is NOT a "
            "reason — that is known and accepted. "
            "Respond ONLY with the JSON object described."
            + (" REVIEW SESSION: nothing on this market passes the trading policy (every EV is "
               "below the bar), so choice MUST be 'NONE'. Debate why the book is negative here "
               "and use search_focus to send the price search to the corner of the contract "
               "matrix (contract type × duration × barrier) most likely to hide a thinner "
               "Deriv margin." if review else
               " Also suggest search_focus for where the price search should look next.")
        )
        cov = self.search.stats if hasattr(self, "search") else {}
        user = (
            f"Mode: {mode}. Symbol: {ctx.focus_symbol}.\n"
            f"Matrix search so far: {cov.get('learned', 0)} live prices learned across the "
            f"contract × duration × barrier grid.\n"
            f"Situation: {json.dumps(briefs.awareness(ctx), default=str)}\n\n"
            f"Roster: {json.dumps(roster)}\n\n"
            f"Shortlist (already passed the trading policy; ev = expected profit per 1 staked; "
            f"p_eff = model probability adjusted by our real results):\n"
            f"{json.dumps([{**{k: c.get(k) for k in ('id', 'contract', 'params', 'payout_ratio', 'p_model', 'p_eff', 'ev_model', 'ev_eff', 'evidence_n', 'exploration', 'backers')}, 'model_trustworthy': c.get('model_ok') is not False} for c in shortlist], default=str)}\n"
            "(model_trustworthy=false: the pricing model doesn't fit this index — drift or jumps — "
            "so its EV is NOT real until our own trades confirm it.)\n\n"
            f"Floor votes so far: {json.dumps(votes, default=str)}\n\n"
            f"Macro: {json.dumps((ctx.extra.get('intel') or {}).get('macro_risk'), default=str)}\n"
            f"Lessons: {json.dumps([r.get('rule_text') for r in (ctx.extra.get('history') or {}).get('rules', [])[:6]])}\n\n"
            "Run the debate and give the floor's choice."
        )
        t0 = time.perf_counter()
        try:
            res = await self.router.route_json_full(
                task=TaskClass.HEAVY_REASON, system=system, user=user,
                schema_hint=DEBATE_SCHEMA, temperature=0.6, max_tokens=2500)
            data = res.data if isinstance(res.data, dict) else {}
            transcript = self._clean_transcript(data.get("transcript"))
            choice = str(data.get("choice") or "").strip().upper()
            ids = {c["id"] for c in shortlist}
            if review:
                choice = "NONE"
            if choice not in ids and choice != "NONE":
                raise ValueError(f"floor chose {choice!r}, not a shortlist id")
            self._take_focus(data.get("search_focus"), ctx.focus_symbol)
            if not transcript:
                raise ValueError("empty transcript")
            return {"choice": None if choice == "NONE" else choice, "transcript": transcript,
                    "rationale": str(data.get("rationale") or "")[:400], "source": "llm",
                    "provider": res.provider.value, "model": res.model,
                    "latency_ms": round((time.perf_counter() - t0) * 1000)}
        except (LLMRouterError, ValueError, KeyError, TypeError) as exc:
            log.info("Floor debate fell back to the deterministic chair: %s", exc)
            fb = self._fallback_debate(ctx, shortlist, str(exc))
            if review:
                fb["choice"] = None
                fb["transcript"][-1]["text"] = (f"Chair: nothing tradeable — best is {shortlist[0]['contract']} "
                                                f"at EV {shortlist[0]['ev_eff']:+.2%}. We keep searching the matrix.")
            return fb

    def _take_focus(self, raw: Any, symbol: Optional[str]) -> None:
        focus = []
        for f in (raw if isinstance(raw, list) else [])[:3]:
            if not isinstance(f, dict):
                continue
            ct = str(f.get("contract") or "").upper()
            if ct not in PRICEABLE:
                continue
            dur = str(f.get("duration") or "").strip().lower().replace(" ", "")
            focus.append((ct, dur, time.time() + 1800, str(f.get("why") or "")[:140]))
        if focus:
            self.search.focus = focus
            bus.emit("decision", "🧭 Floor steers the matrix search → " + " · ".join(
                f"{ct} {d or 'all durations'}" + (f" ({w})" if w else "") for ct, d, _, w in focus),
                symbol=symbol)

    def _clean_transcript(self, raw: Any) -> List[Dict[str, str]]:
        out = []
        valid = {self.handle(a.agent_id): a.agent_id for a in self.swarm.all}
        for m in raw if isinstance(raw, list) else []:
            if not isinstance(m, dict) or not m.get("text"):
                continue
            speaker = str(m.get("speaker") or "")[:60]
            aid = str(m.get("agent_id") or valid.get(speaker) or "")
            if aid in valid.values():
                speaker = self.handle(aid)
            out.append({"speaker": speaker, "agent_id": aid,
                        "to": str(m.get("to") or "")[:60], "text": str(m["text"])[:300]})
        return out[:14]

    def _fallback_debate(self, ctx, shortlist, why: str) -> Dict[str, Any]:
        top = shortlist[0]
        lines = []
        for d in ctx.prior_decisions:
            q = (d.extra or {}).get("quip")
            if q and d.squad in (6, 7, 8):
                lines.append({"speaker": self.handle(d.agent_id), "agent_id": d.agent_id,
                              "to": (d.extra or {}).get("addressed_to", ""), "text": q[:300]})
        lines = lines[:6]
        lines.append({"speaker": self.handle("warroom_floor_boss"), "agent_id": "warroom_floor_boss",
                      "to": "", "text": (f"Chair's call: {top['id']} {top['contract']} — best "
                                         f"evidence-adjusted EV {top['ev_eff']:+.2%} on the board.")})
        return {"choice": top["id"], "transcript": lines, "source": "fallback",
                "rationale": f"Deterministic chair (debate unavailable: {why[:120]}).", "error": why}

    # ══════════════════════════════════════════════════════════════════════════
    #  4) Weighted floor vote + vetoes + judge → trade spec
    # ══════════════════════════════════════════════════════════════════════════
    @staticmethod
    def support(d: AgentDecision, final: Dict[str, Any]) -> float:
        if not d.approval:
            return 0.0
        rc = (d.recommended_contract or "").upper()
        if not rc:
            return 0.5
        if rc == final["contract"]:
            return 1.0
        if _side(rc) == _side(final["contract"]) and _side(rc) in ("UP", "DOWN"):
            return 0.75
        return 0.0

    def weighted_vote(self, ctx: MarketContext, final: Dict[str, Any]) -> Dict[str, Any]:
        cred = ctx.extra.get("credibility") or {}
        is_digit = final["contract"].startswith("DIGIT")
        num = den = 0.0
        rows = []
        for d in ctx.prior_decisions:
            if d.is_veto or d.error is not None or d.agent_id in (
                    "supreme_consensus_judge", "execution_sniper"):
                continue
            # Specialists only vote inside their own book.
            if (d.squad == 6 and not is_digit) or (d.squad == 7 and is_digit):
                continue
            w = float(cred.get(d.agent_id, 1.0))
            s = self.support(d, final)
            num += w * (d.confidence / 100.0) * s
            den += w
            rows.append({"agent_id": d.agent_id, "handle": self.handle(d.agent_id),
                         "squad": d.squad, "weight": round(w, 3), "support": s,
                         "confidence": round(d.confidence), "approve": d.approval,
                         "contract": d.recommended_contract})
        pct = 100.0 * num / den if den else 0.0
        return {"weighted_pct": round(pct, 1), "voters": len(rows), "rows": rows}

    def support_threshold(self, adaptive: Optional[float]) -> Tuple[float, str]:
        if settings.autopilot and adaptive is not None:
            t = max(25.0, min(70.0, adaptive * 0.7))
            return t, f"{t:.0f}% (Autopilot: 0.7 × adaptive {adaptive:.0f}%)"
        return settings.war_room_support_pct, f"{settings.war_room_support_pct:.0f}% (setting)"

    def session(self, ctx: MarketContext) -> Dict[str, Any]:
        return ctx.extra.setdefault("_wr_session", self.last)

    async def decide(self, ctx: MarketContext, adaptive_threshold: Optional[float]) -> ConsensusResult:
        sess = self.session(ctx)
        final = ctx.extra.get("final_proposal")
        if not final:
            return ConsensusResult(approved=False, reasons=[
                sess.get("debate", {}).get("rationale") or "the floor passed"])
        vote = self.weighted_vote(ctx, final)
        thr, why = self.support_threshold(adaptive_threshold)
        sess["vote"] = {**vote, "threshold": thr, "threshold_reason": why}
        tally = {"weighted_confidence": vote["weighted_pct"], "voters": vote["voters"]}
        vetoes = [d.agent_id for d in ctx.prior_decisions if d.vetoes]
        if vetoes:
            return ConsensusResult(approved=False, active_vetoes=vetoes, tally=tally,
                                   weighted_confidence=vote["weighted_pct"], threshold=thr,
                                   reasons=[f"veto by {', '.join(self.handle(v) for v in vetoes)}"])
        if vote["weighted_pct"] < thr:
            return ConsensusResult(approved=False, weighted_confidence=vote["weighted_pct"],
                                   tally=tally, threshold=thr, reasons=[
                f"floor support {vote['weighted_pct']:.1f}% < {thr:.0f}% needed"])
        result = ConsensusResult(approved=True, direction=final["contract"], tally=tally,
                                 weighted_confidence=vote["weighted_pct"], threshold=thr,
                                 reasons=[f"floor support {vote['weighted_pct']:.1f}% ≥ {thr:.0f}%"])
        judge = self.swarm.get("supreme_consensus_judge")
        if judge is not None:
            jd = await judge.analyze(ctx)
            ctx.prior_decisions.append(jd)
            result.judge = jd
            if not jd.approval:
                result.approved = False
                result.reasons.append(f"judge overruled: {jd.reasoning[:140]}")
                return result
            result.reasons.append(f"judge concurs ({jd.confidence:.0f}%)")
        risk = next((d for d in ctx.prior_decisions if d.agent_id == "risk_position_sizing"), None)
        stake = float((risk.extra or {}).get("stake") or 0.0) if risk else 0.0
        if stake <= 0:
            result.approved = False
            result.reasons.append("no stake from the risk agent")
            return result
        result.trade = {"symbol": ctx.focus_symbol, "contract_type": final["contract"],
                        "stake": round(stake, 2), "currency": ctx.currency,
                        "overrides": dict(final["params"]),
                        "backers": final.get("backers", []), "war_room": {
                            k: final.get(k) for k in ("key", "p_model", "p_eff", "ev_model", "ev_eff",
                                                      "evidence_n", "exploration", "payout_ratio")}}
        return result

    # ══════════════════════════════════════════════════════════════════════════
    #  Orchestration helpers used by the loop
    # ══════════════════════════════════════════════════════════════════════════
    async def run_front(self, ctx: MarketContext, run_agents) -> None:
        """Squads 6/7/8 huddle concurrently (the loop runs 2→3 alongside)."""
        vets = [a for sq in VETERAN_FRONT for a in self.swarm.by_squad(sq)]
        await run_agents(vets, ctx)

    async def floor(self, ctx: MarketContext) -> Optional[Dict[str, Any]]:
        """Shortlist → debate → final proposal (stored on ctx for every later agent)."""
        short, rejected = self.shortlist(ctx)
        sym = ctx.focus_symbol
        if ctx.extra.get("_wr_board"):       # freshest numbers (incl. evidence) → shared board
            self.boards[sym] = [{**c, "pip": ctx.pip_decimals.get(sym, 2)} for c in ctx.extra["_wr_board"]]
        review = not short
        if review:
            board = sorted(ctx.extra.get("_wr_board") or [],
                           key=lambda c: (c.get("model_ok") is not False, c["ev_eff"]), reverse=True)[:5]
            for i, c in enumerate(board, start=1):
                c["id"] = f"R{i}"
            short_for_debate = board
            if board:
                bus.emit("decision", f"📋 {sym} review (nothing tradeable): " + " · ".join(
                    f"{c['id']} {c['contract']} {c['params'].get('duration')}{c['params'].get('duration_unit', '')} "
                    f"{c['payout_ratio']}x EV {c['ev_eff']:+.2%}" for c in board), symbol=sym)
        else:
            short_for_debate = short
            bus.emit("decision", f"📋 {sym} shortlist: " + " · ".join(
                f"{c['id']} {c['contract']} {c['payout_ratio']}x EV {c['ev_eff']:+.2%}" for c in short),
                symbol=sym)
        deb = await self.debate(ctx, short_for_debate, review=review)
        for m in deb.get("transcript") or []:
            bus.emit("debate", f"{m['speaker']}" + (f" → {m['to']}" if m.get("to") else "") +
                     f": {m['text']}", symbol=sym, agent=m.get("agent_id"))
        if short_for_debate:
            bus.emit("decision", f"🏛 Floor's call on {sym}: "
                                 f"{deb.get('choice') or 'PASS'} — {deb.get('rationale', '')}", symbol=sym)
        chosen = None if review else next((c for c in short if c["id"] == deb.get("choice")), None)
        if chosen:
            chosen = {**chosen, "by": "war_room", "reasoning": deb.get("rationale", "")}
            ctx.extra["final_proposal"] = chosen
            ctx.extra["final_win_prob"] = chosen["p_eff"]
            ctx.extra["exploration"] = chosen["exploration"]
        self.session(ctx).update({"shortlist": short, "rejected": rejected, "debate": deb,
                                  "final": chosen, "quips": self._quips(ctx)})
        return chosen

    def _quips(self, ctx: MarketContext) -> List[Dict[str, Any]]:
        return [{"handle": self.handle(d.agent_id), "agent_id": d.agent_id, "squad": d.squad,
                 "approve": d.approval, "veto": d.is_veto, "confidence": round(d.confidence),
                 "contract": d.recommended_contract, "quip": (d.extra or {}).get("quip", ""),
                 "to": (d.extra or {}).get("addressed_to", ""), "why": d.reasoning[:220],
                 "error": d.error}
                for d in ctx.prior_decisions if d.squad >= 6]

    def finish(self, ctx: MarketContext, result: ConsensusResult) -> None:
        sess = self.session(ctx)
        sess["quips"] = self._quips(ctx)
        sess["outcome"] = result.headline()
        sess["approved"] = result.approved
        sess["finished"] = time.time()
        sym = ctx.focus_symbol
        final = ctx.extra.get("final_proposal")
        v = sess.get("vote")
        if v:
            bus.emit("vote", f"🗳 {sym}: floor support {v['weighted_pct']}% from {v['voters']} voters "
                             f"(needs {v['threshold']:.0f}%)", symbol=sym)
        for d in ctx.prior_decisions:
            if d.vetoes:
                bus.emit("veto", f"⛔ {self.handle(d.agent_id)} vetoed on {sym}: {d.reasoning[:200]}",
                         symbol=sym, agent=d.agent_id)
        bus.emit("decision", f"{'✅' if result.approved else '❌'} {sym}: {result.headline()}", symbol=sym)

    def snapshot(self) -> Dict[str, Any]:
        """The session to show: the latest finished one (or the one running)."""
        done = [x for x in self.sessions.values() if x.get("finished")]
        return max(done, key=lambda x: x["finished"]) if done else self.last

    def sessions_summary(self) -> List[Dict[str, Any]]:
        rows = []
        for x in sorted(self.sessions.values(), key=lambda x: x.get("time", 0), reverse=True)[:12]:
            f = x.get("final") or {}
            rows.append({"symbol": x.get("symbol"), "time": x.get("time"), "cycle": x.get("cycle"),
                         "outcome": x.get("outcome") or "debating…", "approved": x.get("approved"),
                         "pick": f"{f.get('contract')} {f.get('params')}" if f else None,
                         "ev_eff": f.get("ev_eff")})
        return rows


# ── evidence helpers ─────────────────────────────────────────────────────────
def _evidence(trades: List[Dict[str, Any]]) -> Dict[str, Tuple[int, float, float]]:
    """Per candidate key: (n, Σ(win − p_model), Σ p(1−p)) over closed trades."""
    out: Dict[str, List[float]] = {}
    for t in trades:
        cons = t.get("consensus") or {}
        wr = cons.get("war_room") if isinstance(cons, dict) else None
        if not isinstance(wr, dict) or t.get("win") is None:
            continue
        key, p = wr.get("key"), _f(wr.get("p_model"))
        if not key or p is None:
            continue
        acc = out.setdefault(key, [0, 0.0, 0.0])
        acc[0] += 1
        acc[1] += (1.0 if t["win"] else 0.0) - p
        acc[2] += p * (1 - p)
    return {k: (int(v[0]), v[1], v[2]) for k, v in out.items()}


def _summary_rows(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    closed = [t for t in trades if t.get("win") is not None]
    n = len(closed)
    wins = sum(1 for t in closed if t["win"])
    return {"trades": n, "wins": wins, "losses": n - wins,
            "win_rate": round(wins / n, 3) if n else None,
            "pnl": round(sum(float(t.get("profit") or 0) for t in closed), 2)}


def _rule_matches(rule: Dict[str, Any], ind: Dict[str, Any]) -> bool:
    from core.memory_db import MemoryDB
    try:
        return MemoryDB.rule_matches(rule, ind)
    except Exception:  # noqa: BLE001
        return False
