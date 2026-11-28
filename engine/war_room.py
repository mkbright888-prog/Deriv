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
                LIVE   needs EV_eff ≥ live_min_ev, ≥ live_min_evidence trades and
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
from engine.consensus import ConsensusResult

log = get_logger(__name__)

K_DIGITS, K_OPTIONS = 100.0, 30.0
Z_PROVEN = 1.645
SHORTLIST = 5
VETERAN_FRONT = (6, 7, 8)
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
        self.last: Dict[str, Any] = {}       # dashboard snapshot of the latest session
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
    def candidate_rows(ctx: MarketContext) -> List[Dict[str, Any]]:
        """Every Digits + Options candidate the briefs can price, with its params."""
        rows: List[Dict[str, Any]] = []
        digits, _ = briefs._digits(ctx)
        for c in briefs.digit_candidates(ctx, digits[-1000:]) if len(digits) >= 50 else []:
            params: Dict[str, Any] = {"duration": 1, "duration_unit": "t"}
            if c["prediction"] is not None:
                params["barrier"] = c["prediction"]
            rows.append({"key": c["key"], "contract": c["contract"], "params": params,
                         "family": "digits", "row": c})
        opts = briefs.options_candidates(ctx)
        for c in opts.get("candidates", []) if opts.get("available") else []:
            rows.append({"key": c["key"], "contract": c["contract"], "params": dict(c["params"]),
                         "family": "options", "row": c})
        seen, out = set(), []
        for r in rows:
            if r["key"] not in seen:
                seen.add(r["key"])
                out.append(r)
        return out

    async def prepare(self, ctx: MarketContext) -> None:
        self.cycles += 1
        sym = ctx.focus_symbol or ""
        cands = self.candidate_rows(ctx)
        ctx.extra["_wr_candidates"] = cands

        async def probe():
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
        ctx.extra["payouts"] = payouts
        ctx.extra.pop("_briefs", None)       # rebuild briefs with live payouts
        if intel_snap:
            ctx.extra["intel"] = intel_snap
        if reg:
            ctx.extra["regimes"] = reg
        ctx.extra.update(mem)
        ctx.extra["entry_indicators"] = self.entry_indicators(ctx)
        self.last = {"cycle": self.cycles, "symbol": sym, "time": time.time(),
                     "probed": len(cands), "priced": len(payouts),
                     "macro_risk": (intel_snap or {}).get("macro_risk"),
                     "regime": ((reg or {}).get("symbols") or {}).get(sym)}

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
    #  2) The trading policy + shortlist
    # ══════════════════════════════════════════════════════════════════════════
    def shortlist(self, ctx: MarketContext) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Returns (shortlist, rejected) — each candidate fully priced and judged."""
        live = settings.trading_mode is TradingMode.LIVE
        band = max(0.0, settings.exploration_band_pct) / 100.0
        min_ev = settings.live_min_ev_pct / 100.0
        min_n = max(0, int(settings.live_min_evidence))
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
            proven = mispriced or (n >= min_n and z >= Z_PROVEN and ev_eff >= min_ev)
            cand = {"key": c["key"], "contract": c["contract"], "params": c["params"],
                    "family": c["family"], "payout_ratio": round(payout, 4),
                    "p_model": round(p_model, 4), "p_eff": round(p_eff, 4),
                    "ev_model": round(ev_model, 4), "ev_eff": round(ev_eff, 4),
                    "evidence_n": n, "evidence_z": round(z, 2), "proven": proven,
                    "mispriced": mispriced, "exploration": not proven,
                    "required_ev": round(min_ev if live or proven else -band, 4),
                    "backers": backers.get(c["contract"], [])}
            why = None
            if live and not proven:
                why = (f"LIVE needs proven edge: EV_eff {ev_eff:+.2%}, {n}/{min_n} trades, "
                       f"z={z:.2f}")
            elif not live and not proven and ev_eff < -band:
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
    async def debate(self, ctx: MarketContext, shortlist: List[Dict[str, Any]]) -> Dict[str, Any]:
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
            "any number. Candidates marked exploration=true are PAPER learning trades at the "
            "minimum stake — that is how the desk builds evidence; pass on them only for a "
            "concrete reason (a matched lesson, a shock headline, a broken payload). "
            "Respond ONLY with the JSON object described."
        )
        user = (
            f"Mode: {mode}. Symbol: {ctx.focus_symbol}.\n"
            f"Situation: {json.dumps(briefs.awareness(ctx), default=str)}\n\n"
            f"Roster: {json.dumps(roster)}\n\n"
            f"Shortlist (already passed the trading policy; ev = expected profit per 1 staked; "
            f"p_eff = model probability adjusted by our real results):\n"
            f"{json.dumps([{k: c[k] for k in ('id', 'contract', 'params', 'payout_ratio', 'p_model', 'p_eff', 'ev_model', 'ev_eff', 'evidence_n', 'exploration', 'backers')} for c in shortlist], default=str)}\n\n"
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
            if choice not in ids and choice != "NONE":
                raise ValueError(f"floor chose {choice!r}, not a shortlist id")
            if not transcript:
                raise ValueError("empty transcript")
            return {"choice": None if choice == "NONE" else choice, "transcript": transcript,
                    "rationale": str(data.get("rationale") or "")[:400], "source": "llm",
                    "provider": res.provider.value, "model": res.model,
                    "latency_ms": round((time.perf_counter() - t0) * 1000)}
        except (LLMRouterError, ValueError, KeyError, TypeError) as exc:
            log.info("Floor debate fell back to the deterministic chair: %s", exc)
            return self._fallback_debate(ctx, shortlist, str(exc))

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

    async def decide(self, ctx: MarketContext, adaptive_threshold: Optional[float]) -> ConsensusResult:
        final = ctx.extra.get("final_proposal")
        if not final:
            return ConsensusResult(approved=False, reasons=[
                self.last.get("debate", {}).get("rationale") or "the floor passed"])
        vote = self.weighted_vote(ctx, final)
        thr, why = self.support_threshold(adaptive_threshold)
        self.last["vote"] = {**vote, "threshold": thr, "threshold_reason": why}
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
        deb = await self.debate(ctx, short)
        chosen = next((c for c in short if c["id"] == deb.get("choice")), None)
        if chosen:
            chosen = {**chosen, "by": "war_room", "reasoning": deb.get("rationale", "")}
            ctx.extra["final_proposal"] = chosen
            ctx.extra["final_win_prob"] = chosen["p_eff"]
            ctx.extra["exploration"] = chosen["exploration"]
        self.last.update({"shortlist": short, "rejected": rejected, "debate": deb,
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
        self.last["quips"] = self._quips(ctx)
        self.last["outcome"] = result.headline()
        self.last["approved"] = result.approved

    def snapshot(self) -> Dict[str, Any]:
        return self.last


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
