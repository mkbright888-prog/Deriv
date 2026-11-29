"""
agents.squad3_strategists  —  Deriv Contract Strategists  (Nvidia / heavy reason)

10. MultipliersStrategist        — multiplier x10–x1000, SL, deal cancellation
11. DigitalOptionsStrategist     — Rise/Fall, Higher/Lower, Touch/No-Touch + expiry
12. DigitsStatisticalSpecialist  — Matches/Differs, Even/Odd, Over/Under
13. AccumulatorsTurbosStrategist — Accumulator growth 1–5%, Turbos
14. PayoutIVOptimizer  (VETO)    — checks Deriv's `proposal` payout edge

These translate "what the market is doing" into "which exact Deriv contract fits".
They read `ctx.focus_contracts()` (the `contracts_for` payload) so they only ever
propose contract types Deriv actually offers on the focus symbol right now.
"""
from __future__ import annotations

from typing import Any, Dict, List, Set

from config import TaskClass, settings
from agents.base_agent import BaseTradingAgent
from agents.schemas import STRATEGIST_SCHEMA, AgentDecision, MarketContext


def _available_contract_types(ctx: MarketContext) -> Set[str]:
    cf = ctx.focus_contracts()
    available = cf.get("available", []) if isinstance(cf, dict) else []
    from core.contracts import is_allowed
    return {c.get("contract_type") for c in available
            if c.get("contract_type") and is_allowed(c["contract_type"])}


def _contract_catalogue(ctx: MarketContext, families: Set[str]) -> List[Dict[str, Any]]:
    """Trimmed list of offered contracts filtered to the given category families."""
    cf = ctx.focus_contracts()
    rows = []
    for c in (cf.get("available", []) if isinstance(cf, dict) else []):
        from core.contracts import is_allowed
        if not is_allowed(str(c.get("contract_type", ""))):
            continue                               # owner's selection is absolute
        if c.get("contract_category") in families or c.get("contract_type") in families:
            rows.append({
                "type": c.get("contract_type"),
                "category": c.get("contract_category"),
                "min_dur": c.get("min_contract_duration"),
                "max_dur": c.get("max_contract_duration"),
                "barriers": c.get("barriers"),
                "barrier_category": c.get("barrier_category"),
            })
    return rows[:25]


class _StrategistBase(BaseTradingAgent):
    squad = 3
    task_class = TaskClass.HEAVY_REASON
    temperature = 0.2
    max_tokens = 800
    decision_schema = STRATEGIST_SCHEMA
    contract_prefixes: tuple = ()          # which contract types this agent prices

    def _focus(self, ctx: MarketContext) -> str:
        if not ctx.focus_symbol:
            raise ValueError("no focus_symbol set")
        return ctx.focus_symbol

    def prompt_suffix(self, ctx: MarketContext) -> str:
        if not settings.autopilot:
            return ("\n\nIn `parameters`, propose duration/multiplier/barrier/exits "
                    "if relevant (the user's fixed defaults may override them).")
        offers = []
        for c in (ctx.focus_contracts() or {}).get("available", []) or []:
            ct = str(c.get("contract_type", "")).upper()
            if any(ct.startswith(px) for px in self.contract_prefixes):
                offers.append({k: c.get(k) for k in (
                    "contract_type", "min_contract_duration", "max_contract_duration",
                    "multiplier_range", "growth_rate_range", "last_digit_range",
                    "barrier", "barriers") if c.get(k) not in (None, [], "")})
        perf = (ctx.extra or {}).get("performance") or {}
        return (
            "\n\nAUTOPILOT IS ON — you choose the trade's exact parameters to "
            "maximise expected profit, not just the direction.\n"
            f"What Deriv offers for your contracts on this symbol: {self._fmt(offers[:8])}\n"
            f"This bot's actual results so far (learn from them — favour contracts and "
            f"settings with positive P/L, avoid repeating losers): {self._fmt(perf)}\n"
            "Fill `parameters` with concrete values inside Deriv's limits: duration + "
            "duration_unit sized to the signal's horizon; multiplier sized to "
            "volatility (lower when ATR is high); growth_rate low in choppy markets; "
            "take_profit_pct / stop_loss_pct as fractions of stake for a positive "
            "reward-to-risk. If no parameters give a positive edge, approval=false."
        )


class MultipliersStrategist(_StrategistBase):
    contract_prefixes = ("MULT",)
    agent_id = "multipliers_strategist"
    name = "Multipliers Strategist"

    def system_prompt(self) -> str:
        r = settings.risk
        return (
            "You are the Multipliers Strategist for Deriv. Multipliers give "
            f"leveraged directional exposure ({r.multiplier_min}x–{r.multiplier_max}x) "
            "with a defined stake, optional Stop Loss / Take Profit and Deal "
            "Cancellation (insurance against early adverse moves). Higher multiplier "
            "= larger P/L per pip AND closer stop-out — size it to the asset's "
            "volatility (ATR). Only favour Multipliers when there is a clear "
            "directional thrust worth leveraging. Respond ONLY with the JSON "
            "decision; put chosen multiplier/SL in `extra` via reasoning."
        )

    def build_user_prompt(self, ctx: MarketContext) -> str:
        sym = self._focus(ctx)
        snap = ctx.focus_indicators(300)
        cat = _contract_catalogue(ctx, {"multiplier"})
        return (
            f"Agent id: {self.agent_id}\nSymbol: {sym}\n"
            f"M5 indicators: {self._fmt(snap)}\n"
            f"Offered multiplier contracts: {self._fmt(cat)}\n"
            f"Prior squad views: {self._fmt(_prior_brief(ctx))}\n\n"
            "Decide if a MULTUP (long) or MULTDOWN (short) multiplier is the best "
            "vehicle. State the multiplier and a volatility-based stop in reasoning. "
            "recommended_contract = 'MULTUP' or 'MULTDOWN'."
        )


class DigitalOptionsStrategist(_StrategistBase):
    contract_prefixes = ("CALL", "PUT", "ONETOUCH", "NOTOUCH", "HIGHER", "LOWER")
    agent_id = "digital_options_strategist"
    name = "Digital Options Strategist"

    def system_prompt(self) -> str:
        return (
            "You are the Digital Options Strategist for Deriv. You choose among "
            "Rise/Fall (CALL/PUT), Higher/Lower (CALL/PUT with a barrier) and "
            "Touch/No-Touch (ONETOUCH/NOTOUCH), and you pick the optimal expiry "
            "(ticks, seconds or minutes) to match the signal's horizon. Short, "
            "sharp momentum → tick/second expiries; structural setups → minutes. "
            "Respond ONLY with the JSON decision."
        )

    def build_user_prompt(self, ctx: MarketContext) -> str:
        sym = self._focus(ctx)
        cat = _contract_catalogue(ctx, {"callput", "touchnotouch", "highlowticks"})
        return (
            f"Agent id: {self.agent_id}\nSymbol: {sym}\n"
            f"Offered digital contracts: {self._fmt(cat)}\n"
            f"Prior squad views: {self._fmt(_prior_brief(ctx))}\n\n"
            "Select the best digital contract type AND expiry. recommended_contract "
            "∈ {CALL, PUT, ONETOUCH, NOTOUCH}. State the expiry (e.g. '5t', '60s', "
            "'5m') and any barrier in reasoning."
        )


class DigitsStatisticalSpecialist(_StrategistBase):
    contract_prefixes = ("DIGIT",)
    agent_id = "digits_statistical_specialist"
    name = "Digits & Statistical Specialist"

    def system_prompt(self) -> str:
        return (
            "You are the Digits & Statistical Specialist for Deriv synthetics. You "
            "trade last-digit contracts: Matches/Differs (DIGITMATCH/DIGITDIFF), "
            "Even/Odd (DIGITEVEN/DIGITODD) and Over/Under (DIGITOVER/DIGITUNDER). "
            "You act ONLY on a statistically meaningful skew in the digit "
            "distribution (elevated chi-square / a persistently over- or under-"
            "represented digit) — never on a uniform distribution, where the house "
            "edge dominates. Respond ONLY with the JSON decision."
        )

    def build_user_prompt(self, ctx: MarketContext) -> str:
        sym = self._focus(ctx)
        from quant import indicators as ind
        quotes = ctx.focus_ticks()
        if len(quotes) < 50:
            raise ValueError("insufficient ticks for digit analysis")
        ds = ind.digit_stats(quotes[-500:], pip_decimals=ctx.pip(sym))
        types = _available_contract_types(ctx)
        digit_types = sorted(t for t in types if t and t.startswith("DIGIT"))
        return (
            f"Agent id: {self.agent_id}\nSymbol: {sym}\n"
            f"Digit distribution (last {ds.get('count')} ticks): {self._fmt(ds)}\n"
            f"Available digit contracts: {digit_types}\n\n"
            "Only approve on a real skew (chi_square well above ~15 for 500 samples, "
            "or a clear even/odd / over-under imbalance). recommended_contract ∈ the "
            "available DIGIT* types; name the target digit/barrier in reasoning."
        )


class AccumulatorsTurbosStrategist(_StrategistBase):
    contract_prefixes = ("ACCU", "TURBOS")
    agent_id = "accumulators_turbos_strategist"
    name = "Accumulators & Turbos Strategist"

    def system_prompt(self) -> str:
        r = settings.risk
        return (
            "You are the Accumulators & Turbos Strategist for Deriv. ACCUMULATORS "
            f"grow the stake by a fixed rate ({r.accumulator_growth_min_pct}–"
            f"{r.accumulator_growth_max_pct}% per tick) while price stays inside a "
            "dynamic range, and bust if it breaks out — ideal for LOW-volatility, "
            "range-bound conditions. TURBOS are leveraged directional with a knockout "
            "barrier — ideal for strong directional momentum. Pick whichever the "
            "regime supports, or neither. Respond ONLY with the JSON decision."
        )

    def build_user_prompt(self, ctx: MarketContext) -> str:
        sym = self._focus(ctx)
        snap = ctx.focus_indicators(300)
        cat = _contract_catalogue(ctx, {"accumulator", "turbos"})
        return (
            f"Agent id: {self.agent_id}\nSymbol: {sym}\n"
            f"M5 indicators (note bandwidth/ATR for range vs trend): {self._fmt(snap)}\n"
            f"Offered accumulator/turbo contracts: {self._fmt(cat)}\n\n"
            "Low bandwidth + low ATR + ranging → ACCU (state growth rate). Strong "
            "directional thrust → TURBOSLONG/TURBOSSHORT. Otherwise approval=false. "
            "recommended_contract ∈ {ACCU, TURBOSLONG, TURBOSSHORT}."
        )


class PayoutIVOptimizer(_StrategistBase):
    """Agent 14 — VETO. Rejects trades where Deriv's pricing edge is unfavourable."""
    agent_id = "payout_iv_optimizer"
    name = "Payout & Implied Volatility Optimizer"
    is_veto = True
    task_class = TaskClass.HEAVY_REASON

    async def analyze(self, ctx: MarketContext) -> AgentDecision:
        """
        Deterministic gate on the live proposal(s): approve only if the best
        available payout ratio clears the configured minimum. No LLM needed —
        this must be exact and fast, and it holds veto power.
        """
        min_ratio = settings.risk.min_payout_ratio
        proposals = ctx.proposals or {}
        final = ctx.extra.get("final_proposal")
        if final:
            return self._war_room_check(ctx, final, proposals)
        if settings.autopilot and proposals:
            return self._expected_value_check(ctx, proposals)
        if not proposals:
            return AgentDecision.abstain(
                self.agent_id, "no live proposal to price-check",
                squad=self.squad, name=self.name, is_veto=self.is_veto,
            )

        best_key, best_ratio = None, -1.0
        for key, prop in proposals.items():
            payout = _num(prop.get("payout"))
            ask = _num(prop.get("ask_price")) or _num(prop.get("display_value"))
            if payout is None or not ask:
                continue
            ratio = payout / ask
            if ratio > best_ratio:
                best_ratio, best_key = ratio, key

        if best_key is None:
            return AgentDecision.abstain(
                self.agent_id, "proposals missing payout/ask fields",
                squad=self.squad, name=self.name, is_veto=self.is_veto,
            )

        approve = best_ratio >= min_ratio
        return AgentDecision(
            agent_id=self.agent_id, name=self.name, squad=self.squad,
            is_veto=self.is_veto, approval=approve,
            confidence=min(100.0, best_ratio * 100.0),
            recommended_asset=ctx.focus_symbol or "",
            recommended_contract=str(best_key),
            reasoning=(
                f"Best payout ratio {best_ratio:.3f} vs min {min_ratio:.3f} on "
                f"'{best_key}' → {'ACCEPT' if approve else 'VETO (edge unfavourable)'}."
            ),
            extra={"best_ratio": round(best_ratio, 4), "min_ratio": min_ratio,
                   "contract": best_key},
        )


    def _war_room_check(self, ctx: MarketContext, final: Dict[str, Any],
                        proposals: Dict[str, Any]) -> AgentDecision:
        """Re-price the floor's pick on a fresh proposal and hold it to its policy bar."""
        prop = proposals.get(final["contract"]) or {}
        payout = _num(prop.get("payout"))
        ask = _num(prop.get("ask_price"))
        live_price = bool(payout and ask and not prop.get("estimated"))
        ratio = payout / ask if live_price else float(final["payout_ratio"])
        ev = float(final["p_eff"]) * ratio - 1.0
        need = float(final["required_ev"])
        ok = ev >= need
        return AgentDecision(
            agent_id=self.agent_id, name=self.name, squad=self.squad, is_veto=self.is_veto,
            approval=ok, confidence=max(0.0, min(100.0, 60.0 + ev * 300.0)),
            recommended_asset=ctx.focus_symbol or "", recommended_contract=final["contract"],
            reasoning=(f"{'Fresh' if live_price else 'Probe'} price {ratio:.3f}x × p_eff "
                       f"{final['p_eff']:.3f} → EV {ev:+.2%} vs required {need:+.2%} → "
                       f"{'ACCEPT' if ok else 'VETO (price moved against us)'}"
                       + (" [paper exploration]" if final.get("exploration") else "") + "."),
            extra={"expected_value": round(ev, 4), "payout_ratio": round(ratio, 4),
                   "required_ev": need, "contract": final["contract"]})

    def _expected_value_check(self, ctx: MarketContext,
                              proposals: Dict[str, Any]) -> AgentDecision:
        """Autopilot: approve only if win-probability × payout beats the stake."""
        from agents.squad4_risk import _consensus_win_prob
        from engine.autopilot import expected_value_ok
        p = _consensus_win_prob(ctx)
        best = None
        for key, prop in proposals.items():
            payout = _num(prop.get("payout"))
            ask = _num(prop.get("ask_price")) or _num(prop.get("display_value"))
            if payout and ask:
                ok, ev = expected_value_ok(p, payout, ask)
                if best is None or ev > best[2]:
                    best = (key, ok, ev, payout / ask)
        if best is None:
            return AgentDecision.abstain(self.agent_id, "proposals missing payout/ask",
                                         squad=self.squad, name=self.name,
                                         is_veto=self.is_veto)
        key, ok, ev, ratio = best
        est = any(pr.get("estimated") for pr in proposals.values())
        return AgentDecision(
            agent_id=self.agent_id, name=self.name, squad=self.squad,
            is_veto=self.is_veto, approval=ok,
            confidence=max(0.0, min(100.0, 50.0 + ev * 250.0)),
            recommended_asset=ctx.focus_symbol or "", recommended_contract=str(key),
            reasoning=(f"Autopilot EV: win prob {p:.0%} × payout {ratio:.2f}x → expected "
                       f"{ev:+.1%} per stake on '{key}' → "
                       f"{'ACCEPT' if ok else 'VETO (negative edge)'}"
                       + (" (payout estimated)" if est else "") + "."),
            extra={"expected_value": ev, "win_prob": round(p, 4),
                   "payout_ratio": round(ratio, 4), "contract": key})


# ── helpers ───────────────────────────────────────────────────────────────────
def _num(v: Any):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _prior_brief(ctx: MarketContext) -> List[Dict[str, Any]]:
    """Condensed view of earlier squads' votes so strategists stay consistent."""
    return [
        {"agent": d.agent_id, "approve": d.approval,
         "conf": round(d.confidence, 1), "dir": d.recommended_contract}
        for d in ctx.prior_decisions if d.squad in (1, 2)
    ][:12]


SQUAD3_AGENTS = [
    MultipliersStrategist,
    DigitalOptionsStrategist,
    DigitsStatisticalSpecialist,
    AccumulatorsTurbosStrategist,
    PayoutIVOptimizer,
]
