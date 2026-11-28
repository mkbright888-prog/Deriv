"""
agents.squad4_risk  —  Risk, Portfolio & Macro Defense  (Nvidia, all VETO)

15. MacroNewsFilterAgent     — high-impact / anomalous volatility trap filter (LLM)
16. RiskPositionSizingAgent  — Kelly stake, per-trade risk, daily drawdown (exact)
17. CorrelationExposureGuard — conflicting / over-correlated exposure (exact)

Agents 16 and 17 are deterministic by design: stake sizing and exposure limits
must be exact, repeatable and instant, so they never touch an LLM. All three hold
absolute veto power (see config.ConsensusConfig.veto_agent_ids).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from config import TaskClass, settings
from agents.base_agent import BaseTradingAgent
from agents.schemas import AgentDecision, MarketContext
from quant import indicators as ind


# ══════════════════════════════════════════════════════════════════════════════
#  15 — Macro & News Filter  (LLM, veto)
# ══════════════════════════════════════════════════════════════════════════════
class MacroNewsFilterAgent(BaseTradingAgent):
    agent_id = "macro_news_filter"
    name = "Macro & News Filter Agent"
    squad = 4
    is_veto = True
    task_class = TaskClass.HEAVY_REASON
    temperature = 0.1
    max_tokens = 600

    def system_prompt(self) -> str:
        return (
            "You are the Macro & News Filter — a DEFENSIVE veto agent. Your only "
            "job is to keep the swarm OUT of traps: anomalous volatility spikes, "
            "erratic whipsaw, or conditions that look like a news/event shock. You "
            "do NOT look for opportunities. Default to APPROVE (approval=true) when "
            "conditions are normal, and VETO (approval=false) only when volatility "
            "is clearly anomalous versus its own recent baseline. Respond ONLY with "
            "the JSON decision."
        )

    def build_user_prompt(self, ctx: MarketContext) -> str:
        sym = ctx.focus_symbol or ""
        frame = ctx.focus_candles(300)
        metrics: Dict[str, Any] = {"symbol": sym}
        if frame is not None and not frame.empty:
            close, high, low = frame["close"], frame["high"], frame["low"]
            atr_series = ind.atr(high, low, close)
            if len(atr_series) > 20:
                cur_atr = float(atr_series.iloc[-1])
                base_atr = float(atr_series.iloc[-20:-1].mean())
                metrics["atr_now"] = round(cur_atr, 6)
                metrics["atr_baseline"] = round(base_atr, 6)
                metrics["atr_ratio"] = round(cur_atr / base_atr, 3) if base_atr else None
            metrics["realized_vol20"] = round(ind.realized_volatility(close, 20), 6)
            metrics["last_return"] = round(float(close.pct_change().iloc[-1]), 6) if len(close) > 1 else None
        return (
            f"Agent id: {self.agent_id}\n"
            f"Volatility diagnostics:\n{self._fmt(metrics)}\n\n"
            "If atr_ratio is roughly ≤ 2.0 and returns look orderly, conditions are "
            "normal → approval=true. If atr_ratio is high (≳2.5) or the last return "
            "is an extreme outlier, this looks like a spike/trap → approval=false. "
            "recommended_contract='' . Explain the volatility read in reasoning."
        )

    async def analyze(self, ctx: MarketContext) -> AgentDecision:
        # If we have no data at all, fail OPEN is unsafe for a veto agent → abstain
        # (abstain = block). But with no candles we can't judge, so allow pass-through
        # with low confidence rather than hard-blocking the whole swarm on cold start.
        if ctx.focus_candles(300) is None:
            return AgentDecision(
                agent_id=self.agent_id, name=self.name, squad=self.squad,
                is_veto=self.is_veto, approval=True, confidence=20.0,
                reasoning="No candle data yet; no anomaly detectable — not vetoing.",
            )
        return await super().analyze(ctx)


# ══════════════════════════════════════════════════════════════════════════════
#  16 — Risk & Position Sizing  (deterministic Kelly, veto)
# ══════════════════════════════════════════════════════════════════════════════
class RiskPositionSizingAgent(BaseTradingAgent):
    agent_id = "risk_position_sizing"
    name = "Risk & Position Sizing Agent"
    squad = 4
    is_veto = True
    task_class = TaskClass.HEAVY_REASON  # unused; analyze() is deterministic

    async def analyze(self, ctx: MarketContext) -> AgentDecision:
        r = settings.risk
        balance = float(ctx.account_balance or 0.0)

        # 1) Hard daily drawdown guard.
        if balance > 0:
            dd_pct = (-ctx.daily_pnl / balance) * 100.0 if ctx.daily_pnl < 0 else 0.0
            if dd_pct >= r.daily_drawdown_limit_pct:
                return self._veto(ctx,
                    f"Daily drawdown {dd_pct:.2f}% ≥ limit {r.daily_drawdown_limit_pct}% — halt.")

        # 2) Need a balance to size against.
        if balance <= 0:
            return AgentDecision.abstain(
                self.agent_id, "no account balance available to size a trade",
                squad=self.squad, name=self.name, is_veto=self.is_veto)

        # 2b) War Room paper exploration: learn at the minimum stake, never Kelly.
        if ctx.extra.get("final_proposal") and ctx.extra.get("exploration"):
            stake = round(r.min_stake, 2)
            if stake > balance * (r.max_risk_per_trade_pct / 100.0) or stake > r.max_stake:
                return self._veto(ctx, f"minimum stake {stake:.2f} breaks your risk caps")
            return AgentDecision(
                agent_id=self.agent_id, name=self.name, squad=self.squad,
                is_veto=self.is_veto, approval=True, confidence=60.0,
                recommended_asset=ctx.focus_symbol or "",
                reasoning=(f"Exploration trade (paper): minimum stake {stake:.2f} "
                           f"{ctx.currency} — Kelly is zero without a proven edge."),
                extra={"stake": stake, "exploration": True,
                       "win_prob": ctx.extra.get("final_win_prob")})

        # 3) Estimate edge: win prob from analytical consensus, odds from payout.
        p = _consensus_win_prob(ctx)
        b = _net_odds(ctx)                       # payout/stake − 1
        kelly_f = _kelly_fraction(p, b)
        capped_f = max(0.0, min(kelly_f, r.kelly_fraction_cap))

        # 4) Convert to a stake, then clamp by per-trade risk and absolute bounds.
        risk_cap_stake = balance * (r.max_risk_per_trade_pct / 100.0)
        stake = min(balance * capped_f, risk_cap_stake, r.max_stake)
        stake = round(stake, 2)

        if stake < r.min_stake:
            return self._veto(ctx,
                f"Kelly stake {stake:.2f} below Deriv minimum {r.min_stake:.2f} "
                f"(edge too thin: p={p:.2f}, b={b:.2f}).")

        confidence = min(100.0, 50.0 + capped_f * 200.0)  # more Kelly → more conviction
        return AgentDecision(
            agent_id=self.agent_id, name=self.name, squad=self.squad,
            is_veto=self.is_veto, approval=True, confidence=confidence,
            recommended_asset=ctx.focus_symbol or "",
            reasoning=(
                f"Kelly f={kelly_f:.3f} (capped {capped_f:.3f}) on p={p:.2f}, b={b:.2f} "
                f"→ stake {stake:.2f} {ctx.currency} "
                f"({(stake/balance*100):.2f}% of {balance:.2f}; "
                f"≤ {r.max_risk_per_trade_pct}% cap)."
            ),
            extra={"stake": stake, "kelly_fraction": round(kelly_f, 4),
                   "capped_fraction": round(capped_f, 4), "win_prob": round(p, 4),
                   "net_odds": round(b, 4)},
        )

    def _veto(self, ctx: MarketContext, msg: str) -> AgentDecision:
        return AgentDecision(
            agent_id=self.agent_id, name=self.name, squad=self.squad,
            is_veto=self.is_veto, approval=False, confidence=100.0,
            recommended_asset=ctx.focus_symbol or "", reasoning=msg,
            extra={"stake": 0.0})


# ══════════════════════════════════════════════════════════════════════════════
#  17 — Correlation & Exposure Guard  (deterministic, veto)
# ══════════════════════════════════════════════════════════════════════════════
class CorrelationExposureGuard(BaseTradingAgent):
    agent_id = "correlation_exposure"
    name = "Correlation & Exposure Guard"
    squad = 4
    is_veto = True
    task_class = TaskClass.HEAVY_REASON  # unused; deterministic

    CORRELATION_THRESHOLD = 0.7

    async def analyze(self, ctx: MarketContext) -> AgentDecision:
        r = settings.risk
        sym = ctx.focus_symbol
        open_pos = ctx.open_positions or []

        # 1) Concurrency cap.
        if len(open_pos) >= r.max_concurrent_positions:
            return self._veto(
                f"{len(open_pos)} open positions ≥ max {r.max_concurrent_positions}.")

        if sym is None:
            return AgentDecision.abstain(
                self.agent_id, "no focus symbol to check exposure",
                squad=self.squad, name=self.name, is_veto=self.is_veto)

        # 2) Duplicate-symbol exposure.
        same_symbol = [p for p in open_pos if p.get("symbol") == sym]
        if same_symbol:
            return self._veto(f"Already exposed to {sym} ({len(same_symbol)} position/s).")

        # 3) Correlation with existing holdings.
        focus_series = ctx.ticks.get(sym, [])
        correlated: List[Dict[str, Any]] = []
        for pos in open_pos:
            psym = pos.get("symbol")
            pseries = ctx.ticks.get(psym, [])
            if len(focus_series) >= 10 and len(pseries) >= 10:
                corr = ind.correlation(focus_series, pseries)
                if corr is not None and abs(corr) >= self.CORRELATION_THRESHOLD:
                    correlated.append({"symbol": psym, "corr": round(corr, 3)})

        if len(correlated) >= r.max_correlated_positions:
            return self._veto(
                f"High correlation with open position(s): {correlated} "
                f"(≥ {self.CORRELATION_THRESHOLD}).")

        return AgentDecision(
            agent_id=self.agent_id, name=self.name, squad=self.squad,
            is_veto=self.is_veto, approval=True, confidence=85.0,
            recommended_asset=sym,
            reasoning=(
                f"Exposure OK: {len(open_pos)}/{r.max_concurrent_positions} positions, "
                f"no duplicate on {sym}, correlation checks clear."
            ),
            extra={"open_positions": len(open_pos), "correlated": correlated})

    def _veto(self, msg: str) -> AgentDecision:
        return AgentDecision(
            agent_id=self.agent_id, name=self.name, squad=self.squad,
            is_veto=self.is_veto, approval=False, confidence=100.0, reasoning=msg)


# ══════════════════════════════════════════════════════════════════════════════
#  Edge-estimation helpers (shared by the risk agent)
# ══════════════════════════════════════════════════════════════════════════════
def _consensus_win_prob(ctx: MarketContext) -> float:
    """
    Estimate win probability from the analytical squads' approving confidence.
    Falls back to a neutral 0.5 if there are no votes yet.
    """
    p_room = ctx.extra.get("final_win_prob")
    if p_room is not None:                  # War Room: evidence-adjusted probability
        return max(0.001, min(0.999, float(p_room)))
    votes = [d for d in ctx.prior_decisions if d.squad in (2, 3) and d.error is None]
    if not votes:
        return 0.5
    # Signed confidence: approve pushes toward 1, reject toward 0.
    signed = []
    for d in votes:
        c = d.confidence / 100.0
        signed.append(c if d.approval else (1.0 - c))
    p = sum(signed) / len(signed)
    return max(0.05, min(0.95, p))


def _net_odds(ctx: MarketContext) -> float:
    """
    Net decimal odds b = payout/stake − 1 from the best live proposal.
    Defaults to 0.9 (a typical binary ~1.9x payout) when no proposal is present.
    """
    best = 0.0
    for prop in (ctx.proposals or {}).values():
        payout = _f(prop.get("payout"))
        ask = _f(prop.get("ask_price")) or _f(prop.get("display_value"))
        if payout and ask:
            best = max(best, payout / ask - 1.0)
    return best if best > 0 else 0.9


def _kelly_fraction(p: float, b: float) -> float:
    """Classic Kelly: f* = (b·p − (1−p)) / b, floored at 0 (no bet on negative edge)."""
    if b <= 0:
        return 0.0
    f = (b * p - (1.0 - p)) / b
    return max(0.0, f)


def _f(v: Any) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


SQUAD4_AGENTS = [
    MacroNewsFilterAgent,
    RiskPositionSizingAgent,
    CorrelationExposureGuard,
]
