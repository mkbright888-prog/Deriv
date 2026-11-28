"""
agents.squad5_consensus  —  Consensus, Execution & Lifecycle  (Groq)

18. ApiHealthLatencyMonitor (VETO) — ping, WS stability, LLM health; blocks on lag
19. SupremeConsensusJudge         — reviews all 1–18 votes, renders final judgment
20. ExecutionSniper               — builds the Deriv `buy` payload; manages exits

The *deterministic* vote-aggregation (weighted ≥85% + hard vetoes) lives in the
Phase-3 consensus engine; Agent 19 is the LLM meta-reviewer that engine consults
as its final gate. Agent 20 is the actuator: it turns an approved decision into a
concrete proposal/buy and decides when to close an open contract early.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from config import TaskClass, settings
from agents.base_agent import BaseTradingAgent
from agents.schemas import AgentDecision, MarketContext


# ══════════════════════════════════════════════════════════════════════════════
#  18 — API Health & Latency Monitor  (deterministic, veto)
# ══════════════════════════════════════════════════════════════════════════════
class ApiHealthLatencyMonitor(BaseTradingAgent):
    agent_id = "api_health_latency"
    name = "API Health & Latency Monitor"
    squad = 5
    is_veto = True
    task_class = TaskClass.FAST_MICRO  # unused; deterministic

    async def analyze(self, ctx: MarketContext) -> AgentDecision:
        max_ms = settings.consensus.max_execution_latency_ms
        ping = float(ctx.deriv_ping_ms or 0.0)
        health = ctx.llm_health or {}

        problems: List[str] = []
        if ping <= 0:
            problems.append("no ping sample (WS health unknown)")
        elif ping > max_ms:
            problems.append(f"Deriv ping {ping:.0f}ms > {max_ms:.0f}ms ceiling")

        # Any enabled LLM provider in cooldown is a soft warning, not a veto, unless
        # ALL of them are down (then the swarm can't reason → block).
        enabled = {k: v for k, v in health.items() if v.get("enabled")}
        if enabled:
            healthy = [k for k, v in enabled.items() if not v.get("in_cooldown")]
            if not healthy:
                problems.append("all enabled LLM providers in cooldown")

        if problems and any("ceiling" in p or "all enabled" in p for p in problems):
            return AgentDecision(
                agent_id=self.agent_id, name=self.name, squad=self.squad,
                is_veto=self.is_veto, approval=False, confidence=100.0,
                reasoning="VETO — " + "; ".join(problems))

        confidence = 95.0 if ping and ping <= max_ms else 50.0
        return AgentDecision(
            agent_id=self.agent_id, name=self.name, squad=self.squad,
            is_veto=self.is_veto, approval=True, confidence=confidence,
            reasoning=(f"Latency OK (ping={ping:.0f}ms ≤ {max_ms:.0f}ms); "
                       f"LLM providers healthy." if not problems
                       else "Acceptable with warnings: " + "; ".join(problems)),
            extra={"ping_ms": ping, "warnings": problems})


# ══════════════════════════════════════════════════════════════════════════════
#  19 — Supreme Consensus Judge  (LLM)
# ══════════════════════════════════════════════════════════════════════════════
class SupremeConsensusJudge(BaseTradingAgent):
    agent_id = "supreme_consensus_judge"
    name = "Supreme Consensus Judge"
    squad = 5
    task_class = TaskClass.CONSENSUS
    temperature = 0.1
    max_tokens = 900

    def system_prompt(self) -> str:
        c = settings.consensus
        return (
            "You are the Supreme Consensus Judge of a 20-agent Deriv trading swarm. "
            "You receive every analytical and defensive agent's vote and render the "
            "FINAL judgment. Rules you must honour:\n"
            f"• Any VETO agent that is blocking (vetoes=true) makes the answer NO.\n"
            f"• Analytical agents must show strong agreement — aim for ≥{c.analytical_confidence_threshold:.0f}% "
            "weighted approving confidence and a coherent single direction.\n"
            "• Conflicting directions, thin quorum, or a lone high-confidence outlier "
            "against the field → do NOT approve.\n"
            "You are conservative: when in doubt, approval=false. Respond ONLY with "
            "the JSON decision; recommended_asset/recommended_contract must match the "
            "agents' consensus."
        )

    def build_user_prompt(self, ctx: MarketContext) -> str:
        votes = [
            {"agent": d.agent_id, "squad": d.squad, "veto": d.is_veto,
             "vetoes": d.vetoes, "approve": d.approval,
             "conf": round(d.confidence, 1),
             "asset": d.recommended_asset, "contract": d.recommended_contract,
             "why": d.reasoning[:140]}
            for d in ctx.prior_decisions
        ]
        if not votes:
            raise ValueError("no prior decisions to judge")
        tally = _tally(ctx.prior_decisions)
        return (
            f"Agent id: {self.agent_id}\nFocus symbol: {ctx.focus_symbol}\n"
            f"Vote tally: {self._fmt(tally)}\n"
            f"All agent votes:\n{self._fmt(votes)}\n\n"
            "Apply the rules and return the final decision. If any blocking veto is "
            "present, approval MUST be false. Otherwise approve only on strong, "
            "coherent analytical agreement."
            + self._autopilot_note(ctx)
        )

    def _autopilot_note(self, ctx: MarketContext) -> str:
        if not settings.autopilot:
            return ""
        ex = ctx.extra or {}
        return ("\nAUTOPILOT: the required agreement right now is "
                f"{ex.get('threshold_reason', '')}. The bot's real results: "
                f"{self._fmt(ex.get('performance', {}))}. Reject setups that resemble "
                "recent losers; favour what has actually been profitable.")


# ══════════════════════════════════════════════════════════════════════════════
#  20 — Execution Sniper & Trade Manager
# ══════════════════════════════════════════════════════════════════════════════
class ExecutionSniper(BaseTradingAgent):
    """
    The actuator. Not a voter — once consensus approves, it:
      • build_proposal_params(): assembles a valid Deriv `proposal` for the chosen
        contract type (CALL/PUT, MULT*, ACCU, TURBOS*, DIGIT*, ONETOUCH/NOTOUCH),
      • (Phase 3) requests the proposal, then fires `buy` at the quoted price,
      • evaluate_open_contract(): decides early take-profit / stop / structure-exit
        from live `proposal_open_contract` updates.
    `analyze()` returns a readiness check so the sniper fits the agent interface.
    """
    agent_id = "execution_sniper"
    name = "Execution Sniper & Trade Manager"
    squad = 5
    task_class = TaskClass.FAST_MICRO

    # Default lifecycle rules (overridable per decision via extra).
    DEFAULT_DURATION = 5
    DEFAULT_DURATION_UNIT = "t"          # ticks
    DEFAULT_MULTIPLIER = 100
    DEFAULT_GROWTH_RATE = 0.02           # 2% accumulator
    TAKE_PROFIT_PCT = 0.60               # close at +60% of stake
    STOP_LOSS_PCT = 0.80                 # close at −80% of stake

    async def analyze(self, ctx: MarketContext) -> AgentDecision:
        """Readiness check: can we build a valid order from the current consensus?"""
        decision = _synthesize_trade(ctx)
        if decision is None:
            return AgentDecision.abstain(
                self.agent_id, "no coherent approved trade to execute",
                squad=self.squad, name=self.name)
        ready = bool(decision.get("symbol") and decision.get("contract_type")
                     and decision.get("stake", 0) > 0)
        return AgentDecision(
            agent_id=self.agent_id, name=self.name, squad=self.squad,
            approval=ready, confidence=95.0 if ready else 0.0,
            recommended_asset=decision.get("symbol", ""),
            recommended_contract=decision.get("contract_type", ""),
            reasoning=("Order is well-formed and ready to fire." if ready
                       else "Could not assemble a valid order."),
            extra=decision)

    # ── order construction ───────────────────────────────────────────────────
    def build_proposal_params(
        self, symbol: str, contract_type: str, stake: float,
        currency: str, *, overrides: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Assemble a Deriv `proposal` payload for any supported contract family.
        `overrides` (from strategist `extra`) can set duration, barrier, multiplier,
        growth_rate, limit_order, etc.
        """
        o = overrides or {}
        ct = contract_type.upper()
        params: Dict[str, Any] = {
            "contract_type": ct,
            "symbol": symbol,
            "amount": round(float(stake), 2),
            "basis": "stake",
            "currency": currency,
        }

        if ct in {"MULTUP", "MULTDOWN"}:
            params["multiplier"] = int(o.get("multiplier", self.DEFAULT_MULTIPLIER))
            if "limit_order" in o:
                params["limit_order"] = o["limit_order"]

        elif ct == "ACCU":
            params["growth_rate"] = float(o.get("growth_rate", self.DEFAULT_GROWTH_RATE))
            if "limit_order" in o:
                params["limit_order"] = o["limit_order"]

        elif ct in {"TURBOSLONG", "TURBOSSHORT"}:
            if "barrier" in o:
                params["barrier"] = o["barrier"]
            params["duration"] = int(o.get("duration", self.DEFAULT_DURATION))
            params["duration_unit"] = o.get("duration_unit", self.DEFAULT_DURATION_UNIT)

        else:
            # CALL/PUT, DIGIT*, ONETOUCH/NOTOUCH, HIGHER/LOWER → duration-based
            params["duration"] = int(o.get("duration", self.DEFAULT_DURATION))
            params["duration_unit"] = o.get("duration_unit", self.DEFAULT_DURATION_UNIT)
            if ct.startswith("DIGIT") and ct not in {"DIGITEVEN", "DIGITODD"}:
                # Matches/Differs/Over/Under need a target digit barrier.
                params["barrier"] = str(o.get("barrier", o.get("digit", 5)))
            elif ct in {"ONETOUCH", "NOTOUCH"} and "barrier" in o:
                params["barrier"] = o["barrier"]
            elif ct in {"HIGHER", "LOWER"} and "barrier" in o:
                params["barrier"] = o["barrier"]

        return params

    def build_buy(self, proposal_id: str, price: float) -> Dict[str, Any]:
        """The `buy` request payload (price = max we'll pay = the quoted ask)."""
        return {"buy": proposal_id, "price": round(float(price), 2)}

    # ── lifecycle management ─────────────────────────────────────────────────
    def evaluate_open_contract(
        self, poc: Dict[str, Any], *, overrides: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Decide whether to close an open contract early from a Deriv
        `proposal_open_contract` update.

        Returns {"action": "hold"|"sell", "reason": str, "profit_pct": float}.
        """
        o = overrides or {}
        tp = float(o.get("take_profit_pct", self.TAKE_PROFIT_PCT))
        sl = float(o.get("stop_loss_pct", self.STOP_LOSS_PCT))

        if poc.get("is_sold"):
            return {"action": "hold", "reason": "already closed", "profit_pct": 0.0}

        buy_price = _f(poc.get("buy_price")) or 0.0
        profit = _f(poc.get("profit"))
        if profit is None or buy_price <= 0:
            return {"action": "hold", "reason": "insufficient P/L data", "profit_pct": 0.0}

        profit_pct = profit / buy_price
        if poc.get("is_expired"):
            return {"action": "hold", "reason": "contract expiring at settlement",
                    "profit_pct": profit_pct}
        if profit_pct >= tp:
            return {"action": "sell",
                    "reason": f"take-profit hit (+{profit_pct*100:.0f}% ≥ {tp*100:.0f}%)",
                    "profit_pct": profit_pct}
        if profit_pct <= -sl:
            return {"action": "sell",
                    "reason": f"stop-loss hit ({profit_pct*100:.0f}% ≤ -{sl*100:.0f}%)",
                    "profit_pct": profit_pct}
        return {"action": "hold",
                "reason": f"within band ({profit_pct*100:+.0f}%)",
                "profit_pct": profit_pct}


# ══════════════════════════════════════════════════════════════════════════════
#  Shared helpers
# ══════════════════════════════════════════════════════════════════════════════
def _tally(decisions: List[AgentDecision]) -> Dict[str, Any]:
    analytical = [d for d in decisions if d.squad in (1, 2, 3) and not d.is_veto]
    # Only agents that actually returned a vote count toward the weighting. An
    # agent that abstained (error set — e.g. a scanner with no symbols in its
    # remit, or missing data) is NEUTRAL, not a drag on confidence. The quorum
    # check in the consensus engine separately guards against too-few votes.
    voting = [d for d in analytical if d.error is None]
    approvals = [d for d in voting if d.approval]
    abstained = len(analytical) - len(voting)
    vetoes = [d.agent_id for d in decisions if d.vetoes]
    weighted = (sum(d.confidence for d in approvals) / len(voting)
                if voting else 0.0)
    # Direction consensus among approving analytical agents.
    dirs: Dict[str, int] = {}
    for d in approvals:
        key = (d.recommended_contract or "?").upper()
        dirs[key] = dirs.get(key, 0) + 1
    return {
        "analytical_total": len(voting),       # agents that participated
        "analytical_eligible": len(analytical),
        "analytical_approving": len(approvals),
        "analytical_abstained": abstained,
        "weighted_confidence": round(weighted, 1),
        "active_vetoes": vetoes,
        "direction_counts": dirs,
    }


def _synthesize_trade(ctx: MarketContext) -> Optional[Dict[str, Any]]:
    """
    Fuse the squads' decisions into a single concrete order spec:
      symbol  → focus symbol
      contract_type → most-supported contract among strategists (squad 3)
      stake   → from the risk agent's computed stake
      overrides → merged `extra` from the contributing strategist(s)
    Returns None if no coherent trade exists (missing stake or contract).
    """
    decisions = ctx.prior_decisions
    if not decisions:
        return None

    # Any blocking veto → no trade.
    if any(d.vetoes for d in decisions):
        return None

    symbol = ctx.focus_symbol or next(
        (d.recommended_asset for d in decisions if d.recommended_asset), None)
    if not symbol:
        return None

    # Pick the contract from approving strategists (squad 3, excluding the veto
    # payout optimizer), most-voted wins.
    strat = [d for d in decisions
             if d.squad == 3 and not d.is_veto and d.approval and d.recommended_contract]
    if not strat:
        return None
    votes: Dict[str, List[AgentDecision]] = {}
    for d in strat:
        votes.setdefault(d.recommended_contract.upper(), []).append(d)
    contract_type, backers = max(votes.items(), key=lambda kv: (len(kv[1]),
                                 sum(x.confidence for x in kv[1])))

    # Stake from the risk agent.
    stake = 0.0
    for d in decisions:
        if d.agent_id == "risk_position_sizing":
            stake = float(d.extra.get("stake", 0.0))
            break

    # Merge any execution overrides the backing strategists supplied.
    overrides: Dict[str, Any] = {}
    for d in backers:
        for k in ("duration", "duration_unit", "barrier", "digit", "multiplier",
                  "growth_rate", "limit_order", "take_profit_pct", "stop_loss_pct"):
            if k in d.extra:
                overrides[k] = d.extra[k]

    if stake <= 0:
        return None

    return {
        "symbol": symbol,
        "contract_type": contract_type,
        "stake": round(stake, 2),
        "currency": ctx.currency,
        "overrides": overrides,
        "backers": [d.agent_id for d in backers],
    }


def _f(v: Any) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


SQUAD5_AGENTS = [
    ApiHealthLatencyMonitor,
    SupremeConsensusJudge,
    ExecutionSniper,
]
