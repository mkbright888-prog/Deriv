"""
engine.consensus
────────────────
The deterministic decision authority. It collects every agent's `AgentDecision`
and applies the swarm's rulebook, THEN consults the LLM Supreme Consensus Judge
as a final, conservative gate.

Rulebook (from config.ConsensusConfig)
──────────────────────────────────────
1. HARD VETO  — if any veto agent (Risk, Payout, Latency, Correlation, Macro) is
   blocking, the trade is rejected outright. No weighting can override a veto.
2. QUORUM     — at least `min_quorum` analytical agents must have returned a real
   (non-error) vote, else there isn't enough signal to act.
3. THRESHOLD  — the weighted approving confidence across analytical agents must
   reach `analytical_confidence_threshold` (default 85%).
4. COHERENCE  — the approving analytical agents must agree on a single direction
   (a clear plurality), not split between CALL and PUT.
5. JUDGE      — only if 1–4 pass do we spend a call on the LLM judge, which can
   still veto (conservative) but cannot approve a trade the math rejected.

`ConsensusEngine.decide()` returns a `ConsensusResult` the execution layer acts on.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config import settings
from utils.logger import get_logger

from agents.schemas import AgentDecision, MarketContext
from agents.squad5_consensus import SupremeConsensusJudge, _synthesize_trade, _tally

log = get_logger(__name__)


@dataclass
class ConsensusResult:
    approved: bool
    direction: str = ""                     # e.g. "CALL" / "PUT" / contract type
    weighted_confidence: float = 0.0
    reasons: List[str] = field(default_factory=list)
    active_vetoes: List[str] = field(default_factory=list)
    tally: Dict[str, Any] = field(default_factory=dict)
    judge: Optional[AgentDecision] = None
    trade: Optional[Dict[str, Any]] = None  # synthesized order spec if approved
    threshold: float = 0.0                   # agreement required this cycle

    def headline(self) -> str:
        if self.approved:
            return (f"APPROVED {self.direction} @ {self.weighted_confidence:.1f}% "
                    f"weighted confidence")
        if self.active_vetoes:
            return f"REJECTED — veto by {', '.join(self.active_vetoes)}"
        return f"REJECTED — {self.reasons[0] if self.reasons else 'threshold not met'}"


class ConsensusEngine:
    def __init__(self, judge: Optional[SupremeConsensusJudge] = None) -> None:
        self.cfg = settings.consensus
        self.judge = judge
        self.threshold_override: Optional[float] = None   # set by Autopilot

    @property
    def threshold(self) -> float:
        return (self.threshold_override if self.threshold_override is not None
                else self.cfg.analytical_confidence_threshold)

    # ── deterministic aggregation (no LLM) ───────────────────────────────────
    def evaluate(self, decisions: List[AgentDecision]) -> ConsensusResult:
        reasons: List[str] = []
        tally = _tally(decisions)

        # 1) Hard vetoes.
        active_vetoes = [d.agent_id for d in decisions if d.vetoes]
        if active_vetoes:
            reasons.append(f"hard veto from {active_vetoes}")
            return ConsensusResult(
                approved=False, active_vetoes=active_vetoes,
                weighted_confidence=tally["weighted_confidence"],
                reasons=reasons, tally=tally)

        # 2) Quorum of real analytical votes.
        analytical = [d for d in decisions
                      if d.squad in (1, 2, 3) and not d.is_veto and d.error is None]
        if len(analytical) < self.cfg.min_quorum:
            reasons.append(
                f"quorum not met ({len(analytical)}/{self.cfg.min_quorum} analysts voted)")
            return ConsensusResult(
                approved=False, weighted_confidence=tally["weighted_confidence"],
                reasons=reasons, tally=tally)

        # 3) Weighted confidence threshold.
        weighted = tally["weighted_confidence"]
        if weighted < self.threshold:
            reasons.append(
                f"weighted confidence {weighted:.1f}% < "
                f"{self.threshold:.0f}% threshold")
            return ConsensusResult(
                approved=False, weighted_confidence=weighted,
                reasons=reasons, tally=tally, threshold=self.threshold)

        # 4) Direction coherence (clear plurality among approvers).
        direction, coherent = self._dominant_direction(decisions)
        if not coherent:
            reasons.append(
                f"no coherent direction (counts={tally['direction_counts']})")
            return ConsensusResult(
                approved=False, weighted_confidence=weighted,
                reasons=reasons, tally=tally)

        reasons.append(
            f"passed veto+quorum+threshold+coherence (dir={direction}, "
            f"{weighted:.1f}% weighted)")
        return ConsensusResult(
            approved=True, direction=direction, weighted_confidence=weighted,
            reasons=reasons, tally=tally)

    # ── full decision incl. the LLM judge ────────────────────────────────────
    async def decide(self, ctx: MarketContext) -> ConsensusResult:
        """
        Run deterministic aggregation over ctx.prior_decisions; if it passes,
        consult the Supreme Consensus Judge, then synthesize the concrete order.
        """
        result = self.evaluate(ctx.prior_decisions)
        result.threshold = self.threshold
        if not result.approved:
            return result

        # Final LLM gate — conservative: the judge can reject but not force-approve.
        if self.judge is not None:
            judge_d = await self.judge.analyze(ctx)
            result.judge = judge_d
            ctx.prior_decisions.append(judge_d)
            if not judge_d.approval:
                result.approved = False
                result.reasons.append(
                    f"judge overruled: {judge_d.reasoning[:120]}")
                return result
            result.reasons.append(f"judge concurs ({judge_d.confidence:.0f}%)")

        # Synthesize the concrete trade spec (symbol, contract, stake, overrides).
        trade = _synthesize_trade(ctx)
        if trade is None:
            result.approved = False
            result.reasons.append("approved but no executable trade could be assembled")
            return result
        result.trade = trade
        result.direction = trade.get("contract_type", result.direction)
        return result

    # ── helpers ──────────────────────────────────────────────────────────────
    @staticmethod
    def _dominant_direction(decisions: List[AgentDecision]) -> tuple[str, bool]:
        """
        Determine the plurality direction among approving analytical agents.
        Returns (direction, is_coherent). Coherent = the top direction holds a
        strict majority of directional votes.
        """
        counts: Dict[str, float] = {}
        for d in decisions:
            if d.squad in (1, 2, 3) and not d.is_veto and d.approval and d.recommended_contract:
                key = _normalize_dir(d.recommended_contract)
                counts[key] = counts.get(key, 0.0) + 1.0
        if not counts:
            return "", False
        top = max(counts, key=lambda k: counts[k])
        total = sum(counts.values())
        return top, counts[top] > total / 2.0


def _normalize_dir(contract: str) -> str:
    """Collapse directional synonyms so CALL/MULTUP etc. aggregate sensibly."""
    c = contract.upper()
    if c in {"CALL", "MULTUP", "TURBOSLONG", "RISE", "HIGHER", "ONETOUCH"}:
        return "UP"
    if c in {"PUT", "MULTDOWN", "TURBOSSHORT", "FALL", "LOWER", "NOTOUCH"}:
        return "DOWN"
    return c  # digits/accumulators keep their own identity
