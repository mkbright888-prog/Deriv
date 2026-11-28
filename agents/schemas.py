"""
agents.schemas
──────────────
Shared data structures passed between the swarm, the consensus engine, and the
execution layer.

* `MarketContext` — the immutable snapshot every agent reasons over for one
  decision cycle.  Populated by the main loop (Phase 3) from the Deriv client
  and the quant engine.
* `AgentDecision` — the structured verdict every agent returns.
* `DECISION_SCHEMA` — the JSON shape injected into LLM prompts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd


# The JSON contract every LLM agent must emit.
DECISION_SCHEMA: Dict[str, str] = {
    "agent_id": "string — your agent id, unchanged",
    "approval": "boolean — true only if YOU would take this trade now",
    "confidence": "number 0-100 — your conviction in this verdict",
    "recommended_asset": "string — Deriv symbol you favour (or '' if N/A)",
    "recommended_contract": "string — contract type/direction you favour (or '')",
    "reasoning": "string — one or two sentences, concrete and specific",
}


# Contract strategists (Squad 3) additionally choose the trade's parameters.
STRATEGIST_SCHEMA: Dict[str, str] = {
    **DECISION_SCHEMA,
    "parameters": ("object — the exact trade you'd place: {duration: integer, "
                   "duration_unit: 't'|'s'|'m'|'h'|'d', multiplier: number (MULTUP/"
                   "MULTDOWN), growth_rate: 0.01-0.05 (ACCU), barrier: digit 0-9 for "
                   "DIGIT* or offset like '+1.5' for touch/higher/lower, "
                   "take_profit_pct: fraction of stake (0.6 = +60%), stop_loss_pct: "
                   "fraction of stake (0.5 = -50%)}. Omit keys that don't apply."),
}


@dataclass
class AgentDecision:
    """A single agent's structured verdict for one decision cycle."""
    agent_id: str
    approval: bool
    confidence: float                       # 0–100
    recommended_asset: str = ""
    recommended_contract: str = ""
    reasoning: str = ""

    # Metadata (not part of the LLM contract)
    squad: int = 0
    name: str = ""
    is_veto: bool = False                   # veto agents can hard-block a trade
    provider: str = ""                      # which LLM answered (telemetry)
    model: str = ""
    latency_ms: float = 0.0
    error: Optional[str] = None             # set when the agent failed/abstained
    extra: Dict[str, Any] = field(default_factory=dict)  # e.g. computed stake, barrier

    @property
    def vetoes(self) -> bool:
        """True when this is a veto agent that is NOT approving → hard block."""
        return self.is_veto and not self.approval

    @classmethod
    def abstain(cls, agent_id: str, reason: str, *, squad: int = 0,
                name: str = "", is_veto: bool = False) -> "AgentDecision":
        """
        A safe, fail-closed default when an agent cannot produce a verdict.
        Abstention = no approval, zero confidence.  For a veto agent this means
        the trade is blocked (the conservative choice).
        """
        return cls(
            agent_id=agent_id, approval=False, confidence=0.0,
            reasoning=f"ABSTAIN: {reason}", squad=squad, name=name,
            is_veto=is_veto, error=reason,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "squad": self.squad,
            "approval": self.approval,
            "confidence": round(self.confidence, 1),
            "recommended_asset": self.recommended_asset,
            "recommended_contract": self.recommended_contract,
            "reasoning": self.reasoning,
            "is_veto": self.is_veto,
            "vetoes": self.vetoes,
            "provider": self.provider,
            "latency_ms": round(self.latency_ms, 1),
            "error": self.error,
            "extra": self.extra,
        }

    def summary_line(self) -> str:
        mark = "✖VETO" if self.vetoes else ("✓" if self.approval else "·")
        return (f"[{self.agent_id:24}] {mark:5} conf={self.confidence:5.1f} "
                f"{self.recommended_asset:10} {self.recommended_contract:14} "
                f"— {self.reasoning[:80]}")


@dataclass
class MarketContext:
    """
    Immutable-ish snapshot handed to every agent for one decision cycle.
    The main loop fills this; agents only read it.
    """
    timestamp: float = 0.0

    # Account / portfolio
    account_balance: float = 0.0
    currency: str = "USD"
    open_positions: List[Dict[str, Any]] = field(default_factory=list)
    daily_pnl: float = 0.0

    # Market universe
    active_symbols: List[Dict[str, Any]] = field(default_factory=list)
    candidate_symbols: List[str] = field(default_factory=list)   # Squad-1 shortlist
    focus_symbol: Optional[str] = None                            # asset under analysis

    # Raw + derived market data, keyed by symbol
    ticks: Dict[str, List[float]] = field(default_factory=dict)            # recent quotes
    candles: Dict[str, Dict[int, pd.DataFrame]] = field(default_factory=dict)  # sym→gran→frame
    contracts_for: Dict[str, Dict[str, Any]] = field(default_factory=dict)    # sym→contracts_for
    pip_decimals: Dict[str, int] = field(default_factory=dict)            # sym→price precision

    # Indicator snapshots keyed by symbol then granularity
    indicators: Dict[str, Dict[int, Dict[str, Any]]] = field(default_factory=dict)

    # Live proposals keyed by (symbol, contract_type)
    proposals: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # Prior squad decisions accumulated this cycle (for the Consensus Judge)
    prior_decisions: List[AgentDecision] = field(default_factory=list)

    # Health / latency telemetry
    deriv_ping_ms: float = 0.0
    llm_health: Dict[str, Any] = field(default_factory=dict)

    extra: Dict[str, Any] = field(default_factory=dict)

    # ── convenience accessors ────────────────────────────────────────────────
    def focus_candles(self, granularity: int = 60) -> Optional[pd.DataFrame]:
        sym = self.focus_symbol
        if sym is None:
            return None
        return self.candles.get(sym, {}).get(granularity)

    def focus_ticks(self) -> List[float]:
        if self.focus_symbol is None:
            return []
        return self.ticks.get(self.focus_symbol, [])

    def focus_indicators(self, granularity: int = 60) -> Dict[str, Any]:
        sym = self.focus_symbol
        if sym is None:
            return {}
        return self.indicators.get(sym, {}).get(granularity, {})

    def focus_contracts(self) -> Dict[str, Any]:
        if self.focus_symbol is None:
            return {}
        return self.contracts_for.get(self.focus_symbol, {})

    def pip(self, symbol: Optional[str] = None) -> int:
        sym = symbol or self.focus_symbol
        return self.pip_decimals.get(sym, 2) if sym else 2
