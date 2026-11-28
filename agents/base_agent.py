"""
agents.base_agent
─────────────────
`BaseTradingAgent` — the modular contract every one of the 20 agents implements.

Two agent flavours share this base:

1. **LLM agents** (scanners, analysts, strategists, judge) implement
   `system_prompt()` and `build_user_prompt(ctx)`.  The base `analyze()` routes
   the prompt through the shared `LLMRouter` in JSON mode, validates/normalises
   the reply into an `AgentDecision`, and fails *closed* on any error.

2. **Deterministic agents** (risk sizing, correlation guard, latency monitor)
   override `analyze()` directly and never call an LLM — their verdicts must be
   exact and instant.

The base handles everything fiddly: schema injection, confidence clamping,
type coercion of the model's JSON, latency timing, and graceful abstention.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from config import TaskClass
from core.llm_router import LLMRouter, LLMRouterError, LLMResult
from utils.logger import get_logger

from agents.schemas import DECISION_SCHEMA, AgentDecision, MarketContext

log = get_logger(__name__)


class BaseTradingAgent(ABC):
    # ── identity (subclasses set these as class attributes) ──────────────────
    agent_id: str = "base"
    name: str = "Base Trading Agent"
    squad: int = 0
    task_class: TaskClass = TaskClass.FAST_MICRO
    is_veto: bool = False

    decision_schema: Dict[str, Any] = DECISION_SCHEMA

    # LLM sampling defaults (subclasses may override)
    temperature: float = 0.2
    max_tokens: int = 700

    def __init__(self, router: LLMRouter) -> None:
        self.router = router

    # ── prompt hooks (LLM agents implement these) ────────────────────────────
    def system_prompt(self) -> str:  # pragma: no cover - overridden
        raise NotImplementedError

    def build_user_prompt(self, ctx: MarketContext) -> str:  # pragma: no cover
        raise NotImplementedError

    def prompt_suffix(self, ctx: MarketContext) -> str:
        """Extra context appended to the user prompt (e.g. Autopilot data)."""
        return ""

    # ── main entry point ─────────────────────────────────────────────────────
    async def analyze(self, ctx: MarketContext) -> AgentDecision:
        """
        Default LLM-backed analysis.  Deterministic agents override this.
        Always returns an AgentDecision — never raises.
        """
        started = time.perf_counter()
        try:
            system = self.system_prompt()
            user = self.build_user_prompt(ctx) + self.prompt_suffix(ctx)
        except Exception as exc:  # prompt construction blew up (bad/missing data)
            return self._abstain(f"prompt build failed: {exc}")

        try:
            result: LLMResult = await self.router.route_json_full(
                task=self.task_class,
                system=system,
                user=user,
                schema_hint=self.decision_schema,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        except LLMRouterError as exc:
            return self._abstain(f"LLM unavailable: {exc}")

        decision = self._normalize(result.data)
        decision.provider = result.provider.value
        decision.model = result.model
        decision.latency_ms = (time.perf_counter() - started) * 1000.0
        return decision

    # ── normalisation of raw LLM JSON → AgentDecision ────────────────────────
    def _normalize(self, data: Dict[str, Any]) -> AgentDecision:
        try:
            approval = _coerce_bool(data.get("approval", False))
            confidence = _coerce_confidence(data.get("confidence", 0.0))
            reasoning = str(data.get("reasoning", "")).strip()[:500]
            asset = str(data.get("recommended_asset", "") or "").strip()
            contract = str(data.get("recommended_contract", "") or "").strip()
        except Exception as exc:
            return self._abstain(f"unparseable decision: {exc}")

        # A high-confidence "approve" with no reasoning is suspicious → damp it.
        if approval and not reasoning:
            confidence = min(confidence, 40.0)
            reasoning = "(model gave no reasoning)"

        extra: Dict[str, Any] = {}
        params = data.get("parameters")
        if isinstance(params, dict):
            extra["parameters"] = {k: v for k, v in params.items()
                                   if isinstance(k, str) and len(k) < 40}
        return AgentDecision(
            agent_id=self.agent_id,
            approval=approval,
            confidence=confidence,
            recommended_asset=asset,
            recommended_contract=contract,
            reasoning=reasoning or "(none)",
            squad=self.squad,
            name=self.name,
            is_veto=self.is_veto,
            extra=extra,
        )

    def _abstain(self, reason: str) -> AgentDecision:
        log.debug("%s abstains: %s", self.agent_id, reason)
        return AgentDecision.abstain(
            self.agent_id, reason, squad=self.squad,
            name=self.name, is_veto=self.is_veto,
        )

    # ── small helpers for subclasses building prompts ────────────────────────
    @staticmethod
    def _fmt(d: Dict[str, Any]) -> str:
        """Compact, deterministic rendering of a dict for prompts."""
        import json
        return json.dumps(d, default=str, sort_keys=True)

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} id={self.agent_id} squad={self.squad}>"


# ══════════════════════════════════════════════════════════════════════════════
#  Coercion helpers (LLMs return messy types)
# ══════════════════════════════════════════════════════════════════════════════
def _coerce_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v > 0
    if isinstance(v, str):
        return v.strip().lower() in {"true", "yes", "1", "approve", "approved", "buy"}
    return False


def _coerce_confidence(v: Any) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    # Some models answer 0–1; scale up if it clearly looks like a probability.
    if 0.0 < f <= 1.0:
        f *= 100.0
    return max(0.0, min(100.0, f))
