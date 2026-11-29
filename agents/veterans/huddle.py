"""
agents.veterans.huddle
──────────────────────
Squad huddles: ONE LLM call per squad per cycle, in which every member speaks in
character and casts an individual vote. 20 veterans → 4 calls instead of 20,
which keeps free-tier AI quotas viable while each agent still has its own vote,
reasoning, parameters and quip.

Concurrent `analyze()` calls from squad members share one in-flight huddle
(memoised on the cycle's MarketContext).
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Callable, Dict, List, Optional

from config import TaskClass
from core.llm_router import LLMResult, LLMRouterError
from utils.logger import get_logger

from agents.base_agent import BaseTradingAgent
from agents.schemas import AgentDecision, MarketContext
from agents.veterans.briefs import awareness
from agents.veterans.personas import BY_ID, SQUAD_NAMES, Persona

log = get_logger(__name__)

HUDDLE_SCHEMA = {
    "members": ("array — exactly one object per squad member, in the order given: "
                "{agent_id: string (unchanged), approval: boolean, confidence: number 0-100, "
                "recommended_asset: string, recommended_contract: string (a Deriv contract type "
                "from the brief, or ''), parameters: object (duration, duration_unit, barrier, "
                "barrier2, selected_tick, multiplier, growth_rate, take_profit_pct, stop_loss_pct "
                "— only what applies), reasoning: string (1-3 sentences that cite the brief's "
                "numbers), quip: string (one in-character line of trader banter, max 160 chars), "
                "addressed_to: string (agent handle you're replying to, or '')}"),
}

DESK_RULES = (
    "Desk rules (non-negotiable): 1) Numbers first — every approval must cite a number from "
    "the brief; a joke never overrides the maths. 2) Honesty — if the brief shows no "
    "statistical edge or a negative/unknown EV, say so and do not approve on 'feel'. "
    "3) Banter roasts setups, never people's worth; no slurs or crude content. "
    "4) Only propose contract types listed as offered in the brief. 5) Stay in character."
)


class SquadHuddle:
    def __init__(self, squad: int, task_class: TaskClass,
                 brief_fn: Callable[[MarketContext], Dict[str, Any]],
                 temperature: float = 0.55, max_tokens: int = 3000) -> None:
        self.squad = squad
        self.task_class = task_class
        self.brief_fn = brief_fn
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.members: List["VeteranAgent"] = []
        self.router = None
        self.calls = 0                              # telemetry for tests/dashboard

    def register(self, agent: "VeteranAgent") -> None:
        self.members.append(agent)
        self.router = agent.router

    async def run(self, ctx: MarketContext) -> Dict[str, Any]:
        cache = ctx.extra.setdefault("_huddles", {})
        task = cache.get(self.squad)
        if task is None:
            task = asyncio.ensure_future(self._run(ctx))
            cache[self.squad] = task
        return await task

    def _prompts(self, ctx: MarketContext) -> tuple[str, str]:
        name = SQUAD_NAMES.get(self.squad, f"Squad {self.squad}")
        roster = [m.persona.card() for m in self.members]
        system = (
            f"You are the {name} (Squad {self.squad}) of a 40-agent quantitative prop-trading "
            "desk that trades Deriv Options and Digits. Each member below is a 10-year veteran "
            "with a distinct personality and dry trader humour. Speak as each of them in turn. "
            "They are aware of the time, session, our streak, balance and their own track "
            "records (in the brief). " + DESK_RULES +
            " Respond ONLY with the JSON object described."
        )
        own_records = {m.agent_id: (ctx.extra.get("scorecards") or {}).get(m.agent_id)
                       for m in self.members}
        user = (
            f"Squad roster:\n{json.dumps(roster)}\n\n"
            f"Situation:\n{json.dumps(awareness(ctx), default=str)}\n\n"
            f"Members' own track records (credibility weight & accuracy):\n"
            f"{json.dumps(own_records, default=str)}\n\n"
            f"Quant brief for this squad:\n{json.dumps(self.brief_fn(ctx), default=str)}\n\n"
            "Give each member's vote on what (if anything) we should trade right now on "
            f"{ctx.focus_symbol}, in character."
        )
        return system, user

    async def _run(self, ctx: MarketContext) -> Dict[str, Any]:
        started = time.perf_counter()
        try:
            system, user = self._prompts(ctx)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"brief failed: {exc}"}
        self.calls += 1
        try:
            res: LLMResult = await self.router.route_json_full(
                task=self.task_class, system=system, user=user, schema_hint=HUDDLE_SCHEMA,
                temperature=self.temperature, max_tokens=self.max_tokens)
        except LLMRouterError as exc:
            try:
                from engine.events import bus
                bus.emit("error", f"🗣 {SQUAD_NAMES.get(self.squad)} couldn't reach any AI model "
                                  "— its members abstain (fail closed)", symbol=ctx.focus_symbol)
            except Exception:  # noqa: BLE001
                pass
            return {"ok": False, "error": f"LLM unavailable: {exc}"}
        members = res.data.get("members") if isinstance(res.data, dict) else None
        if not isinstance(members, list):
            return {"ok": False, "error": "huddle reply had no members list"}
        by_id: Dict[str, Dict[str, Any]] = {}
        for i, m in enumerate(members):
            if not isinstance(m, dict):
                continue
            aid = str(m.get("agent_id") or "")
            if aid not in BY_ID and i < len(self.members):
                aid = self.members[i].agent_id          # tolerate renamed ids
            by_id[aid] = m
        latency = (time.perf_counter() - started) * 1000.0
        try:
            from engine.events import bus
            name = SQUAD_NAMES.get(self.squad, f"Squad {self.squad}")
            yes = sum(1 for m in by_id.values() if m.get("approval"))
            bus.emit("huddle", f"🗣 {name} answered in {latency / 1000:.1f}s ({res.model}) — "
                               f"{yes}/{len(by_id)} approve", symbol=ctx.focus_symbol)
            for aid, m in list(by_id.items())[:5]:
                p = BY_ID.get(aid)
                if p and m.get("quip"):
                    bus.emit("huddle", f"   {p.handle}: “{str(m['quip'])[:160]}”"
                                       + (f" → {m.get('addressed_to')}" if m.get("addressed_to") else ""),
                             symbol=ctx.focus_symbol, agent=aid)
        except Exception:  # noqa: BLE001
            pass
        return {"ok": True, "members": by_id, "provider": res.provider.value, "model": res.model,
                "latency_ms": latency}


class VeteranAgent(BaseTradingAgent):
    """Base for Agents 21–40. Subclasses set `persona_id` and may override post_check()."""
    persona_id: str = ""
    huddle: Optional[SquadHuddle] = None

    def __init__(self, router, huddle: SquadHuddle) -> None:
        super().__init__(router)
        self.persona: Persona = BY_ID[self.persona_id]
        self.agent_id = self.persona.agent_id
        self.name = f"{self.persona.name} “{self.persona.nickname}” (#{self.persona.number})"
        self.squad = self.persona.squad
        self.huddle = huddle
        huddle.register(self)

    async def analyze(self, ctx: MarketContext) -> AgentDecision:
        result = await self.huddle.run(ctx)
        entry = (result.get("members") or {}).get(self.agent_id) if result.get("ok") else None
        if entry is None:
            d = self._abstain(result.get("error") or "no entry in squad huddle")
        else:
            d = self._normalize(entry)
            d.extra["quip"] = str(entry.get("quip") or "")[:200]
            d.extra["addressed_to"] = str(entry.get("addressed_to") or "")[:60]
            d.provider = result.get("provider", "")
            d.model = result.get("model", "")
            d.latency_ms = result.get("latency_ms", 0.0)
        d.extra["persona"] = self.persona.handle
        try:
            d = self.post_check(d, ctx)
        except Exception as exc:  # noqa: BLE001 — a guard bug must fail closed
            log.error("%s post-check failed: %s", self.agent_id, exc)
            d = self._abstain(f"post-check error: {exc}")
        return d

    def post_check(self, d: AgentDecision, ctx: MarketContext) -> AgentDecision:
        """Deterministic guard applied after the LLM's in-character vote."""
        return d
