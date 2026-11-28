"""
agents.registry
───────────────
Instantiates the full 20-agent swarm and exposes convenient groupings the
Phase-3 orchestrator will drive (by squad, by role, veto set, etc.).

    from core.llm_router import LLMRouter
    from agents.registry import build_swarm

    router = LLMRouter()
    swarm = build_swarm(router)
    print(len(swarm.all))                 # 20
    s1 = swarm.by_squad(1)                # the four scanners
    judge = swarm.get("supreme_consensus_judge")
    sniper = swarm.sniper                 # ExecutionSniper instance
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Type

from core.llm_router import LLMRouter
from utils.logger import get_logger

from agents.base_agent import BaseTradingAgent
from agents.squad1_scanners import SQUAD1_AGENTS
from agents.squad2_analysts import SQUAD2_AGENTS
from agents.squad3_strategists import SQUAD3_AGENTS
from agents.squad4_risk import SQUAD4_AGENTS
from agents.squad5_consensus import (
    SQUAD5_AGENTS, SupremeConsensusJudge, ExecutionSniper,
)

log = get_logger(__name__)

# Ordered list of all 20 agent classes (squads 1→5).
ALL_AGENT_CLASSES: List[Type[BaseTradingAgent]] = [
    *SQUAD1_AGENTS,   # 1–4
    *SQUAD2_AGENTS,   # 5–9
    *SQUAD3_AGENTS,   # 10–14
    *SQUAD4_AGENTS,   # 15–17
    *SQUAD5_AGENTS,   # 18–20
]


@dataclass
class Swarm:
    """A live, instantiated swarm with lookup helpers."""
    all: List[BaseTradingAgent]
    _by_id: Dict[str, BaseTradingAgent] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._by_id = {a.agent_id: a for a in self.all}

    # ── lookups ──────────────────────────────────────────────────────────────
    def get(self, agent_id: str) -> Optional[BaseTradingAgent]:
        return self._by_id.get(agent_id)

    def by_squad(self, squad: int) -> List[BaseTradingAgent]:
        return [a for a in self.all if a.squad == squad]

    @property
    def veto_agents(self) -> List[BaseTradingAgent]:
        return [a for a in self.all if a.is_veto]

    @property
    def analytical_agents(self) -> List[BaseTradingAgent]:
        """Voting analysts/strategists (squads 1–3, excluding veto agents)."""
        return [a for a in self.all if a.squad in (1, 2, 3) and not a.is_veto]

    @property
    def judge(self) -> SupremeConsensusJudge:
        agent = self._by_id.get("supreme_consensus_judge")
        assert isinstance(agent, SupremeConsensusJudge)
        return agent

    @property
    def sniper(self) -> ExecutionSniper:
        agent = self._by_id.get("execution_sniper")
        assert isinstance(agent, ExecutionSniper)
        return agent

    def summary(self) -> str:
        lines = [f"Swarm: {len(self.all)} agents"]
        for sq in range(1, 6):
            members = self.by_squad(sq)
            tag = ", ".join(f"{a.agent_id}{'*' if a.is_veto else ''}" for a in members)
            lines.append(f"  Squad {sq} ({len(members)}): {tag}")
        lines.append(f"  Veto agents (*): {len(self.veto_agents)}")
        return "\n".join(lines)


def build_swarm(router: LLMRouter) -> Swarm:
    """Instantiate all 20 agents with a shared LLM router."""
    agents = [cls(router) for cls in ALL_AGENT_CLASSES]
    ids = [a.agent_id for a in agents]
    if len(set(ids)) != len(ids):
        dupes = {i for i in ids if ids.count(i) > 1}
        raise RuntimeError(f"duplicate agent ids in registry: {dupes}")
    if len(agents) != 20:
        log.warning("Expected 20 agents, built %d", len(agents))
    log.info("Built swarm of %d agents.", len(agents))
    return Swarm(all=agents)


def build_full_swarm(router: LLMRouter) -> Swarm:
    """All 40 agents: the original 20 plus the veterans (Squads 6–9)."""
    from agents.veterans.squads import build_veterans
    agents = [cls(router) for cls in ALL_AGENT_CLASSES] + build_veterans(router)
    ids = [a.agent_id for a in agents]
    if len(set(ids)) != len(ids):
        dupes = {i for i in ids if ids.count(i) > 1}
        raise RuntimeError(f"duplicate agent ids in registry: {dupes}")
    log.info("Built full swarm of %d agents.", len(agents))
    return Swarm(all=agents)
