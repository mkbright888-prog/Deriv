"""
tests.test_swarm_offline
────────────────────────
Exercises the full 20-agent swarm WITHOUT network or API keys, using a mock LLM
router that returns canned JSON decisions. Verifies:

  * the registry builds exactly 20 unique agents with the right veto set,
  * every agent's analyze() returns a well-formed AgentDecision (never raises),
  * the deterministic agents compute correctly (Kelly stake, latency veto,
    payout veto, correlation/exposure veto),
  * the ExecutionSniper assembles valid orders and manages exits.

Run:  python -m tests.test_swarm_offline   (or: pytest tests/)
"""
from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config import Provider, TaskClass
from core.llm_router import LLMResult
from agents.schemas import AgentDecision, MarketContext
from agents.registry import build_swarm
from agents.squad5_consensus import ExecutionSniper


# ── a mock router matching LLMRouter's surface used by BaseTradingAgent ───────
class MockRouter:
    def __init__(self, approval: bool = True, confidence: float = 88.0,
                 contract: str = "CALL") -> None:
        self.approval, self.confidence, self.contract = approval, confidence, contract
        self.calls = 0

    async def route_json_full(self, task, system, user, *, schema_hint=None,
                              temperature=0.2, max_tokens=1024) -> LLMResult:
        self.calls += 1
        return LLMResult(
            data={
                "agent_id": "mock",
                "approval": self.approval,
                "confidence": self.confidence,
                "recommended_asset": "R_75",
                "recommended_contract": self.contract,
                "reasoning": "Mock response for offline test.",
            },
            provider=Provider.GROQ, model="mock-model",
            latency_ms=1.0, attempts=1, raw_text="{}",
        )

    async def aclose(self) -> None:
        pass

    def health_snapshot(self) -> Dict[str, Any]:
        return {p.value: {"enabled": True, "in_cooldown": False} for p in Provider}


# ── synthetic market data ─────────────────────────────────────────────────────
def _synth_frame(n: int = 300, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    walk = np.cumsum(rng.normal(0.05, 1.0, n)) + 1000  # mild uptrend
    return pd.DataFrame({
        "open": walk,
        "high": walk + rng.random(n),
        "low": walk - rng.random(n),
        "close": walk + rng.normal(0, 0.3, n),
    }, index=[1_600_000_000 + i * 60 for i in range(n)])


def _build_context(*, with_proposal: bool = True, ping_ms: float = 120.0,
                   balance: float = 1000.0) -> MarketContext:
    from quant import indicators as ind
    frame_m1 = _synth_frame(300, seed=1)
    frame_m5 = _synth_frame(300, seed=2)
    frame_h1 = _synth_frame(300, seed=3)
    sym = "R_75"
    ticks = list(frame_m1["close"].values[-300:])

    candles = {sym: {60: frame_m1, 300: frame_m5, 900: frame_m5,
                     3600: frame_h1, 14400: frame_h1}}
    indicators = {sym: {g: ind.summarize(f) for g, f in candles[sym].items()}}

    proposals = {}
    if with_proposal:
        proposals = {
            "CALL": {"payout": 1.95, "ask_price": 1.0, "display_value": "1.00",
                     "id": "prop-call", "spot": 1000.0},
        }

    return MarketContext(
        timestamp=time.time(),
        account_balance=balance, currency="USD", daily_pnl=0.0,
        active_symbols=[
            {"symbol": "R_75", "display_name": "Volatility 75 Index",
             "market": "synthetic_index", "submarket": "random_index",
             "exchange_is_open": 1, "pip": 0.01},
            {"symbol": "frxEURUSD", "display_name": "EUR/USD", "market": "forex",
             "submarket": "major_pairs", "exchange_is_open": 1, "pip": 0.00001},
            {"symbol": "cryBTCUSD", "display_name": "BTC/USD",
             "market": "cryptocurrency", "submarket": "crypto",
             "exchange_is_open": 1, "pip": 0.01},
        ],
        candidate_symbols=[sym], focus_symbol=sym,
        ticks={sym: ticks}, candles=candles, indicators=indicators,
        pip_decimals={sym: 2},
        contracts_for={sym: {"available": [
            {"contract_type": "CALL", "contract_category": "callput",
             "min_contract_duration": "1t", "max_contract_duration": "365d"},
            {"contract_type": "PUT", "contract_category": "callput",
             "min_contract_duration": "1t", "max_contract_duration": "365d"},
            {"contract_type": "MULTUP", "contract_category": "multiplier"},
            {"contract_type": "DIGITOVER", "contract_category": "digits"},
            {"contract_type": "ACCU", "contract_category": "accumulator"},
        ]}},
        proposals=proposals,
        deriv_ping_ms=ping_ms,
        llm_health={p.value: {"enabled": True, "in_cooldown": False} for p in Provider},
    )


# ── the tests ─────────────────────────────────────────────────────────────────
async def _run() -> None:
    passed: List[str] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        status = "PASS" if cond else "FAIL"
        print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))
        assert cond, f"{name} failed: {detail}"
        passed.append(name)

    router = MockRouter()
    swarm = build_swarm(router)       # type: ignore[arg-type]

    print("\n== registry ==")
    print(swarm.summary())
    check("swarm has 20 agents", len(swarm.all) == 20, f"got {len(swarm.all)}")
    check("5 veto agents", len(swarm.veto_agents) == 5,
          f"got {[a.agent_id for a in swarm.veto_agents]}")
    check("unique ids", len({a.agent_id for a in swarm.all}) == 20)

    ctx = _build_context()

    print("\n== every agent returns a valid AgentDecision ==")
    # Run squads 1-4 first so the judge/sniper have prior_decisions to work on.
    for agent in swarm.all:
        if agent.agent_id in ("supreme_consensus_judge", "execution_sniper"):
            continue
        d = await agent.analyze(ctx)
        ctx.prior_decisions.append(d)
        ok = isinstance(d, AgentDecision) and d.agent_id == agent.agent_id \
            and 0.0 <= d.confidence <= 100.0
        check(f"{agent.agent_id} decision", ok, d.summary_line()[:90])

    print("\n== deterministic agents ==")
    risk = next(d for d in ctx.prior_decisions if d.agent_id == "risk_position_sizing")
    check("risk agent computed a stake", risk.extra.get("stake", 0) > 0,
          f"stake={risk.extra.get('stake')} kelly={risk.extra.get('kelly_fraction')}")

    payout = next(d for d in ctx.prior_decisions if d.agent_id == "payout_iv_optimizer")
    check("payout optimizer accepts good ratio (1.95)", payout.approval,
          payout.reasoning[:70])

    latency = next(d for d in ctx.prior_decisions if d.agent_id == "api_health_latency")
    check("latency monitor OK at 120ms", latency.approval, latency.reasoning[:60])

    # Now the judge (LLM/mock) and sniper.
    judge_d = await swarm.judge.analyze(ctx)
    ctx.prior_decisions.append(judge_d)
    check("judge returns decision", isinstance(judge_d, AgentDecision),
          judge_d.summary_line()[:80])

    sniper_d = await swarm.sniper.analyze(ctx)
    check("sniper assembles an order", sniper_d.approval,
          f"{sniper_d.recommended_contract} {sniper_d.extra.get('stake')}")

    print("\n== negative paths ==")
    # High latency must veto.
    ctx_lag = _build_context(ping_ms=900.0)
    lat = await swarm.get("api_health_latency").analyze(ctx_lag)
    check("latency monitor vetoes at 900ms", lat.vetoes, lat.reasoning[:60])

    # Bad payout ratio must veto.
    ctx_bad = _build_context()
    ctx_bad.proposals = {"CALL": {"payout": 0.80, "ask_price": 1.0}}
    pay = await swarm.get("payout_iv_optimizer").analyze(ctx_bad)
    check("payout optimizer vetoes thin edge (0.80)", pay.vetoes, pay.reasoning[:60])

    # Over-exposure must veto.
    ctx_exp = _build_context()
    ctx_exp.open_positions = [{"symbol": "R_75"}]
    cor = await swarm.get("correlation_exposure").analyze(ctx_exp)
    check("exposure guard vetoes duplicate symbol", cor.vetoes, cor.reasoning[:60])

    # Drawdown breach must veto.
    ctx_dd = _build_context()
    ctx_dd.daily_pnl = -60.0   # -6% on 1000 balance, limit is 5%
    rsk = await swarm.get("risk_position_sizing").analyze(ctx_dd)
    check("risk agent vetoes on drawdown breach", rsk.vetoes, rsk.reasoning[:60])

    print("\n== ExecutionSniper order construction & lifecycle ==")
    sniper: ExecutionSniper = swarm.sniper
    p = sniper.build_proposal_params("R_75", "MULTUP", 10.0, "USD",
                                     overrides={"multiplier": 200})
    check("MULTUP params include multiplier", p.get("multiplier") == 200, str(p))
    p2 = sniper.build_proposal_params("R_75", "DIGITOVER", 5.0, "USD",
                                      overrides={"barrier": 4, "duration": 5})
    check("DIGITOVER params include barrier+duration",
          p2.get("barrier") == "4" and p2.get("duration") == 5, str(p2))
    p3 = sniper.build_proposal_params("R_75", "ACCU", 5.0, "USD",
                                      overrides={"growth_rate": 0.03})
    check("ACCU params include growth_rate", p3.get("growth_rate") == 0.03, str(p3))

    tp = sniper.evaluate_open_contract({"buy_price": 10.0, "profit": 7.0, "is_sold": 0})
    check("sniper takes profit at +70%", tp["action"] == "sell", tp["reason"])
    sl = sniper.evaluate_open_contract({"buy_price": 10.0, "profit": -8.5, "is_sold": 0})
    check("sniper stops out at -85%", sl["action"] == "sell", sl["reason"])
    hold = sniper.evaluate_open_contract({"buy_price": 10.0, "profit": 1.0, "is_sold": 0})
    check("sniper holds inside band", hold["action"] == "hold", hold["reason"])

    await router.aclose()
    print(f"\n✅ ALL {len(passed)} CHECKS PASSED")


def test_swarm_offline():
    """pytest entry point."""
    asyncio.run(_run())


if __name__ == "__main__":
    asyncio.run(_run())
