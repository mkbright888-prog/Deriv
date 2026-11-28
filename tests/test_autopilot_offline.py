"""
tests.test_autopilot_offline
────────────────────────────
Autopilot behaviour, offline:
  * agents' chosen parameters are clamped to Deriv's offer and used in the trade
  * multiplier take-profit / stop-loss become native Deriv limit orders
  * the scanners pick the market (fixed focus symbol ignored) when ON
  * closed trades feed the performance memory (persisted) → adaptive threshold
  * expected-value payout check replaces the fixed ratio
  * OFF: fixed settings are used and agent parameters ignored

Run:  python -m tests.test_autopilot_offline
"""
from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from config import Provider, settings
from core.llm_router import LLMResult
from core.store import Store
from agents.registry import build_swarm
from engine.loop import TradingLoop
from tests.test_loop_offline import FakeDerivClient


class ParamRouter:
    """Every agent approves MULTUP; strategists choose multiplier + exits."""

    async def route_json_full(self, task, system, user, *, schema_hint=None,
                              temperature=0.2, max_tokens=1024) -> LLMResult:
        data = {"approval": True, "confidence": 90, "recommended_asset": "R_75",
                "recommended_contract": "MULTUP", "reasoning": "trend up"}
        if schema_hint and "parameters" in schema_hint:
            data["parameters"] = {"multiplier": 120, "take_profit_pct": 0.5,
                                  "stop_loss_pct": 0.4}
        return LLMResult(data=data, provider=Provider.GROQ, model="mock",
                         latency_ms=1, attempts=1)

    async def aclose(self): ...

    def health_snapshot(self):
        return {p.value: {"enabled": True, "in_cooldown": False} for p in Provider}


class OfferDeriv(FakeDerivClient):
    async def contracts_for(self, symbol, currency=None, product_type="basic"):
        base = await super().contracts_for(symbol)
        for c in base["available"]:
            if c["contract_type"] == "MULTUP":
                c["multiplier_range"] = [10, 20, 40, 100, 200]
        return base


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    assert cond, f"{name}: {detail}"


async def _run():
    object.__setattr__(settings, "autopilot", True)
    object.__setattr__(settings, "focus_symbol", "R_100")     # should be ignored
    store = Store(database_url="", secret_key="k",
                  path=Path(tempfile.mkdtemp()) / "s.json")
    router, deriv = ParamRouter(), OfferDeriv()
    loop = TradingLoop(deriv, router, build_swarm(router))      # type: ignore[arg-type]
    loop.memory.store = store

    print("== Autopilot ON ==")
    check("market chosen by agents (fixed focus ignored)", loop.focus_override is None)
    await loop.run_cycle()
    c = loop.state.consensus
    check("trade approved", c is not None and c.approved, c.headline() if c else "")
    check("adaptive threshold used (65% starting level with no history)", c.threshold == 65.0,
          str(loop.autopilot_status.get("threshold_reason")))
    ov = c.trade["overrides"]
    check("agent's multiplier clamped to Deriv's offer (120 → 100)", ov.get("multiplier") == 100,
          str(ov))
    check("agent's exits carried into the trade",
          ov.get("take_profit_pct") == 0.5 and ov.get("stop_loss_pct") == 0.4)
    stake = c.trade["stake"]
    check("native Deriv take-profit/stop-loss limit order set",
          ov.get("limit_order") == {"take_profit": round(stake * 0.5, 2),
                                    "stop_loss": round(stake * 0.4, 2)}, str(ov.get("limit_order")))
    payout = next(d for d in loop.state.decisions if d.agent_id == "payout_iv_optimizer")
    check("payout judged by expected value", "Autopilot EV" in payout.reasoning,
          payout.reasoning[:90])
    check("focus came from scanners", loop.state.focus_symbol == "R_75", loop.state.focus_symbol)

    print("\n== learning from results ==")
    for p in loop.execution.open_positions:
        p.expiry_time = 0
    await loop.run_cycle()
    check("closed trade recorded in performance memory", len(loop.memory.trades) >= 1,
          str(loop.memory.trades[-1] if loop.memory.trades else None))
    saved = await store.get("performance")
    check("performance memory persisted", len(saved.get("trades", [])) >= 1)
    # 10 recorded losses → the swarm gets pickier
    from types import SimpleNamespace as P
    for _ in range(10):
        await loop.memory.record(P(stake=10, payout=19, symbol="R_75", contract_type="MULTUP",
                                   profit=-10, is_paper=True, overrides={}))
    from engine.autopilot import adaptive_threshold
    thr, why = adaptive_threshold(loop.memory)
    check("losing streak raises the bar", thr > 80, why)
    brief = loop.memory.brief("R_75")
    check("agents see per-contract stats", "MULTUP" in brief["by_contract_on_symbol"],
          str(brief["by_contract_on_symbol"]))

    print("\n== Autopilot OFF ==")
    object.__setattr__(settings, "autopilot", False)
    check("fixed focus symbol used", loop.focus_override == "R_100")
    loop2 = TradingLoop(OfferDeriv(), router, build_swarm(router))   # type: ignore[arg-type]
    object.__setattr__(settings, "focus_symbol", "R_75")
    await loop2.run_cycle()
    c2 = loop2.state.consensus
    check("fixed threshold used",
          c2.threshold == settings.consensus.analytical_confidence_threshold, str(c2.threshold))
    ov2 = (c2.trade or {}).get("overrides", {})
    check("agent parameters ignored when OFF", "multiplier" not in ov2 and "limit_order" not in ov2,
          str(ov2))

    object.__setattr__(settings, "autopilot", True)
    object.__setattr__(settings, "focus_symbol", "")
    print("\n✅ AUTOPILOT TEST PASSED")


def test_autopilot_offline():
    asyncio.run(_run())


if __name__ == "__main__":
    asyncio.run(_run())
