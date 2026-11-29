"""
tests.test_loop_offline
───────────────────────
End-to-end Phase-3 wiring test with NO network and NO API keys:

    FakeDerivClient + MockRouter → TradingLoop.run_cycle()

Verifies the full workflow reaches a paper execution:
  scan → data → analyse → price → defend → consensus(+judge) → execute,
and that the dashboard renders from the resulting state without error.

Run:  python -m tests.test_loop_offline
"""
from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List

import numpy as np

from config import Provider, settings
from core.llm_router import LLMResult
from agents.registry import build_swarm
from engine.loop import TradingLoop


# ── mock LLM router (approving, high-confidence, CALL) ────────────────────────
class MockRouter:
    def __init__(self, approval=True, confidence=90.0, contract="CALL"):
        self.approval, self.confidence, self.contract = approval, confidence, contract

    async def route_json_full(self, task, system, user, *, schema_hint=None,
                              temperature=0.2, max_tokens=1024) -> LLMResult:
        return LLMResult(
            data={"agent_id": "mock", "approval": self.approval,
                  "confidence": self.confidence, "recommended_asset": "R_75",
                  "recommended_contract": self.contract,
                  "reasoning": "Mock: aligned signal."},
            provider=Provider.GROQ, model="mock", latency_ms=1.0, attempts=1)

    async def aclose(self): ...
    def health_snapshot(self) -> Dict[str, Any]:
        return {p.value: {"enabled": True, "in_cooldown": False,
                          "total_calls": 3, "total_failures": 0} for p in Provider}


# ── fake Deriv client (canned market data, paper buy) ─────────────────────────
def _candles(n=200, seed=5) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    walk = np.cumsum(rng.normal(0.06, 1.0, n)) + 1000
    base = 1_600_000_000
    return [{"epoch": base + i * 60, "open": f"{walk[i]:.3f}",
             "high": f"{walk[i] + rng.random():.3f}",
             "low": f"{walk[i] - rng.random():.3f}",
             "close": f"{walk[i] + rng.normal(0, 0.3):.3f}"} for i in range(n)]


def _tick_history(n=500, seed=6) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    walk = np.cumsum(rng.normal(0.01, 0.5, n)) + 1000
    base = 1_600_000_000
    return {"prices": [round(float(x), 2) for x in walk],
            "times": [base + i for i in range(n)]}


class FakeDerivClient:
    def __init__(self):
        self.api_token = "fake-token"
        self.currency = "USD"
        self.last_ping_ms = 0.0

    async def connect(self): ...
    async def close(self): ...

    async def authorize(self, token=None):
        return {"balance": 1000.0, "currency": "USD", "loginid": "VRTC0001"}

    async def ping(self):
        self.last_ping_ms = 45.0
        return 45.0

    async def get_balance(self, subscribe=False):
        return {"balance": 1000.0, "currency": "USD"}

    async def active_symbols(self, product_type="brief"):
        return [{"symbol": "R_75", "display_name": "Volatility 75 Index",
                 "market": "synthetic_index", "submarket": "random_index",
                 "exchange_is_open": 1, "pip": 0.01},
                {"symbol": "R_100", "display_name": "Volatility 100 Index",
                 "market": "synthetic_index", "submarket": "random_index",
                 "exchange_is_open": 1, "pip": 0.01}]

    async def ticks_history(self, symbol, *, count=500, end="latest", start=None,
                            style="candles", granularity=60):
        if style == "candles":
            return {"candles": _candles(min(count, 200), seed=granularity % 97)}
        return {"history": _tick_history(count)}

    async def contracts_for(self, symbol, currency=None, product_type="basic"):
        return {"available": [
            {"contract_type": "CALL", "contract_category": "callput",
             "min_contract_duration": "1t", "max_contract_duration": "365d"},
            {"contract_type": "PUT", "contract_category": "callput",
             "min_contract_duration": "1t", "max_contract_duration": "365d"},
            {"contract_type": "DIGITOVER", "contract_category": "digits"},
            {"contract_type": "MULTUP", "contract_category": "multiplier"}]}

    async def proposal(self, params, *, subscribe=False):
        stake = float(params.get("amount", 1.0))
        return {"id": "prop-xyz", "ask_price": stake,
                "payout": round(stake * 1.95, 2), "display_value": f"{stake:.2f}",
                "spot": 1000.0}

    async def buy(self, proposal_id, price, *, subscribe_contract=False):
        # Mirror paper-mode behaviour.
        return {"paper": True, "buy_price": price, "proposal_id": proposal_id,
                "contract_id": f"paper-{int(time.time()*1000)}-{id(object())}",
                "longcode": "PAPER", "purchase_time": int(time.time())}

    async def subscribe_open_contract(self, contract_id=None):
        raise RuntimeError("no live monitoring in paper test")


# ── the test ──────────────────────────────────────────────────────────────────
async def _run():
    assert settings.trading_mode.value == "paper", "test expects paper mode"
    router = MockRouter()
    deriv = FakeDerivClient()
    swarm = build_swarm(router)                     # type: ignore[arg-type]
    loop = TradingLoop(deriv, router, swarm)        # type: ignore[arg-type]
    loop.state.currency = "USD"

    print("Running one full cycle through TradingLoop…\n")
    await loop.run_cycle()

    st = loop.state
    print(f"phase          : {st.phase}")
    print(f"focus_symbol   : {st.focus_symbol}")
    print(f"decisions      : {len(st.decisions)} agents voted")
    print(f"last_action    : {st.last_action}")
    c = st.consensus
    assert c is not None, "no consensus result produced"
    print(f"consensus      : {c.headline()}")
    print(f"  weighted     : {c.weighted_confidence:.1f}%")
    print(f"  tally        : {c.tally}")
    if c.trade:
        print(f"  trade        : {c.trade['contract_type']} {c.trade['symbol']} "
              f"stake={c.trade['stake']}")

    def check(name, cond, detail=""):
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
        assert cond, f"{name}: {detail}"

    print("\n== assertions ==")
    check("focus symbol selected", st.focus_symbol == "R_75", st.focus_symbol)
    check("≥18 agents voted", len(st.decisions) >= 18, f"{len(st.decisions)}")
    check("no spurious vetoes", not c.active_vetoes, str(c.active_vetoes))
    check("consensus approved", c.approved, c.headline())
    check("weighted ≥ 85%", c.weighted_confidence >= 85.0, f"{c.weighted_confidence:.1f}")
    check("trade synthesized", c.trade is not None and c.trade["stake"] > 0,
          str(c.trade))
    check("paper order fired", "FIRED" in st.last_action, st.last_action)
    opened = loop.execution.positions or loop.execution.closed
    check("position recorded", len(opened) >= 1, f"{len(opened)} position(s)")

    # Dashboard renders from state without raising.
    print("\n== dashboard render ==")
    from engine.dashboard import Dashboard
    dash = Dashboard(st)
    layout = dash._layout()
    check("dashboard layout builds", layout is not None)
    # Render to a string buffer to ensure no exceptions in any panel.
    from rich.console import Console
    import io
    buf = io.StringIO()
    Console(file=buf, width=120).print(layout)
    check("dashboard renders to text", len(buf.getvalue()) > 0,
          f"{len(buf.getvalue())} chars")

    print("\n✅ FULL-LOOP TEST PASSED")


def test_loop_offline():
    asyncio.run(_run())


if __name__ == "__main__":
    asyncio.run(_run())
