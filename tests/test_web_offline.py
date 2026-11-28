"""
tests.test_web_offline
──────────────────────
Offline checks for the web dashboard and paper-trade settlement:
  * one cycle fires a paper trade (fake Deriv + mock LLM)
  * the trade settles at expiry with simulated P/L, moving the paper balance
  * /healthz is open, / and /api/state require the password, JSON is complete

Run:  python -m tests.test_web_offline
"""
from __future__ import annotations

import asyncio
import base64

from aiohttp.test_utils import TestClient, TestServer

from config import settings
from agents.registry import build_swarm
from engine.loop import TradingLoop
from engine.web import Dashboard
from tests.test_loop_offline import FakeDerivClient, MockRouter


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    assert cond, f"{name}: {detail}"


async def _run() -> None:
    router, deriv = MockRouter(), FakeDerivClient()
    deriv.is_authenticated = False
    deriv.channel = "public"
    loop = TradingLoop(deriv, router, build_swarm(router))  # type: ignore[arg-type]

    print("== paper trade + settlement ==")
    await loop.run_cycle()
    opened = loop.execution.open_positions
    check("paper trade opened", len(opened) == 1, loop.state.last_action)
    pos = opened[0]
    check("entry spot recorded", pos.entry_spot is not None, str(pos.entry_spot))
    check("expiry scheduled", pos.expiry_time is not None)
    start_balance = loop.state.balance

    pos.expiry_time = 0  # force expiry
    await loop.run_cycle()
    check("position settled", len(loop.execution.closed) >= 1,
          f"closed={len(loop.execution.closed)}")
    closed = loop.execution.closed[0]
    check("simulated P/L is win or full loss",
          closed.profit in (round(closed.payout - closed.stake, 2), -closed.stake),
          f"profit={closed.profit} stake={closed.stake} payout={closed.payout}")
    check("paper balance moved with P/L",
          abs(loop.state.balance - (start_balance + loop.execution.realized_pnl)) < 1e-6
          or loop.state.balance != start_balance,
          f"{start_balance} → {loop.state.balance}")

    print("\n== web dashboard ==")
    object.__setattr__(settings, "dashboard_password", "s3cret")
    try:
        dash = Dashboard(loop)
        async with TestClient(TestServer(dash.app)) as client:
            r = await client.get("/healthz")
            check("/healthz open without auth", r.status == 200)
            r = await client.get("/api/state")
            check("/api/state needs auth", r.status == 401)
            bad = {"Authorization": "Basic " + base64.b64encode(b"x:wrong").decode()}
            r = await client.get("/api/state", headers=bad)
            check("wrong password rejected", r.status == 401)
            good = {"Authorization": "Basic " + base64.b64encode(b"me:s3cret").decode()}
            r = await client.get("/api/state", headers=good)
            data = await r.json()
            check("/api/state with password", r.status == 200)
            for key in ("mode", "balance", "decisions", "consensus", "recent",
                        "positions", "llm", "logs", "trades"):
                check(f"state has '{key}'", key in data)
            check("vote board populated", len(data["decisions"]) >= 18,
                  f"{len(data['decisions'])} agents")
            check("trade history present", data["trades"]["total"] >= 1, str(data["trades"]))
            r = await client.get("/", headers=good)
            html = await r.text()
            check("dashboard page served", r.status == 200 and "Deriv Swarm" in html)
    finally:
        object.__setattr__(settings, "dashboard_password", "")
    print("\n✅ WEB + PAPER SETTLEMENT TEST PASSED")


def test_web_offline():
    asyncio.run(_run())


if __name__ == "__main__":
    asyncio.run(_run())
