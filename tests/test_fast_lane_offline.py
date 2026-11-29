"""
tests.test_fast_lane_offline
────────────────────────────
The fast lane: live price streams → instant EV re-check → guardrails → order,
with the signal→order latency measured; and the live event stream (SSE) the
dashboard reads. No network, no keys.

Run:  python -m tests.test_fast_lane_offline
"""
from __future__ import annotations

import asyncio
import json
import time

from config import TradingMode, settings
from agents.registry import build_full_swarm
from engine.events import bus
from engine.fast_lane import FastLane
from engine.loop import TradingLoop
from tests.test_loop_offline import FakeDerivClient
from tests.test_war_room_offline import Router


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    assert cond, f"{name}: {detail}"


class Stream:
    def __init__(self):
        self.q: asyncio.Queue = asyncio.Queue()

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self.q.get()

    async def unsubscribe(self):
        pass


class StreamDeriv(FakeDerivClient):
    """Hands out one live price stream per subscribed contract."""

    def __init__(self):
        super().__init__()
        self.streams = {}
        self.subscribes = 0

    async def proposal(self, params, *, subscribe=False):
        if subscribe:
            self.subscribes += 1
            key = (params.get("underlying_symbol") or params.get("symbol"), params["contract_type"])
            st = self.streams[key] = Stream()
            return st
        stake = float(params.get("amount", 1.0))
        ratio = 2.10 if params.get("contract_type") == "DIGITEVEN" else 1.9
        return {"id": "p1", "ask_price": stake, "payout": round(stake * ratio, 2), "spot": 1000.0}

    async def push(self, sym, ct, ratio):
        if (sym, ct) in self.streams:          # a setup never streamed gets no prices
            await self.streams[(sym, ct)].q.put({"proposal": {"ask_price": 1.0, "payout": ratio, "id": "x"}})


def cand(contract, key, p, ev, **kw):
    return {"key": key, "contract": contract, "params": kw.pop("params", {"duration": 1, "duration_unit": "t"}),
            "family": "digits", "payout_ratio": 1.95, "p_model": p, "p_eff": p, "ev_model": ev,
            "ev_eff": ev, "evidence_n": 0, "evidence_z": 0.0, "proven": False, "mispriced": False,
            "pip": 2, **kw}


async def settle():
    for _ in range(5):
        await asyncio.sleep(0.02)


async def _run():
    saved = (settings.trading_mode, settings.allowed_contracts, settings.exploration_per_hour)
    object.__setattr__(settings, "trading_mode", TradingMode.PAPER)
    object.__setattr__(settings, "exploration_per_hour", 0)     # edge-only first
    try:
        print("== event bus ==")
        n0 = bus.seq
        q = bus.subscribe()
        bus.emit("signal", "test signal", symbol="R_50")
        check("events are numbered, buffered and pushed to subscribers",
              bus.seq == n0 + 1 and q.get_nowait()["text"] == "test signal"
              and bus.since(n0)[0]["kind"] == "signal")
        bus.unsubscribe(q)

        print("\n== fast lane ==")
        deriv = StreamDeriv()
        loop = TradingLoop(deriv, Router(), swarm=build_full_swarm(Router()))
        loop.state.balance, loop.state.running = 1000.0, True
        fl = FastLane(loop)
        fl.update_watchlist({"R_50": [cand("DIGITEVEN", "DIGITEVEN", 0.5, -0.025),
                                      cand("DIGITODD", "DIGITODD", 0.5, -0.025)],
                             "R_75": [cand("DIGITOVER", "DIGITOVER:4", 0.5, -0.03,
                                      params={"duration": 1, "duration_unit": "t", "barrier": 4})]})
        await settle()
        check("watchlist streams the most promising contracts across markets",
              len(fl.watch) == 3 and len(deriv.streams) == 3, str(list(fl.watch)))
        await deriv.push("R_50", "DIGITEVEN", 1.95)
        await settle()
        check("fair price 1.95x → EV −2.5% → no signal, no order",
              fl.stats["signals"] == 0 and not loop.execution.open_positions)
        t = time.perf_counter()
        await deriv.push("R_50", "DIGITEVEN", 2.10)
        await settle()
        check("price jumps to 2.10x → EV +5% → SIGNAL and ORDER",
              fl.stats["fires"] == 1 and loop.execution.open_positions, str(fl.stats))
        check("signal→order latency measured in milliseconds",
              fl.stats["last_fire_ms"] is not None and fl.stats["last_fire_ms"] < 500,
              f"{fl.stats['last_fire_ms']} ms")
        pos = loop.execution.open_positions[0]
        check("Kelly-sized within your risk caps (≤1% of balance)",
              settings.risk.min_stake <= pos.stake <= 10.0, f"stake {pos.stake}")
        await deriv.push("R_50", "DIGITEVEN", 2.12)
        await settle()
        check("no machine-gunning: same market+contract blocked (already holding / cooldown)",
              fl.stats["fires"] == 1 and fl.stats["blocked"] >= 1)

        object.__setattr__(settings, "allowed_contracts", "DIGITEVEN")
        await deriv.push("R_50", "DIGITODD", 2.10)
        await settle()
        check("your contract selection blocks DIGITODD instantly", fl.stats["fires"] == 1,
              bus.since(bus.seq - 3)[-1]["text"][:100])
        object.__setattr__(settings, "allowed_contracts", "")

        await deriv.push("R_75", "DIGITOVER", 2.20)
        await settle()
        check("no War Room standing vetoes any more — R_75 DIGITOVER fires", fl.stats["fires"] == 2)

        object.__setattr__(settings, "trading_mode", TradingMode.LIVE)
        deriv.is_authenticated = True
        await deriv.push("R_50", "DIGITODD", 2.02)
        await settle()
        check("LIVE: a positive-EV signal fires without the old 20-trade evidence rule",
              fl.stats["fires"] == 3, bus.since(bus.seq - 2)[-1]["text"][:120])
        deriv.is_authenticated = False
        object.__setattr__(settings, "trading_mode", TradingMode.PAPER)

        print("\n== Deriv refuses a stream (rate limit) ==")
        before = deriv.subscribes
        await deriv.streams[("R_75", "DIGITOVER")].q.put(
            {"error": {"code": "RateLimit", "message": "You have reached the rate limit for proposal."}})
        await asyncio.sleep(0.6)
        check("refused stream backs off (no instant retry storm)", deriv.subscribes - before == 0,
              f"{deriv.subscribes - before} re-subscribes in 0.6 s")
        check("one plain-English notice in the feed, orders unaffected",
              any("rate limit" in e["text"] and "orders unaffected" in e["text"] for e in bus.since(bus.seq - 5)))

        print("\n== stream slots go only to tradeable setups ==")
        fl2 = FastLane(loop)
        fl2.update_watchlist({"CRASH600": [cand("PUT", "PUT:5m", 0.5, 0.35, family="options", model_ok=False,
                                                params={"duration": 5, "duration_unit": "m"})],
                              "R_10": [cand("DIGITEVEN", "DIGITEVEN", 0.5, -0.025)]})
        check("untrusted CRASH600 '+35%' gets no stream slot; R_10 does",
              list(fl2.watch) == [("R_10", "DIGITEVEN")], str(list(fl2.watch)))
        await fl2.stop()

        print("\n== model validity ==")
        rd = cand("NOTOUCH", "NOTOUCH:5t", 0.768, 0.011, family="options", model_ok=False,
                  params={"duration": 5, "duration_unit": "t", "barrier": "+1.0"})
        k_rd = ("RDBULL", "NOTOUCH:5t")
        fl.watch[k_rd] = {**rd, "symbol": "RDBULL"}          # e.g. kept from an older board
        fl._tasks[k_rd] = asyncio.create_task(fl._watch(k_rd))
        await settle()
        f0 = fl.stats["fires"]
        await deriv.push("RDBULL", "NOTOUCH", 1.47)
        await settle()
        check("RDBULL (drift index) +1.1% 'edge' is NOT traded — model doesn't fit, no evidence",
              fl.stats["fires"] == f0 and any("doesn't fit" in e["text"] for e in bus.since(bus.seq - 3)))
        n_before = bus.counts.get("gate", 0)
        for _ in range(5):
            await deriv.push("RDBULL", "NOTOUCH", 1.47)
        await settle()
        check("repeated identical blocks are not spammed to the feed",
              bus.counts.get("gate", 0) == n_before, f"{bus.counts.get('gate', 0) - n_before} new gate lines")

        snap = fl.snapshot()
        check("dashboard speed stats; untrusted-model prices never shown as 'closest to profit'",
              snap["checks_per_min"] >= 5 and snap["fires"] == 3
              and all(n["symbol"] != "RDBULL" for n in snap["nearest"]),
              json.dumps({k: snap[k] for k in ("checks_per_min", "signals", "fires", "blocked")}))
        await fl.stop()

        print("\n== live stream endpoint (SSE) ==")
        from aiohttp.test_utils import TestClient, TestServer
        from engine.web import Dashboard
        object.__setattr__(settings, "dashboard_password", "")
        dash = Dashboard(loop)
        async with TestClient(TestServer(dash.app)) as client:
            r = await client.get("/api/events?after=0")
            evs = (await r.json())["events"]
            check("/api/events returns the reasoning trail", any(e["kind"] == "fire" for e in evs),
                  f"{len(evs)} events")
            r = await client.get("/api/stream?after=0")
            check("/api/stream is a Server-Sent Events stream",
                  r.headers.get("Content-Type", "").startswith("text/event-stream"))
            chunk = await asyncio.wait_for(r.content.readuntil(b"\n\n"), 5)
            check("…that replays recent events immediately", b"data: " in chunk, chunk[:80].decode())
            r.close()
            r = await client.get("/api/state")
            st = await r.json()
            check("state carries fast-lane stats", st.get("fast_lane") is None or "checks_per_min" in st["fast_lane"])
            html = await (await client.get("/")).text()
            check("Overview has the Live panel", "liveCard" in html and "EventSource" in html)
    finally:
        object.__setattr__(settings, "trading_mode", saved[0])
        object.__setattr__(settings, "allowed_contracts", saved[1])
        object.__setattr__(settings, "exploration_per_hour", saved[2])
    await _exploration()
    await _settlement()
    print("\n✅ FAST LANE TEST PASSED")


async def _settlement():
    print("\n== live trade results always come back ==")
    from core.deriv_client import _cid
    from engine.execution import ExecutionManager, Position
    check("contract ids sent to Deriv as integers (fixes 'Input validation failed')",
          _cid("22183598259") == 22183598259 and isinstance(_cid("22183598259"), int))

    class D:
        calls = 0

        async def subscribe_open_contract(self, cid):
            raise RuntimeError("Input validation failed: contract_id")

        async def open_contract(self, cid):
            D.calls += 1
            if D.calls < 2:
                return {"is_sold": 0, "profit": 0.02}
            return {"is_sold": 1, "profit": 0.02, "exit_tick": 1234.56}

    em = ExecutionManager(D(), sniper=None)
    closed = []

    async def on_close(p):
        closed.append(p)
    em.on_close = on_close
    pos = Position(contract_id="22183598259", symbol="JD10", contract_type="DIGITDIFF", stake=0.35,
                   buy_price=0.35, entry_time=time.time(), expiry_time=time.time())
    em.positions[pos.contract_id] = pos
    await asyncio.wait_for(em._monitor(pos), 15)
    check("status stream fails → backup polling still settles the trade",
          pos.status == "closed" and closed and pos.profit == 0.02 and pos.exit_spot == 1234.56,
          f"status {pos.status}, profit {pos.profit}, {D.calls} polls")
    check("…and it moves to 'Bot trades'", em.closed and em.closed[0] is pos)


async def _exploration():
    print("\n== exploration in LIVE (owner-authorised) ==")
    saved = (settings.trading_mode, settings.exploration_per_hour, settings.exploration_band_pct)
    object.__setattr__(settings, "trading_mode", TradingMode.LIVE)
    object.__setattr__(settings, "exploration_per_hour", 2)
    object.__setattr__(settings, "exploration_band_pct", 10.0)
    try:
        deriv = StreamDeriv()
        deriv.is_authenticated = True
        loop = TradingLoop(deriv, Router(), swarm=build_full_swarm(Router()))
        loop.state.balance, loop.state.running = 1000.0, True
        fl = FastLane(loop)
        fl.update_watchlist({"R_50": [cand("DIGITEVEN", "DIGITEVEN", 0.5, -0.025),
                                      cand("DIGITODD", "DIGITODD", 0.5, -0.03)],
                             "CRASH600": [cand("PUT", "PUT:5m", 0.5, 0.35, family="options", model_ok=False,
                                               params={"duration": 5, "duration_unit": "m"})]})
        await settle()
        await deriv.push("CRASH600", "PUT", 2.7)
        await deriv.push("R_50", "DIGITODD", 1.94)
        await deriv.push("R_50", "DIGITEVEN", 1.95)
        await settle()
        await fl.explore_tick()
        await settle()
        pos = loop.execution.open_positions
        check("LIVE exploration fires on the setup closest to break-even (DIGITEVEN −2.5%)",
              len(pos) == 1 and pos[0].contract_type == "DIGITEVEN" and pos[0].symbol == "R_50",
              str([(p.symbol, p.contract_type) for p in pos]))
        check("…at the minimum stake", pos and pos[0].stake == round(settings.risk.min_stake, 2),
              str(pos and pos[0].stake))
        check("never explores an index where the maths doesn't fit (CRASH600 '+35%')",
              not any(p.symbol == "CRASH600" for p in pos))
        for _ in range(5):
            fl._explore_next = 0            # skip spacing to test the hourly cap
            fl._cooldown.clear()
            for p in list(loop.execution.open_positions):
                loop.execution.positions.pop(p.contract_id, None)
            await fl.explore_tick()
            await settle()
        check("hourly cap respected (2 per hour)", fl.stats["fires"] == 2, f"{fl.stats['fires']} fires")
        await fl.stop()
    finally:
        object.__setattr__(settings, "trading_mode", saved[0])
        object.__setattr__(settings, "exploration_per_hour", saved[1])
        object.__setattr__(settings, "exploration_band_pct", saved[2])


def test_fast_lane_offline():
    asyncio.run(_run())


if __name__ == "__main__":
    asyncio.run(_run())
