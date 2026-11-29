"""
tests.test_war_room_offline
───────────────────────────
Phase C offline: the full 40-agent War Room cycle (probe → huddles → policy
shortlist → floor debate → squad 9 → weighted vote → trade), paper settlement
on the real tick path, the evolution engine (vote grading, credibility, LLM
post-mortem, noise-guarded lessons) and the LIVE policy. No network, no keys.

Run:  python -m tests.test_war_room_offline
"""
from __future__ import annotations

import asyncio
import re
import tempfile
import time
from pathlib import Path

import numpy as np

from config import Provider, TradingMode, settings
from core.llm_router import LLMResult
from core.memory_db import MemoryDB
from agents.registry import build_full_swarm
from engine.evolution_engine import EvolutionEngine, validate_rule
from engine.execution import Position, simulate_on_path
from engine.loop import TradingLoop
from engine.war_room import WarRoom, _evidence
import engine.war_room as _wrm
_wrm.GRID_BUDGET = 100_000     # tests: price the whole matrix in one sweep
from tests.test_loop_offline import FakeDerivClient


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    assert cond, f"{name}: {detail}"


class Deriv(FakeDerivClient):
    """Fake Deriv with a house margin: every contract pays 0.95 / p (≈ −5% EV)."""

    def __init__(self, mispriced_even=False):
        super().__init__()
        self.mispriced_even = mispriced_even
        self.quoted = 0
        self._t0 = time.time()

    async def ticks_history(self, symbol, *, count=500, end="latest", start=None,
                            style="candles", granularity=60):
        if style == "candles" or start is None:
            return await super().ticks_history(symbol, count=count, end=end, start=start,
                                               style=style, granularity=granularity)
        rng = np.random.default_rng(int(start) % 1000)
        n = 40
        prices = [round(1000 + float(x), 2) for x in np.cumsum(rng.normal(0, 0.4, n))]
        return {"history": {"prices": prices, "times": [int(start) + 1 + i for i in range(n)]}}

    async def contracts_for(self, symbol, currency=None, product_type="basic"):
        return {"available": [{"contract_type": c} for c in (
            "CALL", "PUT", "HIGHER", "LOWER", "ONETOUCH", "NOTOUCH", "DIGITEVEN", "DIGITODD",
            "DIGITOVER", "DIGITUNDER", "DIGITMATCH", "DIGITDIFF", "MULTUP")]}

    async def quote_many(self, symbol, candidates, stake=1.0, concurrency=6):
        from agents.veterans import briefs  # noqa: F401
        out = []
        for c in candidates:
            self.quoted += 1
            ct, p = c["contract_type"], c["params"]
            b = p.get("barrier")
            prob = {"DIGITEVEN": .5, "DIGITODD": .5, "DIGITMATCH": .1, "DIGITDIFF": .9}.get(ct)
            if ct == "DIGITOVER":
                prob = (9 - int(b)) / 10
            elif ct == "DIGITUNDER":
                prob = int(b) / 10
            prob = prob or 0.5
            ratio = 2.10 if (self.mispriced_even and ct == "DIGITEVEN") else round(0.95 / prob, 3)
            if ct not in ("DIGITEVEN", "DIGITODD", "DIGITOVER", "DIGITUNDER", "DIGITMATCH",
                          "DIGITDIFF", "CALL", "PUT"):
                out.append({"ok": False, "error": "not offered"})
                continue
            out.append({"ok": True, "payout_ratio": ratio, "ask_price": 1.0, "payout": ratio})
        return out

    async def proposal(self, params, *, subscribe=False):
        stake = float(params.get("amount", 1.0))
        return {"id": "prop-xyz", "ask_price": stake, "payout": round(stake * 1.9, 2),
                "spot": 1000.0}


class Router:
    """Huddles in character, a floor debate that replies by handle, an autopsy."""

    def __init__(self, choice="C1", bad_rule=False):
        self.choice, self.bad_rule = choice, bad_rule
        self.calls = {"huddle": 0, "debate": 0, "autopsy": 0, "agent": 0}

    async def route_json_full(self, task, system, user, *, schema_hint=None,
                              temperature=0.2, max_tokens=1024):
        def res(data):
            return LLMResult(data=data, provider=Provider.GROQ, model="mock", latency_ms=1, attempts=1)
        if schema_hint and "members" in schema_hint:
            self.calls["huddle"] += 1
            ids = re.findall(r'"agent_id": "([a-z0-9_]+)"', user.split("Situation:")[0])
            return res({"members": [{"agent_id": a, "approval": True, "confidence": 75,
                                     "recommended_asset": "R_100", "recommended_contract": "DIGITEVEN",
                                     "parameters": {"duration": 1}, "reasoning": "EV −2.5% per brief, paper only",
                                     "quip": "I've seen RNGs with more personality.",
                                     "addressed_to": "#36 The Roaster"} for a in ids]})
        if schema_hint and "transcript" in schema_hint:
            self.calls["debate"] += 1
            return res({"transcript": [
                {"speaker": "#34 The Ledger", "agent_id": "intel_ev_arbitrageur", "to": "",
                 "text": "C1 is −2.5% EV — paper only, minimum stake, we're buying data."},
                {"speaker": "#36 The Roaster", "agent_id": "warroom_devils_advocate",
                 "to": "#34 The Ledger", "text": "Buying data at a 2.5% discount. Bold."}],
                "choice": self.choice, "rationale": "Cheapest lesson on the board.",
                "search_focus": [{"contract": "NOTOUCH", "duration": "5t", "why": "thinnest margin seen"}]})
        if schema_hint and "root_cause" in schema_hint:
            self.calls["autopsy"] += 1
            rule = {"action": "avoid", "rule_text": "Avoid this when entropy is high",
                    "condition": {"all": [["entropy_200", ">", 3.0], ["made_up_key", ">", 1]]},
                    "confidence": 0.8}
            return res({"steps": ["entry", "exit"], "root_cause": "a fair coin landed tails",
                        "verdict": "variance", "failed_assumptions": [],
                        "accountability": [{"agent_id": "intel_ev_arbitrageur",
                                            "statement": "I priced it right; it lost anyway."},
                                           {"agent_id": "not_an_agent", "statement": "x"}],
                        "rule": rule})
        self.calls["agent"] += 1
        return res({"approval": True, "confidence": 70, "recommended_asset": "R_100",
                    "recommended_contract": "DIGITEVEN", "reasoning": "ok"})

    def health_snapshot(self):
        return {}

    async def aclose(self):
        ...


async def make_room(tmp: Path, router, deriv):
    swarm = build_full_swarm(router)
    loop = TradingLoop(deriv, router, swarm=swarm, focus_override="R_100")
    mem = MemoryDB(database_url="", sqlite_path=tmp / "mem.db", rules_json_path=tmp / "rules.json")
    await mem.init()
    loop.war_room = WarRoom(swarm, deriv, router, memory=mem, intel=None)
    loop.evolution = EvolutionEngine(mem, deriv, router, war_room=loop.war_room)
    loop._paper_start = 1000.0
    return loop, mem


async def _run():
    saved = (settings.trading_mode, settings.war_room)
    object.__setattr__(settings, "war_room", True)
    tmp = Path(tempfile.mkdtemp())
    try:
        print("== evidence-adjusted probability ==")
        trades = [{"win": 1, "consensus": {"war_room": {"key": "CALL:5t", "p_model": 0.5}}}] * 30 + \
                 [{"win": 0, "consensus": {"war_room": {"key": "CALL:5t", "p_model": 0.5}}}] * 10
        n, exc, var = _evidence(trades)["CALL:5t"]
        check("40 trades, 30 wins at p=0.5 → excess +10, z = 3.16", n == 40 and exc == 10 and
              abs(exc / var ** .5 - 3.162) < 0.01)
        p_eff = 0.5 + exc / (n + 30)
        check("shrunk p_eff = 0.643 (not the raw 0.75)", abs(p_eff - 0.6429) < 1e-3, f"{p_eff:.4f}")

        print("\n== full parameter matrix + adaptive margin learning ==")
        from engine.param_search import ParamSearch
        ps = ParamSearch()
        offers = [{"contract_type": c, "min_contract_duration": "1t", "max_contract_duration": "1h"}
                  for c in ("CALL", "PUT", "HIGHER", "LOWER", "ONETOUCH", "NOTOUCH", "RANGE", "UPORDOWN")]
        g = ps.grid("R_75", 40000.0, 0.75, 2, offers, {o["contract_type"] for o in offers})
        durs = {f"{c['params']['duration']}{c['params']['duration_unit']}" for c in g if c["contract"] == "CALL"}
        check("every tick count 1–10 AND every window step (15s … 5m … 1h) is in the matrix",
              {f"{t}t" for t in range(1, 11)} <= durs and {"15s", "30s", "1m", "2m", "3m", "4m", "5m", "1h"} <= durs,
              f"{len(g)} setups; durations {sorted(durs)[:6]}…")
        ks = {c["k"] for c in g if c["contract"] == "ONETOUCH"}
        check("barriers searched from 0.25σ to 3σ", min(ks) == 0.25 and max(ks) == 3.0)
        # Deriv's margin: 10% everywhere except a thin 1% pocket on NOTOUCH 3–4 ticks.
        def margin(c):
            return 0.01 if c["contract"] == "NOTOUCH" and c["n_ticks"] in (3, 4) else 0.10
        seed = [c for c in g if c["contract"] in ("CALL", "NOTOUCH") and c["n_ticks"] in (1, 3, 8)][:40]
        for c in seed:
            ps.observe("R_75", c, 1.0 / (c["row"]["p_model"] + margin(c)))
        picks = ps.select("R_75", g, {c["key"] for c in seed}, 12)
        thin = sum(1 for c in picks if c["contract"] == "NOTOUCH" and c["n_ticks"] in (2, 3, 4, 5))
        check("adaptive search sends quotes toward the thin-margin pocket it learned",
              thin >= 8, f"{thin}/12 picks near NOTOUCH 3–4 ticks")

        print("\n== paper settlement on the real tick path ==")
        now = time.time()
        times = [int(now) + i for i in range(1, 8)]
        def pos(ct, **o):
            return Position(contract_id="x", symbol="R_100", contract_type=ct, stake=1.0,
                            buy_price=1.0, entry_time=now, payout=1.9, overrides=o)
        px = [100.00, 100.20, 100.40, 100.10, 100.55, 100.30, 100.31]
        r = simulate_on_path(pos("HIGHER", duration=5, duration_unit="t", barrier="+0.40"), times, px, 2)
        check("HIGHER +0.40: exit 100.30 < barrier 100.40 → loss (old model said win)", r[0] == -1.0, str(r))
        r = simulate_on_path(pos("ONETOUCH", duration=5, duration_unit="t", barrier="+0.50"), times, px, 2)
        check("ONETOUCH +0.50 touched at 100.55 → win", round(r[0], 2) == 0.9, str(r))
        r = simulate_on_path(pos("RANGE", duration=5, duration_unit="t", barrier="+0.50", barrier2="-0.50"), times, px, 2)
        check("RANGE ±0.50 broken by 100.55 → loss", r[0] == -1.0, str(r))
        r = simulate_on_path(pos("DIGITEVEN", duration=5, duration_unit="t"), times, px, 2)
        check("DIGITEVEN on exit 100.30 (digit 0) → win", round(r[0], 2) == 0.9, str(r))
        check("incomplete path → wait", simulate_on_path(pos("CALL", duration=10, duration_unit="t"),
                                                         times, px, 2) is None)

        print("\n== lessons are noise-guarded ==")
        rule = validate_rule({"action": "avoid", "rule_text": "Avoid DIGITEVEN when entropy high",
                              "condition": {"all": [["entropy_200", ">", 3.0], ["bogus", ">", 1]]}},
                             {"entropy_200": 3.3}, {"symbol": "R_100", "contract_type": "DIGITEVEN"},
                             {"prior_trades": 2, "excess_loss_z": 0.4})
        check("'avoid' from one loss is downgraded to an unconfirmed note",
              rule["action"] == "note" and rule["confidence"] <= 0.25, rule["rule_text"])
        check("condition keeps only keys recorded at entry",
              rule["condition"] == {"all": [["entropy_200", ">", 3.0]]})
        rule = validate_rule({"action": "avoid", "rule_text": "Avoid DIGITEVEN when entropy high"},
                             {}, {"symbol": "R_100", "contract_type": "DIGITEVEN"},
                             {"prior_trades": 25, "excess_loss_z": 2.1})
        check("'avoid' with statistical support (25 trades, z=2.1) is kept", rule["action"] == "avoid")

        print("\n== full paper War Room cycle ==")
        object.__setattr__(settings, "trading_mode", TradingMode.PAPER)
        router, deriv = Router(), Deriv()
        loop, mem = await make_room(tmp, router, deriv)
        await loop.run_cycle()
        wr = loop.war_room.last
        check("payout probe priced the candidate book", wr["priced"] >= 12, f"{wr['priced']}/{wr['probed']}")
        check("shortlist = exploration candidates (fair −5% book, no history)",
              wr["shortlist"] and all(c["exploration"] for c in wr["shortlist"]),
              ", ".join(f"{c['id']} {c['contract']} {c['ev_eff']:+.3f}" for c in wr["shortlist"]))
        check("one huddle per veteran squad (4 calls for 20 veterans)", router.calls["huddle"] == 4,
              str(router.calls))
        check("floor debate ran once, agents reply by handle",
              router.calls["debate"] == 1 and wr["debate"]["transcript"][1]["to"] == "#34 The Ledger")
        check("the room's pick is the final proposal", wr["final"] and wr["final"]["id"] == "C1",
              str((wr["final"] or {}).get("contract")))
        dec = {d.agent_id: d for d in loop.state.decisions}
        check("Fallacy Guard allows a PAPER exploration trade", dec["warroom_fallacy_guard"].approval,
              dec["warroom_fallacy_guard"].reasoning[:90])
        check("risk agent stakes the minimum for exploration",
              dec["risk_position_sizing"].extra.get("stake") == round(settings.risk.min_stake, 2),
              dec["risk_position_sizing"].reasoning[:80])
        check("weighted floor vote computed", "vote" in wr and wr["vote"]["voters"] >= 20,
              f"{wr.get('vote', {}).get('weighted_pct')}% from {wr.get('vote', {}).get('voters')}")
        c = loop.state.consensus
        check("trade approved & fired", c.approved and loop.execution.open_positions, c.headline())
        pos_ = loop.execution.open_positions[0]
        check("trade recorded in memory with all votes", pos_.memory_id is not None)
        t = await mem.get_trade(pos_.memory_id)
        check("…35 votes (40 − 4 scanners on a pinned market − sniper) + debate stored", len(t["votes"]) >= 35 and t["debate"],
              f"{len(t['votes'])} votes")

        print("\n== close → evolution ==")
        pos_.entry_time -= 100
        pos_.expiry_time = time.time() - 1
        await loop._settle_paper_positions(None)
        await loop.evolution.drain()
        t = await mem.get_trade(pos_.memory_id)
        check("trade closed and graded", t["win"] is not None and all(
            v["correct"] is not None for v in t["votes"] if not v["abstained"]), f"profit {t['profit']}")
        cred = await mem.credibility()
        moved = [a for a, r in cred.items() if abs(float(r["weight"]) - 1.0) > 1e-9]
        check("credibility moved for the voters", len(moved) >= 20, f"{len(moved)} agents updated")
        a = t["autopsy"] or {}
        if t["win"]:
            check("win → deterministic reconstruction, no LLM call",
                  a.get("verdict") == "win" and router.calls["autopsy"] == 0, a.get("summary", ""))
        else:
            check("loss → LLM post-mortem", router.calls["autopsy"] == 1 and a.get("root_cause"))
            check("accountability only from real voters",
                  all(x["agent_id"] != "not_an_agent" for x in a.get("accountability", [])))
            check("one-loss 'avoid' saved only as an unconfirmed note",
                  (a.get("rule_saved") or {}).get("action") == "note", str(a.get("rule_saved")))
        snap = loop.evolution.snapshot()
        check("dashboard sees the post-mortem", snap["autopsies"] and snap["autopsies"][0]["trade_id"] == t["id"])

        print("\n== the next cycle learns from that trade ==")
        await loop.run_cycle()
        board = loop.war_room.boards.get("R_100") or []
        traded = next((x for x in board if x["key"] == t["consensus"]["war_room"]["key"]), None)
        check("evidence n=1 on the traded contract", traded and traded["evidence_n"] == 1,
              str(traded and {k: traded[k] for k in ("key", "p_model", "p_eff", "evidence_n")}))

        print("\n== LIVE policy ==")
        object.__setattr__(settings, "trading_mode", TradingMode.LIVE)
        loopx, _ = await make_room(Path(tempfile.mkdtemp()), Router(), Deriv())
        loopx.deriv.is_authenticated = True
        await loopx.run_cycle()
        px = loopx.execution.open_positions
        check("LIVE + exploration on: the room takes the best learning trade at minimum stake",
              len(px) == 1 and px[0].stake == round(settings.risk.min_stake, 2),
              f"{[(p.contract_type, p.stake) for p in px]} — {loopx.state.last_action[:80]}")
        band_saved = settings.exploration_band_pct
        object.__setattr__(settings, "exploration_band_pct", 0.0)
        loop2, _ = await make_room(Path(tempfile.mkdtemp()), Router(), Deriv())
        loop2.deriv.is_authenticated = True
        await loop2.run_cycle()
        object.__setattr__(settings, "exploration_band_pct", band_saved)
        sw2 = loop2.war_room.sweep_state
        check("LIVE + exploration OFF + fair book → no signal, no trade",
              not any(r.get("signal") for r in sw2["rows"]) and not loop2.execution.open_positions,
              loop2.state.last_action[:120])
        rev = next(iter(loop2.war_room.sessions.values()), {})
        check("…but the agents still convene in REVIEW mode and discuss it",
              rev.get("debate", {}).get("transcript") and not rev.get("final"),
              (rev.get("debate") or {}).get("rationale", "")[:100])
        check("…and steer the matrix search (floor's search_focus applied)",
              any(f[0] == "NOTOUCH" and f[1] == "5t" for f in loop2.war_room.search.focus),
              str(loop2.war_room.search.focus))
        loop3, _ = await make_room(Path(tempfile.mkdtemp()), Router(), Deriv(mispriced_even=True))
        ctx = _ctx_for(loop3)
        await loop3._load_market_data(ctx, "R_100")
        await loop3.war_room.prepare(ctx)
        short, _ = loop3.war_room.shortlist(ctx)
        check("LIVE + digit payout mispricing (EVEN at 2.10x) → proven without history",
              short and short[0]["contract"] == "DIGITEVEN" and short[0]["proven"],
              str(short[:1]))

        print("\n== debate fallback ==")
        object.__setattr__(settings, "trading_mode", TradingMode.PAPER)
        loop4, _ = await make_room(Path(tempfile.mkdtemp()), Router(choice="C9"), Deriv())
        await loop4.run_cycle()
        d4 = loop4.war_room.last["debate"]
        check("invalid floor choice → deterministic chair picks the top candidate",
              d4["source"] == "fallback" and loop4.war_room.last["final"]["id"] == "C1", d4.get("error", ""))
    finally:
        object.__setattr__(settings, "trading_mode", saved[0])
        object.__setattr__(settings, "war_room", saved[1])
    print("\n== all-market sweep → parallel War Rooms ==")
    await _multi_market(tmp)
    print("\n== your contract selection is absolute ==")
    await _selection(tmp)
    print("\n✅ WAR ROOM TEST PASSED")


class MultiDeriv(Deriv):
    """Six open markets; Deriv misprices DIGITEVEN on two of them (2.10x)."""
    EDGE = {"R_50", "1HZ100V"}

    async def active_symbols(self, product_type="brief"):
        return [{"symbol": s, "display_name": s, "market": m, "exchange_is_open": 1, "pip": 0.01}
                for s, m in (("R_10", "synthetic_index"), ("R_25", "synthetic_index"),
                             ("R_50", "synthetic_index"), ("R_75", "synthetic_index"),
                             ("1HZ100V", "synthetic_index"), ("cryBTCUSD", "cryptocurrency"))]

    async def contracts_for(self, symbol, currency=None, product_type="basic"):
        if symbol.startswith("cry"):
            return {"available": [{"contract_type": "MULTUP"}, {"contract_type": "MULTDOWN"}]}
        return await super().contracts_for(symbol)

    async def proposal(self, params, *, subscribe=False):
        sym = params.get("underlying_symbol") or params.get("symbol")
        if params.get("contract_type") == "DIGITEVEN" and sym in self.EDGE:
            stake = float(params.get("amount", 1.0))
            return {"id": "prop-edge", "ask_price": stake, "payout": round(stake * 2.10, 2),
                    "spot": 1000.0}
        return await super().proposal(params)

    async def quote_many(self, symbol, candidates, stake=1.0, concurrency=6):
        self.mispriced_even = symbol in self.EDGE
        return await super().quote_many(symbol, candidates, stake, concurrency)


async def _multi_market(tmp):
    saved = settings.trading_mode
    object.__setattr__(settings, "trading_mode", TradingMode.PAPER)
    try:
        router, deriv = Router(), MultiDeriv()
        swarm = build_full_swarm(router)
        loop = TradingLoop(deriv, router, swarm=swarm)            # no pinned market
        mem = MemoryDB(database_url="", sqlite_path=tmp / "m2.db", rules_json_path=tmp / "r2.json")
        await mem.init()
        loop.war_room = WarRoom(swarm, deriv, router, memory=mem, intel=None)
        loop.evolution = EvolutionEngine(mem, deriv, router, war_room=loop.war_room)
        loop._paper_start = 1000.0
        await loop.run_cycle()
        sw = loop.war_room.sweep_state
        rows = {r["symbol"]: r for r in sw["rows"]}
        check("all 6 open markets swept in one pass", sw["markets_open"] == 6 and len(rows) == 6,
              f"{sw['markets_priced']} priced, {sw['quotes']} quotes")
        check("crypto (multipliers only) skipped honestly", "no Digits/Options" in rows["cryBTCUSD"].get("skipped", ""))
        edge = sorted(s for s, r in rows.items() if r.get("signal") == "edge")
        check("edge signals found exactly where Deriv misprices", edge == ["1HZ100V", "R_50"], str(edge))
        check("scanner LLMs not needed (sweep is pure maths)",
              not any(d.squad == 1 for d in loop.state.decisions))
        check("a War Room ran for EACH signalling market, in parallel",
              set(loop.war_room.sessions) == {"1HZ100V", "R_50"} and router.calls["debate"] == 2,
              str(router.calls))
        opened = sorted(p.symbol for p in loop.execution.open_positions)
        check("trades fired on both signalling markets", opened == ["1HZ100V", "R_50"],
              f"{opened} — {loop.state.last_action[:160]}")
        check("…proven edge sized by Kelly, not the exploration minimum",
              all(p.stake > settings.risk.min_stake for p in loop.execution.open_positions),
              str([p.stake for p in loop.execution.open_positions]))
    finally:
        object.__setattr__(settings, "trading_mode", saved)


async def _selection(tmp):
    from core.contracts import is_allowed, parse_selection
    saved = (settings.trading_mode, settings.allowed_contracts)
    object.__setattr__(settings, "trading_mode", TradingMode.PAPER)
    try:
        check("selection parser validates & normalises", parse_selection("put, call") == ["CALL", "PUT"])
        try:
            parse_selection("CALL,BANANA")
            bad = False
        except ValueError:
            bad = True
        check("unknown contract rejected", bad)
        object.__setattr__(settings, "allowed_contracts", "CALL,PUT")
        check("is_allowed honours the selection", is_allowed("CALL") and not is_allowed("DIGITEVEN"))
        # Deriv misprices DIGITEVEN everywhere — but the owner only allows CALL/PUT.
        router, deriv = Router(), MultiDeriv()
        swarm = build_full_swarm(router)
        loop = TradingLoop(deriv, router, swarm=swarm)
        mem = MemoryDB(database_url="", sqlite_path=tmp / "m3.db", rules_json_path=tmp / "r3.json")
        await mem.init()
        loop.war_room = WarRoom(swarm, deriv, router, memory=mem, intel=None)
        loop._paper_start = 1000.0
        await loop.run_cycle()
        rows = [r for r in loop.war_room.sweep_state["rows"] if not r.get("skipped")]
        bests = {(r.get("best") or {}).get("contract") for r in rows} - {None}
        check("sweep prices ONLY the selected contracts (ignores the DIGITEVEN edge)",
              bests <= {"CALL", "PUT"}, str(bests))
        check("no digit trade despite the mispricing",
              not any(p.contract_type.startswith("DIGIT") for p in loop.execution.open_positions))
        pos = await loop.execution.execute({"symbol": "R_50", "contract_type": "DIGITEVEN",
                                            "stake": 1.0, "overrides": {"duration": 1, "duration_unit": "t"}})
        check("execution layer refuses a non-selected contract (no bypass)", pos is None)
        object.__setattr__(settings, "allowed_contracts", "")
        check("empty selection = all contracts", is_allowed("DIGITEVEN") and is_allowed("MULTUP"))
    finally:
        object.__setattr__(settings, "trading_mode", saved[0])
        object.__setattr__(settings, "allowed_contracts", saved[1])


def _ctx_for(loop):
    from agents.schemas import MarketContext
    ctx = MarketContext(timestamp=time.time(), focus_symbol="R_100", currency="USD",
                        account_balance=1000.0)
    ctx.active_symbols = [{"symbol": "R_100", "pip": 0.01, "exchange_is_open": 1}]
    return ctx


def test_war_room_offline():
    asyncio.run(_run())


if __name__ == "__main__":
    asyncio.run(_run())
