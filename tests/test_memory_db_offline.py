"""
tests.test_memory_db_offline — trade memory on SQLite (same SQL runs on Postgres).

Run:  python -m tests.test_memory_db_offline
"""
from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

from core.memory_db import CRED_MAX, CRED_MIN, MemoryDB


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    assert cond, f"{name}: {detail}"


async def _run():
    d = Path(tempfile.mkdtemp())
    db = MemoryDB(database_url="", sqlite_path=d / "m.db", rules_json_path=d / "evolution_rules.json")
    await db.init()
    agents = [f"agent_{i:02d}" for i in range(1, 41)]
    await db.ensure_agents(agents)
    cred = await db.credibility()
    check("40 agents start at weight 1.0", len(cred) == 40 and all(c["weight"] == 1.0 for c in cred.values()))

    print("== trades & votes ==")
    digits = [3, 0, 7, 0, 1] * 10
    tid = await db.record_trade_open(
        symbol="R_100", contract_type="digitover", mode="paper", stake=1.0, payout=1.95,
        params={"barrier": 2, "duration": 1, "duration_unit": "t"}, entry_spot=1250.40,
        consensus={"weighted": 88.0, "threshold": 65}, indicators={"entropy_200": 3.30, "chi2_p": 0.4},
        digits=digits, ticks={"entry": [1250.38, 1250.40]},
        debate=[{"agent": "agent_40", "text": "Floor's open."}], opened_at=1_800_000_000.0)
    t = await db.get_trade(tid)
    check("trade stored with JSON fields round-tripped",
          t["params"]["barrier"] == 2 and t["digits"][:3] == [3, 0, 7] and t["contract_type"] == "DIGITOVER")
    check("entry spot keeps full precision", t["entry_spot"] == 1250.40)
    check("hour/weekday captured for the Chronomancer", t["hour_utc"] is not None and t["weekday_utc"] is not None)
    await db.record_votes(tid, [
        {"agent_id": "agent_21", "approval": True, "confidence": 90, "recommended_contract": "DIGITOVER"},
        {"agent_id": "agent_36", "approval": False, "confidence": 80, "reasoning": "entropy is flat"},
        {"agent_id": "agent_24", "approval": True, "confidence": 60},
        {"agent_id": "agent_31", "approval": False, "confidence": 0, "error": "LLM unavailable"},
    ])
    await db.record_trade_close(tid, profit=-1.0, sell_price=0.0, exit_spot=1250.41,
                                ticks={"entry": [1250.40], "during": [1250.41]})
    t = await db.get_trade(tid)
    graded = {v["agent_id"]: v["correct"] for v in t["votes"]}
    check("loss graded: approvers wrong, the dissenter right, abstainer ungraded",
          graded == {"agent_21": False, "agent_36": True, "agent_24": False, "agent_31": None}, str(graded))

    print("\n== credibility ==")
    new = await db.update_credibility_for_trade(tid, pnl_ratio=-1.0)
    check("confident wrong call loses the most", new["agent_21"] < new["agent_24"] < 1.0, str(new))
    check("the devil's advocate gains", new["agent_36"] > 1.0)
    # repeated wrong calls are bounded
    for _ in range(80):
        x = await db.record_trade_open(symbol="R_100", contract_type="CALL", mode="paper", stake=1)
        await db.record_votes(x, [{"agent_id": "agent_21", "approval": True, "confidence": 100},
                                  {"agent_id": "agent_36", "approval": False, "confidence": 100}])
        await db.record_trade_close(x, profit=-1.0)
        await db.update_credibility_for_trade(x)
    c = await db.credibility()
    check("weights stay within 0.1–2.5",
          c["agent_21"]["weight"] == CRED_MIN and c["agent_36"]["weight"] == CRED_MAX,
          f"{c['agent_21']['weight']}, {c['agent_36']['weight']}")
    sc = await db.agent_scorecard("agent_36")
    check("agent scorecard (self-awareness)", sc["recent_accuracy"] == 1.0 and sc["correct_calls"] >= 81, str(sc))

    print("\n== history queries (Agent 32 / 35) ==")
    for i, (ent, profit) in enumerate([(3.30, -1), (3.28, -1), (3.31, 0.95), (3.10, 0.95), (3.29, -1)]):
        x = await db.record_trade_open(symbol="R_100", contract_type="DIGITOVER", mode="paper", stake=1,
                                       params={"barrier": 2}, indicators={"entropy_200": ent},
                                       opened_at=1_800_000_000.0 + 3600 * i)
        await db.record_trade_close(x, profit=profit)
    sim = await db.similar_trades(symbol="R_100", contract_type="DIGITOVER", barrier=2,
                                  conditions={"entropy_200": (">", 3.25)})
    check("'DIGITOVER 2 on R_100 when entropy > 3.25' → 5 trades, 4 losses",
          sim["trades"] == 5 and sim["losses"] == 4, json.dumps({k: sim[k] for k in ('trades', 'wins', 'losses', 'pnl')}))
    perf = await db.performance(group_by="contract_type")
    check("performance by contract", perf["CALL"]["trades"] == 80 and perf["CALL"]["win_rate"] == 0.0)
    hours = await db.performance(group_by="hour_utc", symbol="R_100")
    check("performance by UTC hour (Chronomancer)", len(hours) >= 2, str(list(hours)[:5]))

    print("\n== evolution rules ==")
    rid = await db.add_rule(rule_text="Avoid DIGITOVER 2 on R_100 when 200-tick entropy > 3.25",
                            action="avoid", symbol="R_100", contract_type="DIGITOVER",
                            condition={"all": [["entropy_200", ">", 3.25]]}, source_trade_id=tid,
                            author_agent="agent_39", confidence=0.6)
    again = await db.add_rule(rule_text="Avoid DIGITOVER 2 on R_100 when 200-tick entropy > 3.25",
                              action="avoid", symbol="R_100", contract_type="DIGITOVER")
    rules = await db.rules_for("R_100", "DIGITOVER")
    check("duplicate lesson strengthens instead of duplicating",
          again == rid and len(rules) == 1 and rules[0]["confidence"] > 0.6, str(rules[0]["confidence"]))
    await db.add_rule(rule_text="General: never fight a 3-loss streak", action="raise_threshold")
    check("general rules apply everywhere", len(await db.rules_for("R_50", "CALL")) == 1)
    check("rule condition evaluates", MemoryDB.rule_matches(rules[0], {"entropy_200": 3.3})
          and not MemoryDB.rule_matches(rules[0], {"entropy_200": 3.2}))
    for _ in range(6):
        await db.rule_feedback(rid, helped=False)
    check("a rule that keeps failing retires itself", len(await db.rules_for("R_100", "DIGITOVER")) == 1)
    exported = json.loads((d / "evolution_rules.json").read_text())
    check("evolution_rules.json exported", len(exported["rules"]) >= 2)
    db2 = MemoryDB(database_url="", sqlite_path=d / "fresh.db", rules_json_path=d / "evolution_rules.json")
    n = await db2.import_rules_json()
    check("rules import into a fresh database", n >= 2)
    await db.close(); await db2.close()
    print("\n✅ MEMORY DB TEST PASSED")


def test_memory_db_offline():
    asyncio.run(_run())


if __name__ == "__main__":
    asyncio.run(_run())
