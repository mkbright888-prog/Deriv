"""
tests.test_veterans_offline
───────────────────────────
Agents 21–40 offline: personas, quant briefs, one LLM huddle per squad, the
deterministic guards (EV arbitrage, fallacy guard, tick sniper, autopsy) and
fail-closed behaviour. No network, no keys.

Run:  python -m tests.test_veterans_offline
"""
from __future__ import annotations

import asyncio
import json
import re

import numpy as np

from config import Provider
from core.llm_router import LLMResult, LLMRouterError
from agents.registry import build_full_swarm
from agents.schemas import MarketContext
from agents.veterans.personas import PERSONAS


class HuddleRouter:
    """Answers squad huddles in character; plain agent calls get a stock vote."""

    def __init__(self, reasoning_6="DIGITOVER 4 has the best estimate in the brief", fail=False):
        self.reasoning_6, self.fail, self.huddles = reasoning_6, fail, 0

    async def route_json_full(self, task, system, user, *, schema_hint=None,
                              temperature=0.2, max_tokens=1024):
        if self.fail:
            raise LLMRouterError("all providers down")
        if schema_hint and "members" in schema_hint:
            self.huddles += 1
            ids = re.findall(r'"agent_id": "([a-z0-9_]+)"', user.split("Situation:")[0])
            squad = int(re.search(r"\(Squad (\d)\)", system).group(1))
            members = []
            for aid in ids:
                m = {"agent_id": aid, "approval": True, "confidence": 80, "recommended_asset": "R_100",
                     "reasoning": "per brief", "quip": f"{aid} says: put down the espresso.",
                     "addressed_to": "#36 The Roaster"}
                if squad == 6:
                    m.update(recommended_contract="DIGITOVER", reasoning=self.reasoning_6,
                             parameters={"barrier": 4, "duration": 25})
                elif squad == 7:
                    m.update(recommended_contract="CALL", parameters={"duration": 5, "duration_unit": "t"})
                members.append(m)
            return LLMResult(data={"members": members}, provider=Provider.GROQ, model="mock",
                             latency_ms=1, attempts=1)
        return LLMResult(data={"approval": True, "confidence": 70, "recommended_asset": "R_100",
                               "recommended_contract": "CALL", "reasoning": "ok"},
                         provider=Provider.GROQ, model="mock", latency_ms=1, attempts=1)

    def health_snapshot(self):
        return {}


def make_ctx(payouts=None, rules=None) -> MarketContext:
    rng = np.random.default_rng(11)
    quotes = list(np.round(1000 + np.cumsum(rng.normal(0, 0.3, 1000)), 2))
    contracts = [{"contract_type": c} for c in
                 ("CALL", "PUT", "HIGHER", "LOWER", "ONETOUCH", "NOTOUCH", "EXPIRYRANGE", "EXPIRYMISS",
                  "RANGE", "UPORDOWN", "DIGITOVER", "DIGITUNDER", "DIGITEVEN", "DIGITODD",
                  "DIGITMATCH", "DIGITDIFF", "TICKHIGH", "TICKLOW", "RUNHIGH", "RUNLOW")]
    ctx = MarketContext(timestamp=1_800_000_000, account_balance=1000.0, currency="USD",
                        focus_symbol="R_100", ticks={"R_100": quotes}, pip_decimals={"R_100": 2},
                        contracts_for={"R_100": {"available": contracts}})
    ctx.extra["payouts"] = payouts or {}
    if rules:
        ctx.extra["history"] = {"rules": rules}
    return ctx


async def run_squads(swarm, ctx):
    for sq in (6, 7, 8, 9):
        res = await asyncio.gather(*[a.analyze(ctx) for a in swarm.by_squad(sq)])
        ctx.prior_decisions.extend(res)
    return {d.agent_id: d for d in ctx.prior_decisions}


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    assert cond, f"{name}: {detail}"


async def _run():
    print("== personas & registry ==")
    check("20 veterans numbered 21–40", sorted(p.number for p in PERSONAS) == list(range(21, 41)))
    check("unique ids & nicknames", len({p.agent_id for p in PERSONAS}) == 20 and len({p.nickname for p in PERSONAS}) == 20)
    router = HuddleRouter()
    swarm = build_full_swarm(router)
    check("full swarm = 40 agents", len(swarm.all) == 40)

    print("\n== scenario A: Deriv misprices DIGITEVEN at 2.10x (fair = 2.00x) ==")
    payouts = {"DIGITEVEN": {"payout_ratio": 2.10}, "DIGITODD": {"payout_ratio": 1.90},
               "DIGITOVER:4": {"payout_ratio": 1.95}, "CALL:5t": {"payout_ratio": 1.95},
               "PUT:5t": {"payout_ratio": 1.95}}
    ctx = make_ctx(payouts)
    d = await run_squads(swarm, ctx)
    vets = [x for x in d.values() if x.squad >= 6]
    check("all 20 veterans voted", len(vets) == 20)
    check("only 4 LLM calls for 20 agents (one huddle per squad)", router.huddles == 4, f"{router.huddles} calls")
    check("every veteran has an in-character quip", all(x.extra.get("quip") for x in vets))
    arb = d["intel_ev_arbitrageur"]
    check("EV Arbitrageur picks the mispriced contract", arb.approval and arb.recommended_contract == "DIGITEVEN",
          arb.reasoning[:110])
    check("…and rejects the negative-EV alternatives",
          all(r["ev_per_1"] <= arb.extra["chosen"]["ev_per_1"] for r in arb.extra["leaderboard"]))
    g = d["warroom_fallacy_guard"]
    check("Fallacy Guard allows a genuine payout edge (no pattern needed)", g.approval, g.extra["guard"]["why"])
    tick = d["digits_tick_sniper"]
    check("Tick Sniper clamps digit duration to Deriv's 1–10 ticks",
          tick.extra["parameters"]["duration"] == 10 and tick.extra["parameters"]["duration_unit"] == "t",
          str(tick.extra["parameters"]))
    dig = ctx.extra["_briefs"]["digits"]
    check("digits brief reads a fair RNG honestly", dig["verdict"].startswith("consistent"), dig["verdict"])
    opt = ctx.extra["_briefs"]["options"]
    check("options brief prices only offered contracts",
          {c["contract"] for c in opt["best_candidates"]} <= set(opt["offered_contracts"]))
    check("CALL at 1.95x shows negative EV", next(c for c in opt["best_candidates"]
                                                    if c["contract"] == "CALL" and c["horizon"] == "5t")["ev_per_1"] < 0)

    print("\n== scenario B: fair payouts only (the normal case) ==")
    router2 = HuddleRouter(reasoning_6="Odd has hit 6 times — even is due now")
    swarm2 = build_full_swarm(router2)
    ctx = make_ctx({"DIGITOVER:4": {"payout_ratio": 1.95}, "DIGITEVEN": {"payout_ratio": 1.95},
                    "CALL:5t": {"payout_ratio": 1.95}})
    d = await run_squads(swarm2, ctx)
    arb = d["intel_ev_arbitrageur"]
    check("Arbitrageur finds no positive-EV trade", not arb.approval and arb.extra["chosen"] is None,
          arb.reasoning[:100])
    g = d["warroom_fallacy_guard"]
    check("Fallacy Guard vetoes the room favourite (digit bet, no edge)", g.vetoes, g.extra["guard"]["why"][:160])
    check("…citing the failed EV bound and the multiple-testing check",
          "lower bound" in g.extra["guard"]["why"] and "multiple-testing" in g.extra["guard"]["why"])

    print("\n== gambler's fallacy detection ==")
    from agents.veterans.squads import FallacyGuard
    ctx = make_ctx({"DIGITEVEN": {"payout_ratio": 1.95}})
    v = FallacyGuard.judge({"contract": "DIGITEVEN", "params": {},
                            "reasoning": "six odds in a row, even is due"}, ctx)
    check("'even is due' with independent runs → flagged as gambler's fallacy",
          not v["approve"] and "gambler's fallacy" in v["why"], v["why"][:150])
    v = FallacyGuard.judge({"contract": "DIGITDIFF", "params": {"barrier": 3}}, ctx)
    check("DIGITDIFF without a priced payout → vetoed", not v["approve"], v["why"])

    print("\n== autopsy lessons ==")
    router3 = HuddleRouter()
    swarm3 = build_full_swarm(router3)
    ctx = make_ctx({"DIGITOVER:4": {"payout_ratio": 1.95}},
                   rules=[{"rule_text": "Avoid DIGITOVER on R_100 — 4 losses in 5", "action": "avoid",
                           "symbol": "R_100", "contract_type": "DIGITOVER", "condition": None}])
    d = await run_squads(swarm3, ctx)
    s = d["warroom_autopsy_surgeon"]
    check("Autopsy Surgeon votes against a setup matching a past lesson",
          not s.approval and s.extra.get("matched_rule"), s.reasoning[:110])

    print("\n== fail closed ==")
    from agents.schemas import AgentDecision
    swarm4 = build_full_swarm(HuddleRouter(fail=True))
    ctx = make_ctx({"CALL:5t": {"payout_ratio": 1.95}})
    # a trade IS on the table (from an original strategist) while the huddles are down
    ctx.prior_decisions.append(AgentDecision(agent_id="digital_options_strategist", approval=True,
                                             confidence=90, recommended_contract="CALL", squad=3))
    d = await run_squads(swarm4, ctx)
    check("AI down + idea on the table → Devil's Advocate blocks (fail closed)",
          d["warroom_devils_advocate"].vetoes, d["warroom_devils_advocate"].reasoning[:80])
    check("AI down → no veteran approves on an LLM vote",
          not any(x.approval for x in d.values() if x.squad >= 6 and x.agent_id != "warroom_fallacy_guard"))
    print("\n✅ VETERANS TEST PASSED")


def test_veterans_offline():
    asyncio.run(_run())


if __name__ == "__main__":
    asyncio.run(_run())
