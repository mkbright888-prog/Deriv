# Deriv Multi-Agent Trading Swarm 🧠⚡

An ultra-low-latency, multi-agent algorithmic trading system for **Deriv.com**.
A swarm of **20 specialised AI agents** (in 5 squads) continuously scans the
market, reaches a high-threshold consensus, and executes autonomously over the
native Deriv WebSocket API. LLM reasoning is load-balanced across **Groq**,
**Google Gemini**, and **Nvidia NIM**.

> ⚠️ **Financial risk.** Automated trading of leveraged/synthetic products can
> lose money rapidly. This software ships in **paper mode** by default
> (`TRADING_MODE=paper`) — the `buy`/`sell` calls are intercepted and never hit
> the exchange. Only flip to `live` with a funded account once you understand
> and accept the risk. Nothing here is financial advice.

---

## Build status — phased delivery

| Phase | Scope | State |
|------:|-------|:-----:|
| **1** | Scaffold, config, LLM router, Deriv client | ✅ **done** |
| **2** | 20 agents + quantitative engine | ✅ **done** |
| 3 | Consensus engine, execution loop, CLI dashboard | ⏳ next |

---

## Project structure

```
Deriv/
├── config.py                 # ✅ central settings, risk limits, routing table
├── requirements.txt          # ✅ runtime deps
├── .env.example              # ✅ secrets template (copy → .env)
├── .gitignore
├── README.md
│
├── core/                     # ✅ transport + reasoning primitives (Phase 1)
│   ├── llm_router.py         # ✅ async Groq/Gemini/Nvidia router, JSON mode, fallback
│   └── deriv_client.py       # ✅ async Deriv WebSocket v3 wrapper
│
├── utils/
│   └── logger.py             # ✅ shared colour logger
│
├── agents/                   # ✅ Phase 2 — the 20 agents
│   ├── schemas.py            # ✅ AgentDecision + MarketContext + JSON schema
│   ├── base_agent.py         # ✅ BaseTradingAgent (LLM + deterministic flavours)
│   ├── squad1_scanners.py    # ✅ Agents 1–4  (Groq)
│   ├── squad2_analysts.py    # ✅ Agents 5–9  (Gemini)
│   ├── squad3_strategists.py # ✅ Agents 10–14 (Nvidia)
│   ├── squad4_risk.py        # ✅ Agents 15–17 (Nvidia)
│   ├── squad5_consensus.py   # ✅ Agents 18–20 (Groq)
│   └── registry.py           # ✅ build_swarm() → all 20 with lookups
│
├── quant/                    # ✅ Phase 2 — deterministic math
│   └── indicators.py         # ✅ RSI/MACD/BB/ATR/Ichimoku/Z-score, digit stats
│
├── tests/
│   └── test_swarm_offline.py # ✅ 36-check offline swarm smoke test (no keys)
│
├── engine/                   # ⏳ Phase 3
│   ├── consensus.py          #    weighted vote + veto logic
│   ├── execution.py          #    sniper + lifecycle manager
│   └── loop.py               #    the main scan→analyse→vote→trade loop
│
├── main.py                   # ⏳ Phase 3 — entrypoint + Rich CLI dashboard
└── logs/
```

---

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env         # then fill in your keys
```

### Verify Phase 1

```bash
python config.py                 # prints resolved config + which providers are enabled
python -m core.deriv_client      # connects, lists markets, streams 5 live R_75 ticks (no key needed)
python -m core.llm_router        # one JSON decision through the router (needs ≥1 LLM key)
```

### Verify Phase 2 (no keys needed)

```bash
python -m quant.indicators       # indicator snapshot on a synthetic series
python -m tests.test_swarm_offline   # builds all 20 agents, runs 36 checks with a mock LLM
```

---

## The 20-agent swarm

**Squad 1 — Scanners & Asset Specialists** *(Groq)*
1. Global Market Scanner · 2. Synthetic Indices · 3. Forex & Commodities · 4. Crypto & Stock Indices

**Squad 2 — Technical & Quant Analysts** *(Gemini)*
5. Multi-Timeframe Trend · 6. Smart Money Concepts / Price Action · 7. Quantitative Indicators · 8. Tick Micro-Structure · 9. Stat-Arb & Mean Reversion

**Squad 3 — Contract Strategists** *(Nvidia)*
10. Multipliers · 11. Digital Options · 12. Digits & Statistics · 13. Accumulators & Turbos · 14. Payout / IV Optimizer

**Squad 4 — Risk & Macro Defense** *(Nvidia)*
15. Macro & News Filter · 16. Risk & Position Sizing (Kelly) · 17. Correlation & Exposure Guard

**Squad 5 — Consensus, Execution & Lifecycle** *(Groq)*
18. API Health & Latency Monitor · 19. Supreme Consensus Judge · 20. Execution Sniper & Trade Manager

**Consensus rule:** veto agents (Risk, Payout, Latency, Correlation, Macro) hold
absolute 100% veto power; analytical agents must clear an **85% weighted
confidence** bar with a minimum quorum before the Execution Sniper fires.
