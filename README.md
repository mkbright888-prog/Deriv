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
| **3** | Consensus engine, execution loop, CLI dashboard | ✅ **done** |

The system is now **runnable end-to-end** (`python main.py`).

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
├── engine/                   # ✅ Phase 3
│   ├── consensus.py          # ✅ veto → quorum → 85% → coherence → judge
│   ├── execution.py          # ✅ proposal→buy→lifecycle manager (paper/live)
│   ├── loop.py               # ✅ main scan→analyse→price→defend→decide→trade loop
│   └── dashboard.py          # ✅ Rich live dashboard (vote board, consensus, P/L)
│
├── auth/                     # ✅ credentials
│   ├── deriv_oauth.py        # ✅ "Sign in with Deriv" OAuth (browser + manual)
│   └── env_store.py          # ✅ safe, comment-preserving .env read/write
├── configure.py              # ✅ interactive setup: API keys + Deriv sign-in
├── main.py                   # ✅ entrypoint + CLI args + signal handling
└── logs/
```

---

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python configure.py          # interactive: enter API keys + sign in with Deriv
```

### Where do the API keys go?

All credentials live in a **`.env`** file in this folder (git-ignored). You can
edit it by hand (`cp .env.example .env`) or let the setup tool write it for you:

```bash
python configure.py          # menu: keys + Deriv sign-in
python configure.py status   # show what's configured (secrets masked)
python configure.py keys     # just the LLM keys (Groq / Gemini / Nvidia)
```

| Credential | Get it from | `.env` key |
|---|---|---|
| Groq | https://console.groq.com/keys | `GROQ_API_KEY` |
| Gemini | https://aistudio.google.com/app/apikey | `GEMINI_API_KEY` |
| Nvidia NIM | https://build.nvidia.com/ → *Get API Key* | `NVIDIA_API_KEY` |
| Deriv | **sign in below**, or paste from https://app.deriv.com/account/api-token | `DERIV_API_TOKEN` |

### Sign in with your Deriv account (OAuth — no manual token)

```bash
python configure.py login        # opens browser, captures your token
python main.py --login           # same thing
python configure.py login --manual   # remote/headless: paste the redirect URL
```

**One-time Deriv app setup for OAuth:** the public app_id `1089` can't redirect
to localhost, so create your own free app at
<https://api.deriv.com/dashboard> and set its **OAuth Redirect URL** to
`http://localhost:8765/`. `configure.py login` will ask for that app_id, open
Deriv's login page, catch the redirect, let you pick an account (it recommends
your **demo** account for safety), and save the token to `.env`. A real-money
login still leaves `TRADING_MODE=paper` until you deliberately switch it.

### Verify Phase 1

```bash
python config.py                 # prints resolved config + which providers are enabled
python -m core.deriv_client      # connects, lists markets, streams 5 live R_75 ticks (no key needed)
python -m core.llm_router        # one JSON decision through the router (needs ≥1 LLM key)
```

### Verify Phase 2 & 3 (no keys needed)

```bash
python -m quant.indicators        # indicator snapshot on a synthetic series
python -m tests.test_swarm_offline    # all 20 agents, 36 checks with a mock LLM
python -m tests.test_loop_offline     # full cycle → paper trade + dashboard render
```

### Run the swarm

```bash
python main.py                    # paper mode, auto-scan, live dashboard
python main.py --symbol R_75      # force a focus symbol (skips scanners, saves tokens)
python main.py --cycles 3 --no-dashboard   # 3 cycles, plain logs (servers/CI)
python main.py --mode live        # REAL orders — requires a funded Deriv token
```

The dashboard shows the header stats, the live 20-agent vote board, the consensus
verdict, open positions, LLM/latency health, and a rolling log pane.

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
