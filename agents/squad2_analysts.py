"""
agents.squad2_analysts  —  Technical & Quantitative Analysts  (Gemini / context)

 5. MultiTimeframeTrendAnalyst   — H4/H1 macro aligned with M15/M5/M1 micro
 6. SmartMoneyConceptsAgent      — Order Blocks, FVG, Liquidity Sweeps, BOS
 7. QuantitativeIndicatorAgent   — RSI/MACD/Bollinger/ATR/Ichimoku readout
 8. TickMicrostructureAnalyst    — tick velocity/momentum + digit distribution
 9. StatArbMeanReversionAgent    — z-scores, std-dev extremes, OB/OS

All operate on `ctx.focus_symbol` using pre-computed indicator snapshots from
`quant.indicators` (the numbers are deterministic; the LLM interprets them).
Gemini-routed for its large context window across timeframes.
"""
from __future__ import annotations

from typing import Any, Dict, List

from config import TaskClass
from agents.base_agent import BaseTradingAgent
from agents.schemas import MarketContext
from quant import indicators as ind

# Timeframes (Deriv granularities, seconds) used for multi-TF context.
GRAN = {"M1": 60, "M5": 300, "M15": 900, "H1": 3600, "H4": 14400}


class _AnalystBase(BaseTradingAgent):
    squad = 2
    task_class = TaskClass.LARGE_CONTEXT
    temperature = 0.25
    max_tokens = 800

    def _require_focus(self, ctx: MarketContext) -> str:
        if not ctx.focus_symbol:
            raise ValueError("no focus_symbol set for analysis")
        return ctx.focus_symbol


class MultiTimeframeTrendAnalyst(_AnalystBase):
    agent_id = "multi_timeframe_trend"
    name = "Multi-Timeframe Trend Analyst"
    max_tokens = 900

    def system_prompt(self) -> str:
        return (
            "You are the Multi-Timeframe Trend Analyst. You align the macro trend "
            "(H4, H1) with micro execution timeframes (M15, M5, M1). A trade is "
            "only high quality when micro momentum agrees with the macro bias "
            "(top-down confluence). Flag conflicts between timeframes explicitly. "
            "Respond ONLY with the JSON decision."
        )

    def build_user_prompt(self, ctx: MarketContext) -> str:
        sym = self._require_focus(ctx)
        tf_snaps: Dict[str, Any] = {}
        for label, g in GRAN.items():
            snap = ctx.indicators.get(sym, {}).get(g)
            if snap is None:
                frame = ctx.candles.get(sym, {}).get(g)
                snap = ind.summarize(frame) if frame is not None else {"available": False}
            tf_snaps[label] = {
                "price": snap.get("price"), "ema20": snap.get("ema20"),
                "ema50": snap.get("ema50"), "rsi": snap.get("rsi"),
                "macd_hist": snap.get("macd_hist"), "cloud": snap.get("cloud_position"),
            }
        return (
            f"Agent id: {self.agent_id}\nSymbol: {sym}\n"
            f"Per-timeframe indicator snapshots (H4→M1):\n{self._fmt(tf_snaps)}\n\n"
            "Determine the dominant macro bias and whether micro timeframes "
            "confirm it. Approve only on multi-timeframe confluence; set "
            "recommended_contract to 'CALL' (up) or 'PUT' (down)."
        )


class SmartMoneyConceptsAgent(_AnalystBase):
    agent_id = "smart_money_concepts"
    name = "Smart Money Concepts & Price Action Agent"

    def system_prompt(self) -> str:
        return (
            "You are the Smart Money Concepts (SMC) & Price Action agent. You read "
            "raw structure: Break of Structure (BOS), Change of Character (CHoCH), "
            "Order Blocks, Fair Value Gaps (FVG / imbalances) and Liquidity Sweeps "
            "(stop runs above/below equal highs/lows). You infer where institutional "
            "liquidity sits and whether price is likely to reverse from or continue "
            "through it. Respond ONLY with the JSON decision."
        )

    def build_user_prompt(self, ctx: MarketContext) -> str:
        sym = self._require_focus(ctx)
        frame = ctx.candles.get(sym, {}).get(GRAN["M5"])
        if frame is None:
            frame = ctx.focus_candles(GRAN["M5"])
        if frame is None or frame.empty:
            raise ValueError("no M5 candles for SMC analysis")
        tail = frame.tail(30)
        ohlc = [
            {"o": round(r.open, 5), "h": round(r.high, 5),
             "l": round(r.low, 5), "c": round(r.close, 5)}
            for r in tail.itertuples()
        ]
        recent_high = round(float(tail["high"].max()), 5)
        recent_low = round(float(tail["low"].min()), 5)
        return (
            f"Agent id: {self.agent_id}\nSymbol: {sym}\n"
            f"Last 30 M5 candles (oldest→newest):\n{self._fmt(ohlc)}\n"
            f"Recent swing high={recent_high} swing low={recent_low}\n\n"
            "Identify the current market structure (bullish/bearish/ranging), the "
            "most recent BOS/CHoCH, any unmitigated FVG or order block, and whether "
            "a liquidity sweep just occurred. Approve a trade only with a clear SMC "
            "setup; recommended_contract = 'CALL' or 'PUT'."
        )


class QuantitativeIndicatorAgent(_AnalystBase):
    agent_id = "quantitative_indicator"
    name = "Quantitative Indicator Agent"

    def system_prompt(self) -> str:
        return (
            "You are the Quantitative Indicator Agent. You interpret a precise, "
            "pre-computed indicator snapshot: RSI (OB>70/OS<30), MACD (line vs "
            "signal & histogram), Bollinger %B and bandwidth, ATR (volatility), "
            "Ichimoku cloud position, and a 20-period z-score. You do NOT recompute "
            "— you synthesise these into one directional read. Respond ONLY with JSON."
        )

    def build_user_prompt(self, ctx: MarketContext) -> str:
        sym = self._require_focus(ctx)
        snap = ctx.focus_indicators(GRAN["M5"])
        if not snap or not snap.get("available"):
            frame = ctx.focus_candles(GRAN["M5"])
            snap = ind.summarize(frame) if frame is not None else {}
        if not snap.get("available"):
            raise ValueError("no indicator snapshot available")
        return (
            f"Agent id: {self.agent_id}\nSymbol: {sym} (M5)\n"
            f"Indicator snapshot:\n{self._fmt(snap)}\n\n"
            "Weigh the indicators together (note agreements and divergences). "
            "Approve only when a majority align; recommended_contract='CALL'/'PUT'. "
            "Confidence should reflect how strongly the indicators agree."
        )


class TickMicrostructureAnalyst(_AnalystBase):
    agent_id = "tick_microstructure"
    name = "Tick-Stream & Micro-Structure Analyst"
    task_class = TaskClass.FAST_MICRO   # ticks are a speed game → route to Groq
    temperature = 0.15
    max_tokens = 600

    def system_prompt(self) -> str:
        return (
            "You are the Tick-Stream & Micro-Structure Analyst. You read raw "
            "tick-by-tick velocity, acceleration, up-tick ratio and net movement, "
            "plus the last-digit frequency distribution. You detect short-horizon "
            "momentum bursts and exhaustion. You are most relevant to very short "
            "expiries (ticks/seconds). Respond ONLY with the JSON decision."
        )

    def build_user_prompt(self, ctx: MarketContext) -> str:
        sym = self._require_focus(ctx)
        quotes = ctx.focus_ticks()
        if len(quotes) < 20:
            raise ValueError("insufficient tick history")
        vel = ind.tick_velocity(quotes, window=30)
        digits = ind.digit_stats(quotes[-200:], pip_decimals=ctx.pip(sym))
        compact_digits = {
            "even_pct": round(digits.get("even_pct", 0), 3),
            "over_pct": round(digits.get("over_pct", 0), 3),
            "most_common": digits.get("most_common"),
            "last_digit": digits.get("last_digit"),
            "chi_square": round(digits.get("chi_square", 0), 2),
        }
        return (
            f"Agent id: {self.agent_id}\nSymbol: {sym}\n"
            f"Tick velocity metrics (last 30 ticks):\n{self._fmt(vel)}\n"
            f"Last-digit distribution (last 200 ticks):\n{self._fmt(compact_digits)}\n\n"
            "Judge immediate momentum direction and strength. Approve only for a "
            "clear, fresh momentum burst (not exhaustion). recommended_contract = "
            "'CALL'/'PUT' for direction, or a digit view if the distribution is skewed."
        )


class StatArbMeanReversionAgent(_AnalystBase):
    agent_id = "statarb_mean_reversion"
    name = "Statistical Arbitrage & Mean Reversion Agent"

    def system_prompt(self) -> str:
        return (
            "You are the Statistical Arbitrage & Mean Reversion Agent. You think in "
            "z-scores and standard deviations: price stretched beyond ±2σ from its "
            "rolling mean is a reversion candidate; price pinned near the mean with "
            "low dispersion is not. You are a COUNTER-trend specialist and must not "
            "fight a strong trending regime. Respond ONLY with the JSON decision."
        )

    def build_user_prompt(self, ctx: MarketContext) -> str:
        sym = self._require_focus(ctx)
        frame = ctx.focus_candles(GRAN["M5"])
        if frame is None or frame.empty:
            raise ValueError("no M5 candles for mean-reversion analysis")
        close = frame["close"]
        z = ind.zscore(close, 20)
        bb = ind.bollinger(close, 20)
        stats = {
            "zscore20": round(float(z.iloc[-1]), 3) if len(z) and not z.isna().all() else None,
            "bb_pct_b": round(float(bb["pct_b"].iloc[-1]), 3) if len(bb["pct_b"]) else None,
            "bb_bandwidth": round(float(bb["bandwidth"].iloc[-1]), 4) if len(bb["bandwidth"]) else None,
            "rsi": round(float(ind.rsi(close).iloc[-1]), 2) if len(close) > 15 else None,
            "realized_vol20": round(ind.realized_volatility(close, 20), 6),
        }
        return (
            f"Agent id: {self.agent_id}\nSymbol: {sym} (M5)\n"
            f"Mean-reversion statistics:\n{self._fmt(stats)}\n\n"
            "If |zscore| ≥ 2 and %B is at an extreme, a reversion trade may be "
            "warranted AGAINST the stretch (CALL if oversold, PUT if overbought). "
            "Do not approve inside ±1σ or in an obvious breakout. recommended_contract"
            "='CALL'/'PUT'."
        )


SQUAD2_AGENTS = [
    MultiTimeframeTrendAnalyst,
    SmartMoneyConceptsAgent,
    QuantitativeIndicatorAgent,
    TickMicrostructureAnalyst,
    StatArbMeanReversionAgent,
]
