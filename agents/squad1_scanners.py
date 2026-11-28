"""
agents.squad1_scanners  —  Market Scanners & Asset Specialists  (Groq / fast)

 1. GlobalMarketScanner      — open markets, liquidity, spread
 2. SyntheticIndicesSpecialist — Volatility / Boom-Crash / Jump / Step
 3. ForexCommoditiesSpecialist — major/minor FX, Gold, Silver, Oil
 4. CryptoStockIndicesSpecialist — BTC/ETH + global stock indices

These run first and cheaply: they narrow the whole market to the handful of
assets the heavier squads will analyse.  All are Groq-routed for sub-second turns.
"""
from __future__ import annotations

from typing import Any, Dict, List

from config import TaskClass
from agents.base_agent import BaseTradingAgent
from agents.schemas import MarketContext


# ── shared helpers ────────────────────────────────────────────────────────────
def _open_symbols(ctx: MarketContext, markets: set[str] | None = None,
                  limit: int = 40) -> List[Dict[str, Any]]:
    out = []
    for s in ctx.active_symbols:
        if s.get("exchange_is_open") != 1:
            continue
        if markets and s.get("market") not in markets:
            continue
        out.append(s)
    return out[:limit]


def _compact(sym: Dict[str, Any]) -> Dict[str, Any]:
    """Trim an active_symbols entry to the fields that matter for scanning."""
    return {
        "symbol": sym.get("symbol"),
        "name": sym.get("display_name"),
        "market": sym.get("market"),
        "submarket": sym.get("submarket"),
        "pip": sym.get("pip"),
        "spread": sym.get("spot_percentage_change"),
    }


class _ScannerBase(BaseTradingAgent):
    squad = 1
    task_class = TaskClass.FAST_MICRO
    temperature = 0.15
    max_tokens = 500
    markets: set[str] | None = None

    def build_user_prompt(self, ctx: MarketContext) -> str:
        syms = [_compact(s) for s in _open_symbols(ctx, self.markets)]
        if not syms:
            raise ValueError(f"no open symbols for markets={self.markets}")
        return (
            f"Agent id: {self.agent_id}\n"
            f"Currently OPEN tradeable symbols in your remit:\n{self._fmt(syms)}\n\n"
            "Pick the single best symbol to trade right now based on liquidity, "
            "tight spread and current momentum. Set `recommended_asset` to its "
            "`symbol`. `recommended_contract` may be a broad direction hint "
            "(e.g. 'CALL' or 'PUT') or ''. Approve only if a clear opportunity "
            "exists; otherwise approval=false with your reasoning."
        )


class GlobalMarketScanner(_ScannerBase):
    agent_id = "global_market_scanner"
    name = "Global Market Scanner"
    markets = None   # all markets

    def system_prompt(self) -> str:
        return (
            "You are the Global Market Scanner for a Deriv trading swarm. You "
            "survey ALL open markets and surface the one asset with the best "
            "combination of liquidity, low spread and active movement. You are a "
            "filter, not a strategist — favour tradeability over cleverness. "
            "Respond ONLY with the JSON decision object."
        )


class SyntheticIndicesSpecialist(_ScannerBase):
    agent_id = "synthetic_indices_specialist"
    name = "Synthetic Indices Specialist"
    markets = {"synthetic_index"}

    def system_prompt(self) -> str:
        return (
            "You are the Synthetic Indices Specialist. You trade ONLY Deriv's "
            "proprietary synthetics: Volatility Indices (10–250, incl. 1s), "
            "Boom/Crash, Jump and Step indices. You know Volatility indices are "
            "continuous GBM-like series (good for options/multipliers/digits), "
            "Boom/Crash spike in one direction, and Step moves in fixed ticks. "
            "Pick the best synthetic to trade now. Respond ONLY with JSON."
        )


class ForexCommoditiesSpecialist(_ScannerBase):
    agent_id = "forex_commodities_specialist"
    name = "Forex & Commodities Specialist"
    markets = {"forex", "commodities"}

    def system_prompt(self) -> str:
        return (
            "You are the Forex & Commodities Specialist. You analyse major and "
            "minor FX pairs and metals/energies (Gold, Silver, Oil). You are "
            "mindful of session liquidity and that these close on weekends. Pick "
            "the best FX/commodity symbol to trade now. Respond ONLY with JSON."
        )


class CryptoStockIndicesSpecialist(_ScannerBase):
    agent_id = "crypto_stock_indices_specialist"
    name = "Crypto & Stock Indices Specialist"
    markets = {"cryptocurrency", "indices", "stock_index"}

    def system_prompt(self) -> str:
        return (
            "You are the Crypto & Stock Indices Specialist. You analyse BTC, ETH "
            "and global stock indices (US Tech 100, Wall Street 30, etc.). You "
            "account for 24/7 crypto vs session-bound indices and higher gap/"
            "volatility risk. Pick the best symbol to trade now. Respond ONLY with JSON."
        )


SQUAD1_AGENTS = [
    GlobalMarketScanner,
    SyntheticIndicesSpecialist,
    ForexCommoditiesSpecialist,
    CryptoStockIndicesSpecialist,
]
