"""
engine.execution
────────────────
Turns an approved `ConsensusResult.trade` into a real Deriv order and manages its
lifecycle.

Flow
────
  execute(trade):
    1. sniper.build_proposal_params() → Deriv `proposal` request
    2. deriv.proposal()                → live ask price + proposal id + payout
    3. deriv.buy(id, ask)              → receipt (paper mode intercepts the send)
    4. register a Position and spawn a monitor task
  monitor(position):
    streams `proposal_open_contract`; on each update asks the sniper whether to
    take profit / stop out early, and sells when told to. Settles on expiry.

Paper mode: `deriv.buy` returns a simulated receipt and no live contract stream
exists, so the monitor settles the paper position from the next balance/tick
instead of subscribing. Everything else is identical, so going live is a config
flip, not a code change.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config import TradingMode, settings
from core.deriv_client import DerivClient, DerivError, Subscription
from utils.logger import get_logger

from agents.squad5_consensus import ExecutionSniper

log = get_logger(__name__)


@dataclass
class Position:
    contract_id: str
    symbol: str
    contract_type: str
    stake: float
    buy_price: float
    entry_time: float
    is_paper: bool = False
    status: str = "open"                    # open | closed
    profit: float = 0.0
    exit_reason: str = ""
    longcode: str = ""
    overrides: Dict[str, Any] = field(default_factory=dict)

    def to_row(self) -> Dict[str, Any]:
        age = time.time() - self.entry_time
        return {
            "contract_id": str(self.contract_id)[:16],
            "symbol": self.symbol,
            "type": self.contract_type,
            "stake": round(self.stake, 2),
            "profit": round(self.profit, 2),
            "status": self.status,
            "age_s": int(age),
            "paper": self.is_paper,
        }


class ExecutionManager:
    def __init__(self, deriv: DerivClient, sniper: ExecutionSniper) -> None:
        self.deriv = deriv
        self.sniper = sniper
        self.positions: Dict[str, Position] = {}
        self.closed: List[Position] = []
        self._monitors: Dict[str, asyncio.Task] = {}
        self.realized_pnl: float = 0.0

    @property
    def open_positions(self) -> List[Position]:
        return [p for p in self.positions.values() if p.status == "open"]

    def open_position_rows(self) -> List[Dict[str, Any]]:
        return [p.to_row() for p in self.open_positions]

    # ── execution ────────────────────────────────────────────────────────────
    async def execute(self, trade: Dict[str, Any]) -> Optional[Position]:
        """
        Execute an approved trade spec:
            {symbol, contract_type, stake, currency, overrides, backers}
        Returns the opened Position, or None if pricing/buy failed.
        """
        symbol = trade["symbol"]
        contract_type = trade["contract_type"]
        stake = float(trade["stake"])
        currency = trade.get("currency", self.deriv.currency)
        overrides = trade.get("overrides", {})

        params = self.sniper.build_proposal_params(
            symbol, contract_type, stake, currency, overrides=overrides)

        # 1) Price it.
        try:
            proposal = await self.deriv.proposal(params)
        except DerivError as exc:
            log.warning("Proposal rejected for %s %s: %s", symbol, contract_type, exc)
            return None
        except Exception as exc:
            log.error("Proposal request failed: %s", exc)
            return None

        proposal_id = proposal.get("id")
        ask_price = _num(proposal.get("ask_price")) or stake
        if not proposal_id:
            log.warning("Proposal for %s %s returned no id: %s",
                        symbol, contract_type, proposal)
            return None

        # 2) Buy (paper mode intercepts inside the client).
        try:
            receipt = await self.deriv.buy(proposal_id, ask_price)
        except DerivError as exc:
            log.warning("Buy rejected: %s", exc)
            return None
        except Exception as exc:
            log.error("Buy request failed: %s", exc)
            return None

        is_paper = bool(receipt.get("paper"))
        contract_id = str(receipt.get("contract_id", f"unknown-{int(time.time()*1000)}"))
        pos = Position(
            contract_id=contract_id, symbol=symbol, contract_type=contract_type,
            stake=stake, buy_price=_num(receipt.get("buy_price")) or ask_price,
            entry_time=time.time(), is_paper=is_paper,
            longcode=receipt.get("longcode", ""), overrides=overrides,
        )
        self.positions[contract_id] = pos
        log.info("%s OPENED %s %s stake=%.2f id=%s",
                 "[PAPER]" if is_paper else "[LIVE]",
                 symbol, contract_type, stake, contract_id)

        # 3) Monitor for early exit (live only; paper settles passively).
        if not is_paper:
            self._monitors[contract_id] = asyncio.create_task(
                self._monitor(pos), name=f"monitor-{contract_id}")
        return pos

    # ── lifecycle monitoring ─────────────────────────────────────────────────
    async def _monitor(self, pos: Position) -> None:
        """Stream the open contract and act on the sniper's exit decisions."""
        sub: Optional[Subscription] = None
        try:
            sub = await self.deriv.subscribe_open_contract(pos.contract_id)
            async for frame in sub:
                poc = frame.get("proposal_open_contract", {})
                if not poc:
                    continue
                pos.profit = _num(poc.get("profit")) or pos.profit

                if poc.get("is_sold"):
                    await self._settle(pos, _num(poc.get("profit")) or 0.0,
                                       reason="settled")
                    break

                verdict = self.sniper.evaluate_open_contract(poc, overrides=pos.overrides)
                if verdict["action"] == "sell":
                    log.info("Trade manager exiting %s: %s",
                             pos.contract_id, verdict["reason"])
                    try:
                        await self.deriv.sell(pos.contract_id)
                    except DerivError as exc:
                        log.warning("Sell failed (will settle at expiry): %s", exc)
                    # Settlement confirmation arrives on the same stream.
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.error("Monitor for %s crashed: %s", pos.contract_id, exc)
        finally:
            if sub is not None:
                await sub.unsubscribe()

    async def _settle(self, pos: Position, profit: float, reason: str) -> None:
        if pos.status == "closed":
            return
        pos.status = "closed"
        pos.profit = profit
        pos.exit_reason = reason
        self.realized_pnl += profit
        self.closed.append(pos)
        self.positions.pop(pos.contract_id, None)
        log.info("%s CLOSED %s %s profit=%.2f (%s). Realized P/L=%.2f",
                 "[PAPER]" if pos.is_paper else "[LIVE]",
                 pos.symbol, pos.contract_type, profit, reason, self.realized_pnl)

    async def settle_paper(self, pos: Position, profit: float) -> None:
        """Externally settle a paper position (the loop simulates its outcome)."""
        await self._settle(pos, profit, reason="paper-settled")

    async def shutdown(self) -> None:
        for task in self._monitors.values():
            if not task.done():
                task.cancel()
        for task in self._monitors.values():
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self._monitors.clear()


def _num(v: Any) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
