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
    # Paper-trade simulation inputs
    entry_spot: Optional[float] = None
    payout: Optional[float] = None
    expiry_time: Optional[float] = None
    exit_spot: Optional[float] = None
    closed_time: Optional[float] = None
    estimated: bool = False                  # priced without a live proposal
    transaction_id: Optional[str] = None     # Deriv's id for the buy (live)
    account_id: Optional[str] = None         # Deriv account it was placed on
    memory_id: Optional[int] = None          # trade-memory row (War Room learning)

    def to_row(self) -> Dict[str, Any]:
        age = (self.closed_time or time.time()) - self.entry_time
        return {
            "contract_id": str(self.contract_id)[:16],
            "symbol": self.symbol,
            "type": self.contract_type,
            "stake": round(self.stake, 2),
            "profit": round(self.profit, 2),
            "status": self.status,
            "age_s": int(age),
            "paper": self.is_paper,
            "entry_spot": self.entry_spot,
            "exit_spot": self.exit_spot,
            "expires_in_s": (max(0, int(self.expiry_time - time.time()))
                             if self.expiry_time and self.status == "open" else None),
            "exit_reason": self.exit_reason,
            "estimated": self.estimated,
            "transaction_id": self.transaction_id,
            "account_id": self.account_id,
            "full_contract_id": str(self.contract_id),
        }


# Expected seconds per tick for duration conversion (1-second indices tick 1/s,
# classic volatility indices about every 2s).
def _seconds_per_tick(symbol: str) -> float:
    return 1.0 if symbol.upper().startswith("1HZ") else 2.0


def contract_duration_s(symbol: str, contract_type: str, overrides: Dict[str, Any],
                        default_s: float = 60.0) -> float:
    """Approximate wall-clock lifetime of a contract (for paper settlement)."""
    dur = overrides.get("duration")
    unit = str(overrides.get("duration_unit", "t"))
    ct = contract_type.upper()
    if dur is None:
        if ct in {"MULTUP", "MULTDOWN", "ACCU"}:
            return default_s
        dur = 5                                   # sniper default: 5 ticks
    dur = float(dur)
    return {
        "t": dur * _seconds_per_tick(symbol),
        "s": dur, "m": dur * 60, "h": dur * 3600, "d": dur * 86400,
    }.get(unit, dur * _seconds_per_tick(symbol))


_UP = {"CALL", "CALLE", "HIGHER", "RISE", "ONETOUCH", "MULTUP", "TURBOSLONG", "ACCU"}
_DOWN = {"PUT", "PUTE", "LOWER", "FALL", "NOTOUCH", "MULTDOWN", "TURBOSSHORT"}


def paper_outcome(pos: "Position", exit_spot: float, pip_decimals: int) -> float:
    """
    Simulated P/L of a paper position closed at `exit_spot`.

    * Binary/digit contracts: win → payout − stake, loss → −stake.
    * Multipliers: stake × multiplier × % move, floored at −stake.
    Touch/no-touch, accumulators and turbos are approximated as directional
    binaries — good enough to judge the swarm, not an exact Deriv replica.
    """
    ct = pos.contract_type.upper()
    entry = pos.entry_spot
    stake = pos.stake
    payout = pos.payout if pos.payout else stake * 1.9

    if ct in {"MULTUP", "MULTDOWN"} and entry:
        mult = float(pos.overrides.get("multiplier", 100))
        move = (exit_spot - entry) / entry
        if ct == "MULTDOWN":
            move = -move
        return max(-stake, stake * mult * move)

    if ct.startswith("DIGIT"):
        from quant.indicators import last_digit
        d = last_digit(exit_spot, pip_decimals)
        barrier = int(pos.overrides.get("barrier", pos.overrides.get("digit", 5)))
        win = {
            "DIGITEVEN": d % 2 == 0, "DIGITODD": d % 2 == 1,
            "DIGITOVER": d > barrier, "DIGITUNDER": d < barrier,
            "DIGITMATCH": d == barrier, "DIGITDIFF": d != barrier,
        }.get(ct, False)
        return (payout - stake) if win else -stake

    if entry is None:
        return 0.0
    if ct in _UP:
        win = exit_spot > entry
    elif ct in _DOWN:
        win = exit_spot < entry
    else:
        win = False
    return (payout - stake) if win else -stake


def _barrier(raw: Any, entry: float) -> Optional[float]:
    if raw is None:
        return None
    txt = str(raw).strip()
    try:
        v = float(txt)
    except ValueError:
        return None
    return entry + v if txt[:1] in "+-" else v


def simulate_on_path(pos: "Position", times: List[int], prices: List[float],
                     pip_decimals: int) -> Optional[tuple]:
    """
    Settle a paper contract on the REAL tick path, as Deriv would:
    entry spot = first tick after purchase; tick contracts end on the N-th tick
    after it, time contracts on the last tick at/before expiry. Returns
    (profit, entry_spot, exit_spot), or None while the path isn't complete yet.
    """
    ct = pos.contract_type.upper()
    o = pos.overrides or {}
    stake = pos.stake
    payout = pos.payout if pos.payout else stake * 1.9
    after = [(t, p) for t, p in zip(times, prices) if t > pos.entry_time]
    if not after:
        return None
    entry_t, entry = after[0]
    unit = str(o.get("duration_unit", "t"))
    try:
        dur = int(float(o.get("duration", 5)))
    except (TypeError, ValueError):
        dur = 5
    if unit == "t":
        path = [p for _, p in after[1:dur + 1]]
        if len(path) < dur:
            return None
    else:
        end = pos.entry_time + contract_duration_s(pos.symbol, ct, o)
        if not after or after[-1][0] < end:
            return None
        path = [p for t, p in after[1:] if t <= end] or [entry]
    exit_ = path[-1]
    b1 = _barrier(o.get("barrier"), entry)
    b2 = _barrier(o.get("barrier2"), entry)
    hi, lo = (max(b1, b2), min(b1, b2)) if b1 is not None and b2 is not None else (None, None)
    win: Optional[bool] = None
    if ct.startswith("DIGIT"):
        from quant.digits_and_options_math import last_digit
        d = last_digit(exit_, pip_decimals)
        b = int(float(o.get("barrier", o.get("digit", 5))))
        win = {"DIGITEVEN": d % 2 == 0, "DIGITODD": d % 2 == 1, "DIGITOVER": d > b,
               "DIGITUNDER": d < b, "DIGITMATCH": d == b, "DIGITDIFF": d != b}.get(ct, False)
    elif ct in ("CALL", "CALLE", "RISE"):
        win = exit_ > entry if ct != "CALLE" else exit_ >= entry
    elif ct in ("PUT", "PUTE", "FALL"):
        win = exit_ < entry if ct != "PUTE" else exit_ <= entry
    elif ct == "HIGHER" and b1 is not None:
        win = exit_ > b1
    elif ct == "LOWER" and b1 is not None:
        win = exit_ < b1
    elif ct in ("ONETOUCH", "NOTOUCH") and b1 is not None:
        touched = any((p >= b1) if b1 >= entry else (p <= b1) for p in path)
        win = touched if ct == "ONETOUCH" else not touched
    elif ct in ("EXPIRYRANGE", "EXPIRYMISS") and hi is not None:
        inside = lo < exit_ < hi
        win = inside if ct == "EXPIRYRANGE" else not inside
    elif ct in ("RANGE", "UPORDOWN") and hi is not None:
        stayed = all(lo < p < hi for p in path)
        win = stayed if ct == "RANGE" else not stayed
    elif ct in ("RUNHIGH", "RUNLOW"):
        seq = [entry] + path
        win = all((b > a) if ct == "RUNHIGH" else (b < a) for a, b in zip(seq, seq[1:]))
    elif ct in ("ASIANU", "ASIAND"):
        avg = sum([entry] + path) / (len(path) + 1)
        win = exit_ > avg if ct == "ASIANU" else exit_ < avg
    elif ct in ("RESETCALL", "RESETPUT"):
        mid = path[(len(path) - 1) // 2] if path else entry
        bar = min(entry, mid) if ct == "RESETCALL" else max(entry, mid)
        win = exit_ > bar if ct == "RESETCALL" else exit_ < bar
    elif ct in ("TICKHIGH", "TICKLOW"):
        sel = int(float(o.get("selected_tick", 1)))
        if 1 <= sel <= len(path):
            target = path[sel - 1]
            win = (target == max(path) and path.count(target) == 1) if ct == "TICKHIGH" \
                else (target == min(path) and path.count(target) == 1)
    if win is None:                              # MULT/ACCU/TURBO etc. → legacy model
        return (paper_outcome(pos, exit_, pip_decimals), entry, exit_)
    return ((payout - stake) if win else -stake, entry, exit_)


class ExecutionManager:
    def __init__(self, deriv: DerivClient, sniper: ExecutionSniper) -> None:
        self.deriv = deriv
        self.sniper = sniper
        self.positions: Dict[str, Position] = {}
        self.closed: List[Position] = []
        self._monitors: Dict[str, asyncio.Task] = {}
        self.on_close = None                     # async callback(pos) — Autopilot memory
        self.realized_pnl: float = 0.0           # paper + live
        self.realized_paper: float = 0.0
        self.realized_live: float = 0.0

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

        from core.contracts import ContractError, is_allowed, selected_contracts
        if not is_allowed(contract_type):
            # Your contract selection is absolute — no agent or Autopilot bypass.
            log.warning("Refused %s on %s: not in your selected contracts (%s).",
                        contract_type, symbol, ", ".join(selected_contracts()))
            return None
        try:
            params = self.sniper.build_proposal_params(
                symbol, contract_type, stake, currency, overrides=overrides)
        except ContractError as exc:
            log.warning("Skipped %s on %s: %s", contract_type, symbol, exc)
            return None

        paper = settings.trading_mode is TradingMode.PAPER
        estimated = False

        # 1) Price it.
        try:
            proposal = await self.deriv.proposal(params)
        except Exception as exc:  # noqa: BLE001
            if paper and trade.get("spot") is not None:
                # The public market-data channel may not quote contracts. For a
                # paper trade, price it with a conservative estimate instead.
                log.warning("Proposal unavailable (%s); paper trade priced with "
                            "an estimated 1.90x payout.", exc)
                proposal = {"id": f"paper-est-{int(time.time()*1000)}",
                            "ask_price": stake, "payout": round(stake * 1.9, 2),
                            "spot": trade["spot"]}
                estimated = True
            else:
                log.warning("Proposal rejected for %s %s: %s",
                            symbol, contract_type, exc)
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
        if contract_id in self.positions:          # never let one order overwrite another
            contract_id = f"{contract_id}-{len(self.positions) + len(self.closed)}"
        now = time.time()
        pos = Position(
            contract_id=contract_id, symbol=symbol, contract_type=contract_type,
            stake=stake, buy_price=_num(receipt.get("buy_price")) or ask_price,
            entry_time=now, is_paper=is_paper,
            longcode=receipt.get("longcode", "") or proposal.get("longcode", ""),
            overrides=overrides,
            entry_spot=_num(proposal.get("spot")) or _num(trade.get("spot")),
            payout=_num(proposal.get("payout")),
            expiry_time=now + contract_duration_s(symbol, contract_type, overrides),
            estimated=estimated,
            transaction_id=(str(receipt["transaction_id"])
                            if receipt.get("transaction_id") else None),
            account_id=None if is_paper else getattr(self.deriv, "account_id", None),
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
                    pos.exit_spot = _num(poc.get("exit_tick") or poc.get("sell_spot")) or pos.exit_spot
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
                try:
                    await sub.unsubscribe()
                except Exception:  # noqa: BLE001
                    pass
        if pos.status != "closed":
            await self._poll_until_settled(pos)

    async def _poll_until_settled(self, pos: Position) -> None:
        """Backup when the live status stream fails: ask Deriv every few seconds."""
        deadline = (pos.expiry_time or time.time()) + 6 * 3600
        delay = 2.0
        while pos.status != "closed" and time.time() < deadline:
            try:
                poc = await self.deriv.open_contract(pos.contract_id)
                if poc:
                    pos.profit = _num(poc.get("profit")) or pos.profit
                    if poc.get("is_sold"):
                        pos.exit_spot = _num(poc.get("exit_tick") or poc.get("sell_spot")) or pos.exit_spot
                        await self._settle(pos, _num(poc.get("profit")) or 0.0, reason="settled")
                        return
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.debug("status poll for %s failed: %s", pos.contract_id, exc)
            await asyncio.sleep(delay)
            delay = min(30.0, delay * 1.5)

    async def _settle(self, pos: Position, profit: float, reason: str) -> None:
        if pos.status == "closed":
            return
        pos.status = "closed"
        pos.profit = profit
        pos.exit_reason = reason
        pos.closed_time = pos.closed_time or time.time()
        self.realized_pnl += profit
        if pos.is_paper:
            self.realized_paper += profit
        else:
            self.realized_live += profit
        if self.on_close is not None:
            try:
                await self.on_close(pos)
            except Exception as exc:  # noqa: BLE001
                log.debug("on_close hook failed: %s", exc)
        self.closed.append(pos)
        self.positions.pop(pos.contract_id, None)
        try:
            from engine.events import bus
            bus.emit("settle", f"{'✅ WON' if profit > 0 else '❌ LOST'} {pos.contract_type} {pos.symbol} "
                               f"{profit:+.2f} ({'paper' if pos.is_paper else 'live'}, "
                               f"{(pos.closed_time or time.time()) - pos.entry_time:.0f}s)",
                     symbol=pos.symbol, profit=round(profit, 2))
        except Exception:  # noqa: BLE001
            pass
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
