"""
engine.loop
───────────
The main trading loop — the heartbeat that runs the full workflow each cycle:

    1. Ingest  — refresh balance + latency; (periodically) refresh active_symbols
    2. Scan    — Squad 1 narrows the market → focus symbol (+ candidates)
    3. Data    — fetch multi-timeframe candles, ticks, contracts_for; compute
                 indicator snapshots for the focus symbol
    4. Analyse — Squad 2 (technical/quant) then Squad 3 strategists (10–13)
    5. Price   — request a live proposal for the leading contract
    6. Defend  — Squad 3 payout optimizer (14) + Squad 4 (macro/risk/correlation)
    7. Decide  — ConsensusEngine (veto → quorum → 85% threshold → coherence → judge)
    8. Execute — ExecutionManager fires the order and manages its lifecycle

Everything the dashboard shows is published to a `SwarmState` snapshot after each
phase, so the UI is a pure reader and the loop never blocks on rendering.
"""
from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from config import TradingMode, settings
from core.deriv_client import DerivClient
from core.llm_router import LLMRouter
from utils.logger import get_logger

from agents.base_agent import BaseTradingAgent
from agents.registry import Swarm, build_swarm
from agents.schemas import AgentDecision, MarketContext
from quant import indicators as ind
from engine.autopilot import (PerformanceMemory, adaptive_threshold, clamp_params,
                              native_limit_order, offer_for)
from engine.consensus import ConsensusEngine, ConsensusResult
from engine.execution import ExecutionManager
from engine.events import bus

log = get_logger(__name__)

# Timeframes fetched each cycle (Deriv granularity seconds).
TIMEFRAMES = [60, 300, 900, 3600, 14400]
CANDLE_COUNT = 200
TICK_COUNT = 1000          # digit statistics use up to 1000 ticks
SWEEP_EVERY_S = 45          # all-market sweep cadence (only stale prices re-checked)
FOCUS_REUSE_S = 1800      # Autopilot keeps its chosen market ~30 min (saves scanner calls)


@dataclass
class SwarmState:
    """Live snapshot the dashboard reads (updated in place by the loop)."""
    phase: str = "idle"
    cycle: int = 0
    running: bool = False
    mode: str = settings.trading_mode.value
    focus_symbol: Optional[str] = None
    candidates: List[str] = field(default_factory=list)
    balance: float = 0.0
    currency: str = "USD"
    start_balance: float = 0.0
    daily_pnl: float = 0.0
    realized_pnl: float = 0.0
    ping_ms: float = 0.0
    decisions: List[AgentDecision] = field(default_factory=list)
    consensus: Optional[ConsensusResult] = None
    positions: List[Dict[str, Any]] = field(default_factory=list)
    llm_health: Dict[str, Any] = field(default_factory=dict)
    last_action: str = ""
    cycle_started: float = 0.0

    @property
    def total_pnl(self) -> float:
        return self.balance - self.start_balance if self.start_balance else self.realized_pnl


class TradingLoop:
    def __init__(
        self,
        deriv: DerivClient,
        router: LLMRouter,
        swarm: Optional[Swarm] = None,
        *,
        focus_override: Optional[str] = None,
        on_update: Optional[Callable[["SwarmState"], None]] = None,
    ) -> None:
        self.deriv = deriv
        self.router = router
        self.swarm = swarm or build_swarm(router)
        self.consensus = ConsensusEngine(judge=self.swarm.judge)
        self.execution = ExecutionManager(deriv, self.swarm.sniper)
        self.memory = PerformanceMemory()          # controller attaches the store
        self.execution.on_close = self._on_close
        self.war_room = None                       # engine.war_room.WarRoom (main attaches)
        self.evolution = None                      # engine.evolution_engine.EvolutionEngine
        self.fast_lane = None                      # engine.fast_lane.FastLane
        self._last_sweep: Optional[tuple] = None   # (time, rows)
        self._bg: List[asyncio.Task] = []
        self._sweep_lock = asyncio.Lock()
        self._focus_cache: Optional[tuple] = None  # (symbol, chosen_at)
        self.autopilot_status: Dict[str, Any] = {}
        self._cli_focus = focus_override           # --symbol beats the panel setting
        self.on_update = on_update
        self.started_at = time.time()
        # Paper equity starts here (real account balance if connected, else
        # PAPER_BALANCE) and moves with simulated realized P/L.
        self._paper_start: Optional[float] = None

        self.state = SwarmState()
        self._stop = asyncio.Event()
        self._wake = asyncio.Event()              # cut the inter-cycle sleep short
        self._reconnect_requested = False
        self._reconnect_lock = asyncio.Lock()
        self._reconnect_task: Optional[asyncio.Task] = None
        self._live_day: Optional[tuple] = None    # (utc date, balance at day start)
        self._active_symbols: List[Dict[str, Any]] = []
        self._symbols_loaded_at = 0.0

    @property
    def focus_override(self) -> Optional[str]:
        """
        Live: CLI --symbol beats everything. With Autopilot on, the scanner
        agents choose the market; otherwise the FOCUS_SYMBOL setting applies.
        """
        if self._cli_focus:
            return self._cli_focus
        if settings.autopilot:
            return None
        return settings.focus_symbol or None

    async def _on_close(self, pos) -> None:
        await self.memory.record(pos)
        if self.evolution is not None:
            await self.evolution.on_close(pos)

    # ── lifecycle ────────────────────────────────────────────────────────────
    async def start(self) -> None:
        await self.deriv.connect()
        if getattr(self.deriv, "is_authenticated", False):
            try:
                auth = await self.deriv.authorize()
                self.state.balance = float(auth.get("balance") or 0.0)
                self.state.currency = auth.get("currency", self.state.currency)
            except Exception as exc:
                log.warning("Account details unavailable: %s", exc)
        if settings.trading_mode is TradingMode.PAPER:
            self._paper_start = self.state.balance or settings.paper_balance
            self.state.balance = self._paper_start
            log.info("Paper trading with virtual balance %.2f %s.",
                     self._paper_start, self.state.currency)
        self.state.start_balance = self.state.balance
        self.state.mode = settings.trading_mode.value
        self.state.running = True

        log.info("Trading loop starting in %s mode (focus=%s).",
                 self.state.mode, self.focus_override or "auto-scan")

        if self.war_room is not None:
            self._bg = [asyncio.create_task(self._sweep_forever(), name="sweep"),
                        asyncio.create_task(self._reconcile_open_trades(), name="reconcile")]
            if self.fast_lane is not None:
                self._bg.append(asyncio.create_task(self.fast_lane.pulse_forever(), name="pulse"))
        try:
            while not self._stop.is_set():
                self.state.cycle += 1
                self.state.cycle_started = time.time()
                try:
                    await self.run_cycle()
                except Exception as exc:
                    log.exception("Cycle %d failed: %s", self.state.cycle, exc)
                    self.state.last_action = f"cycle error: {exc}"
                self._publish("sleep")
                await self._sleep(settings.scan_interval_s)
        finally:
            self.state.running = False
            for t in self._bg:
                t.cancel()
            if self.fast_lane is not None:
                await self.fast_lane.stop()
            await self.execution.shutdown()
            log.info("Trading loop stopped after %d cycles.", self.state.cycle)

    async def stop(self) -> None:
        self._stop.set()

    def request_reconnect(self) -> None:
        """
        Reconnect Deriv (new login / account / logout) right away — don't wait
        for the current analysis cycle, which can take minutes. Safe because
        every caller switches to paper first, so no live order is in flight;
        any in-flight market-data request just fails and the cycle fails closed.
        """
        self._reconnect_requested = True
        self._wake.set()
        try:
            if self._reconnect_task is None or self._reconnect_task.done():
                self._reconnect_task = asyncio.create_task(self._do_reconnect())
        except RuntimeError:                       # no running event loop
            pass

    async def _do_reconnect(self) -> None:
        async with self._reconnect_lock:
            if not self._reconnect_requested:
                return
            self._reconnect_requested = False
            try:
                await self.deriv.reconnect()
            except Exception as exc:  # noqa: BLE001
                log.error("Reconnect failed: %s", exc)
            self._live_day = None
            self.state.start_balance = 0.0

    def wake(self) -> None:
        self._wake.set()

    async def _sleep(self, seconds: float) -> None:
        self._wake.clear()
        stop = asyncio.ensure_future(self._stop.wait())
        wake = asyncio.ensure_future(self._wake.wait())
        try:
            await asyncio.wait({stop, wake}, timeout=seconds,
                               return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in (stop, wake):
                t.cancel()

    # ── one full cycle ───────────────────────────────────────────────────────
    async def run_cycle(self) -> None:
        if self._reconnect_requested:
            self._publish("reconnect")
            await self._do_reconnect()
        ctx = MarketContext(timestamp=time.time())
        ctx.currency = self.state.currency
        bus.emit("cycle", f"🔁 War Room cycle #{self.state.cycle} starting")
        self.state.decisions = []
        self.state.consensus = None

        # 1) Ingest health + account + positions.
        await self._ingest(ctx)
        self._publish("ingest")

        # 2) Latency gate FIRST — don't waste LLM calls if we can't execute.
        health = self.swarm.get("api_health_latency")
        health_d = await health.analyze(ctx)
        ctx.prior_decisions.append(health_d)
        self.state.decisions = list(ctx.prior_decisions)
        if health_d.vetoes:
            self.state.last_action = f"skipped: {health_d.reasoning}"
            self._publish("health-veto")
            return

        # War Room: sweep EVERY open market at once, debate the ones with signals.
        if settings.war_room and self.war_room is not None:
            await self._sweep_cycle(ctx)
            return

        # 3) Scan → focus symbol.
        self._publish("scan")
        await self._select_focus(ctx)
        if not ctx.focus_symbol:
            self.state.last_action = "no tradeable focus symbol found"
            self._publish("no-focus")
            return
        self.state.focus_symbol = ctx.focus_symbol

        # 4) Market data for the focus symbol.
        self._publish("data")
        await self._load_market_data(ctx, ctx.focus_symbol)

        # Autopilot: share the bot's track record and set today's selectivity.
        ctx.extra["performance"] = self.memory.brief(ctx.focus_symbol)
        if settings.autopilot:
            thr, why = adaptive_threshold(self.memory)
            self.consensus.threshold_override = thr
            ctx.extra["threshold_reason"] = why
        else:
            self.consensus.threshold_override = None
            why = (f"{settings.consensus.analytical_confidence_threshold:.0f}% "
                   "(fixed setting)")
        self.autopilot_status = {"on": settings.autopilot,
                                 "threshold": self.consensus.threshold,
                                 "threshold_reason": why,
                                 "recent": self.memory.recent(20),
                                 "market": ctx.focus_symbol,
                                 "market_by": ("agents" if settings.autopilot and
                                               not self._cli_focus else "you")}

        # 5) Analytical squads 2 then 3 (strategists 10–13).
        self._publish("analyse")
        await self._run_agents(self.swarm.by_squad(2), ctx)
        strat_analytical = [a for a in self.swarm.by_squad(3)
                            if a.agent_id != "payout_iv_optimizer"]
        await self._run_agents(strat_analytical, ctx)
        self._apply_agent_parameters(ctx)

        # 6) Price the leading contract so payout/risk have a real proposal.
        self._publish("price")
        await self._request_proposal(ctx)

        # 7) Defensive squads: payout optimizer (14) + Squad 4.
        self._publish("defend")
        await self._run_agents([self.swarm.get("payout_iv_optimizer")], ctx)
        await self._run_agents(self.swarm.by_squad(4), ctx)
        self.state.decisions = list(ctx.prior_decisions)

        # 8) Consensus (+ judge).
        self._publish("consensus")
        result = await self.consensus.decide(ctx)
        self.state.consensus = result
        self.state.decisions = list(ctx.prior_decisions)

        if not result.approved:
            self.state.last_action = result.headline()
            self._publish("rejected")
            return

        # 9) Execute.
        await self._execute(ctx, result)

    async def _execute(self, ctx: MarketContext, result: ConsensusResult):
        if settings.trading_mode is TradingMode.LIVE and \
                not getattr(self.deriv, "is_authenticated", False):
            self.state.last_action = ("APPROVED but not placed: LIVE mode needs a "
                                      "logged-in Deriv account")
            self._publish("blocked")
            return
        tr = result.trade
        if any(p.symbol == tr["symbol"] and p.contract_type == tr["contract_type"]
               for p in self.execution.open_positions):
            self.state.last_action = (f"APPROVED {tr['contract_type']} {tr['symbol']} but already "
                                      "holding it (fast lane got there first)")
            bus.emit("gate", "🛡 " + self.state.last_action, symbol=tr["symbol"])
            return None
        t0 = time.perf_counter()
        self._publish("execute")
        quotes = ctx.ticks.get(result.trade["symbol"]) or []
        if quotes:
            result.trade["spot"] = quotes[-1]
        if settings.autopilot:
            lo = native_limit_order(result.trade["contract_type"],
                                    float(result.trade["stake"]),
                                    result.trade.get("overrides") or {})
            if lo:
                result.trade.setdefault("overrides", {})["limit_order"] = lo
            self.autopilot_status["last_trade_params"] = {
                k: v for k, v in (result.trade.get("overrides") or {}).items()}
        pos = await self.execution.execute(result.trade)
        ms = (time.perf_counter() - t0) * 1000
        if pos is None:
            self.state.last_action = f"APPROVED but execution failed ({result.direction})"
            bus.emit("error", f"✖ {result.trade['symbol']} {result.direction}: order failed", symbol=result.trade["symbol"])
        else:
            self.state.last_action = (
                f"{'PAPER ' if pos.is_paper else ''}FIRED {pos.contract_type} "
                f"{pos.symbol} stake={pos.stake:.2f}")
            bus.emit("fire", f"⚡ {'PAPER ' if pos.is_paper else ''}BOUGHT {pos.contract_type} {pos.symbol} "
                             f"stake {pos.stake:.2f} (War Room decision) — order {ms:.0f} ms",
                     symbol=pos.symbol, ms=round(ms))
        self.state.realized_pnl = self.execution.realized_pnl
        self.state.positions = self.execution.open_position_rows()
        self._publish("fired")
        return pos

    # ── all-market sweep → parallel War Rooms ────────────────────────────────
    async def _reconcile_open_trades(self) -> None:
        """Live trades opened before a restart: fetch their results from Deriv."""
        mem = getattr(self.war_room, "memory", None)
        if mem is None or not getattr(self.deriv, "is_authenticated", False):
            return
        from engine.execution import Position
        try:
            rows = await mem.query_trades(mode="live", closed_only=False, limit=200)
        except Exception as exc:  # noqa: BLE001
            log.debug("reconcile: memory unavailable: %s", exc)
            return
        known = set(self.execution.positions)
        pending = [r for r in rows if r.get("closed_at") is None and r.get("contract_id")
                   and str(r["contract_id"]) not in known]
        if not pending:
            return
        bus.emit("cycle", f"🔄 Recovering {len(pending)} live trade(s) opened before a restart — "
                          "fetching their results from Deriv")
        for r in pending:
            pos = Position(contract_id=str(r["contract_id"]), symbol=r["symbol"],
                           contract_type=r["contract_type"], stake=float(r.get("stake") or 0),
                           buy_price=float(r.get("stake") or 0), entry_time=float(r["opened_at"]),
                           is_paper=False, overrides=r.get("params") or {},
                           entry_spot=r.get("entry_spot"), payout=r.get("payout"),
                           expiry_time=time.time(), transaction_id=r.get("transaction_id"),
                           account_id=r.get("account_id"), memory_id=int(r["id"]))
            self.execution.positions[pos.contract_id] = pos
            asyncio.create_task(self.execution._poll_until_settled(pos))

    async def _do_sweep(self, base: MarketContext) -> List[Dict[str, Any]]:
        if self._sweep_lock.locked():
            # A sweep is already running — share its result, don't double the quotes.
            async with self._sweep_lock:
                return self._last_sweep[1] if self._last_sweep else []
        only = [self._cli_focus] if self._cli_focus else None
        async with self._sweep_lock:
            rows = await self.war_room.sweep(base, only=only)
            self._last_sweep = (time.time(), rows)
        if self.fast_lane is not None:
            self.fast_lane.update_watchlist(self.war_room.boards)
        return rows

    async def _sweep_forever(self) -> None:
        """Continuous all-market sweep, independent of the (slower) AI debates."""
        await asyncio.sleep(1.0)
        while not self._stop.is_set():
            try:
                if settings.war_room and self.war_room is not None:
                    if not self._active_symbols:
                        self._active_symbols = await self.deriv.active_symbols("brief")
                        self._symbols_loaded_at = time.time()
                    base = MarketContext(timestamp=time.time())
                    base.currency = self.state.currency
                    base.account_balance = self.state.balance
                    base.active_symbols = self._active_symbols
                    await self._do_sweep(base)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("Background sweep failed: %s", exc)
                bus.emit("error", f"Sweep failed: {str(exc)[:160]}")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=SWEEP_EVERY_S)
            except asyncio.TimeoutError:
                pass

    async def _sweep_cycle(self, base: MarketContext) -> None:
        wr = self.war_room
        self._publish("sweep")
        if self._last_sweep and time.time() - self._last_sweep[0] < 3 * SWEEP_EVERY_S + 300:
            rows = self._last_sweep[1]               # the background sweep is fresh
        else:
            rows = await self._do_sweep(base)
        if settings.autopilot:
            thr, why = adaptive_threshold(self.memory)
            self.consensus.threshold_override = thr
        else:
            self.consensus.threshold_override = None
            why = f"{settings.consensus.analytical_confidence_threshold:.0f}% (fixed setting)"
        picks = wr.pick_signals(rows, settings.max_war_rooms_per_cycle)
        st = wr.sweep_state
        self.state.candidates = [r["symbol"] for r in picks]
        self.autopilot_status = {"on": settings.autopilot, "threshold": self.consensus.threshold,
                                 "threshold_reason": why, "recent": self.memory.recent(20),
                                 "market": ", ".join(self.state.candidates) or
                                           f"none of {st.get('markets_open', 0)} signalled",
                                 "market_by": "all-market sweep"}
        if not picks:
            self.state.last_action = (f"Swept {st.get('markets_open', 0)} markets "
                                      f"({st.get('quotes', 0)} live prices): no signal.")
            self._publish("no-signal")
            return
        self.state.focus_symbol = picks[0]["symbol"]
        self._publish("war rooms")
        results = await asyncio.gather(*[self._market_session(base, r) for r in picks],
                                       return_exceptions=True)
        notes = []
        for r, res in zip(picks, results):
            if isinstance(res, Exception):
                log.error("War Room for %s failed: %s", r["symbol"], res)
                notes.append(f"{r['symbol']}: error")
            else:
                notes.append(f"{r['symbol']}: {res}")
        self.state.last_action = " · ".join(notes)
        self._publish("done")

    async def _market_session(self, base: MarketContext, row: Dict[str, Any]) -> str:
        sym = row["symbol"]
        ctx = MarketContext(timestamp=time.time())
        for k in ("currency", "account_balance", "open_positions", "daily_pnl", "active_symbols",
                  "deriv_ping_ms", "llm_health"):
            setattr(ctx, k, getattr(base, k))
        ctx.prior_decisions = [d for d in base.prior_decisions]     # latency gate vote
        ctx.focus_symbol = sym
        ctx.candidate_symbols = [sym]
        await self._load_market_data(ctx, sym)
        ctx.extra["performance"] = self.memory.brief(sym)
        await self._war_room_cycle(ctx, row)
        sess = ctx.extra.get("_wr_session") or {}
        return sess.get("outcome") or "passed"

    # ── the 40-agent War Room cycle (one market) ─────────────────────────────
    async def _war_room_cycle(self, ctx: MarketContext, row: Optional[Dict[str, Any]] = None) -> None:
        wr = self.war_room
        self._publish("war-room prep")
        if row is not None:
            await wr.prepare(ctx, payouts=row.get("payouts"), candidates=row.get("candidates"))
        else:
            await wr.prepare(ctx)

        # Original analysts (2 → 3) and the veteran desks (6/7/8) huddle at once.
        self._publish("huddles")
        strat = [a for a in self.swarm.by_squad(3) if a.agent_id != "payout_iv_optimizer"]

        async def originals():
            await self._run_agents(self.swarm.by_squad(2), ctx)
            await self._run_agents(strat, ctx)
        await asyncio.gather(originals(), wr.run_front(ctx, self._run_agents))
        self._apply_agent_parameters(ctx)

        # Floor debate → the room's single proposal (or a pass).
        self._publish("floor debate")
        final = await wr.floor(ctx)
        if not final:
            result = ConsensusResult(approved=False, reasons=[
                (wr.session(ctx).get("debate") or {}).get("rationale") or "the floor passed"])
            self.state.consensus = result
            wr.finish(ctx, result)
            self.state.last_action = "War Room: " + result.reasons[0]
            self._publish("rejected")
            return

        # Fresh price for the pick, then gates + psychology squad in parallel.
        self._publish("price")
        from core.contracts import ContractError
        try:
            params = self.swarm.sniper.build_proposal_params(
                ctx.focus_symbol, final["contract"], 1.0, ctx.currency, overrides=final["params"])
            prop = await self.deriv.proposal(params)
            if prop and prop.get("id"):
                ctx.proposals[final["contract"]] = prop
        except (ContractError, Exception) as exc:  # noqa: BLE001
            log.info("Fresh price for %s failed (%s); using the probe price.", final["contract"], exc)

        self._publish("defend")
        await asyncio.gather(
            self._run_agents([self.swarm.get("payout_iv_optimizer")], ctx),
            self._run_agents(self.swarm.by_squad(4), ctx),
            self._run_agents(self.swarm.by_squad(9), ctx))

        self._publish("consensus")
        result = await wr.decide(ctx, self.consensus.threshold_override)
        self.state.consensus = result
        self.state.decisions = list(ctx.prior_decisions)
        wr.finish(ctx, result)
        if not result.approved:
            self.state.last_action = "War Room: " + result.headline()
            self._publish("rejected")
            return
        pos = await self._execute(ctx, result)
        if pos is not None and self.evolution is not None:
            await self.evolution.record_open(pos, ctx, result)
            if final.get("exploration"):
                self.state.last_action += " (exploration, min stake)"

    # ── phase helpers ────────────────────────────────────────────────────────
    async def _ingest(self, ctx: MarketContext) -> None:
        try:
            ctx.deriv_ping_ms = await self.deriv.ping()
        except Exception:
            ctx.deriv_ping_ms = 0.0
        ctx.llm_health = self.router.health_snapshot()

        real_balance: Optional[float] = None
        try:
            bal = await self.deriv.get_balance()
            if "balance" in bal:
                real_balance = float(bal["balance"])
                ctx.currency = bal.get("currency", ctx.currency)
        except Exception as exc:
            log.debug("Balance refresh failed: %s", exc)

        if settings.trading_mode is TradingMode.PAPER:
            if self._paper_start is None:
                self._paper_start = real_balance or settings.paper_balance
            # Settle any paper contracts that have reached expiry first.
            await self._settle_paper_positions(ctx)
            self.state.balance = self._paper_start + self.execution.realized_paper
            self.state.daily_pnl = self.execution.realized_paper
            if not self.state.start_balance:
                self.state.start_balance = self._paper_start
        elif real_balance is not None:
            self.state.balance = real_balance
            today = time.strftime("%Y-%m-%d", time.gmtime())
            if self._live_day is None or self._live_day[0] != today:
                self._live_day = (today, real_balance)
            # Live daily P/L = change in the real account balance since UTC midnight
            # (or since this account was selected), so the drawdown guard works.
            self.state.daily_pnl = real_balance - self._live_day[1]
            if not self.state.start_balance:
                self.state.start_balance = real_balance
        ctx.account_balance = self.state.balance

        # Open positions snapshot (from our own tracker).
        ctx.open_positions = [
            {"symbol": p.symbol, "contract_type": p.contract_type,
             "contract_id": p.contract_id}
            for p in self.execution.open_positions
        ]
        ctx.daily_pnl = self.state.daily_pnl

        # Refresh the symbol universe at most every 5 minutes.
        if not self._active_symbols or (time.time() - self._symbols_loaded_at) > 300:
            try:
                self._active_symbols = await self.deriv.active_symbols("brief")
                self._symbols_loaded_at = time.time()
            except Exception as exc:
                log.warning("active_symbols refresh failed: %s", exc)
        ctx.active_symbols = self._active_symbols

        # State mirror.
        self.state.ping_ms = ctx.deriv_ping_ms
        self.state.llm_health = ctx.llm_health
        self.state.balance = ctx.account_balance
        self.state.currency = ctx.currency

    def _apply_agent_parameters(self, ctx: MarketContext) -> None:
        """
        Autopilot: take each strategist's chosen parameters, force them inside
        what Deriv offers for that contract, and use them for the trade.
        """
        if not settings.autopilot:
            return
        offers = ctx.focus_contracts()
        for d in ctx.prior_decisions:
            raw = (d.extra or {}).get("parameters")
            if d.squad != 3 or not d.recommended_contract or not isinstance(raw, dict):
                continue
            ct = d.recommended_contract.upper()
            clamped, notes = clamp_params(ct, raw, offer_for(offers, ct))
            d.extra.update(clamped)
            d.extra["chosen_parameters"] = clamped
            for n in notes:
                log.info("Autopilot adjusted %s's %s: %s", d.agent_id, ct, n)

    async def _settle_paper_positions(self, ctx: MarketContext) -> None:
        """Close paper contracts whose expiry has passed, settled on the real tick path."""
        from engine.execution import simulate_on_path
        now = time.time()
        due = [p for p in self.execution.open_positions
               if p.is_paper and p.expiry_time is not None and now >= p.expiry_time]
        for pos in due:
            pip = _pip_decimals(self._active_symbols, pos.symbol)
            try:
                resp = await self.deriv.ticks_history(
                    pos.symbol, count=5000, start=int(pos.entry_time) - 1, end="latest",
                    style="ticks")
                h = resp.get("history") or {}
                prices = [float(x) for x in h.get("prices") or []]
                times = [int(x) for x in h.get("times") or []]
            except Exception as exc:
                log.debug("Paper settle path for %s failed: %s", pos.symbol, exc)
                continue
            if not prices:
                continue
            res = simulate_on_path(pos, times, prices, pip) if times else None
            if res is None:
                if now - pos.expiry_time < 600:
                    continue                      # path not complete yet — next cycle
                from engine.execution import paper_outcome
                res = (paper_outcome(pos, prices[-1], pip), pos.entry_spot, prices[-1])
            profit, entry, exit_spot = res
            pos.entry_spot = entry if entry is not None else pos.entry_spot
            pos.exit_spot = exit_spot
            pos.closed_time = now
            await self.execution.settle_paper(pos, round(profit, 2))

    async def _select_focus(self, ctx: MarketContext) -> None:
        # Explicit override skips the scanner squad (cheaper, deterministic).
        if self.focus_override:
            ctx.focus_symbol = self.focus_override
            ctx.candidate_symbols = [self.focus_override]
            self.state.candidates = [self.focus_override]
            return

        open_syms = {s["symbol"] for s in ctx.active_symbols
                     if s.get("exchange_is_open") == 1}
        if settings.war_room and self.war_room is not None:
            # The War Room trades Digits and Options, which Deriv offers on its
            # synthetic indices — crypto/forex here are multiplier-only.
            synth = {s["symbol"] for s in ctx.active_symbols
                     if s.get("exchange_is_open") == 1 and (
                         s.get("market") == "synthetic_index"
                         or str(s.get("symbol", "")).startswith(("R_", "1HZ")))}
            open_syms = synth or open_syms
        fc = self._focus_cache
        if fc and time.time() - fc[1] < FOCUS_REUSE_S and fc[0] in open_syms:
            ctx.focus_symbol = fc[0]
            ctx.candidate_symbols = [fc[0]]
            self.state.candidates = [fc[0]]
            return

        await self._run_agents(self.swarm.by_squad(1), ctx)
        self.state.decisions = list(ctx.prior_decisions)

        # Tally scanner recommendations weighted by confidence.
        scores: Dict[str, float] = {}
        for d in ctx.prior_decisions:
            if d.squad == 1 and d.approval and d.recommended_asset in open_syms:
                scores[d.recommended_asset] = scores.get(d.recommended_asset, 0.0) + d.confidence
        ranked = sorted(scores, key=lambda s: scores[s], reverse=True)
        ctx.candidate_symbols = ranked[: settings.top_assets_to_analyse]

        if ctx.candidate_symbols:
            ctx.focus_symbol = ctx.candidate_symbols[0]
        else:
            # Fallback: a liquid default synthetic if available, else first open symbol.
            for pref in ("R_75", "R_100", "R_50"):
                if pref in open_syms:
                    ctx.focus_symbol = pref
                    break
            else:
                ctx.focus_symbol = next(iter(open_syms), None)
            ctx.candidate_symbols = [ctx.focus_symbol] if ctx.focus_symbol else []
        self.state.candidates = ctx.candidate_symbols
        if ctx.focus_symbol:
            self._focus_cache = (ctx.focus_symbol, time.time())

    async def _load_market_data(self, ctx: MarketContext, symbol: str) -> None:
        # Pip precision for digit math.
        ctx.pip_decimals[symbol] = _pip_decimals(ctx.active_symbols, symbol)

        # Candles across timeframes (concurrent).
        async def _fetch_candles(g: int):
            try:
                resp = await self.deriv.ticks_history(
                    symbol, count=CANDLE_COUNT, style="candles", granularity=g)
                return g, ind.candles_to_frame(resp.get("candles", []))
            except Exception as exc:
                log.debug("candles %s/%ds failed: %s", symbol, g, exc)
                return g, None

        results = await asyncio.gather(*[_fetch_candles(g) for g in TIMEFRAMES])
        ctx.candles[symbol] = {g: f for g, f in results if f is not None}
        ctx.indicators[symbol] = {
            g: ind.summarize(f) for g, f in ctx.candles[symbol].items()
        }

        # Raw ticks for micro-structure + digit stats.
        try:
            resp = await self.deriv.ticks_history(
                symbol, count=TICK_COUNT, style="ticks")
            hist = resp.get("history", {})
            ctx.ticks[symbol] = [float(p) for p in hist.get("prices", [])]
        except Exception as exc:
            log.debug("ticks %s failed: %s", symbol, exc)
            ctx.ticks[symbol] = []

        # Contract catalogue.
        try:
            ctx.contracts_for[symbol] = await self.deriv.contracts_for(symbol)
        except Exception as exc:
            log.debug("contracts_for %s failed: %s", symbol, exc)
            ctx.contracts_for[symbol] = {}

    async def _request_proposal(self, ctx: MarketContext) -> None:
        """Price the leading contract from the strategists so payout/risk can judge."""
        leading = self._leading_contract(ctx.prior_decisions)
        if not leading or not ctx.focus_symbol:
            return
        provisional_stake = max(settings.risk.min_stake, 1.0)
        from core.contracts import ContractError
        try:
            params = self.swarm.sniper.build_proposal_params(
                ctx.focus_symbol, leading, provisional_stake, ctx.currency,
                overrides=self._leading_overrides(ctx.prior_decisions, leading))
        except ContractError as exc:
            log.info("Can't price %s yet: %s", leading, exc)
            return
        try:
            proposal = await self.deriv.proposal(params)
            if proposal and proposal.get("id"):
                ctx.proposals[leading] = proposal
                return
        except Exception as exc:
            log.debug("proposal for %s %s failed: %s", ctx.focus_symbol, leading, exc)
        if settings.trading_mode is TradingMode.PAPER:
            # Public channel may not quote contracts; give paper mode a clearly
            # labelled estimate so the payout/risk agents can still reason.
            ctx.proposals[leading] = {
                "id": "paper-estimate", "ask_price": provisional_stake,
                "payout": round(provisional_stake * 1.9, 2), "estimated": True}

    async def _run_agents(self, agents: List[BaseTradingAgent],
                          ctx: MarketContext) -> List[AgentDecision]:
        agents = [a for a in agents if a is not None]
        results = await asyncio.gather(*[a.analyze(ctx) for a in agents])
        ctx.prior_decisions.extend(results)
        self.state.decisions = list(ctx.prior_decisions)
        if self.on_update:
            self._publish(self.state.phase)
        return results

    # ── small helpers ────────────────────────────────────────────────────────
    @staticmethod
    def _leading_contract(decisions: List[AgentDecision]) -> Optional[str]:
        votes: Dict[str, float] = {}
        for d in decisions:
            if d.squad == 3 and not d.is_veto and d.approval and d.recommended_contract:
                key = d.recommended_contract.upper()
                votes[key] = votes.get(key, 0.0) + d.confidence
        if votes:
            return max(votes, key=lambda k: votes[k])
        # Fall back to a plain directional view from squad 2.
        dir_votes: Dict[str, float] = {}
        for d in decisions:
            if d.squad == 2 and d.approval and d.recommended_contract in ("CALL", "PUT"):
                dir_votes[d.recommended_contract] = \
                    dir_votes.get(d.recommended_contract, 0.0) + d.confidence
        return max(dir_votes, key=lambda k: dir_votes[k]) if dir_votes else None

    @staticmethod
    def _leading_overrides(decisions: List[AgentDecision], contract: str) -> Dict[str, Any]:
        o: Dict[str, Any] = {}
        for d in decisions:
            if d.squad == 3 and d.recommended_contract.upper() == contract.upper():
                for k in ("duration", "duration_unit", "barrier", "digit",
                          "multiplier", "growth_rate", "take_profit_pct",
                          "stop_loss_pct"):
                    if k in d.extra:
                        o[k] = d.extra[k]
        return o

    def _publish(self, phase: str) -> None:
        self.state.phase = phase
        self.state.positions = self.execution.open_position_rows()
        self.state.realized_pnl = self.execution.realized_pnl
        if self.on_update:
            try:
                self.on_update(self.state)
            except Exception as exc:
                log.debug("dashboard update failed: %s", exc)


def _pip_decimals(active_symbols: List[Dict[str, Any]], symbol: str) -> int:
    for s in active_symbols:
        if s.get("symbol") == symbol:
            pip = s.get("pip")
            try:
                return max(0, int(round(-math.log10(float(pip)))))
            except (TypeError, ValueError):
                return 2
    return 2
