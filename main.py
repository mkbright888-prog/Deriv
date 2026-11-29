"""
main.py  —  Deriv Multi-Agent Trading Swarm entrypoint
──────────────────────────────────────────────────────
Wires the Deriv client, LLM router, 20-agent swarm, consensus engine, execution
manager and live dashboard into one runnable system.

Usage
─────
    python main.py                      # paper mode, auto-scan, live dashboard
    python main.py --symbol R_75        # force a focus symbol (skips scanners)
    python main.py --cycles 3           # run 3 cycles then exit
    python main.py --no-dashboard       # plain logging (good for servers/CI)
    python main.py --mode live          # REAL orders (requires a funded token)

Safety: defaults to paper mode. Live mode refuses to start without a Deriv token
and prints a confirmation banner. Ctrl-C stops the loop gracefully.
"""
from __future__ import annotations

import argparse
import asyncio
import signal
import sys

from config import TradingMode, settings
from core.deriv_client import DerivClient
from core.llm_router import LLMRouter
from engine.loop import TradingLoop
from utils.logger import get_logger

log = get_logger(__name__)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Deriv Multi-Agent Trading Swarm")
    p.add_argument("--mode", choices=["paper", "live"], default=None,
                   help="override TRADING_MODE (default: from .env, else paper)")
    p.add_argument("--symbol", default=None,
                   help="force focus symbol (e.g. R_75); skips Squad-1 scanners")
    p.add_argument("--cycles", type=int, default=0,
                   help="run N cycles then exit (0 = run until Ctrl-C)")
    p.add_argument("--no-dashboard", action="store_true",
                   help="disable the Rich dashboard; log to stderr instead")
    p.add_argument("--interval", type=float, default=None,
                   help="override scan interval (seconds)")
    p.add_argument("--web", action="store_true",
                   help="serve the web dashboard on $PORT (for cloud hosting)")
    p.add_argument("--login", action="store_true",
                   help="sign in with Deriv (OAuth) to save a token, then exit")
    p.add_argument("--setup", action="store_true",
                   help="open the interactive credential setup, then exit")
    return p.parse_args()


def _apply_overrides(args: argparse.Namespace) -> None:
    # `settings` is a frozen dataclass built at import time, so CLI overrides
    # must patch the live object (setting env vars here would be too late).
    if args.mode:
        object.__setattr__(settings, "trading_mode", TradingMode(args.mode))
    if args.interval:
        object.__setattr__(settings, "scan_interval_s", args.interval)


async def _run(args: argparse.Namespace) -> int:
    # Validate configuration up front.
    want_trading = (args.mode == "live") or settings.trading_mode is TradingMode.LIVE
    issues = settings.validate(require_llm=True, require_trading=want_trading)
    if issues:
        for i in issues:
            log.error("Config problem: %s", i)
        if want_trading:
            log.error("Refusing to start in LIVE mode with configuration problems.")
            return 2
        log.warning("Continuing despite config warnings (paper/analysis mode).")

    if settings.trading_mode is TradingMode.LIVE:
        log.warning("⚠  LIVE MODE — real orders will be placed on account %s.",
                    "***" )

    router = LLMRouter()
    deriv = DerivClient()
    from agents.registry import build_full_swarm
    from core.memory_db import MemoryDB
    from engine.evolution_engine import EvolutionEngine
    from engine.war_room import WarRoom
    from intel.external_intel import ExternalIntel
    swarm = build_full_swarm(router)              # all 40 agents
    loop = TradingLoop(deriv, router, swarm=swarm, focus_override=args.symbol)
    memory_db = MemoryDB()                        # Postgres if DATABASE_URL, else SQLite
    try:
        await memory_db.init()
    except Exception as exc:  # noqa: BLE001
        log.error("Trade memory unavailable (%s) — the War Room runs without learning.", exc)
        memory_db = None
    intel = ExternalIntel()
    loop.war_room = WarRoom(swarm, deriv, router, memory=memory_db, intel=intel)
    loop.evolution = EvolutionEngine(memory_db, deriv, router, war_room=loop.war_room)
    from engine.fast_lane import FastLane
    loop.fast_lane = FastLane(loop)               # millisecond execution on live prices

    # Optional cycle cap.
    if args.cycles > 0:
        async def _cap():
            while loop.state.cycle < args.cycles:
                await asyncio.sleep(0.2)
            await loop.stop()
        asyncio.create_task(_cap())

    # Signal handling for graceful shutdown.
    stop_requested = asyncio.Event()

    def _request_stop(*_):
        stop_requested.set()
        asyncio.get_event_loop().call_soon_threadsafe(
            lambda: asyncio.ensure_future(loop.stop()))

    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                asyncio.get_running_loop().add_signal_handler(sig, _request_stop)
            except (NotImplementedError, RuntimeError):
                pass  # Windows / no event loop signal support

        if args.web:
            # Web dashboard (for cloud hosting). Keep the page up even if the
            # trading loop crashes, and restart the loop with backoff.
            import os
            from engine.control import Controller
            from engine.web import Dashboard as WebDashboard
            controller = Controller(loop, router)
            await controller.startup()        # restore settings + Deriv login first
            web_dash = WebDashboard(loop, controller)
            port = int(os.environ.get("PORT", "8080"))

            async def _loop_forever() -> None:
                delay = 5.0
                while not stop_requested.is_set():
                    try:
                        await loop.start()
                        if args.cycles > 0 or stop_requested.is_set():
                            return
                    except Exception as exc:  # noqa: BLE001
                        log.error("Trading loop crashed: %s — restarting in %.0fs",
                                  exc, delay)
                        loop.state.last_action = f"loop error: {exc}"
                        loop._stop.clear()
                        await asyncio.sleep(delay)
                        delay = min(delay * 2, 120.0)

            await asyncio.gather(_loop_forever(),
                                 web_dash.serve(port, stop_event=stop_requested))
        elif args.no_dashboard:
            await loop.start()
        else:
            from engine.dashboard import Dashboard
            dash = Dashboard(loop.state)
            await asyncio.gather(loop.start(), dash.refresh())
    finally:
        await loop.stop()
        try:
            await loop.evolution.drain()
            await intel.aclose()
            if memory_db is not None:
                await memory_db.close()
        except Exception:  # noqa: BLE001
            pass
        await deriv.close()
        await router.aclose()

    # Summary.
    st = loop.state
    log.info("Session over: %d cycles, realized P/L=%.2f %s, %d open position(s).",
             st.cycle, st.realized_pnl, st.currency, len(st.positions))
    return 0


def main() -> None:
    args = _parse_args()

    # Credential helpers run and exit before any trading machinery spins up.
    if args.setup:
        import configure
        configure.menu()
        sys.exit(0)
    if args.login:
        import configure
        configure.cmd_login()
        sys.exit(0)

    _apply_overrides(args)
    try:
        rc = asyncio.run(_run(args))
    except KeyboardInterrupt:
        rc = 0
    sys.exit(rc)


if __name__ == "__main__":
    main()
