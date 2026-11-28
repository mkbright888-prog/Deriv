"""
engine.dashboard
────────────────
A live terminal dashboard (Rich) that reads a `SwarmState` and renders the swarm
in real time: header stats, the 20-agent vote board, the consensus verdict, open
positions, LLM/latency health, and a rolling log pane.

The dashboard is a pure reader — it never drives the loop. `main.py` runs its
`refresh` coroutine concurrently with `TradingLoop.start()`, both sharing the one
`SwarmState` instance.
"""
from __future__ import annotations

import logging
import time
from collections import deque
from typing import Deque, Optional

from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from engine.loop import SwarmState


# ── capture recent log lines for the log pane ─────────────────────────────────
class DashboardLogHandler(logging.Handler):
    def __init__(self, capacity: int = 200) -> None:
        super().__init__()
        self.records: Deque[tuple[int, str]] = deque(maxlen=capacity)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.records.append((record.levelno, self.format(record)))
        except Exception:
            pass


_LEVEL_STYLE = {
    logging.DEBUG: "dim", logging.INFO: "cyan", logging.WARNING: "yellow",
    logging.ERROR: "red", logging.CRITICAL: "bold white on red",
}


class Dashboard:
    def __init__(self, state: SwarmState) -> None:
        self.state = state
        self.console = Console()
        self.log_handler = DashboardLogHandler()
        self.log_handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
        logging.getLogger("deriv_swarm").addHandler(self.log_handler)

    # ── layout ───────────────────────────────────────────────────────────────
    def _layout(self) -> Layout:
        root = Layout()
        root.split_column(
            Layout(self._header(), name="header", size=3),
            Layout(name="body"),
            Layout(self._logs(), name="logs", size=9),
        )
        root["body"].split_row(
            Layout(self._votes(), name="votes", ratio=2),
            Layout(name="side", ratio=1),
        )
        root["body"]["side"].split_column(
            Layout(self._consensus(), name="consensus"),
            Layout(self._positions(), name="positions"),
            Layout(self._health(), name="health"),
        )
        return root

    def _header(self) -> Panel:
        s = self.state
        pnl = s.realized_pnl
        pnl_style = "green" if pnl >= 0 else "red"
        mode_style = "bold green" if s.mode == "paper" else "bold red blink"
        txt = Text()
        txt.append(" DERIV SWARM ", style="bold white on blue")
        txt.append(f"  mode=", style="dim")
        txt.append(f"{s.mode.upper()}", style=mode_style)
        txt.append(f"  cycle={s.cycle}", style="white")
        txt.append(f"  phase={s.phase}", style="magenta")
        txt.append(f"  focus={s.focus_symbol or '—'}", style="yellow")
        txt.append(f"  bal={s.balance:.2f}{s.currency}", style="white")
        txt.append(f"  realizedP/L=", style="dim")
        txt.append(f"{pnl:+.2f}", style=pnl_style)
        txt.append(f"  ping={s.ping_ms:.0f}ms",
                   style="green" if 0 < s.ping_ms < 400 else "red")
        return Panel(txt, border_style="blue")

    def _votes(self) -> Panel:
        t = Table(expand=True, show_edge=False, pad_edge=False)
        t.add_column("Sq", width=2, justify="center")
        t.add_column("Agent", ratio=3, no_wrap=True)
        t.add_column("Vote", width=6, justify="center")
        t.add_column("Conf", width=5, justify="right")
        t.add_column("Dir", width=11, no_wrap=True)
        t.add_column("Reasoning", ratio=4, no_wrap=True)

        for d in sorted(self.state.decisions, key=lambda x: (x.squad, x.agent_id)):
            if d.vetoes:
                vote, vstyle = "✖VETO", "bold red"
            elif d.approval:
                vote, vstyle = "✓", "green"
            elif d.error:
                vote, vstyle = "·", "dim"
            else:
                vote, vstyle = "✗", "yellow"
            conf_style = "green" if d.confidence >= 85 else \
                "yellow" if d.confidence >= 50 else "dim"
            t.add_row(
                str(d.squad), d.name or d.agent_id,
                Text(vote, style=vstyle),
                Text(f"{d.confidence:.0f}", style=conf_style),
                (d.recommended_contract or "")[:11],
                Text(d.reasoning[:70], style="dim"),
            )
        if not self.state.decisions:
            t.add_row("", "(waiting for first cycle…)", "", "", "", "")
        return Panel(t, title="20-Agent Vote Board", border_style="cyan")

    def _consensus(self) -> Panel:
        c = self.state.consensus
        if c is None:
            body: object = Text("No verdict yet this cycle.", style="dim")
            border = "grey50"
        else:
            border = "green" if c.approved else "red"
            lines = Text()
            head = c.headline()
            lines.append(head + "\n", style="bold green" if c.approved else "bold red")
            lines.append(f"weighted: {c.weighted_confidence:.1f}%  "
                         f"(need {self.state.consensus and '≥85'}%)\n", style="white")
            if c.tally:
                lines.append(
                    f"analysts: {c.tally.get('analytical_approving')}/"
                    f"{c.tally.get('analytical_total')} approve\n", style="cyan")
                dirs = c.tally.get("direction_counts", {})
                lines.append(f"directions: {dirs}\n", style="dim")
            if c.active_vetoes:
                lines.append(f"vetoes: {', '.join(c.active_vetoes)}\n", style="red")
            if c.trade:
                lines.append(
                    f"→ {c.trade['contract_type']} {c.trade['symbol']} "
                    f"stake={c.trade['stake']}\n", style="bold yellow")
            for r in c.reasons[-3:]:
                lines.append(f"• {r[:60]}\n", style="dim")
            body = lines
        return Panel(body, title="Consensus", border_style=border)

    def _positions(self) -> Panel:
        t = Table(expand=True, show_edge=False)
        t.add_column("Sym", no_wrap=True)
        t.add_column("Type", no_wrap=True)
        t.add_column("Stake", justify="right")
        t.add_column("P/L", justify="right")
        t.add_column("Age", justify="right")
        for p in self.state.positions:
            pstyle = "green" if p["profit"] >= 0 else "red"
            t.add_row(p["symbol"], p["type"], f"{p['stake']:.2f}",
                      Text(f"{p['profit']:+.2f}", style=pstyle), f"{p['age_s']}s")
        if not self.state.positions:
            t.add_row("—", "no open positions", "", "", "")
        return Panel(t, title="Open Positions", border_style="magenta")

    def _health(self) -> Panel:
        t = Table(expand=True, show_edge=False)
        t.add_column("Provider", no_wrap=True)
        t.add_column("State", no_wrap=True)
        t.add_column("Calls", justify="right")
        t.add_column("Fails", justify="right")
        for name, h in (self.state.llm_health or {}).items():
            if not h.get("enabled"):
                state, style = "disabled", "dim"
            elif h.get("in_cooldown"):
                state, style = "cooldown", "red"
            else:
                state, style = "ready", "green"
            t.add_row(name, Text(state, style=style),
                      str(h.get("total_calls", 0)), str(h.get("total_failures", 0)))
        if not self.state.llm_health:
            t.add_row("—", "no data", "", "")
        return Panel(t, title="LLM Health", border_style="blue")

    def _logs(self) -> Panel:
        recs = list(self.log_handler.records)[-7:]
        g = Text()
        for levelno, msg in recs:
            g.append(msg + "\n", style=_LEVEL_STYLE.get(levelno, "white"))
        if not recs:
            g.append("(logs will appear here)", style="dim")
        return Panel(g, title="Log", border_style="grey50")

    # ── run loop ─────────────────────────────────────────────────────────────
    async def refresh(self, interval: float = 0.25) -> None:
        import asyncio
        with Live(self._layout(), console=self.console, screen=True,
                  refresh_per_second=8, transient=False) as live:
            while self.state.running or self.state.cycle == 0:
                live.update(self._layout())
                await asyncio.sleep(interval)
                if not self.state.running and self.state.cycle > 0:
                    break
            live.update(self._layout())
