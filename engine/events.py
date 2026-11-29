"""
engine.events
─────────────
One live feed of everything the system thinks and does: sweep results, price
checks, agent huddles, debate lines, vetoes, guardrail decisions, orders and
their latency. The dashboard streams it (Server-Sent Events) as it happens.

    from engine.events import bus
    bus.emit("fire", "⚡ BUY DIGITEVEN R_50 …", symbol="R_50", ms=184)
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from typing import Any, Deque, Dict, List, Set

# kind → what the dashboard filters on
KINDS = ("cycle", "sweep", "market", "price", "pulse", "signal", "gate", "fire",
         "settle", "huddle", "debate", "vote", "veto", "decision", "learn", "error")


class EventBus:
    def __init__(self, maxlen: int = 800) -> None:
        self.buf: Deque[Dict[str, Any]] = deque(maxlen=maxlen)
        self.seq = 0
        self._subs: Set[asyncio.Queue] = set()
        self.counts: Dict[str, int] = {}

    def emit(self, kind: str, text: str, **data: Any) -> Dict[str, Any]:
        self.seq += 1
        ev = {"id": self.seq, "t": round(time.time(), 3), "kind": kind, "text": text[:400]}
        for k, v in data.items():
            if v is not None:
                ev[k] = v
        self.buf.append(ev)
        self.counts[kind] = self.counts.get(kind, 0) + 1
        for q in list(self._subs):
            try:
                q.put_nowait(ev)
            except asyncio.QueueFull:          # a slow browser never blocks trading
                pass
        return ev

    def since(self, after: int = 0, limit: int = 200) -> List[Dict[str, Any]]:
        return [e for e in self.buf if e["id"] > after][-limit:]

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=1000)
        self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subs.discard(q)


bus = EventBus()
