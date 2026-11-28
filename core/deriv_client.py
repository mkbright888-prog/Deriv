"""
core.deriv_client
─────────────────
Async wrapper around the Deriv WebSocket API v3.

    wss://ws.derivws.com/websockets/v3?app_id=APP_ID

What it gives you
─────────────────
* A single multiplexed connection with a background reader that dispatches every
  inbound frame either to the Future that is awaiting a one-shot reply (matched
  by `req_id`) or to the Queue feeding an active subscription.
* App-level ping keepalive + round-trip latency measurement (for Agent 18).
* Automatic reconnect with exponential backoff, re-authorization, and *replay*
  of all active subscriptions so streams survive a dropped socket.
* Typed high-level helpers for the calls the swarm needs:
      authorize, balance, active_symbols, contracts_for, ticks_history (candles),
      subscribe_ticks, subscribe_candles, proposal, buy,
      subscribe_open_contract, forget / forget_all.

Everything is `async`.  Streaming helpers return a `Subscription` object you can
`async for` over.

    client = DerivClient()
    await client.connect()
    await client.authorize()                       # uses DERIV_API_TOKEN
    syms = await client.active_symbols()
    sub = await client.subscribe_ticks("R_75")
    async for tick in sub:
        print(tick["tick"]["quote"])
        if ...: await sub.unsubscribe(); break
    await client.close()
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional

import websockets
from websockets.exceptions import ConnectionClosed

from config import settings
from utils.logger import get_logger

log = get_logger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
#  Errors
# ══════════════════════════════════════════════════════════════════════════════
class DerivError(RuntimeError):
    """A Deriv API `error` object came back for one of our requests."""

    def __init__(self, code: str, message: str, echo: Optional[dict] = None) -> None:
        super().__init__(f"Deriv API error [{code}]: {message}")
        self.code = code
        self.message = message
        self.echo = echo or {}


class DerivConnectionError(RuntimeError):
    """The socket is not usable (never connected, or permanently dropped)."""


# ══════════════════════════════════════════════════════════════════════════════
#  Subscription handle
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class Subscription:
    """
    An async-iterable stream of Deriv messages for a single `subscribe` request.

    * `.id`            — Deriv's subscription id (set once the first frame arrives)
    * `async for msg`  — yields each inbound frame (dict) for this stream
    * `.unsubscribe()` — tells Deriv to `forget` the stream and closes the queue
    """
    req_id: int
    request: Dict[str, Any]                 # original payload (for reconnect replay)
    _client: "DerivClient"
    id: Optional[str] = None
    _queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=1000))
    _closed: bool = False

    def __aiter__(self) -> AsyncIterator[Dict[str, Any]]:
        return self._iterator()

    async def _iterator(self) -> AsyncIterator[Dict[str, Any]]:
        while True:
            msg = await self._queue.get()
            if msg is _STREAM_SENTINEL:
                return
            yield msg

    async def get(self) -> Dict[str, Any]:
        """Await the next single frame (alternative to `async for`)."""
        msg = await self._queue.get()
        if msg is _STREAM_SENTINEL:
            raise StopAsyncIteration
        return msg

    async def _put(self, msg: Any) -> None:
        if self._closed:
            return
        try:
            self._queue.put_nowait(msg)
        except asyncio.QueueFull:
            # Drop the oldest frame to keep the freshest data flowing.
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
            self._queue.put_nowait(msg)

    async def unsubscribe(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self._client._drop_subscription(self)
        await self._put(_STREAM_SENTINEL)


_STREAM_SENTINEL = object()


# ══════════════════════════════════════════════════════════════════════════════
#  The client
# ══════════════════════════════════════════════════════════════════════════════
class DerivClient:
    def __init__(
        self,
        app_id: Optional[str] = None,
        endpoint: Optional[str] = None,
        api_token: Optional[str] = None,
    ) -> None:
        cfg = settings.deriv
        self.app_id = app_id or cfg.app_id
        self.endpoint = endpoint or cfg.endpoint
        self.api_token = api_token or cfg.api_token
        self._cfg = cfg

        self._ws: Optional[websockets.WebSocketClientProtocol] = None
        self._req_id = 0
        self._pending: Dict[int, asyncio.Future] = {}        # req_id → Future (one-shot)
        self._subs: Dict[int, Subscription] = {}             # req_id → Subscription
        self._subs_by_id: Dict[str, Subscription] = {}       # deriv sub id → Subscription

        self._reader_task: Optional[asyncio.Task] = None
        self._keepalive_task: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()                          # serialises (re)connects
        self._closing = False
        self._authorized = False
        self._connected_evt = asyncio.Event()

        # Latency telemetry (Agent 18)
        self.last_ping_ms: float = 0.0
        self.balance: Optional[float] = None
        self.currency: str = cfg.default_currency
        self.loginid: Optional[str] = None

    # ── connection lifecycle ─────────────────────────────────────────────────
    @property
    def url(self) -> str:
        return f"{self.endpoint}?app_id={self.app_id}"

    @property
    def is_connected(self) -> bool:
        return self._ws is not None and self._connected_evt.is_set()

    async def connect(self) -> None:
        """Open the socket and start the reader + keepalive tasks."""
        async with self._lock:
            if self.is_connected:
                return
            await self._open_socket()

    async def _open_socket(self) -> None:
        # Browser-like headers so Cloudflare doesn't reject us as a bot (HTTP 520).
        headers = {
            "User-Agent": self._cfg.ws_user_agent,
            "Origin": self._cfg.ws_origin,
        }
        # Try the configured endpoint first, then known alternates.
        endpoints = self._cfg.endpoints
        last_exc: Optional[Exception] = None
        for ep in endpoints:
            url = f"{ep}?app_id={self.app_id}"
            try:
                log.info("Connecting to %s", url)
                self._ws = await self._ws_connect(url, headers)
                self.endpoint = ep            # stick with whichever worked
                break
            except Exception as exc:
                last_exc = exc
                log.warning("Connect to %s failed: %s: %s",
                            ep, type(exc).__name__, str(exc)[:120])
        else:
            raise DerivConnectionError(
                f"could not connect to any Deriv endpoint ({len(endpoints)} tried). "
                f"Last error: {last_exc}")

        self._connected_evt.set()
        self._closing = False

        # (Re)start background tasks.
        # (continued below)
        await self._start_background_tasks()

    async def _ws_connect(self, url: str, headers: Dict[str, str]):
        """
        Open one websocket, passing custom headers. The header kwarg was renamed
        between websockets versions (`extra_headers` → `additional_headers`), so
        try the modern name first and fall back for older installs.
        """
        common = dict(
            ping_interval=None,            # we run our own app-level ping
            max_size=4 * 1024 * 1024,      # 4 MB frames (large active_symbols)
            open_timeout=15,
        )
        try:
            return await websockets.connect(url, additional_headers=headers, **common)
        except TypeError:
            # Older websockets (<14) used extra_headers.
            return await websockets.connect(url, extra_headers=headers, **common)

    async def _start_background_tasks(self) -> None:
        if self._reader_task is None or self._reader_task.done():
            self._reader_task = asyncio.create_task(self._reader_loop(), name="deriv-reader")
        if self._keepalive_task is None or self._keepalive_task.done():
            self._keepalive_task = asyncio.create_task(self._keepalive_loop(), name="deriv-keepalive")

        log.info("WebSocket connected.")

    async def close(self) -> None:
        """Gracefully tear everything down."""
        self._closing = True
        self._connected_evt.clear()

        for task in (self._keepalive_task, self._reader_task):
            if task and not task.done():
                task.cancel()
        for task in (self._keepalive_task, self._reader_task):
            if task:
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass

        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None

        # Fail any still-pending one-shot requests.
        for fut in list(self._pending.values()):
            if not fut.done():
                fut.set_exception(DerivConnectionError("client closed"))
        self._pending.clear()

        # Close any open subscriptions.
        for sub in list(self._subs.values()):
            await sub._put(_STREAM_SENTINEL)
        self._subs.clear()
        self._subs_by_id.clear()
        log.info("Deriv client closed.")

    async def __aenter__(self) -> "DerivClient":
        await self.connect()
        return self

    async def __aexit__(self, *_exc) -> None:
        await self.close()

    # ── background reader ────────────────────────────────────────────────────
    async def _reader_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    log.warning("Dropping non-JSON frame: %r", raw[:120])
                    continue
                self._dispatch(msg)
        except ConnectionClosed as exc:
            log.warning("WebSocket closed (code=%s). %s",
                        getattr(exc, "code", "?"),
                        "shutting down" if self._closing else "will reconnect")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            log.error("Reader loop crashed: %s", exc)
        finally:
            self._connected_evt.clear()
            if not self._closing:
                asyncio.create_task(self._reconnect())

    def _dispatch(self, msg: Dict[str, Any]) -> None:
        """Route a single inbound frame to its waiter(s)."""
        req_id = msg.get("req_id")
        sub_info = msg.get("subscription") or {}
        sub_id = sub_info.get("id")

        # Register the Deriv subscription id against our Subscription the first
        # time we see it, so a later `forget`/error can find it.
        if sub_id and req_id in self._subs:
            sub = self._subs[req_id]
            if sub.id is None:
                sub.id = sub_id
                self._subs_by_id[sub_id] = sub

        # Streaming frame → push to the subscription queue.
        if req_id in self._subs:
            sub = self._subs[req_id]
            if "error" in msg:
                err = msg["error"]
                log.warning("Subscription %s error [%s]: %s",
                            sub.id, err.get("code"), err.get("message"))
                asyncio.create_task(sub._put(_STREAM_SENTINEL))
                self._subs.pop(req_id, None)
                if sub.id:
                    self._subs_by_id.pop(sub.id, None)
            else:
                asyncio.create_task(sub._put(msg))
            return

        # One-shot reply → resolve the awaiting Future.
        fut = self._pending.pop(req_id, None)
        if fut is not None and not fut.done():
            if "error" in msg:
                err = msg["error"]
                fut.set_exception(DerivError(
                    err.get("code", "unknown"), err.get("message", ""), echo=msg))
            else:
                fut.set_result(msg)
            return

        # Unmatched frame (e.g. a late stream update after forget) — ignore quietly.
        if req_id is not None:
            log.debug("Unmatched frame req_id=%s msg_type=%s", req_id, msg.get("msg_type"))

    # ── keepalive / latency ──────────────────────────────────────────────────
    async def _keepalive_loop(self) -> None:
        try:
            while not self._closing:
                await asyncio.sleep(self._cfg.ping_interval_s)
                if not self.is_connected:
                    continue
                try:
                    await self.ping()
                except Exception as exc:
                    log.debug("Keepalive ping failed: %s", exc)
        except asyncio.CancelledError:
            raise

    async def ping(self) -> float:
        """Round-trip an app-level ping; returns latency in ms (also cached)."""
        started = time.perf_counter()
        await self.send({"ping": 1})
        self.last_ping_ms = (time.perf_counter() - started) * 1000.0
        return self.last_ping_ms

    # ── reconnect + resubscribe ──────────────────────────────────────────────
    async def _reconnect(self) -> None:
        if self._closing:
            return
        async with self._lock:
            if self.is_connected or self._closing:
                return
            attempt = 0
            delay = self._cfg.reconnect_base_delay_s
            while attempt < self._cfg.reconnect_max_attempts and not self._closing:
                attempt += 1
                try:
                    log.info("Reconnect attempt %d/%d in %.1fs",
                             attempt, self._cfg.reconnect_max_attempts, delay)
                    await asyncio.sleep(delay)
                    await self._open_socket()
                    if self._authorized and self.api_token:
                        await self._do_authorize(self.api_token)
                    await self._replay_subscriptions()
                    log.info("Reconnected and restored %d subscription(s).",
                             len(self._subs))
                    return
                except Exception as exc:
                    log.warning("Reconnect attempt %d failed: %s", attempt, exc)
                    delay = min(delay * 2, self._cfg.reconnect_max_delay_s)

            log.error("Giving up after %d reconnect attempts.",
                      self._cfg.reconnect_max_attempts)
            for sub in list(self._subs.values()):
                await sub._put(_STREAM_SENTINEL)

    async def _replay_subscriptions(self) -> None:
        """Re-issue every active subscription on a fresh socket."""
        old = list(self._subs.values())
        self._subs.clear()
        self._subs_by_id.clear()
        for sub in old:
            new_req_id = self._next_req_id()
            sub.req_id = new_req_id
            sub.id = None
            payload = dict(sub.request)
            payload["req_id"] = new_req_id
            self._subs[new_req_id] = sub
            await self._raw_send(payload)

    # ── low-level send ───────────────────────────────────────────────────────
    def _next_req_id(self) -> int:
        self._req_id += 1
        return self._req_id

    async def _raw_send(self, payload: Dict[str, Any]) -> None:
        if self._ws is None or not self._connected_evt.is_set():
            raise DerivConnectionError("socket not connected")
        await self._ws.send(json.dumps(payload))

    async def send(
        self, payload: Dict[str, Any], *, timeout: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Send a one-shot request and await its matching reply.
        Adds `req_id` automatically.  Raises DerivError on an API error.
        """
        if not self.is_connected:
            # Allow a lazy connect so callers can `send` without manual connect().
            await self.connect()

        req_id = self._next_req_id()
        payload = {**payload, "req_id": req_id}
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        self._pending[req_id] = fut

        await self._raw_send(payload)
        try:
            return await asyncio.wait_for(
                fut, timeout=timeout or self._cfg.request_timeout_s)
        except asyncio.TimeoutError:
            self._pending.pop(req_id, None)
            raise DerivConnectionError(
                f"request timed out after {timeout or self._cfg.request_timeout_s}s "
                f"(msg_type={next(iter(payload))})"
            )

    async def _subscribe(self, payload: Dict[str, Any]) -> Subscription:
        """Send a `subscribe:1` request and return a Subscription handle."""
        if not self.is_connected:
            await self.connect()

        req_id = self._next_req_id()
        full = {**payload, "subscribe": 1, "req_id": req_id}
        sub = Subscription(req_id=req_id, request=full, _client=self)
        self._subs[req_id] = sub
        await self._raw_send(full)
        return sub

    async def _drop_subscription(self, sub: Subscription) -> None:
        self._subs.pop(sub.req_id, None)
        if sub.id:
            self._subs_by_id.pop(sub.id, None)
            try:
                await self.send({"forget": sub.id})
            except (DerivError, DerivConnectionError) as exc:
                log.debug("forget %s failed (already gone?): %s", sub.id, exc)

    # ══════════════════════════════════════════════════════════════════════════
    #  High-level API
    # ══════════════════════════════════════════════════════════════════════════
    async def authorize(self, token: Optional[str] = None) -> Dict[str, Any]:
        token = token or self.api_token
        if not token:
            raise DerivConnectionError(
                "No API token provided (set DERIV_API_TOKEN or pass token=).")
        return await self._do_authorize(token)

    async def _do_authorize(self, token: str) -> Dict[str, Any]:
        resp = await self.send({"authorize": token})
        auth = resp.get("authorize", {})
        self._authorized = True
        self.api_token = token
        self.loginid = auth.get("loginid")
        self.balance = auth.get("balance")
        self.currency = auth.get("currency", self.currency)
        log.info("Authorized as %s (balance=%.2f %s)",
                 self.loginid, self.balance or 0.0, self.currency)
        return auth

    async def get_balance(self, subscribe: bool = False) -> Dict[str, Any]:
        if subscribe:
            sub = await self._subscribe({"balance": 1})
            first = await sub.get()
            return first.get("balance", {})
        resp = await self.send({"balance": 1})
        bal = resp.get("balance", {})
        if "balance" in bal:
            self.balance = bal["balance"]
            self.currency = bal.get("currency", self.currency)
        return bal

    async def active_symbols(self, product_type: str = "brief") -> List[Dict[str, Any]]:
        """
        Fetch all tradeable symbols.  `product_type` is "brief" or "full".
        Used by the Global Market Scanner (Agent 1).
        """
        resp = await self.send({"active_symbols": product_type})
        return resp.get("active_symbols", [])

    async def contracts_for(
        self, symbol: str, currency: Optional[str] = None,
        product_type: str = "basic",
    ) -> Dict[str, Any]:
        """Available contract types / durations / barriers for one symbol."""
        resp = await self.send({
            "contracts_for": symbol,
            "currency": currency or self.currency,
            "product_type": product_type,
        })
        return resp.get("contracts_for", {})

    async def ticks_history(
        self, symbol: str, *, count: int = 500, end: str = "latest",
        start: Optional[int] = None, style: str = "candles",
        granularity: int = 60,
    ) -> Dict[str, Any]:
        """
        Historical data for indicators / multi-timeframe analysis.

        style="candles"  → OHLC list in resp["candles"] (needs `granularity`)
        style="ticks"    → resp["history"] = {prices:[], times:[]}
        """
        payload: Dict[str, Any] = {
            "ticks_history": symbol,
            "count": count,
            "end": end,
            "style": style,
        }
        if style == "candles":
            payload["granularity"] = granularity
        if start is not None:
            payload["start"] = start
        return await self.send(payload)

    async def subscribe_ticks(self, symbol: str) -> Subscription:
        """Live tick stream.  Each frame: {'tick': {'quote', 'epoch', ...}}."""
        return await self._subscribe({"ticks": symbol})

    async def subscribe_candles(
        self, symbol: str, granularity: int = 60, count: int = 200
    ) -> Subscription:
        """
        Live OHLC stream.  First frame carries `candles` history, subsequent
        frames carry a single updating `ohlc` object.
        """
        return await self._subscribe({
            "ticks_history": symbol,
            "style": "candles",
            "granularity": granularity,
            "count": count,
            "end": "latest",
        })

    async def proposal(
        self, params: Dict[str, Any], *, subscribe: bool = False
    ):
        """
        Price a contract.  `params` is a Deriv proposal payload, e.g.:

            {
              "amount": 10, "basis": "stake", "contract_type": "CALL",
              "currency": "USD", "symbol": "R_75",
              "duration": 5, "duration_unit": "t"
            }

        * subscribe=False → returns the proposal dict (one-shot)
        * subscribe=True  → returns a Subscription streaming live re-prices
        """
        payload = {"proposal": 1, "currency": self.currency, **params}
        if subscribe:
            return await self._subscribe(payload)
        resp = await self.send(payload)
        return resp.get("proposal", {})

    async def buy(
        self, proposal_id: str, price: float, *, subscribe_contract: bool = False
    ):
        """
        Execute a trade against a previously-returned proposal id.

        In TRADING_MODE=paper this is intercepted and NO real order is sent —
        it returns a simulated receipt so the full pipeline can be exercised
        safely.  Set TRADING_MODE=live (and authorize with a funded account)
        to place real orders.
        """
        from config import TradingMode  # local import to avoid cycle at module load
        if settings.trading_mode is TradingMode.PAPER:
            log.warning("[PAPER] Intercepted buy(proposal=%s, price=%s) — not sent.",
                        proposal_id, price)
            return {
                "buy": {
                    "paper": True,
                    "buy_price": price,
                    "proposal_id": proposal_id,
                    "contract_id": f"paper-{int(time.time()*1000)}",
                    "longcode": "PAPER TRADE — no real order placed",
                    "purchase_time": int(time.time()),
                }
            }

        resp = await self.send({"buy": proposal_id, "price": price})
        buy = resp.get("buy", {})
        if subscribe_contract and buy.get("contract_id"):
            # Caller can monitor via subscribe_open_contract(buy['contract_id'])
            pass
        return buy

    async def subscribe_open_contract(
        self, contract_id: Optional[str] = None
    ) -> Subscription:
        """
        Monitor an open position in real time (Agent 20 trade manager).
        Omit contract_id to stream updates for *all* open contracts.
        """
        payload: Dict[str, Any] = {"proposal_open_contract": 1}
        if contract_id is not None:
            payload["contract_id"] = contract_id
        return await self._subscribe(payload)

    async def sell(self, contract_id: str, price: float = 0.0) -> Dict[str, Any]:
        """
        Close an open contract early (price=0 means 'at market').
        Honours paper mode like buy().
        """
        from config import TradingMode
        if settings.trading_mode is TradingMode.PAPER:
            log.warning("[PAPER] Intercepted sell(contract=%s) — not sent.", contract_id)
            return {"sell": {"paper": True, "contract_id": contract_id, "sold_for": price}}
        resp = await self.send({"sell": contract_id, "price": price})
        return resp.get("sell", {})

    async def forget(self, subscription_id: str) -> Dict[str, Any]:
        return await self.send({"forget": subscription_id})

    async def forget_all(self, *stream_types: str) -> Dict[str, Any]:
        """
        Cancel all subscriptions of given type(s): 'ticks', 'candles',
        'proposal', 'proposal_open_contract', 'balance'.
        """
        resp = await self.send({"forget_all": list(stream_types) or "ticks"})
        # Local bookkeeping: drop matching subs.
        forgotten = set(resp.get("forget_all", []))
        for rid, sub in list(self._subs.items()):
            if sub.id in forgotten:
                self._subs.pop(rid, None)
                if sub.id:
                    self._subs_by_id.pop(sub.id, None)
                await sub._put(_STREAM_SENTINEL)
        return resp


# ──────────────────────────────────────────────────────────────────────────────
#  Manual smoke test:  python -m core.deriv_client
#  Works WITHOUT an API token (public data): connects, lists markets, streams a
#  few live ticks from the Volatility 75 synthetic index, then exits.
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    async def _demo() -> None:
        client = DerivClient()
        try:
            await client.connect()
            latency = await client.ping()
            print(f"Ping: {latency:.0f} ms")

            symbols = await client.active_symbols("brief")
            open_syms = [s for s in symbols if s.get("exchange_is_open") == 1]
            print(f"active_symbols: {len(symbols)} total, {len(open_syms)} open")
            synth = [s for s in symbols if s.get("market") == "synthetic_index"][:5]
            for s in synth:
                print(f"  {s['symbol']:12} {s['display_name']}")

            if client.api_token:
                await client.authorize()

            print("\nStreaming 5 ticks of R_75 ...")
            sub = await client.subscribe_ticks("R_75")
            n = 0
            async for frame in sub:
                tick = frame.get("tick", {})
                print(f"  {tick.get('epoch')}  quote={tick.get('quote')}")
                n += 1
                if n >= 5:
                    await sub.unsubscribe()
                    break
        finally:
            await client.close()

    asyncio.run(_demo())
