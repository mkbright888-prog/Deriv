"""
core.deriv_client
─────────────────
Async wrapper around Deriv's current **Options API** (developers.deriv.com).

    Public market data (no auth):
        wss://api.derivws.com/trading/v1/options/ws/public
    Account access (PAT + App ID):
        GET  https://api.derivws.com/trading/v1/options/accounts
        POST https://api.derivws.com/trading/v1/options/accounts/{id}/otp
        → {"data": {"url": "wss://…/ws/demo?otp=…"}}   (single-use, 120 s)

The message protocol is the familiar Deriv JSON one (req_id, subscribe, ticks,
proposal, buy…), with renames handled here so the rest of the system is
unchanged: proposals take `underlying_symbol`, and active_symbols entries come
back as `underlying_symbol` / `underlying_symbol_name` / `pip_size` (normalised
to `symbol` / `display_name` / `pip`). The legacy ws.derivws.com/websockets/v3
endpoint is deprecated and returns HTTP 520.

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
def _cid(contract_id: Any) -> Any:
    """Deriv's schema wants contract ids as integers ('Input validation failed: contract_id')."""
    try:
        return int(str(contract_id))
    except (TypeError, ValueError):
        return contract_id


import itertools as _it
_PAPER_IDS = _it.count(1)          # unique paper ids even for same-millisecond orders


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
        self.endpoint = endpoint or cfg.public_ws_url
        self.api_token = api_token or cfg.api_token
        self._cfg = cfg
        # Credentials can be set at runtime from the dashboard (OAuth/PAT).
        from core.deriv_auth import DerivCredentials
        self.creds: Optional[DerivCredentials] = None
        if self.api_token and self.app_id and not self.api_token.lower().startswith("your_"):
            self.creds = DerivCredentials(kind="pat", token=self.api_token,
                                          app_id=str(self.app_id))
        self.selected_account_id: Optional[str] = None
        self.auth_error: str = ""
        # Which channel we're on: "public" (market data only) or "demo"/"real".
        self.channel: str = "public"
        self.account_id: Optional[str] = None
        self.accounts: List[Dict[str, Any]] = []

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
        return self.endpoint

    @property
    def is_connected(self) -> bool:
        return self._ws is not None and self._connected_evt.is_set()

    @property
    def is_authenticated(self) -> bool:
        """True when connected to an account channel (demo/real), not public."""
        return self.channel in ("demo", "real")

    async def connect(self) -> None:
        """Open the socket and start the reader + keepalive tasks."""
        async with self._lock:
            if self.is_connected:
                return
            await self._open_socket()

    # ── REST (accounts + one-time WebSocket URL) ─────────────────────────────
    @property
    def has_credentials(self) -> bool:
        return self.creds is not None and not self.creds.expired

    def set_credentials(self, creds) -> None:
        self.creds = creds
        self.api_token = creds.token
        self.app_id = creds.app_id
        self.accounts = []
        self.auth_error = ""

    def clear_credentials(self) -> None:
        self.creds = None
        self.api_token = ""
        self.accounts = []
        self.account_id = None
        self.selected_account_id = None

    async def reconnect(self) -> None:
        """Drop the socket and reconnect (fresh OTP / new account / public)."""
        await self.close()
        await self.connect()

    def _rest_headers(self) -> Dict[str, str]:
        h = {
            "Authorization": f"Bearer {self.creds.token if self.creds else ''}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        # Deriv-App-ID is required for PATs, not for OAuth tokens.
        if self.creds and self.creds.kind == "pat":
            h["Deriv-App-ID"] = str(self.creds.app_id)
        return h

    async def _rest(self, method: str, path: str) -> Dict[str, Any]:
        import httpx
        url = f"{self._cfg.rest_base}{path}"
        async with httpx.AsyncClient(timeout=20.0, trust_env=True) as http:
            resp = await http.request(method, url, headers=self._rest_headers())
        try:
            body = resp.json()
        except ValueError:
            body = {}
        if resp.status_code in (401, 403):
            self.auth_error = (f"Deriv rejected the login (HTTP {resp.status_code}). "
                               "Log in again.")
        if resp.status_code >= 400:
            errs = body.get("errors") or [{}]
            err = errs[0] if isinstance(errs, list) and errs else {}
            raise DerivError(str(err.get("code", resp.status_code)),
                             str(err.get("message", resp.text[:200])), echo=body)
        return body

    async def fetch_accounts(self) -> List[Dict[str, Any]]:
        """GET /trading/v1/options/accounts → list of {account_id, balance, …}."""
        body = await self._rest("GET", "/trading/v1/options/accounts")
        self.accounts = list(body.get("data") or [])
        return self.accounts

    def _choose_account(self) -> Optional[Dict[str, Any]]:
        want = self._cfg.account_type
        active = [a for a in self.accounts if a.get("status", "active") == "active"]
        if self.selected_account_id:
            for a in active:
                if a.get("account_id") == self.selected_account_id:
                    return a
        for a in active:
            if a.get("account_type") == want:
                return a
        return active[0] if active else None

    async def _resolve_ws_url(self) -> str:
        """
        With a PAT + App ID: list accounts, pick demo/real, request a fresh OTP
        and return its single-use WebSocket URL. Otherwise (or on any failure)
        fall back to the public market-data channel.
        """
        if not self.has_credentials:
            if self.creds is not None and self.creds.expired:
                self.auth_error = "Your Deriv login has expired — log in again."
            self.channel = "public"
            self.account_id = None
            return self._cfg.public_ws_url
        try:
            await self.fetch_accounts()              # fresh balances every connect
            acct = self._choose_account()
            if not acct:
                raise DerivError("AccountNotFound", "no active Options account found")
            self.account_id = acct["account_id"]
            self.balance = float(acct.get("balance") or 0.0)
            self.currency = acct.get("currency") or self.currency
            self.loginid = self.account_id
            body = await self._rest(
                "POST", f"/trading/v1/options/accounts/{self.account_id}/otp")
            url = (body.get("data") or {}).get("url")
            if not url:
                raise DerivError("NoOtpUrl", f"OTP response had no url: {body}")
            self.channel = acct.get("account_type", "demo")
            log.info("Using %s account %s (balance %.2f %s).", self.channel,
                     self.account_id, self.balance, self.currency)
            self.auth_error = ""
            return url
        except Exception as exc:  # noqa: BLE001
            log.error("Account login failed (%s) — falling back to PUBLIC market "
                      "data only (paper trading still works).", exc)
            if not self.auth_error:
                self.auth_error = f"Couldn't open your Deriv account: {exc}"
            self.channel = "public"
            self.account_id = None
            return self._cfg.public_ws_url

    async def _open_socket(self) -> None:
        url = await self._resolve_ws_url()
        safe = url.split("?", 1)[0]                 # never log the OTP
        headers = {"User-Agent": self._cfg.ws_user_agent}
        log.info("Connecting to %s (%s channel)", safe, self.channel)
        try:
            self._ws = await self._ws_connect(url, headers)
        except Exception as exc:
            raise DerivConnectionError(
                f"could not connect to {safe}: {type(exc).__name__}: {exc}") from exc
        self.endpoint = safe
        self._authorized = self.is_authenticated

        self._connected_evt.set()
        self._closing = False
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
                now = time.time()
                code = err.get("code")
                # Rate-limit refusals come in bursts — log once a minute, not per stream.
                if code != "RateLimit" or now - self._ratelimit_logged > 60:
                    log.warning("Subscription %s error [%s]: %s%s", sub.id, code, err.get("message"),
                                " (further rate-limit refusals muted for 60 s)" if code == "RateLimit" else "")
                    if code == "RateLimit":
                        self._ratelimit_logged = now
                asyncio.create_task(sub._put(msg))          # let the consumer see why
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
                    # _open_socket fetches a fresh single-use OTP URL, which is
                    # what re-authenticates on the new API.
                    await self._open_socket()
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
        """
        The new API has no `authorize` message — authentication happens via the
        OTP WebSocket URL during connect(). This returns the connected account's
        details in the legacy shape {loginid, balance, currency} for callers.
        """
        if token:
            self.api_token = token
        if not self.is_authenticated:
            raise DerivConnectionError(
                "Not on an account channel. Set DERIV_API_TOKEN (pat_…) and a "
                "DERIV_APP_ID from developers.deriv.com, then reconnect.")
        return {"loginid": self.loginid, "balance": self.balance,
                "currency": self.currency, "account_type": self.channel}

    async def get_balance(self, subscribe: bool = False) -> Dict[str, Any]:
        if not self.is_authenticated:
            # Public channel has no account; report nothing rather than error.
            return {}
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
        return [_normalize_symbol(s) for s in resp.get("active_symbols", [])]

    async def contracts_for(
        self, symbol: str, currency: Optional[str] = None,
        product_type: str = "basic",
    ) -> Dict[str, Any]:
        """
        Available contract types / durations / barriers for one symbol.
        (The new API's request schema is strict: only `contracts_for` is allowed;
        `currency`/`product_type` are accepted here for backward compatibility
        and ignored.)
        """
        resp = await self.send({"contracts_for": symbol})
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
        params = dict(params)
        # New API renamed `symbol` → `underlying_symbol` for proposals.
        if "symbol" in params and "underlying_symbol" not in params:
            params["underlying_symbol"] = params.pop("symbol")
        payload = {"proposal": 1, "currency": self.currency, **params}
        if subscribe:
            return await self._subscribe(payload)
        resp = await self.send(payload)
        return resp.get("proposal", {})

    # Self-pacing for price quotes (Deriv rate-limits `proposal`): additive
    # increase on success, halve on a RateLimit error.
    QUOTE_RATE_MIN, QUOTE_RATE_MAX = 0.5, 8.0
    _quote_rate: float = 1.0
    _quote_next: float = 0.0
    _ratelimit_logged: float = 0.0

    async def _quote_slot(self) -> None:
        now = time.monotonic()
        start = max(now, self._quote_next)
        self._quote_next = start + 1.0 / self._quote_rate
        if start > now:
            await asyncio.sleep(start - now)

    @property
    def quote_rate(self) -> float:
        return round(self._quote_rate, 2)

    async def quote_many(self, symbol: str, candidates: List[Dict[str, Any]],
                         stake: float = 1.0, concurrency: int = 6) -> List[Dict[str, Any]]:
        """
        Price several candidate contracts at once (payout probe for the EV
        tables). Each candidate: {"contract_type": ..., "params": {...}}.
        Returns one row per candidate with payout ratio or the reason it failed.
        """
        from core.contracts import ContractError, build_proposal
        sem = asyncio.Semaphore(concurrency)

        async def one(c: Dict[str, Any]) -> Dict[str, Any]:
            ct = str(c.get("contract_type", "")).upper()
            row: Dict[str, Any] = {"contract_type": ct, "params": c.get("params") or {}}
            try:
                payload = build_proposal(ct, symbol, stake, self.currency, c.get("params"))
            except ContractError as exc:
                return {**row, "ok": False, "error": str(exc)}
            async with sem:
                prop = None
                for attempt in range(3):
                    await self._quote_slot()
                    try:
                        prop = await self.proposal(payload)
                        self._quote_rate = min(self.QUOTE_RATE_MAX, self._quote_rate + 0.1)
                        break
                    except DerivError as exc:
                        if exc.code == "RateLimit" and attempt < 2:
                            # Deriv says slow down: halve our pace, wait, retry.
                            self._quote_rate = max(self.QUOTE_RATE_MIN, self._quote_rate * 0.7)
                            await asyncio.sleep(4.0 * (attempt + 1))
                            continue
                        return {**row, "ok": False, "error": str(exc)[:160],
                                "rate_limited": exc.code == "RateLimit"}
                    except Exception as exc:  # noqa: BLE001
                        return {**row, "ok": False, "error": str(exc)[:160]}
            ask = float(prop.get("ask_price") or stake)
            payout = float(prop.get("payout") or 0)
            return {**row, "ok": bool(payout), "ask_price": ask, "payout": payout,
                    "payout_ratio": round(payout / ask, 4) if ask else None,
                    "proposal_id": prop.get("id"), "longcode": prop.get("longcode", "")}

        return list(await asyncio.gather(*[one(c) for c in candidates]))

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
                    "contract_id": f"paper-{int(time.time()*1000)}-{next(_PAPER_IDS)}",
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
            payload["contract_id"] = _cid(contract_id)
        return await self._subscribe(payload)

    async def open_contract(self, contract_id: Any) -> Dict[str, Any]:
        """One-shot status of a contract (is_sold, profit, exit spot…)."""
        resp = await self.send({"proposal_open_contract": 1, "contract_id": _cid(contract_id)})
        return resp.get("proposal_open_contract", {}) or {}

    async def sell(self, contract_id: str, price: float = 0.0) -> Dict[str, Any]:
        """
        Close an open contract early (price=0 means 'at market').
        Honours paper mode like buy().
        """
        from config import TradingMode
        if settings.trading_mode is TradingMode.PAPER:
            log.warning("[PAPER] Intercepted sell(contract=%s) — not sent.", contract_id)
            return {"sell": {"paper": True, "contract_id": contract_id, "sold_for": price}}
        resp = await self.send({"sell": _cid(contract_id), "price": price})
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


def _normalize_symbol(s: Dict[str, Any]) -> Dict[str, Any]:
    """
    Map the new API's active_symbols fields onto the legacy names the rest of
    the system uses, keeping the originals too:
        underlying_symbol → symbol, underlying_symbol_name → display_name,
        pip_size → pip
    """
    out = dict(s)
    if "symbol" not in out and "underlying_symbol" in out:
        out["symbol"] = out["underlying_symbol"]
    if "display_name" not in out and "underlying_symbol_name" in out:
        out["display_name"] = out["underlying_symbol_name"]
    if "pip" not in out and "pip_size" in out:
        out["pip"] = out["pip_size"]
    return out
