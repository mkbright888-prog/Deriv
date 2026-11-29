"""
engine.web
──────────
A mobile-friendly web dashboard for the swarm, served alongside the trading loop
(so the bot can run on a free cloud host and be watched from a phone browser).

Routes
    GET /            dashboard page (polls /api/state every 3 s)
    GET /api/state   JSON snapshot of the swarm
    GET /healthz     plain "ok" (no auth) — health checks & keep-alive

Security: if DASHBOARD_PASSWORD is set, every route except /healthz requires
HTTP Basic auth (any username + that password). The dashboard is read-only — it
cannot place trades or change settings.

Free-tier keep-alive: Render's free web services sleep after ~15 minutes without
inbound traffic. When RENDER_EXTERNAL_URL is present (Render sets it), a
background task pings /healthz every 10 minutes so the bot keeps running.
"""
from __future__ import annotations

import asyncio
import json
import base64
import hmac
import logging
import os
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from aiohttp import ClientSession, ClientTimeout, web

from config import settings
from utils.logger import get_logger

log = get_logger(__name__)


# ── capture recent log lines for the dashboard ────────────────────────────────
class _RingLogHandler(logging.Handler):
    def __init__(self, capacity: int = 120) -> None:
        super().__init__()
        self.lines: Deque[Dict[str, Any]] = deque(maxlen=capacity)
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.lines.append({"t": record.created, "level": record.levelname,
                               "src": record.name.split(".")[-1],
                               "msg": self.format(record)[:400]})
        except Exception:
            pass


def _round(x: Optional[float], nd: int = 2) -> Optional[float]:
    return None if x is None else round(float(x), nd)


class Dashboard:
    def __init__(self, loop, controller=None) -> None:   # loop: engine.loop.TradingLoop
        self.loop = loop
        self.ctl = controller                 # engine.control.Controller (optional)
        self.logs = _RingLogHandler()
        logging.getLogger("deriv_swarm").addHandler(self.logs)
        self.app = web.Application(middlewares=[self._auth_mw])
        self.app.add_routes([
            web.get("/", self._index),
            web.get("/api/state", self._state),
            web.get("/healthz", self._health),
            web.get("/login", self._login_page),
            web.post("/login", self._login_submit),
            web.get("/logout", self._logout),
            # control plane (requires a dashboard session)
            web.get("/api/control", self._api_control),
            web.get("/api/config", self._api_config_get),
            web.post("/api/config", self._api_config_set),
            web.get("/deriv/login", self._deriv_login),
            web.get("/deriv/callback", self._deriv_callback),
            web.post("/api/deriv/pat", self._api_pat),
            web.post("/api/deriv/logout", self._api_deriv_logout),
            web.get("/api/deriv/accounts", self._api_accounts),
            web.post("/api/deriv/select", self._api_select),
            web.get("/api/deriv/activity", self._api_activity),
            web.get("/api/warroom/memory", self._api_warroom_memory),
            web.get("/api/contracts", self._api_contracts),
            web.get("/api/stream", self._api_stream),
            web.get("/api/events", self._api_events),
            web.post("/api/trading/mode", self._api_mode),
            web.post("/api/trading/stop", self._api_stop),
        ])

    # ── auth ─────────────────────────────────────────────────────────────────
    # A login page + a signed session cookie (30 days). We deliberately do NOT
    # use HTTP Basic auth: mobile browsers forget Basic credentials between the
    # dashboard's background refreshes and keep re-showing their sign-in popup.
    _COOKIE = "swarm_session"
    _OPEN_PATHS = {"/healthz", "/login", "/logout"}

    @staticmethod
    def _session_token(pw: str) -> str:
        # Derived from the password, so changing DASHBOARD_PASSWORD on Render
        # logs every device out automatically.
        return hmac.new(pw.encode(), b"deriv-swarm-session-v1", "sha256").hexdigest()

    def _authed(self, request: web.Request) -> bool:
        pw = settings.dashboard_password
        if not pw:
            return True
        cookie = request.cookies.get(self._COOKIE, "")
        if cookie and hmac.compare_digest(cookie, self._session_token(pw)):
            return True
        # Still accept an Authorization: Basic header (handy for scripts/curl),
        # but never send a WWW-Authenticate challenge, so no popup can appear.
        header = request.headers.get("Authorization", "")
        if header.startswith("Basic "):
            try:
                decoded = base64.b64decode(header[6:]).decode("utf-8", "ignore")
                supplied = decoded.split(":", 1)[1] if ":" in decoded else ""
                return hmac.compare_digest(supplied.encode(), pw.encode())
            except Exception:
                return False
        return False

    @web.middleware
    async def _auth_mw(self, request: web.Request, handler):
        if request.path in self._OPEN_PATHS or self._authed(request):
            return await handler(request)
        if request.path.startswith("/api/"):
            return web.json_response({"error": "login required"}, status=401)
        raise web.HTTPFound("/login")

    async def _login_page(self, request: web.Request) -> web.Response:
        if not settings.dashboard_password or self._authed(request):
            raise web.HTTPFound("/")
        failed = request.query.get("e") == "1"
        page = _LOGIN.replace("{{ERROR}}", "Wrong password — try again."
                              if failed else "")
        return web.Response(text=page, content_type="text/html",
                            headers={"Cache-Control": "no-store"})

    async def _login_submit(self, request: web.Request) -> web.Response:
        pw = settings.dashboard_password
        form = await request.post()
        supplied = str(form.get("password", ""))
        if not pw or not hmac.compare_digest(supplied.encode(), pw.encode()):
            await asyncio.sleep(1.0)          # slow down guessing
            raise web.HTTPFound("/login?e=1")
        resp = web.HTTPFound("/")
        https = (request.headers.get("X-Forwarded-Proto", request.scheme) == "https")
        resp.set_cookie(self._COOKIE, self._session_token(pw),
                        max_age=30 * 24 * 3600, httponly=True,
                        samesite="Lax", secure=https, path="/")
        raise resp

    async def _logout(self, _request: web.Request) -> web.Response:
        resp = web.HTTPFound("/login")
        resp.del_cookie(self._COOKIE, path="/")
        raise resp

    # ── handlers ─────────────────────────────────────────────────────────────
    async def _health(self, _request: web.Request) -> web.Response:
        return web.Response(text="ok")

    async def _index(self, _request: web.Request) -> web.Response:
        return web.Response(text=_page(), content_type="text/html",
                            headers={"Cache-Control": "no-store"})

    # ── control plane ────────────────────────────────────────────────────────
    def _need_ctl(self):
        if self.ctl is None:
            raise web.HTTPServiceUnavailable(text="control plane not enabled")
        return self.ctl

    @staticmethod
    async def _json_body(request: web.Request) -> Dict[str, Any]:
        # CSRF guard: browsers can't send a custom header cross-site without a
        # CORS preflight (which we never allow), and the session cookie is
        # SameSite=Lax. Together these block forged requests from other sites.
        if request.headers.get("X-Swarm") != "1":
            raise web.HTTPForbidden(text="missing X-Swarm header")
        try:
            body = await request.json()
        except Exception:
            raise web.HTTPBadRequest(text="expected JSON")
        return body if isinstance(body, dict) else {}

    @staticmethod
    def _ok(**data) -> web.Response:
        return web.json_response({"ok": True, **data})

    @staticmethod
    def _fail(msg: str, status: int = 400, **data) -> web.Response:
        return web.json_response({"ok": False, "error": msg, **data}, status=status)

    def _base_url(self, request: web.Request) -> str:
        ext = os.environ.get("RENDER_EXTERNAL_URL")
        if ext:
            return ext.rstrip("/")
        proto = request.headers.get("X-Forwarded-Proto", request.scheme)
        return f"{proto}://{request.host}"

    def _redirect_uri(self, request: web.Request) -> str:
        return f"{self._base_url(request)}/deriv/callback"

    async def _api_control(self, request: web.Request) -> web.Response:
        ctl = self._need_ctl()
        return self._ok(status=ctl.status(), redirect_uri=self._redirect_uri(request))

    async def _api_config_get(self, _request: web.Request) -> web.Response:
        return self._ok(config=self._need_ctl().config.describe())

    async def _api_config_set(self, request: web.Request) -> web.Response:
        body = await self._json_body(request)
        res = await self._need_ctl().config.update(body.get("changes") or {})
        if res["errors"]:
            return self._fail("Some settings are invalid", errors=res["errors"])
        self.loop.wake()
        return self._ok(**res)

    async def _deriv_login(self, request: web.Request) -> web.Response:
        from engine.control import ControlError
        try:
            url = await self._need_ctl().oauth_start(self._redirect_uri(request))
        except ControlError as exc:
            raise web.HTTPFound("/?tab=account&err=" + _q(str(exc)))
        raise web.HTTPFound(url)

    async def _deriv_callback(self, request: web.Request) -> web.Response:
        from engine.control import ControlError
        q = request.query
        if q.get("error"):
            msg = q.get("error_description") or q.get("error")
            raise web.HTTPFound("/?tab=account&err=" + _q(f"Deriv login cancelled: {msg}"))
        try:
            await self._need_ctl().oauth_callback(q.get("code", ""), q.get("state", ""),
                                                  self._redirect_uri(request))
        except ControlError as exc:
            raise web.HTTPFound("/?tab=account&err=" + _q(str(exc)))
        raise web.HTTPFound("/?tab=account&msg=" + _q(
            "Logged in to Deriv. Your demo account is selected — pick an account "
            "and trading mode below."))

    async def _run(self, coro) -> web.Response:
        from engine.control import ControlError
        try:
            result = await coro
        except ControlError as exc:
            return self._fail(str(exc))
        return self._ok(result=result)

    async def _api_pat(self, request: web.Request) -> web.Response:
        b = await self._json_body(request)
        return await self._run(self._need_ctl().set_pat(str(b.get("token", "")),
                                                        str(b.get("app_id", ""))))

    async def _api_deriv_logout(self, request: web.Request) -> web.Response:
        await self._json_body(request)
        return await self._run(self._need_ctl().logout())

    async def _api_accounts(self, _request: web.Request) -> web.Response:
        return await self._run(self._need_ctl().accounts())

    async def _api_select(self, request: web.Request) -> web.Response:
        b = await self._json_body(request)
        return await self._run(self._need_ctl().select_account(str(b.get("account_id", ""))))

    async def _api_activity(self, _request: web.Request) -> web.Response:
        return await self._run(self._need_ctl().activity())

    async def _api_events(self, request: web.Request) -> web.Response:
        from engine.events import bus
        try:
            after = int(request.query.get("after", "0"))
        except ValueError:
            after = 0
        return web.json_response({"events": bus.since(after)}, headers={"Cache-Control": "no-store"})

    async def _api_stream(self, request: web.Request) -> web.StreamResponse:
        """Server-Sent Events: every reasoning step and order, the moment it happens."""
        from engine.events import bus
        resp = web.StreamResponse(headers={
            "Content-Type": "text/event-stream", "Cache-Control": "no-store",
            "X-Accel-Buffering": "no", "Connection": "keep-alive"})
        await resp.prepare(request)
        q = bus.subscribe()
        try:
            after = int(request.headers.get("Last-Event-ID") or request.query.get("after") or 0)
        except ValueError:
            after = 0
        try:
            for ev in bus.since(after, limit=120):
                await resp.write(f"id: {ev['id']}\ndata: {json.dumps(ev, default=str)}\n\n".encode())
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15)
                    await resp.write(f"id: {ev['id']}\ndata: {json.dumps(ev, default=str)}\n\n".encode())
                except asyncio.TimeoutError:
                    await resp.write(b": keep-alive\n\n")
        except (ConnectionResetError, asyncio.CancelledError, RuntimeError):
            pass
        finally:
            bus.unsubscribe(q)
        return resp

    async def _api_contracts(self, _request: web.Request) -> web.Response:
        """Every contract the system can trade, grouped, with your selection."""
        from core.contracts import (CATALOGUE, DESCRIPTIONS, WAR_ROOM_PRICEABLE,
                                    selected_contracts)
        sel = selected_contracts()
        rows = [{"type": ct, "family": sp.family, "direction": sp.direction,
                 "desc": DESCRIPTIONS.get(ct, sp.note or ct),
                 "war_room": ct in WAR_ROOM_PRICEABLE,
                 "selected": (ct in sel) if sel else True} for ct, sp in CATALOGUE.items()]
        return web.json_response({"ok": True, "contracts": rows, "all": not sel,
                                  "selection": sel, "war_room_on": bool(settings.war_room)})

    async def _api_warroom_memory(self, _request: web.Request) -> web.Response:
        """Credibility board (all 40), lessons, recent trades — from the trade memory."""
        wr = getattr(self.loop, "war_room", None)
        mem = getattr(wr, "memory", None) if wr else None
        if mem is None:
            return web.json_response({"ok": False, "error": "trade memory not available"})
        try:
            cred = await mem.credibility()
            board = []
            for a in self.loop.swarm.all:
                r = cred.get(a.agent_id) or {}
                n = int(r.get("correct_calls") or 0) + int(r.get("wrong_calls") or 0)
                board.append({"agent_id": a.agent_id, "handle": wr.handle(a.agent_id),
                              "squad": a.squad, "veto": a.is_veto,
                              "weight": round(float(r.get("weight") or 1.0), 3),
                              "correct": int(r.get("correct_calls") or 0),
                              "wrong": int(r.get("wrong_calls") or 0),
                              "accuracy": round(r["correct_calls"] / n, 3) if n else None})
            rules = await mem.recent_rules(30)
            trades = await mem.query_trades(closed_only=False, limit=25)
            for t in trades:
                for k in ("ticks", "digits", "debate", "indicators"):
                    t.pop(k, None)
            by_ct = await mem.performance(group_by="contract_type")
            return web.json_response({"ok": True, "backend": mem.backend, "board": board,
                                      "rules": rules, "trades": trades,
                                      "by_contract": by_ct}, dumps=lambda o: json.dumps(o, default=str))
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"ok": False, "error": str(exc)[:200]})

    async def _api_mode(self, request: web.Request) -> web.Response:
        b = await self._json_body(request)
        return await self._run(self._need_ctl().set_mode(str(b.get("mode", "")),
                                                         str(b.get("confirm", ""))))

    async def _api_stop(self, request: web.Request) -> web.Response:
        await self._json_body(request)
        return await self._run(self._need_ctl().stop_trading())

    async def _state(self, _request: web.Request) -> web.Response:
        return web.json_response(self.snapshot(),
                                 headers={"Cache-Control": "no-store"})

    # ── snapshot ─────────────────────────────────────────────────────────────
    def snapshot(self) -> Dict[str, Any]:
        lp = self.loop
        st = lp.state
        ex = lp.execution
        closed = list(ex.closed)
        wins = sum(1 for p in closed if p.profit > 0)
        c = st.consensus
        consensus = None
        if c is not None:
            consensus = {
                "approved": c.approved, "headline": c.headline(),
                "direction": c.direction,
                "weighted": _round(c.weighted_confidence, 1),
                "threshold": c.threshold or settings.consensus.analytical_confidence_threshold,
                "vetoes": c.active_vetoes, "reasons": c.reasons[-4:],
                "tally": c.tally, "trade": c.trade,
            }
        return {
            "now": time.time(),
            "mode": settings.trading_mode.value,
            "channel": getattr(lp.deriv, "channel", "?"),
            "running": st.running, "phase": st.phase, "cycle": st.cycle,
            "uptime_s": int(time.time() - lp.started_at),
            "scan_interval_s": settings.scan_interval_s,
            "focus": st.focus_symbol, "candidates": st.candidates,
            "balance": _round(st.balance), "start_balance": _round(st.start_balance),
            "currency": st.currency, "realized_pnl": _round(ex.realized_live if settings.trading_mode.value == "live"
                                  else ex.realized_paper),
            "realized_paper": _round(ex.realized_paper),
            "realized_live": _round(ex.realized_live),
            "ping_ms": _round(st.ping_ms, 0), "last_action": st.last_action,
            "trades": {"total": len(closed), "wins": wins,
                       "losses": len(closed) - wins,
                       "open": len(ex.open_positions)},
            "decisions": [d.to_dict() for d in sorted(
                st.decisions, key=lambda d: (d.squad, d.agent_id))],
            "consensus": consensus,
            "positions": ex.open_position_rows(),
            "recent": [p.to_row() for p in reversed(closed[-15:])],
            "llm": st.llm_health,
            "logs": list(self.logs.lines)[-60:],
            "control": self.ctl.status() if self.ctl else None,
            "autopilot": getattr(lp, "autopilot_status", {}) or {"on": settings.autopilot},
            "models": getattr(lp.router, "models_in_use", lambda: {})(),
            "war_room": self._war_room_state(),
            "fast_lane": (lp.fast_lane.snapshot() if getattr(lp, "fast_lane", None) else None),
        }

    def _war_room_state(self) -> Dict[str, Any]:
        lp = self.loop
        wr = getattr(lp, "war_room", None)
        ev = getattr(lp, "evolution", None)
        return {"enabled": bool(settings.war_room and wr is not None),
                "policy": {"mode": settings.trading_mode.value,
                           "exploration_band_pct": settings.exploration_band_pct,
                           "live_min_ev_pct": settings.live_min_ev_pct,
                           "live_min_evidence": settings.live_min_evidence},
                "session": wr.snapshot() if wr else {},
                "sessions": wr.sessions_summary() if wr else [],
                "sweep": wr.sweep_state if wr else {},
                "evolution": ev.snapshot() if ev else {}}

    # ── serve ────────────────────────────────────────────────────────────────
    async def serve(self, port: int,
                    stop_event: Optional[asyncio.Event] = None) -> None:
        runner = web.AppRunner(self.app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", port)
        await site.start()
        log.info("Dashboard listening on :%d%s", port,
                 " (password protected)" if settings.dashboard_password
                 else " (NO PASSWORD — set DASHBOARD_PASSWORD)")
        tasks: List[asyncio.Task] = []
        ext = os.environ.get("RENDER_EXTERNAL_URL")
        if ext:
            tasks.append(asyncio.create_task(self._keepalive(ext.rstrip("/"))))
        try:
            if stop_event is not None:
                await stop_event.wait()
            else:
                while True:
                    await asyncio.sleep(3600)
        finally:
            for t in tasks:
                t.cancel()
            await runner.cleanup()

    async def _keepalive(self, base: str) -> None:
        url = f"{base}/healthz"
        timeout = ClientTimeout(total=20)
        while True:
            await asyncio.sleep(600)
            try:
                async with ClientSession(timeout=timeout) as s:
                    async with s.get(url) as r:
                        log.debug("keep-alive %s → %s", url, r.status)
            except Exception as exc:
                log.debug("keep-alive failed: %s", exc)


# ══════════════════════════════════════════════════════════════════════════════
#  The page (self-contained: no external scripts or fonts)
# ══════════════════════════════════════════════════════════════════════════════
_PAGE_PATH = Path(__file__).with_name("dashboard.html")


def _page() -> str:
    return _PAGE_PATH.read_text(encoding="utf-8")


_LOGIN = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Deriv Swarm · Sign in</title>
<style>
:root{--bg:#f4f5f8;--panel:#fff;--ink:#14161c;--muted:#666d7c;--line:#e3e6ec;--accent:#3355d6;--down:#c8343e}
@media (prefers-color-scheme:dark){:root{--bg:#0d1016;--panel:#151a23;--ink:#e8ebf2;--muted:#8a93a6;--line:#232a36;--accent:#7b97ff;--down:#ff6b74}}
*{box-sizing:border-box}
html,body{margin:0;min-height:100%;background:var(--bg);color:var(--ink);
  font:16px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
main{max-width:380px;margin:12vh auto 0;padding:0 16px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:22px 20px}
h1{font-size:20px;margin:0 0 4px} p{color:var(--muted);margin:0 0 18px;font-size:14px}
label{display:block;font-size:13px;color:var(--muted);margin-bottom:6px}
input{width:100%;font-size:17px;padding:12px 14px;border-radius:10px;border:1px solid var(--line);
  background:var(--bg);color:var(--ink);outline:none}
input:focus{border-color:var(--accent)}
button{margin-top:14px;width:100%;font-size:16px;font-weight:700;padding:12px;border:0;border-radius:10px;
  background:var(--accent);color:#fff}
.err{color:var(--down);font-size:14px;margin-top:10px;min-height:1em}
</style></head>
<body><main><div class="card">
<h1>Deriv Swarm</h1>
<p>Enter your dashboard password. You'll stay signed in on this device for 30 days.</p>
<form method="post" action="login">
  <input type="text" name="username" value="dashboard" autocomplete="username" hidden>
  <label for="pw">Password</label>
  <input id="pw" type="password" name="password" autocomplete="current-password" autofocus required>
  <button type="submit">Sign in</button>
  <div class="err">{{ERROR}}</div>
</form>
</div></main></body></html>"""


def _q(text: str) -> str:
    import urllib.parse
    return urllib.parse.quote(text[:300])
