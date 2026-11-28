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
import base64
import hmac
import logging
import os
import time
from collections import deque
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
    def __init__(self, loop) -> None:   # loop: engine.loop.TradingLoop
        self.loop = loop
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
        return web.Response(text=_PAGE, content_type="text/html",
                            headers={"Cache-Control": "no-store"})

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
                "threshold": settings.consensus.analytical_confidence_threshold,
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
            "currency": st.currency, "realized_pnl": _round(ex.realized_pnl),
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
        }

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
_PAGE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Deriv Swarm</title>
<style>
:root{
  --bg:#f4f5f8;--panel:#ffffff;--ink:#14161c;--muted:#666d7c;--line:#e3e6ec;
  --up:#0f8a5f;--down:#c8343e;--warn:#a86a00;--accent:#3355d6;--chip:#eef0f5;
}
@media (prefers-color-scheme:dark){:root{
  --bg:#0d1016;--panel:#151a23;--ink:#e8ebf2;--muted:#8a93a6;--line:#232a36;
  --up:#3fcf8e;--down:#ff6b74;--warn:#f0b44c;--accent:#7b97ff;--chip:#1d2430;}}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--ink);
  font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
.wrap{max-width:1100px;margin:0 auto;padding:12px 16px 40px}
header{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:6px 0 12px}
h1{font-size:18px;margin:0;font-weight:700;letter-spacing:-.01em}
.pill{font-size:12px;font-weight:700;padding:3px 9px;border-radius:999px;background:var(--chip);color:var(--muted)}
.pill.paper{color:var(--up)} .pill.live{color:#fff;background:var(--down)}
.dot{width:9px;height:9px;border-radius:50%;background:var(--muted);display:inline-block}
.dot.on{background:var(--up);box-shadow:0 0 0 3px color-mix(in srgb,var(--up) 25%,transparent)}
.spacer{flex:1}.small{font-size:12px;color:var(--muted)}
.grid{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}
@media (min-width:760px){.grid{grid-template-columns:repeat(4,1fr)}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:12px 14px}
.kpi .l{font-size:12px;color:var(--muted)} .kpi .v{font-size:21px;font-weight:700;font-variant-numeric:tabular-nums;margin-top:2px}
.kpi .s{font-size:12px;color:var(--muted);margin-top:2px}
.up{color:var(--up)} .down{color:var(--down)} .warn{color:var(--warn)}
section{margin-top:14px} h2{font-size:14px;margin:0 0 8px;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.04em}
.verdict{font-size:16px;font-weight:700}
.bar{position:relative;height:10px;border-radius:6px;background:var(--chip);margin:10px 0 4px;overflow:hidden}
.bar i{position:absolute;left:0;top:0;bottom:0;background:var(--accent);border-radius:6px}
.bar b{position:absolute;top:-2px;bottom:-2px;width:2px;background:var(--ink)}
ul.reasons{margin:6px 0 0;padding-left:18px;color:var(--muted);font-size:13px}
.two{display:grid;gap:14px;grid-template-columns:minmax(0,1fr)}
@media (min-width:900px){.two{grid-template-columns:minmax(0,1.6fr) minmax(0,1fr)}}
.two>*,.grid>*,.card{min-width:0}
.tablewrap{overflow-x:auto}
.squad{font-size:12px;color:var(--muted);margin:10px 0 4px;font-weight:600}
details.agent{border-top:1px solid var(--line);padding:7px 0}
details.agent:first-of-type{border-top:0}
details.agent summary{list-style:none;display:flex;gap:8px;align-items:center;cursor:pointer}
details.agent summary::-webkit-details-marker{display:none}
.name{flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.badge{font-size:11px;font-weight:700;padding:2px 7px;border-radius:6px;background:var(--chip);min-width:44px;text-align:center}
.badge.yes{color:var(--up)} .badge.no{color:var(--warn)} .badge.veto{color:#fff;background:var(--down)} .badge.abs{color:var(--muted)}
.conf{width:34px;text-align:right;font-variant-numeric:tabular-nums;font-size:13px}
.dir{width:72px;font-size:12px;color:var(--muted);text-align:right;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.why{font-size:13px;color:var(--muted);padding:6px 0 2px}
table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:6px 4px;border-bottom:1px solid var(--line)} th{color:var(--muted);font-weight:600;font-size:12px}
td.r,th.r{text-align:right}
.empty{color:var(--muted);font-size:13px;padding:4px 0}
.log{font:12px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;max-height:280px;overflow:auto;white-space:pre-wrap;word-break:break-word}
.log .WARNING{color:var(--warn)} .log .ERROR,.log .CRITICAL{color:var(--down)}
.err{background:var(--down);color:#fff;border-radius:10px;padding:8px 12px;margin-bottom:10px;display:none}
</style></head>
<body><div class="wrap">
<div id="err" class="err"></div>
<header>
  <span id="dot" class="dot"></span><h1>Deriv Swarm</h1>
  <span id="mode" class="pill">—</span><span id="chan" class="pill">—</span>
  <span class="spacer"></span><span id="upd" class="small">connecting…</span>
</header>

<div class="grid">
  <div class="card kpi"><div class="l">Balance</div><div class="v" id="bal">—</div><div class="s" id="bals">—</div></div>
  <div class="card kpi"><div class="l">Realized P/L</div><div class="v" id="pnl">—</div><div class="s" id="pnls">—</div></div>
  <div class="card kpi"><div class="l">Trades</div><div class="v" id="trd">—</div><div class="s" id="trds">—</div></div>
  <div class="card kpi"><div class="l">Cycle</div><div class="v" id="cyc">—</div><div class="s" id="cycs">—</div></div>
</div>

<section class="card"><h2>Consensus</h2>
  <div id="verdict" class="verdict">Waiting for the first cycle…</div>
  <div class="bar"><i id="wbar" style="width:0"></i><b id="tmark" style="left:85%"></b></div>
  <div class="small" id="wtxt"></div>
  <ul class="reasons" id="reasons"></ul>
  <div class="small" style="margin-top:8px" id="last"></div>
</section>

<div class="two">
<section class="card"><h2>20-agent vote board</h2><div id="votes" class="empty">No votes yet.</div></section>
<div>
<section class="card"><h2>Open positions</h2><div id="pos"></div></section>
<section class="card"><h2>Recent trades</h2><div id="recent"></div></section>
<section class="card"><h2>AI providers</h2><div id="llm"></div></section>
</div></div>

<section class="card"><h2>Log</h2><div id="log" class="log"></div></section>
<p class="small">Read-only view. Updates every 3 seconds. Paper mode places no real orders. · <a href="logout" style="color:inherit">Log out</a></p>
</div>
<script>
const $=id=>document.getElementById(id);
const el=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!=null)e.textContent=text;return e};
const money=(v,c)=>v==null?'—':Number(v).toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2})+(c?' '+c:'');
const signed=v=>v==null?'—':(v>=0?'+':'')+Number(v).toFixed(2);
const dur=s=>{s=Math.max(0,s|0);const h=s/3600|0,m=(s%3600)/60|0;return h?`${h}h ${m}m`:m?`${m}m ${s%60}s`:`${s}s`};
let lastOk=0;

function table(rows,cols){
  if(!rows.length)return el('div','empty','None.');
  const w=el('div','tablewrap'),t=el('table'),hd=el('tr');w.appendChild(t);
  cols.forEach(c=>{const th=el('th',c.r?'r':'',c.h);hd.appendChild(th)});
  const th=el('thead');th.appendChild(hd);t.appendChild(th);
  const tb=el('tbody');
  rows.forEach(r=>{const tr=el('tr');cols.forEach(c=>{const v=c.f(r);const td=el('td',c.r?'r':'');
    if(v instanceof Node)td.appendChild(v);else td.textContent=v;tr.appendChild(td)});tb.appendChild(tr)});
  t.appendChild(tb);return w;
}
const pl=v=>{const s=el('span',v>0?'up':v<0?'down':'',signed(v));return s};

function render(d){
  $('dot').className='dot'+(d.running?' on':'');
  const m=$('mode');m.textContent=d.mode.toUpperCase();m.className='pill '+(d.mode==='live'?'live':'paper');
  $('chan').textContent=(d.channel||'?')+' data';
  $('bal').textContent=money(d.balance,d.currency);
  $('bals').textContent='started '+money(d.start_balance);
  const p=$('pnl');p.textContent=signed(d.realized_pnl);p.className='v '+(d.realized_pnl>0?'up':d.realized_pnl<0?'down':'');
  const ret=d.start_balance?((d.balance-d.start_balance)/d.start_balance*100):0;
  $('pnls').textContent=(ret>=0?'+':'')+ret.toFixed(2)+'% since start';
  const t=d.trades;$('trd').textContent=t.total;
  $('trds').textContent=t.total?`${t.wins}W / ${t.losses}L · ${Math.round(t.wins/t.total*100)}% · ${t.open} open`:`${t.open} open`;
  $('cyc').textContent='#'+d.cycle;
  $('cycs').textContent=`${d.phase} · every ${d.scan_interval_s}s · up ${dur(d.uptime_s)} · ${d.ping_ms??'—'}ms`;

  const c=d.consensus;
  if(c){
    const v=$('verdict');v.textContent=c.headline;v.className='verdict '+(c.approved?'up':'down');
    $('wbar').style.width=Math.min(100,c.weighted||0)+'%';$('tmark').style.left=c.threshold+'%';
    const tl=c.tally||{};
    $('wtxt').textContent=`Weighted ${c.weighted??0}% (needs ≥${c.threshold}%) · ${tl.analytical_approving??0}/${tl.analytical_total??0} analysts approve`+(c.vetoes&&c.vetoes.length?` · vetoes: ${c.vetoes.join(', ')}`:'');
    const ul=$('reasons');ul.replaceChildren(...(c.reasons||[]).map(r=>el('li',null,r)));
  }
  $('last').textContent=d.focus?`Focus: ${d.focus} · Last action: ${d.last_action||'—'}`:(d.last_action||'');

  const box=$('votes');
  if(d.decisions.length){
    box.className='';const frag=document.createDocumentFragment();let sq=0;
    const names={1:'Squad 1 · Scanners',2:'Squad 2 · Analysts',3:'Squad 3 · Contract strategists',4:'Squad 4 · Risk & defense',5:'Squad 5 · Consensus & execution'};
    d.decisions.forEach(a=>{
      if(a.squad!==sq){sq=a.squad;frag.appendChild(el('div','squad',names[sq]||('Squad '+sq)))}
      const det=el('details','agent'),sum=el('summary');
      let b='abs',bt='—';
      if(a.vetoes){b='veto';bt='VETO'}else if(a.approval){b='yes';bt='YES'}else if(!a.error){b='no';bt='NO'}
      sum.append(el('span','name',a.name||a.agent_id),el('span','badge '+b,bt),el('span','conf',Math.round(a.confidence)),el('span','dir',a.recommended_contract||''));
      det.append(sum,el('div','why',(a.reasoning||'')+(a.provider?`  — ${a.provider}`:'')));
      frag.appendChild(det);
    });
    box.replaceChildren(frag);
  }

  $('pos').replaceChildren(table(d.positions,[
    {h:'Symbol',f:r=>r.symbol},{h:'Type',f:r=>r.type},{h:'Stake',r:1,f:r=>money(r.stake)},
    {h:'Ends',r:1,f:r=>r.expires_in_s!=null?r.expires_in_s+'s':'—'}]));
  $('recent').replaceChildren(table(d.recent,[
    {h:'Type',f:r=>r.type},{h:'Stake',r:1,f:r=>money(r.stake)},{h:'P/L',r:1,f:r=>pl(r.profit)},
    {h:'Entry→Exit',r:1,f:r=>r.entry_spot!=null&&r.exit_spot!=null?`${r.entry_spot}→${r.exit_spot}`:'—'}]));
  const llm=Object.entries(d.llm||{}).map(([k,v])=>({k,...v}));
  $('llm').replaceChildren(table(llm,[
    {h:'Provider',f:r=>r.k},{h:'State',f:r=>el('span',!r.enabled?'':r.in_cooldown?'down':'up',!r.enabled?'no key':r.in_cooldown?'cooldown':'ready')},
    {h:'Calls',r:1,f:r=>r.total_calls??0},{h:'Fails',r:1,f:r=>r.total_failures??0}]));

  const lg=$('log'),atBottom=lg.scrollHeight-lg.scrollTop-lg.clientHeight<30;
  lg.replaceChildren(...d.logs.map(l=>{const s=el('div',l.level);
    s.textContent=new Date(l.t*1000).toLocaleTimeString()+'  '+l.msg;return s}));
  if(atBottom)lg.scrollTop=lg.scrollHeight;
}

async function tick(){
  try{
    const r=await fetch('api/state',{cache:'no-store',credentials:'same-origin'});
    if(r.status===401){location.href='login';return}
    if(!r.ok)throw new Error('HTTP '+r.status);
    render(await r.json());lastOk=Date.now();$('err').style.display='none';
  }catch(e){$('err').textContent='Connection problem: '+e.message+' — retrying…';$('err').style.display='block'}
  $('upd').textContent=lastOk?'updated '+Math.round((Date.now()-lastOk)/1000)+'s ago':'connecting…';
}
tick();setInterval(tick,3000);
</script></body></html>"""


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
