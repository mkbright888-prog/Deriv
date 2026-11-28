"""
render_probe.py  —  one-off Deriv reachability probe for Render
───────────────────────────────────────────────────────────────
Deployed to Render to answer a single question: can a Render server reach
Deriv's WebSocket API (or does it get the HTTP 520 block like other data
centers)? Runs the test once at startup, logs the result, then serves it on the
web port so Render keeps the service healthy.
"""
from __future__ import annotations

import asyncio
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

APP_ID = os.environ.get("DERIV_APP_ID", "1089")
BROWSER = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"),
    "Origin": "https://app.deriv.com",
}
ENDPOINTS = [
    "wss://ws.derivws.com/websockets/v3",
    "wss://ws.binaryws.com/websockets/v3",
]
RESULT: dict = {"status": "pending"}


async def _try(url: str, headers) -> dict:
    import websockets
    common = dict(open_timeout=15, ping_interval=None, max_size=2 * 1024 * 1024)
    try:
        if headers:
            try:
                ws = await websockets.connect(url, additional_headers=headers, **common)
            except TypeError:
                ws = await websockets.connect(url, extra_headers=headers, **common)
        else:
            ws = await websockets.connect(url, **common)
        try:
            await ws.send(json.dumps({"ping": 1}))
            reply = await asyncio.wait_for(ws.recv(), timeout=10)
            return {"ok": True, "reply": str(reply)[:80]}
        finally:
            await ws.close()
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:120]}"}


async def _probe() -> dict:
    out = []
    for ep in ENDPOINTS:
        url = f"{ep}?app_id={APP_ID}"
        plain = await _try(url, None)
        browser = await _try(url, BROWSER)
        out.append({"endpoint": ep, "plain": plain, "browser": browser})
    any_ok = any(r["plain"]["ok"] or r["browser"]["ok"] for r in out)
    return {"status": "done", "any_ok": any_ok, "results": out}


def _run_probe() -> None:
    global RESULT
    try:
        RESULT = asyncio.run(_probe())
    except Exception as exc:  # noqa: BLE001
        RESULT = {"status": "error", "error": str(exc)}
    print("DERIV_PROBE_RESULT " + json.dumps(RESULT), flush=True)


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(RESULT).encode())

    def log_message(self, *_a):
        pass


if __name__ == "__main__":
    _run_probe()
    port = int(os.environ.get("PORT", "10000"))
    print(f"DERIV_PROBE serving on :{port}", flush=True)
    HTTPServer(("0.0.0.0", port), _Handler).serve_forever()
