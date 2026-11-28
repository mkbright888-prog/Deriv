"""
check_deriv.py  —  Deriv connection diagnostic
───────────────────────────────────────────────
Run this to find out whether your device can reach Deriv's live data servers,
and which endpoint/headers work. It makes NO trades and needs no keys.

    python check_deriv.py

Report the summary at the bottom if you need help.
"""
from __future__ import annotations

import asyncio
import json
import sys

try:
    import websockets
except ImportError:
    print("websockets not installed. Run:  pip install websockets")
    sys.exit(1)

from config import settings

BROWSER_HEADERS = {
    "User-Agent": settings.deriv.ws_user_agent,
    "Origin": settings.deriv.ws_origin,
}
APP_ID = settings.deriv.app_id

ENDPOINTS = [
    "wss://ws.derivws.com/websockets/v3",
    "wss://ws.binaryws.com/websockets/v3",
    "wss://frontend.binaryws.com/websockets/v3",
]


async def _attempt(endpoint: str, headers) -> tuple[bool, str]:
    url = f"{endpoint}?app_id={APP_ID}"
    common = dict(ping_interval=None, open_timeout=15, max_size=2 * 1024 * 1024)
    try:
        try:
            ws = await websockets.connect(url, additional_headers=headers, **common)
        except TypeError:
            ws = await websockets.connect(url, extra_headers=headers, **common)
        try:
            await ws.send(json.dumps({"ping": 1}))
            resp = await asyncio.wait_for(ws.recv(), timeout=10)
            data = json.loads(resp)
            ok = data.get("ping") == "pong" or "ping" in data
            return ok, "pong received" if ok else f"unexpected reply: {resp[:60]}"
        finally:
            await ws.close()
    except Exception as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:90]}"


async def main() -> None:
    print("\n" + "=" * 56)
    print("  DERIV CONNECTION CHECK")
    print("=" * 56)
    print(f"  app_id: {APP_ID}")
    print("  Testing each server (with browser headers)…\n")

    results = []
    for ep in ENDPOINTS:
        ok, detail = await _attempt(ep, BROWSER_HEADERS)
        mark = "✓ WORKS" if ok else "✗ fail "
        print(f"  [{mark}] {ep}")
        print(f"            {detail}")
        results.append((ep, ok, detail))

    # Also test the primary WITHOUT headers, to show whether headers are the fix.
    print("\n  Control test (no browser headers):")
    ok_plain, detail_plain = await _attempt(ENDPOINTS[0], None)
    print(f"  [{'✓ WORKS' if ok_plain else '✗ fail '}] {ENDPOINTS[0]}  — {detail_plain}")

    print("\n" + "-" * 56)
    working = [ep for ep, ok, _ in results if ok]
    if working:
        print(f"  ✅ SUCCESS — you can reach Deriv via:\n     {working[0]}")
        print("  You're good to run:  python main.py --symbol R_75 --no-dashboard")
    else:
        print("  ❌ No Deriv server reachable from this network.")
        print("  Likely causes & fixes:")
        print("   • Your mobile carrier / Wi-Fi may block or throttle it →")
        print("     try switching between Wi-Fi and mobile data.")
        print("   • A VPN/proxy can trigger HTTP 520 → turn it off.")
        print("   • Deriv may be region-restricted where you are → a different")
        print("     network or location may be required.")
    print("-" * 56 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
