"""
check_deriv2.py  —  match what the Deriv web app actually sends
───────────────────────────────────────────────────────────────
Your browser reaches Deriv but every bot gets HTTP 520. The difference is likely
the exact URL parameters / Origin / endpoint host the web app uses. This tries
the known good combinations. No trades, no keys.

    python check_deriv2.py
"""
from __future__ import annotations

import asyncio
import json
import sys

try:
    import websockets
except ImportError:
    print("Run: pip install websockets"); sys.exit(1)

from config import settings

APP = settings.deriv.app_id
BROWSER_UA = ("Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/125.0.0.0 Mobile Safari/537.36")

# (label, full_url, origin)
VARIANTS = [
    ("derivws +brand +home-origin",
     f"wss://ws.derivws.com/websockets/v3?app_id={APP}&l=EN&brand=deriv",
     "https://home.deriv.com"),
    ("derivws +brand, no origin",
     f"wss://ws.derivws.com/websockets/v3?app_id={APP}&l=EN&brand=deriv",
     None),
    ("derivws +brand +app-origin",
     f"wss://ws.derivws.com/websockets/v3?app_id={APP}&l=EN&brand=deriv",
     "https://app.deriv.com"),
    ("ws.deriv.com +brand +home-origin",
     f"wss://ws.deriv.com/websockets/v3?app_id={APP}&l=EN&brand=deriv",
     "https://home.deriv.com"),
    ("derivws plain +home-origin",
     f"wss://ws.derivws.com/websockets/v3?app_id={APP}",
     "https://home.deriv.com"),
]


async def _try(label, url, origin):
    headers = {"User-Agent": BROWSER_UA}
    if origin:
        headers["Origin"] = origin
    common = dict(ping_interval=None, open_timeout=15, max_size=2 * 1024 * 1024)
    try:
        try:
            ws = await websockets.connect(url, additional_headers=headers, **common)
        except TypeError:
            ws = await websockets.connect(url, extra_headers=headers, **common)
        try:
            await ws.send(json.dumps({"ping": 1}))
            reply = await asyncio.wait_for(ws.recv(), timeout=10)
            return True, f"reply: {str(reply)[:55]}"
        finally:
            await ws.close()
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {str(exc)[:70]}"


async def main():
    print("\n" + "=" * 56)
    print("  DERIV WEB-APP MATCH CHECK")
    print("=" * 56 + f"\n  app_id: {APP}\n")
    winner = None
    for label, url, origin in VARIANTS:
        ok, detail = await _try(label, url, origin)
        print(f"  [{'✓ WORKS' if ok else '✗ fail '}] {label}")
        print(f"            {detail}")
        if ok and winner is None:
            winner = (label, url, origin)
    print("\n" + "-" * 56)
    if winner:
        print(f"  ✅ FOUND A WORKING COMBO:\n     {winner[0]}")
        print(f"     url={winner[1]}\n     origin={winner[2]}")
        print("  Tell Claude this label and it will lock the bot to it.")
    else:
        print("  ❌ None worked. Deriv is blocking programmatic access from this")
        print("     network/device regardless of request shape.")
        print("  → Next step: run on a computer (details from Claude).")
    print("-" * 56 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
