"""
check_curl.py  —  does curl_cffi (browser impersonation) defeat Deriv's HTTP 520?
──────────────────────────────────────────────────────────────────────────────
This tries to reach Deriv's WebSocket using curl_cffi with a real Chrome TLS
fingerprint. If it gets a "pong" back, impersonation works and we can rebuild
the bot's connection on top of it. Makes no trades, needs no keys.

    python check_curl.py
"""
from __future__ import annotations

import json
import sys

try:
    import curl_cffi
    from curl_cffi import requests as cffi_requests
except Exception as exc:  # noqa: BLE001
    print(f"curl_cffi not usable: {exc}")
    print("Install it with:  pip install curl_cffi")
    sys.exit(1)

from config import settings

VERSION = getattr(curl_cffi, "__version__", "?")
URL = f"wss://ws.derivws.com/websockets/v3?app_id={settings.deriv.app_id}"


def _to_text(msg) -> str:
    if isinstance(msg, tuple):           # some versions return (data, flags)
        msg = msg[0]
    if isinstance(msg, (bytes, bytearray)):
        return bytes(msg).decode("utf-8", "ignore")
    return str(msg)


def _try(impersonate) -> tuple[bool, str]:
    label = impersonate or "none"
    try:
        session = cffi_requests.Session()
        if not hasattr(session, "ws_connect"):
            return False, "this curl_cffi build has no ws_connect() API"
        kwargs = {}
        if impersonate:
            kwargs["impersonate"] = impersonate
        ws = session.ws_connect(URL, **kwargs)
        try:
            ws.send(json.dumps({"ping": 1}))
            reply = _to_text(ws.recv())
            data = json.loads(reply) if reply.strip().startswith("{") else {}
            ok = ("ping" in data) or ("pong" in reply)
            return ok, (f"reply: {reply[:70]}" if ok else f"odd reply: {reply[:70]}")
        finally:
            try:
                ws.close()
            except Exception:
                pass
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {str(exc)[:110]}"


def main() -> None:
    print("\n" + "=" * 56)
    print("  CURL_CFFI IMPERSONATION CHECK")
    print("=" * 56)
    print(f"  curl_cffi version: {VERSION}")
    print(f"  app_id: {settings.deriv.app_id}")
    print(f"  endpoint: ws.derivws.com\n")

    worked = None
    for imp in ("chrome", "chrome124", "chrome120", "safari17_0", None):
        ok, detail = _try(imp)
        print(f"  [{'✓ WORKS' if ok else '✗ fail '}] impersonate={imp or 'none'}")
        print(f"            {detail}")
        if ok:
            worked = imp
            break

    print("\n" + "-" * 56)
    if worked is not None:
        print(f"  ✅ SUCCESS — curl_cffi bypasses the block (impersonate='{worked}')!")
        print("     Tell Claude this worked and which value, and it will rebuild")
        print("     the bot's connection to use it.")
    else:
        print("  ❌ Still blocked even with browser impersonation.")
        print("     Deriv is using a stronger challenge than TLS fingerprinting.")
        print("     The realistic path is to run the bot on a computer/cloud VM.")
    print("-" * 56 + "\n")


if __name__ == "__main__":
    main()
