"""
check_deriv.py  —  Deriv connection diagnostic (new Options API)
────────────────────────────────────────────────────────────────
Checks that this machine can reach Deriv's public market-data WebSocket and,
if DERIV_API_TOKEN + DERIV_APP_ID are set, that your account login works.
Makes NO trades.

    python check_deriv.py
"""
from __future__ import annotations

import asyncio
import sys

from config import settings
from core.deriv_client import DerivClient


async def main() -> int:
    print("\n" + "=" * 56)
    print("  DERIV CONNECTION CHECK  (Options API)")
    print("=" * 56)
    client = DerivClient()
    ok = True
    try:
        await client.connect()
        print(f"  ✓ Connected — channel: {client.channel.upper()}")
        ms = await client.ping()
        print(f"  ✓ Ping: {ms:.0f} ms")
        syms = await client.active_symbols("brief")
        open_syms = [s for s in syms if s.get("exchange_is_open") == 1]
        print(f"  ✓ active_symbols: {len(syms)} total, {len(open_syms)} open")
        for s in [s for s in syms if s.get("market") == "synthetic_index"][:4]:
            print(f"      {s.get('symbol'):12} {s.get('display_name')}")
        hist = await client.ticks_history("R_75", count=5, style="ticks")
        prices = (hist.get("history") or {}).get("prices", [])
        print(f"  ✓ R_75 last ticks: {prices}")
        if client.is_authenticated:
            print(f"  ✓ Account {client.account_id}: "
                  f"{client.balance:.2f} {client.currency}")
        elif settings.deriv.api_token and not settings.deriv.app_id:
            print("  ⓘ Token set but DERIV_APP_ID is empty — register an app on")
            print("    developers.deriv.com for account access (paper mode works).")
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"  ✗ FAILED: {type(exc).__name__}: {exc}")
    finally:
        await client.close()
    print("-" * 56)
    print("  ✅ Deriv reachable — you can run the bot." if ok
          else "  ❌ Could not reach Deriv from this network.")
    print("-" * 56 + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
