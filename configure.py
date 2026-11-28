"""
configure.py  —  one place to set up the swarm's credentials
────────────────────────────────────────────────────────────
Interactive helper that writes your API keys and Deriv login into `.env`
(created from `.env.example` on first run). Nothing here trades — it only
stores credentials.

Run it:

    python configure.py            # interactive menu
    python configure.py login      # jump straight to "Sign in with Deriv"
    python configure.py status     # show what's configured (secrets masked)

Where do the API keys go?
    → into the `.env` file in this folder. This tool writes them for you, or you
      can edit `.env` by hand (copy `.env.example` → `.env` first).
    • Groq   : https://console.groq.com/keys              → GROQ_API_KEY
    • Gemini : https://aistudio.google.com/app/apikey     → GEMINI_API_KEY
    • Nvidia : https://build.nvidia.com/  (Get API Key)   → NVIDIA_API_KEY
    • Deriv  : sign in below (OAuth) OR paste a token from
               https://app.deriv.com/account/api-token    → DERIV_API_TOKEN
"""
from __future__ import annotations

import getpass
import sys
from typing import List

from auth import deriv_oauth
from auth.deriv_oauth import DerivAccount
from auth.env_store import ENV_PATH, ensure_env, mask, read_env, set_env_vars

KEY_SOURCES = {
    "GROQ_API_KEY": "Groq        (https://console.groq.com/keys)",
    "GEMINI_API_KEY": "Gemini      (https://aistudio.google.com/app/apikey)",
    "NVIDIA_API_KEY": "Nvidia NIM  (https://build.nvidia.com/)",
}

# Placeholder values shipped in .env.example that don't count as a real key.
_PLACEHOLDER_PREFIXES = ("your_", "gsk_your", "nvapi-your")


def _is_real(value: str | None) -> bool:
    return bool(value) and not value.lower().startswith(_PLACEHOLDER_PREFIXES)


def _prompt_secret(label: str) -> str:
    """Hidden input where possible; falls back to visible input without a tty."""
    try:
        return getpass.getpass(f"  {label}: ").strip()
    except (EOFError, getpass.GetPassWarning, Exception):
        return input(f"  {label}: ").strip()


# ── commands ──────────────────────────────────────────────────────────────────
def cmd_status() -> None:
    ensure_env()
    env = read_env()
    print(f"\n  Config file: {ENV_PATH}")
    print("  " + "-" * 50)
    rows = [
        ("Deriv app_id", env.get("DERIV_APP_ID", "")),
        ("Deriv token", mask(env.get("DERIV_API_TOKEN"))),
        ("Trading mode", env.get("TRADING_MODE", "paper (default)")),
        ("Currency", env.get("DEFAULT_CURRENCY", "USD (default)")),
        ("GROQ_API_KEY", mask(env.get("GROQ_API_KEY"))),
        ("GEMINI_API_KEY", mask(env.get("GEMINI_API_KEY"))),
        ("NVIDIA_API_KEY", mask(env.get("NVIDIA_API_KEY"))),
    ]
    for label, val in rows:
        print(f"  {label:16}: {val}")
    print("  " + "-" * 50)
    enabled = sum(_is_real(env.get(k)) for k in KEY_SOURCES)
    print(f"  LLM providers with a key: {enabled}/3")
    deriv_ok = _is_real(env.get("DERIV_API_TOKEN"))
    print(f"  Deriv token: {'set ✓' if deriv_ok else 'NOT set — run: python configure.py login'}")
    print()


def cmd_keys() -> None:
    ensure_env()
    env = read_env()
    print("\n  Enter API keys (press Enter to keep the current value).")
    updates = {}
    for key, src in KEY_SOURCES.items():
        current = mask(env.get(key))
        print(f"\n  {src}\n    current: {current}")
        val = _prompt_secret(f"new {key} (blank = keep)")
        if val:
            updates[key] = val
    if updates:
        set_env_vars(updates)
        print(f"\n  ✓ Saved {len(updates)} key(s) to {ENV_PATH}\n")
    else:
        print("\n  Nothing changed.\n")


def cmd_appid() -> None:
    ensure_env()
    env = read_env()
    print(f"\n  Current Deriv app_id: {env.get('DERIV_APP_ID', '(unset)')}")
    print("  Create your own app (free) at https://api.deriv.com/dashboard")
    print("  and set its OAuth Redirect URL to  http://localhost:8765/")
    val = input("  New DERIV_APP_ID (blank = keep): ").strip()
    if val:
        set_env_vars({"DERIV_APP_ID": val})
        print(f"  ✓ app_id set to {val}\n")


def cmd_token() -> None:
    ensure_env()
    print("\n  Paste a Deriv API token from")
    print("  https://app.deriv.com/account/api-token  (scopes: read, trade).")
    token = _prompt_secret("DERIV_API_TOKEN")
    if token:
        set_env_vars({"DERIV_API_TOKEN": token})
        print(f"  ✓ Token saved to {ENV_PATH}\n")


def cmd_login(manual: bool = False, port: int = deriv_oauth.DEFAULT_PORT) -> None:
    ensure_env()
    env = read_env()
    app_id = env.get("DERIV_APP_ID", "").strip()

    if not app_id or app_id == "1089":
        print("\n  ⚠ OAuth sign-in needs YOUR OWN Deriv app_id (the public 1089")
        print("    app does not allow localhost redirects).")
        print("    Create one at https://api.deriv.com/dashboard and set its")
        print(f"    OAuth Redirect URL to  http://localhost:{port}/")
        entered = input("\n  Enter your Deriv app_id now (blank to cancel): ").strip()
        if not entered:
            print("  Cancelled.\n")
            return
        app_id = entered
        set_env_vars({"DERIV_APP_ID": app_id})

    try:
        accounts = deriv_oauth.login(app_id, port=port, manual=manual)
    except RuntimeError as exc:
        print(f"\n  ✗ Sign-in failed: {exc}\n")
        return

    account = _choose_account(accounts)
    if account is None:
        print("  Cancelled.\n")
        return

    updates = {
        "DERIV_API_TOKEN": account.token,
        "DERIV_APP_ID": app_id,
    }
    if account.currency:
        updates["DEFAULT_CURRENCY"] = account.currency
    # Default a real-money login to paper mode for safety; the user opts in later.
    if not account.is_demo:
        updates["TRADING_MODE"] = read_env().get("TRADING_MODE", "paper") or "paper"

    set_env_vars(updates)
    print(f"\n  ✓ Signed in as {account.display()}")
    print(f"  ✓ Token saved to {ENV_PATH}")
    if not account.is_demo:
        print("  ⚠ This is a REAL-money account. TRADING_MODE stays 'paper' until")
        print("    you deliberately set it to 'live'. Test on demo first.")
    print()


def _choose_account(accounts: List[DerivAccount]) -> DerivAccount | None:
    if not accounts:
        return None
    if len(accounts) == 1:
        return accounts[0]
    print("\n  Authorised accounts:")
    for i, a in enumerate(accounts, 1):
        print(f"    [{i}] {a.display()}")
    # Recommend the first demo account for safety.
    demo_idx = next((i for i, a in enumerate(accounts, 1) if a.is_demo), 1)
    raw = input(f"\n  Choose account to use [default {demo_idx} = safest]: ").strip()
    if not raw:
        return accounts[demo_idx - 1]
    try:
        idx = int(raw)
        if 1 <= idx <= len(accounts):
            return accounts[idx - 1]
    except ValueError:
        pass
    print("  Invalid choice.")
    return None


# ── interactive menu ──────────────────────────────────────────────────────────
def menu() -> None:
    print("\n" + "=" * 60)
    print("  DERIV SWARM — SETUP")
    print("=" * 60)
    while True:
        print("""
  1) Show status
  2) Sign in with Deriv  (OAuth, recommended)
  3) Paste a Deriv API token manually
  4) Set Deriv app_id
  5) Enter LLM API keys (Groq / Gemini / Nvidia)
  6) Quit""")
        choice = input("\n  Select [1-6]: ").strip()
        if choice == "1":
            cmd_status()
        elif choice == "2":
            m = input("  Remote/headless machine? (manual paste) [y/N]: ").strip().lower()
            cmd_login(manual=m == "y")
        elif choice == "3":
            cmd_token()
        elif choice == "4":
            cmd_appid()
        elif choice == "5":
            cmd_keys()
        elif choice in ("6", "q", "quit", "exit"):
            print("  Done.\n")
            return
        else:
            print("  Please choose 1-6.")


def main(argv: List[str]) -> int:
    if not argv:
        menu()
        return 0
    cmd = argv[0].lower()
    manual = "--manual" in argv
    port = deriv_oauth.DEFAULT_PORT
    for a in argv:
        if a.startswith("--port="):
            try:
                port = int(a.split("=", 1)[1])
            except ValueError:
                pass
    if cmd == "status":
        cmd_status()
    elif cmd == "login":
        cmd_login(manual=manual, port=port)
    elif cmd == "keys":
        cmd_keys()
    elif cmd == "token":
        cmd_token()
    elif cmd in ("help", "-h", "--help"):
        print(__doc__)
    else:
        print(f"Unknown command: {cmd}\n")
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        print("\nCancelled.")
        sys.exit(130)
