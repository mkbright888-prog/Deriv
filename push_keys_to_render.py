"""
push_keys_to_render.py  —  copy your AI keys from .env to your Render service
─────────────────────────────────────────────────────────────────────────────
Run this where your keys already live (e.g. Termux on your phone):

    python push_keys_to_render.py

It reads GROQ_API_KEY / GEMINI_API_KEY / NVIDIA_API_KEY from your local .env,
asks for a Render API key (hidden input — create one at dashboard.render.com →
Account Settings → API Keys), sets each key on the `deriv-swarm` service
(other settings are left untouched) and triggers a redeploy.

Keys travel only from this device to Render over HTTPS. Nothing is printed
except masked previews.
"""
from __future__ import annotations

import getpass
import os
import sys

try:
    import httpx
except ImportError:
    print("httpx missing — run:  pip install httpx")
    sys.exit(1)

from auth.env_store import mask, read_env

API = "https://api.render.com/v1"
SERVICE_NAME = os.environ.get("RENDER_SERVICE_NAME", "deriv-swarm")
KEYS = ("GROQ_API_KEY", "GEMINI_API_KEY", "NVIDIA_API_KEY")
_PLACEHOLDERS = ("your_", "gsk_your", "nvapi-your")


def _real(v: str | None) -> bool:
    return bool(v) and not v.lower().startswith(_PLACEHOLDERS)


def main() -> int:
    env = read_env()
    found = {k: env[k] for k in KEYS if _real(env.get(k))}
    print("\n" + "=" * 56)
    print("  PUSH AI KEYS → RENDER")
    print("=" * 56)
    if not found:
        print("  ✗ No real AI keys found in .env.")
        print("    Add them first:  python configure.py keys")
        return 1
    for k in KEYS:
        print(f"  {k:16}: {mask(found[k]) if k in found else '(not set — skipped)'}")

    token = os.environ.get("RENDER_API_KEY", "").strip()
    if not token:
        print("\n  Create a Render API key: dashboard.render.com → Account")
        print("  Settings → API Keys → Create API Key. Then paste it below")
        print("  (typing is hidden — that's normal).\n")
        try:
            token = getpass.getpass("  Render API key: ").strip()
        except Exception:
            token = input("  Render API key: ").strip()
    if not token:
        print("  Cancelled.")
        return 1

    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json",
               "Content-Type": "application/json"}
    with httpx.Client(timeout=30.0, headers=headers) as http:
        r = http.get(f"{API}/services", params={"name": SERVICE_NAME, "limit": 20})
        if r.status_code == 401:
            print("  ✗ Render rejected that API key (401). Check it and try again.")
            return 1
        r.raise_for_status()
        services = [x.get("service", x) for x in r.json()]
        svc = next((s for s in services if s.get("name") == SERVICE_NAME), None)
        if not svc:
            print(f"  ✗ No Render service named '{SERVICE_NAME}' on this account.")
            return 1
        sid = svc["id"]
        print(f"\n  Service: {SERVICE_NAME} ({sid})")

        for k, v in found.items():
            resp = http.put(f"{API}/services/{sid}/env-vars/{k}", json={"value": v})
            ok = resp.status_code == 200
            print(f"  {'✓' if ok else '✗'} {k} {'saved' if ok else f'failed (HTTP {resp.status_code})'}")
            if not ok:
                return 1

        resp = http.post(f"{API}/services/{sid}/deploys", json={})
        if resp.status_code in (200, 201, 202):
            print("  ✓ Redeploy started — the swarm restarts with your keys in ~3 min.")
        else:
            print(f"  ⚠ Keys saved, but redeploy request returned HTTP {resp.status_code}.")
            print("    Trigger it manually: Render dashboard → Manual Deploy.")

    url = (svc.get("serviceDetails") or {}).get("url", "")
    print("-" * 56)
    print(f"  ✅ Done. Open your dashboard: {url}")
    print("  Tip: you can delete the Render API key afterwards if you like.")
    print("-" * 56 + "\n")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nCancelled.")
        sys.exit(130)
