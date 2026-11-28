"""
auth.deriv_oauth
────────────────
"Sign in with Deriv" — OAuth2 login that fetches API tokens for you instead of
creating one by hand at app.deriv.com.

How Deriv OAuth works
──────────────────────
1. You send the user to
       https://oauth.deriv.com/oauth2/authorize?app_id=<APP_ID>
2. They log in and authorise your app on Deriv's site.
3. Deriv redirects the browser back to the Redirect URL registered on your app,
   appending each authorised account's token as query params:
       <redirect>/?acct1=CR123&token1=a1-xxx&cur1=USD&acct2=VRTC9&token2=a1-yyy&cur2=USD
4. Those `tokenN` values ARE API tokens — we hand them to `authorize` exactly
   like a manually-created one.

So that step 3 can land on this program, your Deriv app's **Redirect URL** must
be set to `http://localhost:<PORT>/` (default port 8765). The public demo
app_id 1089 does NOT allow localhost, so for sign-in you need your own app_id
(free): https://api.deriv.com/dashboard  → create app → OAuth details.

Two capture modes
─────────────────
* **local server** (default): we start a tiny web server on localhost, open your
  browser, and catch the redirect automatically. Use this when running on your
  own computer.
* **manual paste** (`--manual`): we print the login URL; you open it, and after
  Deriv redirects (the localhost page may fail to load — that's fine), you copy
  the full address-bar URL and paste it back. Use this on a remote/headless box.
"""
from __future__ import annotations

import http.server
import socket
import threading
import urllib.parse
import webbrowser
from dataclasses import dataclass
from typing import List, Optional

from utils.logger import get_logger

log = get_logger(__name__)

OAUTH_AUTHORIZE_URL = "https://oauth.deriv.com/oauth2/authorize"
DEFAULT_PORT = 8765


@dataclass
class DerivAccount:
    loginid: str
    token: str
    currency: str

    @property
    def is_demo(self) -> bool:
        return self.loginid.upper().startswith("VRT")

    @property
    def kind(self) -> str:
        return "DEMO" if self.is_demo else "REAL"

    def display(self) -> str:
        return f"{self.loginid} ({self.kind}, {self.currency or '?'})"


# ══════════════════════════════════════════════════════════════════════════════
#  URL building + parsing
# ══════════════════════════════════════════════════════════════════════════════
def build_authorize_url(app_id: str, language: str = "EN",
                        brand: str = "deriv") -> str:
    q = urllib.parse.urlencode({"app_id": app_id, "l": language, "brand": brand})
    return f"{OAUTH_AUTHORIZE_URL}?{q}"


def parse_accounts(url_or_query: str) -> List[DerivAccount]:
    """
    Extract accounts from a redirect URL or a bare query string.
    Deriv numbers them acct1/token1/cur1, acct2/token2/cur2, …
    """
    # Accept a full URL or just the query portion.
    parsed = urllib.parse.urlparse(url_or_query)
    query = parsed.query or url_or_query.lstrip("?")
    params = urllib.parse.parse_qs(query, keep_blank_values=True)

    accounts: List[DerivAccount] = []
    i = 1
    while f"acct{i}" in params or f"token{i}" in params:
        acct = params.get(f"acct{i}", [""])[0]
        token = params.get(f"token{i}", [""])[0]
        cur = params.get(f"cur{i}", [""])[0]
        if token:
            accounts.append(DerivAccount(loginid=acct, token=token, currency=cur))
        i += 1
    return accounts


# ══════════════════════════════════════════════════════════════════════════════
#  Local redirect-capture server
# ══════════════════════════════════════════════════════════════════════════════
_SUCCESS_HTML = b"""<!doctype html><html><head><meta charset="utf-8">
<title>Signed in</title><style>
body{font-family:system-ui,sans-serif;background:#0b1020;color:#e6e9f0;
display:flex;height:100vh;align-items:center;justify-content:center;margin:0}
.card{text-align:center;padding:2rem 3rem;background:#131a33;border-radius:16px;
box-shadow:0 10px 40px rgba(0,0,0,.4)}h1{color:#5ad67d;margin:0 0 .5rem}
p{color:#9aa4bf}</style></head><body><div class="card">
<h1>&#10003; Signed in to Deriv</h1>
<p>Tokens captured. You can close this tab and return to the terminal.</p>
</div></body></html>"""


class _CaptureHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        self.server.captured_path = self.path  # type: ignore[attr-defined]
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(_SUCCESS_HTML)
        self.server.capture_event.set()  # type: ignore[attr-defined]

    def log_message(self, *_args):  # silence default stderr logging
        pass


def capture_via_local_server(port: int = DEFAULT_PORT,
                             timeout: float = 180.0) -> Optional[str]:
    """
    Start a one-shot localhost server, wait for Deriv's redirect, return the
    captured path+query (or None on timeout).
    """
    try:
        server = http.server.HTTPServer(("127.0.0.1", port), _CaptureHandler)
    except OSError as exc:
        log.error("Could not bind localhost:%d (%s). Try --port or --manual.",
                  port, exc)
        return None

    server.captured_path = None          # type: ignore[attr-defined]
    server.capture_event = threading.Event()  # type: ignore[attr-defined]

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    log.info("Listening on http://localhost:%d/ for the Deriv redirect…", port)

    got = server.capture_event.wait(timeout)  # type: ignore[attr-defined]
    server.shutdown()
    thread.join(timeout=5)
    if not got:
        return None
    return server.captured_path          # type: ignore[attr-defined]


def _port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


# ══════════════════════════════════════════════════════════════════════════════
#  High-level login
# ══════════════════════════════════════════════════════════════════════════════
def login(app_id: str, *, port: int = DEFAULT_PORT, manual: bool = False,
          open_browser: bool = True) -> List[DerivAccount]:
    """
    Run the OAuth flow and return the authorised accounts (with tokens).
    Raises RuntimeError on failure.
    """
    url = build_authorize_url(app_id)
    print("\n" + "=" * 70)
    print("  SIGN IN WITH DERIV")
    print("=" * 70)
    print(f"  App ID       : {app_id}")
    print(f"  Redirect URL : http://localhost:{port}/   "
          "(must be set on your Deriv app)")
    print(f"\n  Open this URL to sign in:\n\n    {url}\n")

    if manual:
        print("  After you log in, Deriv redirects to the localhost URL. That page")
        print("  may not load here — that's OK. Copy the FULL address-bar URL and")
        print("  paste it below.\n")
        redirect = input("  Paste the redirected URL: ").strip()
        accounts = parse_accounts(redirect)
        if not accounts:
            raise RuntimeError("No tokens found in the pasted URL.")
        return accounts

    # Automatic local-server capture.
    if not _port_is_free(port):
        raise RuntimeError(
            f"Port {port} is already in use. Close what's using it, pick another "
            f"with --port, or use --manual.")
    if open_browser:
        try:
            webbrowser.open(url, new=2)
            print("  (Your browser should open automatically — if not, use the URL above.)\n")
        except Exception:
            pass

    captured = capture_via_local_server(port=port)
    if captured is None:
        raise RuntimeError(
            "Timed out waiting for the Deriv redirect. On a remote/headless "
            "machine use --manual instead.")
    accounts = parse_accounts(captured)
    if not accounts:
        raise RuntimeError(
            "Redirect captured but it carried no tokens — check your app's "
            "Redirect URL and OAuth scopes.")
    return accounts


if __name__ == "__main__":
    # Parsing self-test (no network/browser).
    sample = ("http://localhost:8765/?acct1=VRTC1001&token1=a1-demo&cur1=USD"
              "&acct2=CR500123&token2=a1-real&cur2=USD")
    for a in parse_accounts(sample):
        print(a.display(), "→", a.token)
    print("authorize url:", build_authorize_url("1089"))
