"""
core.deriv_auth
───────────────
"Log in with Deriv" for the web dashboard — OAuth 2.0 Authorization Code + PKCE,
per developers.deriv.com/docs/intro/oauth:

    1. GET https://auth.deriv.com/oauth2/auth?response_type=code&client_id=<APP_ID>
           &redirect_uri=<exact registered URL>&scope=trade&state=…
           &code_challenge=…&code_challenge_method=S256
    2. Deriv redirects back with ?code=…&state=…
    3. POST https://auth.deriv.com/oauth2/token (form-encoded):
           grant_type=authorization_code, client_id, code, code_verifier, redirect_uri
       → {"access_token": "...", "expires_in": 2592000, "token_type": "Bearer"}

No client secret, no refresh tokens: when the token expires the user logs in
again. The user's Deriv password is only ever typed on Deriv's own page.

Also supports a Personal Access Token (pat_…) + App ID as an alternative.
"""
from __future__ import annotations

import base64
import hashlib
import secrets
import time
import urllib.parse
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

import httpx

AUTH_URL = "https://auth.deriv.com/oauth2/auth"
TOKEN_URL = "https://auth.deriv.com/oauth2/token"
DEFAULT_SCOPE = "trade"


@dataclass
class DerivCredentials:
    kind: str                      # "oauth" | "pat"
    token: str
    app_id: str
    expires_at: Optional[float] = None     # epoch seconds (OAuth only)
    obtained_at: float = 0.0

    @property
    def expired(self) -> bool:
        return self.expires_at is not None and time.time() >= self.expires_at - 60

    @property
    def expires_in_s(self) -> Optional[int]:
        return None if self.expires_at is None else max(0, int(self.expires_at - time.time()))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> Optional["DerivCredentials"]:
        try:
            return cls(kind=d["kind"], token=d["token"], app_id=str(d.get("app_id", "")),
                       expires_at=d.get("expires_at"), obtained_at=d.get("obtained_at", 0.0))
        except (KeyError, TypeError):
            return None


def make_pkce() -> Tuple[str, str]:
    """(code_verifier, code_challenge) — S256."""
    verifier = secrets.token_urlsafe(64)[:96]
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def build_authorize_url(app_id: str, redirect_uri: str, state: str,
                        code_challenge: str, scope: str = DEFAULT_SCOPE) -> str:
    q = urllib.parse.urlencode({
        "response_type": "code",
        "client_id": app_id,
        "redirect_uri": redirect_uri,
        "scope": scope,
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    })
    return f"{AUTH_URL}?{q}"


class OAuthError(RuntimeError):
    pass


async def exchange_code(app_id: str, code: str, verifier: str, redirect_uri: str,
                        http: Optional[httpx.AsyncClient] = None) -> DerivCredentials:
    data = {"grant_type": "authorization_code", "client_id": app_id, "code": code,
            "code_verifier": verifier, "redirect_uri": redirect_uri}
    own = http is None
    http = http or httpx.AsyncClient(timeout=20.0, trust_env=True)
    try:
        r = await http.post(TOKEN_URL, data=data,
                            headers={"Accept": "application/json"})
    finally:
        if own:
            await http.aclose()
    try:
        body = r.json()
    except ValueError:
        body = {}
    if r.status_code != 200 or "access_token" not in body:
        msg = body.get("error_description") or body.get("error") or r.text[:200]
        raise OAuthError(f"token exchange failed (HTTP {r.status_code}): {msg}")
    now = time.time()
    exp = body.get("expires_in")
    return DerivCredentials(kind="oauth", token=body["access_token"], app_id=app_id,
                            expires_at=(now + float(exp)) if exp else None,
                            obtained_at=now)


class PendingLogins:
    """Short-lived state → PKCE verifier map (CSRF protection for the callback)."""

    def __init__(self, ttl_s: float = 600) -> None:
        self.ttl = ttl_s
        self._items: Dict[str, Tuple[str, str, float]] = {}

    def new(self, app_id: str) -> Tuple[str, str]:
        self._gc()
        state = secrets.token_hex(16)
        verifier, challenge = make_pkce()
        self._items[state] = (verifier, app_id, time.time())
        return state, challenge

    def take(self, state: str) -> Optional[Tuple[str, str]]:
        self._gc()
        item = self._items.pop(state, None)
        return None if item is None else (item[0], item[1])

    def _gc(self) -> None:
        cutoff = time.time() - self.ttl
        for k in [k for k, v in self._items.items() if v[2] < cutoff]:
            self._items.pop(k, None)
