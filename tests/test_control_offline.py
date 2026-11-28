"""
tests.test_control_offline
──────────────────────────
End-to-end checks of the dashboard control plane with a fake Deriv account
backend (no network): OAuth login flow, PAT login, account listing/selection,
paper↔live safety rules, kill switch, Deriv activity, settings panel, CSRF
guard and persistence across a simulated restart.

Run:  python -m tests.test_control_offline
"""
from __future__ import annotations

import asyncio
import tempfile
import urllib.parse
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

import engine.control as control_mod
from config import TradingMode, settings
from agents.registry import build_swarm
from core.deriv_auth import DerivCredentials
from core.store import Store
from engine.control import Controller
from engine.loop import TradingLoop
from engine.web import Dashboard
from tests.test_loop_offline import FakeDerivClient, MockRouter

ACCOUNTS = [
    {"account_id": "DOT900001", "account_type": "demo", "balance": 10000.0,
     "currency": "USD", "status": "active", "group": "row"},
    {"account_id": "ROT500777", "account_type": "real", "balance": 25.5,
     "currency": "USD", "status": "active", "group": "row"},
]


class FakeAccountDeriv(FakeDerivClient):
    """Adds the account-related surface of DerivClient."""

    def __init__(self):
        super().__init__()
        self.creds = None
        self.accounts = []
        self.selected_account_id = None
        self.account_id = None
        self.channel = "public"
        self.auth_error = ""
        self.reconnects = 0

    @property
    def has_credentials(self):
        return self.creds is not None and not self.creds.expired

    @property
    def is_authenticated(self):
        return self.channel in ("demo", "real")

    def set_credentials(self, creds):
        self.creds = creds

    def clear_credentials(self):
        self.creds = None
        self.account_id = None
        self.selected_account_id = None

    async def fetch_accounts(self):
        if self.creds is None or self.creds.token == "bad":
            raise RuntimeError("401 Unauthorized")
        self.accounts = [dict(a) for a in ACCOUNTS]
        return self.accounts

    async def reconnect(self):
        self.reconnects += 1
        if self.has_credentials and self.selected_account_id:
            acct = next(a for a in ACCOUNTS if a["account_id"] == self.selected_account_id)
            self.account_id, self.channel = acct["account_id"], acct["account_type"]
        else:
            self.account_id, self.channel = None, "public"

    async def get_balance(self, subscribe=False):
        if not self.is_authenticated:
            return {}
        acct = next(a for a in ACCOUNTS if a["account_id"] == self.account_id)
        return {"balance": acct["balance"], "currency": "USD"}

    async def send(self, payload, *, timeout=None):
        if "portfolio" in payload:
            return {"portfolio": {"contracts": [{"contract_id": 111, "contract_type": "CALL",
                                                 "underlying_symbol": "R_75", "buy_price": 1,
                                                 "payout": 1.95}]}}
        if "profit_table" in payload:
            return {"profit_table": {"transactions": [
                {"contract_id": 222, "contract_type": "PUT", "buy_price": 2,
                 "sell_price": 3.8, "sell_time": 1700000000}]}}
        return {}


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    assert cond, f"{name}: {detail}"


async def _run():
    tmp = Path(tempfile.mkdtemp()) / "state.json"
    object.__setattr__(settings, "trading_mode", TradingMode.PAPER)
    object.__setattr__(settings, "dashboard_password", "pw123456")
    object.__setattr__(settings.deriv, "app_id", "")
    router, deriv = MockRouter(), FakeAccountDeriv()
    loop = TradingLoop(deriv, router, build_swarm(router))   # type: ignore[arg-type]
    store = Store(database_url="", secret_key="test-secret", path=tmp)
    ctl = Controller(loop, router, store=store)
    await ctl.startup()

    # Fake the Deriv token endpoint.
    async def fake_exchange(app_id, code, verifier, redirect_uri, http=None):
        assert code == "GOODCODE" and len(verifier) > 40
        return DerivCredentials(kind="oauth", token="ory_at_x", app_id=app_id,
                                expires_at=9e12, obtained_at=0)
    control_mod.exchange_code = fake_exchange

    async def drain():                       # apply the requested reconnect
        if loop._reconnect_requested:
            loop._reconnect_requested = False
            await deriv.reconnect()

    dash = Dashboard(loop, ctl)
    async with TestClient(TestServer(dash.app)) as c:
        await c.post("/login", data={"password": "pw123456"})
        H = {"X-Swarm": "1"}

        print("== CSRF + settings ==")
        r = await c.post("/api/config", json={"changes": {"min_quorum": 5}})
        check("POST without X-Swarm header refused", r.status == 403)
        r = await c.post("/api/config", headers=H, json={"changes": {"scan_interval_s": 1}})
        j = await r.json()
        check("invalid setting rejected with message", not j["ok"] and "scan_interval_s" in j["errors"])
        r = await c.post("/api/config", headers=H,
                         json={"changes": {"min_quorum": 5, "deriv_app_id": "54321",
                                           "nvidia_api_key": "nvapi-REALKEY99"}})
        j = await r.json()
        check("valid settings applied", j["ok"] and settings.consensus.min_quorum == 5
              and settings.deriv.app_id == "54321", str(j))
        r = await c.get("/api/config"); j = await r.json()
        dump = str(j)
        check("API key never sent back to the browser", "REALKEY99" not in dump)
        check("settings panel lists many fields",
              sum(len(s["fields"]) for s in j["config"]["sections"]) >= 30)

        print("\n== Log in with Deriv (OAuth) ==")
        r = await c.get("/deriv/login", allow_redirects=False)
        loc = r.headers["Location"]
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(loc).query))
        check("redirects to Deriv's own login page", loc.startswith("https://auth.deriv.com/oauth2/auth"))
        check("uses App ID, PKCE S256 and trade scope",
              q.get("client_id") == "54321" and q.get("code_challenge_method") == "S256"
              and q.get("scope") == "trade" and len(q.get("code_challenge", "")) >= 43)
        check("redirect_uri points back to /deriv/callback",
              q.get("redirect_uri", "").endswith("/deriv/callback"))
        r = await c.get("/deriv/callback?code=GOODCODE&state=forged", allow_redirects=False)
        check("forged/expired state rejected", "err=" in r.headers["Location"]
              and not deriv.has_credentials)
        ctl.pending._items.clear()          # simulate a server restart mid-login
        r = await c.get(f"/deriv/callback?code=GOODCODE&state={q['state']}", allow_redirects=False)
        check("login survives a restart mid-login (state in store)",
              deriv.has_credentials and "msg=" in r.headers["Location"])
        check("demo account selected by default", deriv.selected_account_id == "DOT900001")
        check("still in PAPER after login", settings.trading_mode is TradingMode.PAPER)
        r = await c.get(f"/deriv/callback?code=GOODCODE&state={q['state']}", allow_redirects=False)
        check("state can't be replayed", "err=" in r.headers["Location"])

        print("\n== accounts & live switching ==")
        r = await c.get("/api/deriv/accounts"); j = await r.json()
        types = {a["account_type"]: a["balance"] for a in j["result"]}
        check("both demo and real balances listed", types == {"demo": 10000.0, "real": 25.5}, str(types))
        await asyncio.sleep(0.05)               # let the immediate reconnect run
        check("account connects right after login (no waiting for a cycle)",
              deriv.account_id == "DOT900001" and deriv.channel == "demo")
        deriv.channel, deriv.account_id = "public", None   # simulate still connecting
        r = await c.post("/api/trading/mode", headers=H, json={"mode": "live"})
        j = await r.json()
        check("live refused while not connected to the account", not j["ok"], j.get("error", ""))
        await deriv.reconnect()
        r = await c.post("/api/trading/mode", headers=H, json={"mode": "live"})
        j = await r.json()
        check("live on DEMO allowed once connected", j["ok"] and settings.trading_mode is TradingMode.LIVE)
        r = await c.post("/api/deriv/select", headers=H, json={"account_id": "ROT500777"})
        j = await r.json()
        check("switching account drops back to PAPER", j["ok"] and settings.trading_mode is TradingMode.PAPER)
        await asyncio.sleep(0.05)
        check("switched account connects immediately", deriv.account_id == "ROT500777")
        r = await c.post("/api/trading/mode", headers=H, json={"mode": "live"})
        j = await r.json()
        check("REAL money refused without typing REAL", not j["ok"] and "REAL" in j["error"])
        r = await c.post("/api/trading/mode", headers=H, json={"mode": "live", "confirm": "real"})
        check("lowercase 'real' not accepted", not (await r.json())["ok"])
        r = await c.post("/api/trading/mode", headers=H, json={"mode": "live", "confirm": "REAL"})
        j = await r.json()
        check("REAL live allowed with confirmation", j["ok"] and settings.trading_mode is TradingMode.LIVE)
        r = await c.post("/api/deriv/select", headers=H, json={"account_id": "HACKER1"})
        check("unknown account refused", not (await r.json())["ok"])

        # an open live position blocks switching / logout
        from engine.execution import Position
        loop.execution.positions["L1"] = Position(contract_id="L1", symbol="R_75",
            contract_type="CALL", stake=1, buy_price=1, entry_time=0, is_paper=False)
        r = await c.post("/api/deriv/select", headers=H, json={"account_id": "DOT900001"})
        check("switch refused while live trades open", not (await r.json())["ok"])
        r = await c.post("/api/deriv/logout", headers=H, json={})
        check("logout refused while live trades open", not (await r.json())["ok"])
        loop.execution.positions.clear()

        print("\n== kill switch, Deriv activity, persistence ==")
        r = await c.get("/api/deriv/activity"); j = await r.json()
        a = j["result"]
        check("Deriv balance/open/history shown", a["connected"] and a["balance"] == 25.5
              and a["open"][0]["contract_id"] == 111 and a["history"][0]["profit"] == 1.8, str(a)[:120])
        r = await c.post("/api/trading/stop", headers=H, json={})
        check("STOP switches to paper", (await r.json())["ok"]
              and settings.trading_mode is TradingMode.PAPER)
        r = await c.post("/api/trading/mode", headers=H, json={"mode": "live", "confirm": "REAL"})
        assert (await r.json())["ok"]

        raw = tmp.read_text()
        check("Deriv token & API key stored encrypted", "ory_at_x" not in raw and "REALKEY99" not in raw)

        # simulate a restart: fresh objects, same store
        object.__setattr__(settings, "trading_mode", TradingMode.PAPER)
        object.__setattr__(settings.consensus, "min_quorum", 6)
        deriv2 = FakeAccountDeriv()
        loop2 = TradingLoop(deriv2, router, build_swarm(router))   # type: ignore[arg-type]
        ctl2 = Controller(loop2, router, store=Store(database_url="", secret_key="test-secret", path=tmp))
        await ctl2.startup()
        check("restart restores Deriv login", deriv2.has_credentials and deriv2.creds.token == "ory_at_x")
        check("restart restores selected account", deriv2.selected_account_id == "ROT500777")
        check("restart restores settings", settings.consensus.min_quorum == 5)
        check("restart restores live mode", settings.trading_mode is TradingMode.LIVE)
        ctl3 = Controller(loop2, router, store=Store(database_url="", secret_key="WRONG", path=tmp))
        object.__setattr__(settings, "trading_mode", TradingMode.PAPER)
        deriv2.clear_credentials()
        await ctl3.startup()
        check("wrong SECRET_KEY → no login, stays paper", not deriv2.has_credentials
              and settings.trading_mode is TradingMode.PAPER)

        r = await c.post("/api/deriv/logout", headers=H, json={})
        check("logout works and returns to paper", (await r.json())["ok"]
              and not deriv.has_credentials and settings.trading_mode is TradingMode.PAPER)
        r = await c.post("/api/deriv/pat", headers=H, json={"token": "abc", "app_id": "1"})
        check("bad PAT format rejected", not (await r.json())["ok"])
        r = await c.post("/api/deriv/pat", headers=H, json={"token": "pat_good", "app_id": "54321"})
        check("PAT login works", (await r.json())["ok"] and deriv.creds.kind == "pat")
        r = await c.get("/")
        check("dashboard page loads with tabs", "tab-settings" in await r.text())

    object.__setattr__(settings, "trading_mode", TradingMode.PAPER)
    object.__setattr__(settings, "dashboard_password", "")
    print("\n✅ CONTROL PANEL TEST PASSED")


def test_control_offline():
    asyncio.run(_run())


if __name__ == "__main__":
    asyncio.run(_run())
