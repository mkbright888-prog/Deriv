"""
engine.control
──────────────
The dashboard's control plane: Deriv login (OAuth / PAT), account selection,
paper ↔ live switching with safety checks, Deriv-side activity, and settings.
Everything that changes state is persisted via core.store so it survives the
free host's restarts.

Safety rules enforced here (not just in the UI):
  * Live trading needs a logged-in Deriv account that the bot is connected to.
  * Live on a REAL-money account requires the typed confirmation "REAL".
  * Switching accounts while live contracts are open is refused.
  * Selecting a different account always drops back to paper mode first.
  * "Stop trading" switches to paper immediately.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from config import TradingMode, settings
from core.deriv_auth import (DerivCredentials, OAuthError, PendingLogins,
                             build_authorize_url, exchange_code)
from core.runtime_config import RuntimeConfig
from core.store import Store
from utils.logger import get_logger

log = get_logger(__name__)


class ControlError(RuntimeError):
    """A user-facing refusal (shown in the dashboard)."""


class Controller:
    def __init__(self, loop, router, store: Optional[Store] = None) -> None:
        self.loop = loop
        self.deriv = loop.deriv
        self.store = store or Store()
        self.config = RuntimeConfig(self.store, router)
        self.pending = PendingLogins()

    # ── startup ──────────────────────────────────────────────────────────────
    async def startup(self) -> None:
        """Restore saved settings, Deriv login, account and trading mode."""
        try:
            await self.config.load()
            self.loop.memory.store = self.store
            await self.loop.memory.load()
            saved = await self.store.get_secret("deriv_credentials")
            creds = DerivCredentials.from_dict(saved) if saved else None
            if creds and not creds.expired:
                self.deriv.set_credentials(creds)
                log.info("Restored Deriv login (%s).", creds.kind)
            trading = await self.store.get("trading")
            if trading.get("account_id"):
                self.deriv.selected_account_id = trading["account_id"]
            if trading.get("mode") == "live" and creds and not creds.expired:
                object.__setattr__(settings, "trading_mode", TradingMode.LIVE)
                log.warning("Resuming LIVE trading on account %s (saved choice).",
                            trading.get("account_id"))
            else:
                object.__setattr__(settings, "trading_mode", TradingMode.PAPER)
        except Exception as exc:  # noqa: BLE001
            log.error("Could not restore saved state (%s) — starting with defaults "
                      "in paper mode.", exc)
            object.__setattr__(settings, "trading_mode", TradingMode.PAPER)

    async def _save_trading(self) -> None:
        await self.store.set("trading", {
            "mode": settings.trading_mode.value,
            "account_id": self.deriv.selected_account_id,
        })

    # ── login ────────────────────────────────────────────────────────────────
    async def oauth_start(self, redirect_uri: str) -> str:
        app_id = str(settings.deriv.app_id or "").strip()
        if not app_id or app_id == "1089":
            raise ControlError("Paste your Deriv App ID below first, then tap "
                               "'Log in with Deriv'.")
        state, challenge = self.pending.new(app_id)
        # Also keep it in the (encrypted) store so a server restart in the middle
        # of logging in doesn't break the login.
        verifier, _ = self.pending._items[state][:2]
        saved = await self.store.get_secret("oauth_pending")
        cutoff = time.time() - self.pending.ttl
        saved = {k: v for k, v in saved.items() if v.get("ts", 0) > cutoff}
        saved[state] = {"verifier": verifier, "app_id": app_id, "ts": time.time()}
        await self.store.set_secret("oauth_pending", saved)
        return build_authorize_url(app_id, redirect_uri, state, challenge)

    async def oauth_callback(self, code: str, state: str, redirect_uri: str) -> None:
        item = self.pending.take(state)
        saved = await self.store.get_secret("oauth_pending")
        entry = saved.pop(state, None) if state else None
        if saved is not None:
            await self.store.set_secret("oauth_pending", saved or None)
        if item is None and entry and entry.get("ts", 0) > time.time() - self.pending.ttl:
            item = (entry["verifier"], entry["app_id"])
        if item is None:
            raise ControlError(
                "Deriv sent you back, but this login wasn't started from this "
                "dashboard (or it took longer than 10 minutes). Paste your App ID "
                "below and tap 'Log in with Deriv' to start it from here — don't "
                "use login/test links on the Deriv developer site.")
        verifier, app_id = item
        try:
            creds = await exchange_code(app_id, code, verifier, redirect_uri)
        except OAuthError as exc:
            raise ControlError(str(exc)) from exc
        await self._adopt(creds)

    async def set_pat(self, token: str, app_id: str) -> None:
        token, app_id = token.strip(), str(app_id).strip()
        if not token.startswith("pat_"):
            raise ControlError("That doesn't look like a Deriv Personal Access "
                               "Token (it should start with pat_).")
        if not app_id:
            raise ControlError("A Personal Access Token also needs your App ID.")
        await self._adopt(DerivCredentials(kind="pat", token=token, app_id=app_id,
                                           obtained_at=time.time()))

    async def _adopt(self, creds: DerivCredentials) -> None:
        old = self.deriv.creds
        self.deriv.set_credentials(creds)
        try:
            accounts = await self.deriv.fetch_accounts()
        except Exception as exc:  # noqa: BLE001
            self.deriv.creds = old
            raise ControlError(f"Deriv didn't accept that login: {exc}") from exc
        # Default to the demo account — safest first choice.
        demo = next((a for a in accounts if a.get("account_type") == "demo"), None)
        self.deriv.selected_account_id = (demo or (accounts[0] if accounts else {})
                                          ).get("account_id")
        object.__setattr__(settings, "trading_mode", TradingMode.PAPER)
        persisted = await self.store.set_secret("deriv_credentials", creds.to_dict())
        await self._save_trading()
        log.info("Logged in to Deriv (%s): %d account(s)%s.", creds.kind, len(accounts),
                 "" if persisted else " — NOT persisted (no SECRET_KEY)")
        self.loop.request_reconnect()

    async def logout(self) -> None:
        if self._open_live_positions():
            raise ControlError("Close or wait for your open live trades before "
                               "logging out.")
        object.__setattr__(settings, "trading_mode", TradingMode.PAPER)
        self.deriv.clear_credentials()
        await self.store.set_secret("deriv_credentials", None)
        await self._save_trading()
        log.info("Logged out of Deriv.")
        self.loop.request_reconnect()

    # ── accounts ─────────────────────────────────────────────────────────────
    async def accounts(self) -> List[Dict[str, Any]]:
        if not self.deriv.has_credentials:
            return []
        try:
            accts = await self.deriv.fetch_accounts()
        except Exception as exc:  # noqa: BLE001
            raise ControlError(f"Couldn't load your Deriv accounts: {exc}") from exc
        return [{
            "account_id": a.get("account_id"),
            "account_type": a.get("account_type"),
            "balance": a.get("balance"),
            "currency": a.get("currency"),
            "status": a.get("status"),
            "selected": a.get("account_id") == self.deriv.selected_account_id,
            "connected": a.get("account_id") == self.deriv.account_id
                         and self.deriv.is_authenticated,
        } for a in accts]

    async def select_account(self, account_id: str) -> None:
        if not self.deriv.has_credentials:
            raise ControlError("Log in to Deriv first.")
        if self._open_live_positions():
            raise ControlError("You have open live trades — wait for them to close "
                               "before switching accounts.")
        ids = {a.get("account_id") for a in (self.deriv.accounts or
                                              await self.deriv.fetch_accounts())}
        if account_id not in ids:
            raise ControlError("That account isn't on your Deriv login.")
        if account_id != self.deriv.selected_account_id:
            # Always re-confirm live trading on a newly selected account.
            object.__setattr__(settings, "trading_mode", TradingMode.PAPER)
        self.deriv.selected_account_id = account_id
        await self._save_trading()
        log.info("Selected Deriv account %s.", account_id)
        self.loop.request_reconnect()

    # ── trading mode ─────────────────────────────────────────────────────────
    async def set_mode(self, mode: str, confirm: str = "") -> None:
        if mode == "paper":
            object.__setattr__(settings, "trading_mode", TradingMode.PAPER)
            await self._save_trading()
            log.info("Switched to PAPER trading.")
            return
        if mode != "live":
            raise ControlError("Mode must be paper or live.")
        if not self.deriv.has_credentials:
            raise ControlError("Log in to Deriv first.")
        if not self.deriv.is_authenticated or \
                self.deriv.account_id != self.deriv.selected_account_id:
            raise ControlError("Still connecting to the selected account — wait a "
                               "few seconds and try again.")
        if self.deriv.channel == "real" and confirm.strip() != "REAL":
            raise ControlError('Type REAL to confirm trading with real money.')
        object.__setattr__(settings, "trading_mode", TradingMode.LIVE)
        await self._save_trading()
        log.warning("LIVE trading enabled on %s account %s.", self.deriv.channel,
                    self.deriv.account_id)
        self.loop.wake()

    async def stop_trading(self) -> None:
        object.__setattr__(settings, "trading_mode", TradingMode.PAPER)
        await self._save_trading()
        log.warning("STOP pressed — trading switched to PAPER. Open contracts on "
                    "Deriv keep running until they expire or are sold.")

    # ── Deriv-side activity ──────────────────────────────────────────────────
    async def activity(self) -> Dict[str, Any]:
        """What Deriv itself reports for the connected account."""
        d = self.deriv
        if not d.is_authenticated:
            return {"connected": False}
        out: Dict[str, Any] = {"connected": True, "account_id": d.account_id,
                               "account_type": d.channel}
        bot_ids = {str(p.contract_id) for p in
                   list(self.loop.execution.positions.values()) +
                   list(self.loop.execution.closed) if not p.is_paper}
        try:
            bal = await d.get_balance()
            out["balance"] = bal.get("balance")
            out["currency"] = bal.get("currency", d.currency)
        except Exception as exc:  # noqa: BLE001
            out["balance_error"] = str(exc)
        try:
            resp = await d.send({"portfolio": 1})
            out["open"] = [{**c, "by_bot": str(c.get("contract_id")) in bot_ids}
                           for c in (resp.get("portfolio") or {}).get("contracts", [])]
        except Exception as exc:  # noqa: BLE001
            out["open_error"] = str(exc)
        try:
            resp = await d.send({"profit_table": 1, "description": 1, "limit": 25,
                                 "sort": "DESC"})
            rows = (resp.get("profit_table") or {}).get("transactions", [])
            out["history"] = [{**t, "by_bot": str(t.get("contract_id")) in bot_ids,
                               "profit": _profit(t)} for t in rows]
        except Exception as exc:  # noqa: BLE001
            out["history_error"] = str(exc)
        return out

    # ── status for the UI ────────────────────────────────────────────────────
    def status(self) -> Dict[str, Any]:
        d = self.deriv
        c = d.creds
        return {
            "logged_in": d.has_credentials,
            "login_kind": c.kind if c else None,
            "expires_in_s": c.expires_in_s if c else None,
            "app_id": settings.deriv.app_id or "",
            "selected_account_id": d.selected_account_id,
            "connected_account_id": d.account_id if d.is_authenticated else None,
            "channel": d.channel,
            "mode": settings.trading_mode.value,
            "auth_error": d.auth_error,
            "open_live_positions": len(self._open_live_positions()),
            "storage": self.store.backend,
            "secrets_persist": self.store.can_store_secrets,
        }

    def _open_live_positions(self) -> list:
        return [p for p in self.loop.execution.open_positions if not p.is_paper]


def _profit(t: Dict[str, Any]) -> Optional[float]:
    try:
        return round(float(t.get("sell_price") or 0) - float(t.get("buy_price") or 0), 2)
    except (TypeError, ValueError):
        return None
