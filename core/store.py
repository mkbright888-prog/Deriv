"""
core.store
──────────
Durable key/value storage for settings changed from the dashboard and for the
Deriv login, so they survive restarts (free cloud hosts restart on every deploy).

Backends (picked automatically):
  * Postgres  — when DATABASE_URL is set (e.g. a free Neon database). Needs
                `asyncpg`.
  * JSON file — otherwise: data/state.json next to the project (Termux/laptop).

Secrets (Deriv tokens, AI keys, the dashboard password) are encrypted with
Fernet (AES-128-CBC + HMAC) using a key derived from SECRET_KEY before they are
stored. With Postgres, secrets are only persisted when SECRET_KEY is set; with the
local file they fall back to plaintext in an owner-only (0600) file — the same
protection level as the .env file that already holds them.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from utils.logger import get_logger

log = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "data" / "state.json"


class _Cipher:
    def __init__(self, secret: str) -> None:
        self.ok = False
        self._f = None
        if not secret:
            return
        try:
            from cryptography.fernet import Fernet
        except ImportError:
            log.warning("cryptography not installed — secrets can't be encrypted.")
            return
        key = base64.urlsafe_b64encode(hashlib.sha256(secret.encode()).digest())
        self._f = Fernet(key)
        self.ok = True

    def encrypt(self, data: Dict[str, Any]) -> str:
        return self._f.encrypt(json.dumps(data).encode()).decode()  # type: ignore[union-attr]

    def decrypt(self, token: str) -> Dict[str, Any]:
        return json.loads(self._f.decrypt(token.encode()))  # type: ignore[union-attr]


class Store:
    """Async KV store. Values are JSON-serialisable dicts."""

    def __init__(self, database_url: Optional[str] = None,
                 secret_key: Optional[str] = None,
                 path: Path = DATA_FILE) -> None:
        self.database_url = database_url if database_url is not None \
            else os.environ.get("DATABASE_URL", "")
        self.cipher = _Cipher(secret_key if secret_key is not None
                              else os.environ.get("SECRET_KEY", ""))
        self.path = path
        self._pool = None
        self._lock = asyncio.Lock()

    @property
    def backend(self) -> str:
        return "postgres" if self.database_url else "file"

    @property
    def can_store_secrets(self) -> bool:
        return self.cipher.ok or self.backend == "file"

    # ── postgres ─────────────────────────────────────────────────────────────
    async def _pg(self):
        if self._pool is None:
            import asyncpg
            self._pool = await asyncpg.create_pool(self.database_url, min_size=1,
                                                   max_size=2, command_timeout=15)
            async with self._pool.acquire() as c:
                await c.execute("""CREATE TABLE IF NOT EXISTS swarm_kv (
                    key TEXT PRIMARY KEY, value TEXT NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now())""")
        return self._pool

    # ── file ─────────────────────────────────────────────────────────────────
    def _read_file(self) -> Dict[str, str]:
        try:
            return json.loads(self.path.read_text())
        except (FileNotFoundError, ValueError):
            return {}

    def _write_file(self, data: Dict[str, str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), prefix=".state.")
        with os.fdopen(fd, "w") as fh:
            json.dump(data, fh)
        os.chmod(tmp, 0o600)
        os.replace(tmp, self.path)

    # ── raw get/set ──────────────────────────────────────────────────────────
    async def _get_raw(self, key: str) -> Optional[str]:
        if self.backend == "postgres":
            pool = await self._pg()
            async with pool.acquire() as c:
                return await c.fetchval("SELECT value FROM swarm_kv WHERE key=$1", key)
        return self._read_file().get(key)

    async def _set_raw(self, key: str, value: Optional[str]) -> None:
        async with self._lock:
            if self.backend == "postgres":
                pool = await self._pg()
                async with pool.acquire() as c:
                    if value is None:
                        await c.execute("DELETE FROM swarm_kv WHERE key=$1", key)
                    else:
                        await c.execute(
                            """INSERT INTO swarm_kv(key, value) VALUES($1, $2)
                               ON CONFLICT (key) DO UPDATE
                               SET value=EXCLUDED.value, updated_at=now()""", key, value)
                return
            data = self._read_file()
            if value is None:
                data.pop(key, None)
            else:
                data[key] = value
            self._write_file(data)

    # ── public API ───────────────────────────────────────────────────────────
    async def get(self, key: str) -> Dict[str, Any]:
        raw = await self._get_raw(key)
        return json.loads(raw) if raw else {}

    async def set(self, key: str, value: Dict[str, Any]) -> None:
        await self._set_raw(key, json.dumps(value))

    async def get_secret(self, key: str) -> Dict[str, Any]:
        raw = await self._get_raw(f"secret:{key}")
        if not raw:
            return {}
        try:
            if raw.startswith("plain:"):
                return json.loads(raw[6:])
            if not self.cipher.ok:
                log.warning("Stored secret '%s' can't be decrypted (SECRET_KEY "
                            "missing or changed).", key)
                return {}
            return self.cipher.decrypt(raw)
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not read secret '%s': %s", key, exc)
            return {}

    async def set_secret(self, key: str, value: Optional[Dict[str, Any]]) -> bool:
        """Persist (or delete when value is None). Returns False if not persisted."""
        if value is None:
            await self._set_raw(f"secret:{key}", None)
            return True
        if self.cipher.ok:
            await self._set_raw(f"secret:{key}", self.cipher.encrypt(value))
            return True
        if self.backend == "file":
            await self._set_raw(f"secret:{key}", "plain:" + json.dumps(value))
            return True
        log.warning("SECRET_KEY not set — '%s' kept in memory only.", key)
        return False

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
