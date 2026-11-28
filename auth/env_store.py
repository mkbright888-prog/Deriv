"""
auth.env_store
──────────────
Safe, comment-preserving read/update of the project `.env` file, so the login
and setup tools can persist secrets without clobbering the user's other settings.

* `ensure_env()`    — create `.env` from `.env.example` if it doesn't exist.
* `read_env()`      — parse `.env` into a dict.
* `set_env_vars()`  — update existing keys in place (preserving order/comments)
                      and append any new ones.  Writes atomically.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
ENV_EXAMPLE_PATH = PROJECT_ROOT / ".env.example"


def ensure_env(path: Path = ENV_PATH) -> Path:
    """Create `.env` from `.env.example` (or empty) if it's missing."""
    if path.exists():
        return path
    if ENV_EXAMPLE_PATH.exists():
        path.write_text(ENV_EXAMPLE_PATH.read_text())
    else:
        path.write_text("# Deriv swarm environment\n")
    try:
        os.chmod(path, 0o600)   # secrets → owner-only
    except OSError:
        pass
    return path


def read_env(path: Path = ENV_PATH) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        key, _, val = s.partition("=")
        out[key.strip()] = val.strip()
    return out


def set_env_vars(updates: Dict[str, str], path: Path = ENV_PATH) -> None:
    """
    Update or append the given KEY=value pairs, preserving every other line
    (comments and ordering included). An existing (possibly commented) default
    like `# DEFAULT_CURRENCY=USD` is left untouched; the real key is set/appended.
    """
    ensure_env(path)
    lines = path.read_text().splitlines()
    remaining = dict(updates)

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key = stripped.split("=", 1)[0].strip()
        if key in remaining:
            lines[i] = f"{key}={remaining.pop(key)}"

    # Append any keys that weren't already present.
    if remaining:
        if lines and lines[-1].strip():
            lines.append("")
        lines.append("# ─── added by auth/setup tooling ───")
        for key, val in remaining.items():
            lines.append(f"{key}={val}")

    # Atomic write with restrictive permissions.
    text = "\n".join(lines).rstrip("\n") + "\n"
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".env.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.replace(tmp, path)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def mask(secret: Optional[str], show: int = 4) -> str:
    """Render a secret for display without leaking it, e.g. 'gsk_…a1b2'."""
    if not secret:
        return "(unset)"
    if len(secret) <= show * 2:
        return "•" * len(secret)
    return f"{secret[:show]}…{secret[-show:]}"
