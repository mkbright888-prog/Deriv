"""
utils.logger
────────────
Single place to build consistently-formatted loggers for the whole swarm.

Every module does:

    from utils.logger import get_logger
    log = get_logger(__name__)

Configuration (level, colour) is read lazily from the environment so this file
has no dependency on `config.py` and can be imported from anywhere, including
from inside `config.py` itself.
"""
from __future__ import annotations

import logging
import os
import sys

_CONFIGURED = False

# ANSI colours for a tty; no-ops when output is piped/redirected.
_COLOURS = {
    "DEBUG": "\033[37m",      # grey
    "INFO": "\033[36m",       # cyan
    "WARNING": "\033[33m",    # yellow
    "ERROR": "\033[31m",      # red
    "CRITICAL": "\033[41m",   # red background
}
_RESET = "\033[0m"


class _ColourFormatter(logging.Formatter):
    """Adds colour to the level name when attached to a terminal."""

    def __init__(self, use_colour: bool) -> None:
        super().__init__(
            fmt="%(asctime)s │ %(levelname)-8s │ %(name)-22s │ %(message)s",
            datefmt="%H:%M:%S",
        )
        self.use_colour = use_colour

    def format(self, record: logging.LogRecord) -> str:
        if self.use_colour:
            colour = _COLOURS.get(record.levelname, "")
            record.levelname = f"{colour}{record.levelname}{_RESET}"
        return super().format(record)


def _configure_root() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return

    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setFormatter(_ColourFormatter(use_colour=sys.stderr.isatty()))

    root = logging.getLogger("deriv_swarm")
    root.setLevel(level)
    root.addHandler(handler)
    root.propagate = False

    # Silence the very chatty websockets/httpx debug logs unless explicitly asked.
    if level > logging.DEBUG:
        logging.getLogger("websockets").setLevel(logging.WARNING)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced child logger (e.g. ``deriv_swarm.core.deriv_client``)."""
    _configure_root()
    short = name.split(".")[-1] if name else "root"
    return logging.getLogger(f"deriv_swarm.{short}")
