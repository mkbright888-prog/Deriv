"""
config.py
─────────
Central, import-anywhere configuration for the Deriv Multi-Agent Trading Swarm.

Design notes
────────────
* All secrets and tunables come from the environment (loaded from `.env` via
  python-dotenv).  Hard defaults live here so the system boots with sane values.
* Nothing in this file performs network I/O; it is pure configuration + a small
  amount of validation so a misconfiguration fails fast and loudly at startup.
* `settings` is a singleton you import:  `from config import settings`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List

from dotenv import load_dotenv

from utils.logger import get_logger

log = get_logger(__name__)

# Load `.env` from the project root (idempotent; safe to call once at import).
load_dotenv()


# ══════════════════════════════════════════════════════════════════════════════
#  Enums
# ══════════════════════════════════════════════════════════════════════════════
class Provider(str, Enum):
    """The three LLM back-ends the router load-balances across."""
    GROQ = "groq"
    GEMINI = "gemini"
    NVIDIA = "nvidia"


class TaskClass(str, Enum):
    """
    Logical workload categories.  The LLMRouter maps each class to a *preferred*
    provider and an ordered fallback chain (see `LLM_ROUTING` below).
    """
    FAST_MICRO = "fast_micro"       # sub-second tick/scan decisions   → Groq
    LARGE_CONTEXT = "large_context"  # multi-timeframe / history synth  → Gemini
    HEAVY_REASON = "heavy_reason"    # risk math, contract selection    → Nvidia
    CONSENSUS = "consensus"          # final judge                      → Nvidia


class TradingMode(str, Enum):
    PAPER = "paper"   # analysis + proposals run; `buy` is intercepted, never sent
    LIVE = "live"     # real orders are placed


# ══════════════════════════════════════════════════════════════════════════════
#  Helpers
# ══════════════════════════════════════════════════════════════════════════════
def _env(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()


def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        log.warning("Env %s=%r is not a float; using default %s", key, raw, default)
        return default


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        log.warning("Env %s=%r is not an int; using default %s", key, raw, default)
        return default


# ══════════════════════════════════════════════════════════════════════════════
#  Deriv transport settings
# ══════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class DerivConfig:
    app_id: str = _env("DERIV_APP_ID", "1089")
    api_token: str = _env("DERIV_API_TOKEN", "")
    endpoint: str = _env("DERIV_ENDPOINT", "wss://ws.derivws.com/websockets/v3")
    default_currency: str = _env("DEFAULT_CURRENCY", "USD")

    # Connection behaviour
    ping_interval_s: float = 20.0          # app-level Deriv ping keepalive
    request_timeout_s: float = 20.0        # one-shot request→response timeout
    reconnect_max_attempts: int = 8
    reconnect_base_delay_s: float = 1.0    # exponential backoff base
    reconnect_max_delay_s: float = 30.0

    # Some networks/edges (Cloudflare) reject bot-looking WebSocket clients with
    # HTTP 520/403. Presenting a browser User-Agent + Origin avoids that. The
    # alternate hosts are tried in order if the primary endpoint fails.
    ws_user_agent: str = _env(
        "DERIV_WS_USER_AGENT",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36")
    ws_origin: str = _env("DERIV_WS_ORIGIN", "https://app.deriv.com")

    @property
    def url(self) -> str:
        return f"{self.endpoint}?app_id={self.app_id}"

    @property
    def endpoints(self) -> tuple[str, ...]:
        """Primary endpoint first, then known alternates (de-duplicated)."""
        alternates = (
            self.endpoint,
            "wss://ws.derivws.com/websockets/v3",
            "wss://ws.binaryws.com/websockets/v3",
            "wss://frontend.binaryws.com/websockets/v3",
        )
        seen: list[str] = []
        for ep in alternates:
            if ep and ep not in seen:
                seen.append(ep)
        return tuple(seen)


# ══════════════════════════════════════════════════════════════════════════════
#  Per-provider LLM settings
# ══════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class ProviderConfig:
    name: Provider
    api_key: str
    base_url: str
    # "openai"  → OpenAI-compatible /chat/completions (Groq, Nvidia NIM)
    # "gemini"  → Google generateContent schema
    kind: str
    models: Dict[str, str]           # logical name → concrete model id
    default_model_key: str
    # Per-provider request tuning
    max_retries: int = 4
    backoff_base_s: float = 0.75
    backoff_max_s: float = 20.0
    timeout_s: float = 45.0
    # Health-circuit: after this many consecutive hard failures the router skips
    # the provider for `cooldown_s` seconds.
    failure_threshold: int = 5
    cooldown_s: float = 60.0

    @property
    def enabled(self) -> bool:
        return bool(self.api_key) and not self.api_key.lower().startswith(("your_", "gsk_your", "nvapi-your"))

    def model(self, key: str | None = None) -> str:
        return self.models[key or self.default_model_key]


def _build_providers() -> Dict[Provider, ProviderConfig]:
    groq = ProviderConfig(
        name=Provider.GROQ,
        api_key=_env("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1",
        kind="openai",
        models={
            "fast": _env("GROQ_MODEL_FAST", "llama-3.1-8b-instant"),
            "main": _env("GROQ_MODEL_MAIN", "llama-3.3-70b-versatile"),
        },
        default_model_key="main",
        timeout_s=20.0,          # speed squad — keep it tight
    )
    gemini = ProviderConfig(
        name=Provider.GEMINI,
        api_key=_env("GEMINI_API_KEY"),
        base_url="https://generativelanguage.googleapis.com/v1beta",
        kind="gemini",
        models={
            "flash": _env("GEMINI_MODEL_FLASH", "gemini-1.5-flash"),
            "pro": _env("GEMINI_MODEL_PRO", "gemini-1.5-pro"),
        },
        default_model_key="flash",
        timeout_s=60.0,          # large context — allow more time
    )
    nvidia = ProviderConfig(
        name=Provider.NVIDIA,
        api_key=_env("NVIDIA_API_KEY"),
        base_url="https://integrate.api.nvidia.com/v1",
        kind="openai",
        models={
            "heavy": _env("NVIDIA_MODEL_HEAVY", "meta/llama-3.1-405b-instruct"),
            "nemotron": _env("NVIDIA_MODEL_NEMOTRON", "nvidia/llama-3.1-nemotron-70b-instruct"),
        },
        default_model_key="nemotron",
        timeout_s=90.0,          # 405B heavy reasoning — generous timeout
    )
    return {Provider.GROQ: groq, Provider.GEMINI: gemini, Provider.NVIDIA: nvidia}


# Routing table: TaskClass → (provider, model_key) preference, then fallbacks.
# Fallbacks let the router keep working when a provider is rate-limited or down.
LLM_ROUTING: Dict[TaskClass, List[tuple[Provider, str]]] = {
    TaskClass.FAST_MICRO: [
        (Provider.GROQ, "fast"),
        (Provider.GROQ, "main"),
        (Provider.GEMINI, "flash"),
    ],
    TaskClass.LARGE_CONTEXT: [
        (Provider.GEMINI, "pro"),
        (Provider.GEMINI, "flash"),
        (Provider.NVIDIA, "nemotron"),
    ],
    TaskClass.HEAVY_REASON: [
        (Provider.NVIDIA, "heavy"),
        (Provider.NVIDIA, "nemotron"),
        (Provider.GEMINI, "pro"),
    ],
    TaskClass.CONSENSUS: [
        (Provider.NVIDIA, "heavy"),
        (Provider.GEMINI, "pro"),
        (Provider.GROQ, "main"),
    ],
}


# ══════════════════════════════════════════════════════════════════════════════
#  Risk / consensus settings
# ══════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class RiskConfig:
    # Position sizing
    max_risk_per_trade_pct: float = _env_float("MAX_RISK_PER_TRADE_PCT", 1.0)   # % of balance
    daily_drawdown_limit_pct: float = _env_float("DAILY_DRAWDOWN_LIMIT_PCT", 5.0)
    kelly_fraction_cap: float = 0.25        # never stake more than ¼-Kelly
    min_stake: float = 0.35                 # Deriv minimum stake (USD)
    max_stake: float = 50.0                 # hard ceiling regardless of Kelly
    max_concurrent_positions: int = 3
    max_correlated_positions: int = 1       # Correlation & Exposure Guard

    # Contract tuning bounds (Squad 3)
    multiplier_min: int = 10
    multiplier_max: int = 1000
    accumulator_growth_min_pct: float = 1.0
    accumulator_growth_max_pct: float = 5.0

    # Payout optimiser (Agent 14): reject if Deriv's edge is worse than this.
    min_payout_ratio: float = 0.90          # expected payout / stake


@dataclass(frozen=True)
class ConsensusConfig:
    # Analytical agents must clear this weighted-confidence bar.
    analytical_confidence_threshold: float = 85.0   # %
    # Agents with absolute veto power (any single NO blocks the trade).
    veto_agent_ids: tuple[str, ...] = (
        "risk_position_sizing",     # Agent 16
        "payout_iv_optimizer",      # Agent 14
        "api_health_latency",       # Agent 18
        "correlation_exposure",     # Agent 17
        "macro_news_filter",        # Agent 15
    )
    # Latency ceiling the health monitor enforces before allowing execution.
    max_execution_latency_ms: float = 400.0
    # Minimum number of analytical agents that must actually return a vote
    # (guards against a trade approved off a handful of responses).
    min_quorum: int = 6


# ══════════════════════════════════════════════════════════════════════════════
#  Top-level settings aggregate
# ══════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class Settings:
    trading_mode: TradingMode = TradingMode(_env("TRADING_MODE", "paper").lower())
    deriv: DerivConfig = field(default_factory=DerivConfig)
    providers: Dict[Provider, ProviderConfig] = field(default_factory=_build_providers)
    routing: Dict[TaskClass, List[tuple[Provider, str]]] = field(default_factory=lambda: LLM_ROUTING)
    risk: RiskConfig = field(default_factory=RiskConfig)
    consensus: ConsensusConfig = field(default_factory=ConsensusConfig)

    # Main loop cadence
    scan_interval_s: float = 2.0            # how often Squad 1 re-scans
    top_assets_to_analyse: int = 3          # Squad 1 narrows the market to N assets

    def provider(self, p: Provider) -> ProviderConfig:
        return self.providers[p]

    def validate(self, *, require_llm: bool = True, require_trading: bool = False) -> List[str]:
        """
        Return a list of human-readable problems.  Empty list == healthy.
        Call at startup and refuse to run live if trading creds are missing.
        """
        problems: List[str] = []

        if require_trading and not self.deriv.api_token:
            problems.append("DERIV_API_TOKEN is empty — cannot authorize for trading.")
        if not self.deriv.app_id:
            problems.append("DERIV_APP_ID is empty.")

        if require_llm:
            enabled = [p.name.value for p in self.providers.values() if p.enabled]
            if not enabled:
                problems.append(
                    "No LLM provider has a usable API key "
                    "(set at least one of GROQ_API_KEY / GEMINI_API_KEY / NVIDIA_API_KEY)."
                )
            else:
                log.info("LLM providers enabled: %s", ", ".join(enabled))

        if self.trading_mode is TradingMode.LIVE and not self.deriv.api_token:
            problems.append("TRADING_MODE=live but DERIV_API_TOKEN is empty.")

        return problems


# The singleton every module imports.
settings = Settings()


if __name__ == "__main__":
    # Quick self-check:  `python config.py`
    print(f"Trading mode : {settings.trading_mode.value}")
    print(f"Deriv URL    : {settings.deriv.url}")
    print(f"Currency     : {settings.deriv.default_currency}")
    for prov in settings.providers.values():
        state = "ENABLED" if prov.enabled else "disabled (no key)"
        print(f"Provider {prov.name.value:7} : {state:18} models={list(prov.models.values())}")
    issues = settings.validate(require_llm=True, require_trading=False)
    print("\nValidation:", "OK" if not issues else "")
    for i in issues:
        print("  -", i)
