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
    """
    Deriv's current Options API (developers.deriv.com).

    * Public market data: a no-auth WebSocket — enough for paper trading.
    * Account access: Personal Access Token (``pat_…``) + an App ID registered on
      developers.deriv.com → REST ``/accounts`` → ``/otp`` → one-time WS URL.
      Legacy App IDs (e.g. 1089) do NOT work with this API.
    """
    # App ID from developers.deriv.com (NOT a legacy id). Only needed with a PAT.
    app_id: str = _env("DERIV_APP_ID", "")
    api_token: str = _env("DERIV_API_TOKEN", "")
    account_type: str = _env("DERIV_ACCOUNT_TYPE", "demo").lower()   # demo | real
    default_currency: str = _env("DEFAULT_CURRENCY", "USD")

    rest_base: str = _env("DERIV_REST_BASE", "https://api.derivws.com")
    public_ws_url: str = _env(
        "DERIV_PUBLIC_WS", "wss://api.derivws.com/trading/v1/options/ws/public")

    # Connection behaviour
    ping_interval_s: float = 20.0          # app-level Deriv ping keepalive
    request_timeout_s: float = 20.0        # one-shot request→response timeout
    reconnect_max_attempts: int = 8
    reconnect_base_delay_s: float = 1.0    # exponential backoff base
    reconnect_max_delay_s: float = 30.0

    ws_user_agent: str = _env(
        "DERIV_WS_USER_AGENT",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36")

    @property
    def has_account_credentials(self) -> bool:
        """True when a PAT and a (new-style) App ID are both configured."""
        tok = self.api_token
        return bool(tok and self.app_id and not tok.lower().startswith("your_"))

    @property
    def url(self) -> str:
        return self.public_ws_url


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
            "fast": _env("GROQ_MODEL_FAST", "meta-llama/llama-4-scout-17b-16e-instruct"),
            "main": _env("GROQ_MODEL_MAIN", "meta-llama/llama-4-maverick-17b-128e-instruct"),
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
            "flash": _env("GEMINI_MODEL_FLASH", "gemini-2.5-flash"),
            "pro": _env("GEMINI_MODEL_PRO", "gemini-2.5-pro"),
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
            "heavy": _env("NVIDIA_MODEL_HEAVY", "meta/llama-4-maverick-17b-128e-instruct"),
            "nemotron": _env("NVIDIA_MODEL_NEMOTRON", "meta/llama-3.3-70b-instruct"),
        },
        default_model_key="nemotron",
        timeout_s=45.0,          # free-tier latency varies; fail over rather than stall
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
        (Provider.GROQ, "main"),        # last resort when free quotas run out
    ],
    TaskClass.HEAVY_REASON: [
        (Provider.NVIDIA, "heavy"),
        (Provider.NVIDIA, "nemotron"),
        (Provider.GEMINI, "pro"),
        (Provider.GROQ, "main"),        # last resort when free quotas run out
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

    # Main loop cadence. Each cycle costs ~15 LLM calls, so on free API tiers
    # keep this generous (Render deploy sets 90s).
    scan_interval_s: float = _env_float("SCAN_INTERVAL_S", 2.0)
    top_assets_to_analyse: int = 3          # Squad 1 narrows the market to N assets
    # Pin the bot to one symbol (skips the 4 scanner LLM calls). Empty = auto-scan.
    focus_symbol: str = _env("FOCUS_SYMBOL", "")

    # Autopilot: agents decide market, contract parameters, exits, selectivity
    # and payout acceptance (adapting to results). Guardrails stay with you.
    autopilot: bool = _env("AUTOPILOT", "on").lower() in ("on", "1", "true", "yes")

    # Paper trading starts from this virtual balance when no real account is
    # connected (public market-data mode).
    paper_balance: float = _env_float("PAPER_BALANCE", 10000.0)

    # War Room (40-agent floor). Paper mode may explore contracts down to
    # -exploration_band_pct EV at the minimum stake to build a track record;
    # LIVE trades need an expected value of at least live_min_ev_pct.
    war_room: bool = _env("WAR_ROOM", "on").lower() in ("on", "1", "true", "yes")
    exploration_band_pct: float = _env_float("EXPLORATION_BAND_PCT", 10.0)
    # Exploration trades (EV inside the band, minimum stake) allowed per hour —
    # paper AND live. 0 = only trade a positive edge.
    exploration_per_hour: int = int(_env_float("EXPLORATION_PER_HOUR", 6))
    live_min_ev_pct: float = _env_float("LIVE_MIN_EV_PCT", 0.5)
    war_room_support_pct: float = _env_float("WAR_ROOM_SUPPORT_PCT", 45.0)
    # Every cycle sweeps ALL open markets (no AI); each market with a signal gets
    # its own War Room, up to this many in parallel per cycle.
    max_war_rooms_per_cycle: int = int(_env_float("MAX_WAR_ROOMS", 3))

    # YOUR contract selection (dashboard panel). Empty = every contract type.
    # A hard rule: Autopilot and every agent work only inside it, and the
    # execution layer refuses anything outside it.
    allowed_contracts: str = _env("ALLOWED_CONTRACTS", "")

    # Web dashboard. If set, the dashboard requires this password (HTTP Basic,
    # any username). Strongly recommended whenever the dashboard is public.
    dashboard_password: str = _env("DASHBOARD_PASSWORD", "")

    def provider(self, p: Provider) -> ProviderConfig:
        return self.providers[p]

    def validate(self, *, require_llm: bool = True, require_trading: bool = False) -> List[str]:
        """
        Return a list of human-readable problems.  Empty list == healthy.
        Call at startup and refuse to run live if trading creds are missing.
        """
        problems: List[str] = []

        if require_trading and not self.deriv.has_account_credentials:
            problems.append(
                "Live trading needs DERIV_API_TOKEN (pat_…) AND a DERIV_APP_ID "
                "registered on developers.deriv.com (legacy ids like 1089 don't work).")

        if require_llm:
            enabled = [p.name.value for p in self.providers.values() if p.enabled]
            if not enabled:
                problems.append(
                    "No LLM provider has a usable API key "
                    "(set at least one of GROQ_API_KEY / GEMINI_API_KEY / NVIDIA_API_KEY)."
                )
            else:
                log.info("LLM providers enabled: %s", ", ".join(enabled))

        if self.trading_mode is TradingMode.LIVE and not self.deriv.has_account_credentials:
            problems.append("TRADING_MODE=live but DERIV_API_TOKEN / DERIV_APP_ID are not both set.")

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
