"""
core.runtime_config
───────────────────
Every setting that operates the system, described once (type, range, help) so
the dashboard can render an editable panel and changes apply *live* — no
restart — and persist across restarts via core.store.

Precedence: stored dashboard overrides  >  environment / .env  >  code defaults.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional

from config import Provider, settings
from utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class Field:
    key: str
    section: str
    label: str
    kind: str                       # int | float | str | choice | secret
    help: str = ""
    min: Optional[float] = None
    max: Optional[float] = None
    choices: List[str] = field(default_factory=list)
    unit: str = ""
    getter: Callable[[], Any] = lambda: None
    setter: Callable[[Any], None] = lambda v: None
    min_len: int = 0

    @property
    def secret(self) -> bool:
        return self.kind == "secret"

    def coerce(self, raw: Any) -> Any:
        if self.kind == "int":
            v: Any = int(float(raw))
        elif self.kind == "float":
            v = float(raw)
        elif self.kind == "contracts":
            from core.contracts import parse_selection
            return ",".join(parse_selection(raw))
        elif self.kind == "choice":
            v = str(raw)
            if v not in self.choices:
                raise ValueError(f"must be one of {', '.join(self.choices)}")
        else:
            v = str(raw).strip()
            if self.min_len and v and len(v) < self.min_len:
                raise ValueError(f"must be at least {self.min_len} characters")
        if self.kind in ("int", "float"):
            if self.min is not None and v < self.min:
                raise ValueError(f"must be ≥ {self.min:g}")
            if self.max is not None and v > self.max:
                raise ValueError(f"must be ≤ {self.max:g}")
        return v


def _set(obj: Any, name: str) -> Callable[[Any], None]:
    return lambda v: object.__setattr__(obj, name, v)


def _get(obj: Any, name: str) -> Callable[[], Any]:
    return lambda: getattr(obj, name)


def _sniper_attr(name: str):
    from agents.squad5_consensus import ExecutionSniper
    return (lambda: getattr(ExecutionSniper, name),
            lambda v: setattr(ExecutionSniper, name, v))


def _provider_key(p: Provider):
    def get():
        return settings.provider(p).api_key

    def set_(v):
        settings.providers[p] = replace(settings.provider(p), api_key=v)
    return get, set_


def _provider_model(p: Provider, role: str, on_change: Callable[[], None]):
    def get():
        return settings.provider(p).models.get(role, "")

    def set_(v):
        if v:
            settings.provider(p).models[role] = v
        on_change()
    return get, set_


class RuntimeConfig:
    """Registry + apply/persist logic for dashboard-editable settings."""

    def __init__(self, store, router=None) -> None:
        self.store = store
        self.router = router
        self.fields: Dict[str, Field] = {}
        self._build()

    # ── registry ─────────────────────────────────────────────────────────────
    def _add(self, **kw) -> None:
        f = Field(**kw)
        self.fields[f.key] = f

    def _build(self) -> None:
        r, c = settings.risk, settings.consensus
        S = settings

        # Autopilot
        self._add(key="autopilot", section="Autopilot", label="Autopilot",
                  kind="choice", choices=["on", "off"],
                  help="ON: the agents choose the market, contract parameters, exits, "
                       "how picky to be and whether a payout is worth it — adapting to "
                       "the bot's real results. Your risk limits below always apply. "
                       "OFF: the fixed values you set here are used.",
                  getter=lambda: "on" if settings.autopilot else "off",
                  setter=lambda v: object.__setattr__(settings, "autopilot", v == "on"))

        # Contracts (the panel on the Overview page)
        self._add(key="allowed_contracts", section="Contracts", label="Contracts to trade",
                  kind="contracts",
                  help="Only these contract types are ever analysed or traded — Autopilot "
                       "can't override it. Empty = all.",
                  getter=_get(S, "allowed_contracts"), setter=_set(S, "allowed_contracts"))

        # War Room
        self._add(key="war_room", section="War Room", label="War Room (40 agents)",
                  kind="choice", choices=["on", "off"],
                  help="ON: all 40 agents debate each cycle and only priced, policy-passing "
                       "contracts can be traded. OFF: the original 20-agent pipeline.",
                  getter=lambda: "on" if settings.war_room else "off",
                  setter=lambda v: object.__setattr__(settings, "war_room", v == "on"))
        self._add(key="max_war_rooms_per_cycle", section="War Room",
                  label="Markets debated per cycle", kind="int", min=1,
                  help="Every cycle scans ALL open markets at once (no AI calls). Each market "
                       "with a signal gets its own 40-agent War Room in parallel — up to this "
                       "many (~20 AI calls each). Strongest signals first.",
                  getter=_get(S, "max_war_rooms_per_cycle"), setter=_set(S, "max_war_rooms_per_cycle"))
        self._add(key="exploration_band_pct", section="War Room", label="Paper exploration band",
                  kind="float", unit="% EV", min=0,
                  help="PAPER only: the room may take contracts whose evidence-adjusted EV is "
                       "no worse than minus this, at the minimum stake, to learn which "
                       "contracts its timing actually beats. 0 = never explore.",
                  getter=_get(S, "exploration_band_pct"), setter=_set(S, "exploration_band_pct"))
        self._add(key="live_min_ev_pct", section="War Room", label="LIVE minimum edge",
                  kind="float", unit="% EV",
                  help="LIVE trades need an evidence-adjusted expected value of at least this "
                       "per unit staked.",
                  getter=_get(S, "live_min_ev_pct"), setter=_set(S, "live_min_ev_pct"))
        self._add(key="live_min_evidence", section="War Room", label="LIVE minimum evidence",
                  kind="int", unit="trades", min=0,
                  help="LIVE trades need at least this many past trades of the same contract on "
                       "the same symbol (paper or live) proving the edge. A pure payout "
                       "mispricing on digits needs no history.",
                  getter=_get(S, "live_min_evidence"), setter=_set(S, "live_min_evidence"))
        self._add(key="war_room_support_pct", section="War Room", label="Room support needed",
                  kind="float", unit="%", min=0, max=100,
                  help="Credibility-weighted support the final proposal needs from the floor. "
                       "With Autopilot on this adapts to results instead.",
                  getter=_get(S, "war_room_support_pct"), setter=_set(S, "war_room_support_pct"))

        # Trading
        self._add(key="focus_symbol", section="Trading", label="Focus symbol",
                  kind="str", help="Trade only this symbol (e.g. R_75, 1HZ100V). "
                  "Leave blank to let the 4 scanner agents pick (uses more AI calls).",
                  getter=_get(S, "focus_symbol"), setter=_set(S, "focus_symbol"))
        self._add(key="scan_interval_s", section="Trading", label="Cycle interval",
                  kind="float", unit="s", min=5,
                  help="Seconds between analysis cycles. Each cycle costs ~15 AI calls — "
                       "short intervals burn free AI quotas fast. (Min 5 s so Deriv and the "
                       "AI providers don't block the bot.)",
                  getter=_get(S, "scan_interval_s"), setter=_set(S, "scan_interval_s"))
        self._add(key="top_assets_to_analyse", section="Trading",
                  label="Scanner shortlist size", kind="int", min=1,
                  getter=_get(S, "top_assets_to_analyse"),
                  setter=_set(S, "top_assets_to_analyse"))
        self._add(key="paper_balance", section="Trading", label="Paper starting balance",
                  kind="float", min=0.01,
                  help="Virtual balance for paper mode (applies after a restart).",
                  getter=_get(S, "paper_balance"), setter=_set(S, "paper_balance"))

        # Risk
        for key, label, lo, hi, unit, help_ in [
            ("max_risk_per_trade_pct", "Max risk per trade", 0.01, 100, "%",
             "Cap on any single stake as % of balance. 100 = no cap."),
            ("daily_drawdown_limit_pct", "Daily loss limit", 0.01, 100, "%",
             "Stop trading for the day after losing this % of balance. 100 = never stop."),
            ("kelly_fraction_cap", "Kelly fraction cap", 0, 1, "",
             "0.25 = quarter-Kelly, 1 = full Kelly (the mathematical maximum)."),
            ("min_stake", "Minimum stake", 0, None, "",
             "Deriv enforces its own minimum (about 0.35) on top of this."),
            ("max_stake", "Maximum stake", 0.01, None, "", "Absolute stake ceiling."),
            ("min_payout_ratio", "Min payout ratio", 0, None, "x",
             "Veto contracts whose payout/stake is below this. 0 = never veto on payout."),
            ("accumulator_growth_min_pct", "Accumulator growth min", 1, 5, "%",
             "Deriv only offers 1–5%."),
            ("accumulator_growth_max_pct", "Accumulator growth max", 1, 5, "%",
             "Deriv only offers 1–5%."),
        ]:
            self._add(key=key, section="Risk", label=label, kind="float", min=lo,
                      max=hi, unit=unit, help=help_, getter=_get(r, key),
                      setter=_set(r, key))
        for key, label, lo, hi in [
            ("max_concurrent_positions", "Max open positions", 1, None),
            ("max_correlated_positions", "Max correlated positions", 0, None),
            ("multiplier_min", "Multiplier min", 1, None),
            ("multiplier_max", "Multiplier max", 1, None),
        ]:
            self._add(key=key, section="Risk", label=label, kind="int", min=lo, max=hi,
                      getter=_get(r, key), setter=_set(r, key))

        # Consensus
        self._add(key="analytical_confidence_threshold", section="Consensus",
                  label="Approval threshold", kind="float", unit="%", min=0, max=100,
                  help="Weighted analyst confidence needed to trade. Lower = more "
                       "trades on weaker agreement.",
                  getter=_get(c, "analytical_confidence_threshold"),
                  setter=_set(c, "analytical_confidence_threshold"))
        self._add(key="min_quorum", section="Consensus", label="Minimum analyst votes",
                  kind="int", min=0, getter=_get(c, "min_quorum"),
                  help="How many analysts must actually vote. 0 = no minimum.",
                  setter=_set(c, "min_quorum"))
        self._add(key="max_execution_latency_ms", section="Consensus",
                  label="Max Deriv latency", kind="float", unit="ms", min=1,
                  help="Latency monitor vetoes trades above this ping.",
                  getter=_get(c, "max_execution_latency_ms"),
                  setter=_set(c, "max_execution_latency_ms"))

        # Execution (Execution Sniper)
        for key, attr, label, kind, lo, hi, unit, help_ in [
            ("take_profit_pct", "TAKE_PROFIT_PCT", "Take profit", "float", 0.01, None, "×stake",
             "Close live contracts early at this profit (0.6 = +60% of stake)."),
            ("stop_loss_pct", "STOP_LOSS_PCT", "Stop loss", "float", 0.01, 1, "×stake",
             "Close live contracts early at this loss (0.8 = −80% of stake; a "
             "contract can't lose more than its stake, so 1 = no early stop)."),
            ("default_duration", "DEFAULT_DURATION", "Default duration", "int", 1, None,
             "", "Contract length when the strategist doesn't specify one."),
            ("default_multiplier", "DEFAULT_MULTIPLIER", "Default multiplier", "int", 1,
             None, "x", "Deriv only accepts certain values per symbol."),
            ("default_growth_rate", "DEFAULT_GROWTH_RATE", "Accumulator growth rate",
             "float", 0.01, 0.05, "", "0.02 = 2% per tick. Deriv only offers 1–5%."),
        ]:
            g, s_ = _sniper_attr(attr)
            self._add(key=key, section="Execution", label=label, kind=kind, min=lo,
                      max=hi, unit=unit, help=help_, getter=g, setter=s_)
        g, s_ = _sniper_attr("DEFAULT_DURATION_UNIT")
        self._add(key="default_duration_unit", section="Execution",
                  label="Default duration unit", kind="choice",
                  choices=["t", "s", "m", "h", "d"],
                  help="t=ticks, s=seconds, m=minutes, h=hours, d=days",
                  getter=g, setter=s_)

        # AI providers
        for p, label in [(Provider.GROQ, "Groq API key"),
                         (Provider.GEMINI, "Gemini API key"),
                         (Provider.NVIDIA, "Nvidia API key")]:
            g, s_ = _provider_key(p)
            self._add(key=f"{p.value}_api_key", section="AI providers", label=label,
                      kind="secret", getter=g, setter=s_,
                      help="Stored encrypted. Leave blank to keep the current key.")
        for p, role, label in [
            (Provider.GROQ, "fast", "Groq fast model"),
            (Provider.GROQ, "main", "Groq main model"),
            (Provider.GEMINI, "flash", "Gemini flash model"),
            (Provider.GEMINI, "pro", "Gemini pro model"),
            (Provider.NVIDIA, "heavy", "Nvidia heavy model"),
            (Provider.NVIDIA, "nemotron", "Nvidia secondary model"),
        ]:
            g, s_ = _provider_model(p, role, self._models_changed)
            self._add(key=f"{p.value}_model_{role}", section="AI providers",
                      label=label, kind="str", getter=g, setter=s_,
                      help="Exact model id. If it's retired the bot picks a "
                           "replacement automatically.")

        # Deriv
        self._add(key="deriv_app_id", section="Deriv", label="Deriv App ID",
                  kind="str", help="From developers.deriv.com → your registered app. "
                  "Needed for 'Log in with Deriv' (legacy IDs like 1089 don't work).",
                  getter=_get(settings.deriv, "app_id"),
                  setter=_set(settings.deriv, "app_id"))

        # Security
        self._add(key="dashboard_password", section="Security",
                  label="Dashboard password", kind="secret", min_len=8,
                  help="Changing it signs out every device. Min 8 characters.",
                  getter=_get(S, "dashboard_password"),
                  setter=_set(S, "dashboard_password"))

    def _models_changed(self) -> None:
        if self.router is not None:
            self.router._resolved.clear()

    # ── read ─────────────────────────────────────────────────────────────────
    def describe(self) -> Dict[str, Any]:
        """Fields grouped by section, with current values (secrets masked)."""
        sections: Dict[str, List[Dict[str, Any]]] = {}
        for f in self.fields.values():
            val = f.getter()
            from engine.autopilot import TACTICAL_KEYS
            entry = {"key": f.key, "label": f.label, "kind": f.kind, "help": f.help,
                     "min": f.min, "max": f.max, "unit": f.unit,
                     "choices": f.choices, "tactical": f.key in TACTICAL_KEYS}
            if f.secret:
                real = bool(val) and not str(val).lower().startswith(
                    ("your_", "gsk_your", "nvapi-your"))
                entry["value"] = ""
                entry["is_set"] = real
                entry["preview"] = (f"…{str(val)[-4:]}" if real and len(str(val)) > 8
                                    else ("set" if real else ""))
            else:
                entry["value"] = val
            sections.setdefault(f.section, []).append(entry)
        return {"sections": [{"name": k, "fields": v} for k, v in sections.items()],
                "autopilot": settings.autopilot,
                "secrets_persist": self.store.can_store_secrets,
                "backend": self.store.backend}

    # ── write ────────────────────────────────────────────────────────────────
    async def update(self, changes: Dict[str, Any]) -> Dict[str, Any]:
        """Validate all, then apply + persist. Returns {applied, errors}."""
        errors: Dict[str, str] = {}
        parsed: Dict[str, Any] = {}
        for key, raw in changes.items():
            f = self.fields.get(key)
            if f is None:
                errors[key] = "unknown setting"
                continue
            if f.secret and (raw is None or str(raw).strip() == ""):
                continue                              # blank = keep current
            try:
                parsed[key] = f.coerce(raw)
            except (TypeError, ValueError) as exc:
                errors[key] = str(exc)
        # Cross-field sanity
        lo = parsed.get("multiplier_min", settings.risk.multiplier_min)
        hi = parsed.get("multiplier_max", settings.risk.multiplier_max)
        if lo > hi:
            errors["multiplier_min"] = "must be ≤ multiplier max"
        lo = parsed.get("min_stake", settings.risk.min_stake)
        hi = parsed.get("max_stake", settings.risk.max_stake)
        if lo > hi:
            errors["min_stake"] = "must be ≤ maximum stake"
        if errors:
            return {"applied": [], "errors": errors}

        plain = await self.store.get("config")
        secrets = await self.store.get_secret("config_secrets")
        for key, val in parsed.items():
            f = self.fields[key]
            f.setter(val)
            if f.secret:
                secrets[key] = val
            else:
                plain[key] = val
        await self.store.set("config", plain)
        persisted = True
        if any(self.fields[k].secret for k in parsed):
            persisted = await self.store.set_secret("config_secrets", secrets)
        log.info("Settings updated from dashboard: %s",
                 ", ".join(k if not self.fields[k].secret else f"{k}=***"
                           for k in parsed))
        return {"applied": list(parsed), "errors": {}, "secrets_persisted": persisted}

    async def load(self) -> None:
        """Apply persisted overrides at startup."""
        import os
        plain = await self.store.get("config")
        secrets = await self.store.get_secret("config_secrets")
        if os.environ.get("RESET_DASHBOARD_PASSWORD") == "1":
            secrets.pop("dashboard_password", None)
        applied = []
        for key, val in {**plain, **secrets}.items():
            f = self.fields.get(key)
            if f is None:
                continue
            try:
                f.setter(f.coerce(val))
                applied.append(key)
            except (TypeError, ValueError) as exc:
                log.warning("Ignoring stored setting %s=%r: %s", key, val, exc)
        if applied:
            log.info("Loaded %d saved setting(s) from %s storage.", len(applied),
                     self.store.backend)
