"""
core.contracts
──────────────
One catalogue of every contract type Deriv's Options API accepts (from the
official proposal schema), with what each needs, and a validating builder that
turns an agent's choice into a correct `proposal` payload.

Not offered by the current API (so never proposed): lookbacks
LBFLOATCALL / LBFLOATPUT / LBHIGHLOW.

Conventions (Deriv):
  * digit prediction goes in `barrier` as a string ("5"); digit contracts run
    1–10 ticks;
  * intraday barriers are *relative* offsets as strings ("+1.25", "-0.80");
  * two-barrier contracts use `barrier` (high) and `barrier2` (low);
  * TICKHIGH / TICKLOW need `selected_tick` (1–5) over 5 ticks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


class ContractError(ValueError):
    """A contract request that Deriv would reject — explained in plain words."""


@dataclass(frozen=True)
class Spec:
    family: str
    direction: Optional[str] = None          # "up" | "down" | None
    duration: bool = True                    # needs duration + unit
    ticks_only: bool = False                 # duration must be in ticks
    tick_range: Tuple[int, int] = (1, 10)
    barrier: Optional[str] = None            # None | "digit" | "relative"
    barrier2: bool = False                   # needs a low barrier too
    digit_range: Tuple[int, int] = (0, 9)
    extra: Tuple[str, ...] = ()              # e.g. ("multiplier",)
    note: str = ""


CATALOGUE: Dict[str, Spec] = {
    # Rise/Fall & Higher/Lower
    "CALL": Spec("rise_fall", "up"), "PUT": Spec("rise_fall", "down"),
    "CALLE": Spec("rise_fall", "up", note="wins on equal too"),
    "PUTE": Spec("rise_fall", "down", note="wins on equal too"),
    "HIGHER": Spec("higher_lower", "up", barrier="relative"),
    "LOWER": Spec("higher_lower", "down", barrier="relative"),
    # Touch
    "ONETOUCH": Spec("touch", None, barrier="relative"),
    "NOTOUCH": Spec("touch", None, barrier="relative"),
    # Ranges
    "EXPIRYRANGE": Spec("range", None, barrier="relative", barrier2=True, note="ends between"),
    "EXPIRYRANGEE": Spec("range", None, barrier="relative", barrier2=True, note="ends between incl. barriers"),
    "EXPIRYMISS": Spec("range", None, barrier="relative", barrier2=True, note="ends outside"),
    "EXPIRYMISSE": Spec("range", None, barrier="relative", barrier2=True, note="ends outside incl. barriers"),
    "RANGE": Spec("range", None, barrier="relative", barrier2=True, note="stays between"),
    "UPORDOWN": Spec("range", None, barrier="relative", barrier2=True, note="goes outside"),
    # Tick exotics
    "ASIANU": Spec("asian", "up", ticks_only=True), "ASIAND": Spec("asian", "down", ticks_only=True),
    "RESETCALL": Spec("reset", "up"), "RESETPUT": Spec("reset", "down"),
    "RUNHIGH": Spec("runs", "up", ticks_only=True, tick_range=(1, 5)),
    "RUNLOW": Spec("runs", "down", ticks_only=True, tick_range=(1, 5)),
    "TICKHIGH": Spec("high_low_tick", None, ticks_only=True, tick_range=(5, 5), extra=("selected_tick",)),
    "TICKLOW": Spec("high_low_tick", None, ticks_only=True, tick_range=(5, 5), extra=("selected_tick",)),
    # Digits
    "DIGITMATCH": Spec("digits", None, ticks_only=True, barrier="digit"),
    "DIGITDIFF": Spec("digits", None, ticks_only=True, barrier="digit"),
    "DIGITOVER": Spec("digits", None, ticks_only=True, barrier="digit", digit_range=(0, 8)),
    "DIGITUNDER": Spec("digits", None, ticks_only=True, barrier="digit", digit_range=(1, 9)),
    "DIGITEVEN": Spec("digits", None, ticks_only=True), "DIGITODD": Spec("digits", None, ticks_only=True),
    # Leveraged / payout-per-point
    "VANILLALONGCALL": Spec("vanilla", "up", barrier="relative", note="strike as offset"),
    "VANILLALONGPUT": Spec("vanilla", "down", barrier="relative", note="strike as offset"),
    "TURBOSLONG": Spec("turbos", "up", barrier="relative", note="knock-out barrier as offset"),
    "TURBOSSHORT": Spec("turbos", "down", barrier="relative", note="knock-out barrier as offset"),
    "MULTUP": Spec("multipliers", "up", duration=False, extra=("multiplier",)),
    "MULTDOWN": Spec("multipliers", "down", duration=False, extra=("multiplier",)),
    "ACCU": Spec("accumulators", None, duration=False, extra=("growth_rate",)),
}
UNAVAILABLE = {"LBFLOATCALL", "LBFLOATPUT", "LBHIGHLOW"}

# What each contract does, in plain words (the dashboard's contract panel).
DESCRIPTIONS: Dict[str, str] = {
    "CALL": "Rise — exit above entry", "PUT": "Fall — exit below entry",
    "CALLE": "Rise or equal", "PUTE": "Fall or equal",
    "HIGHER": "Ends above a barrier", "LOWER": "Ends below a barrier",
    "ONETOUCH": "Touches a barrier", "NOTOUCH": "Never touches a barrier",
    "EXPIRYRANGE": "Ends between two barriers", "EXPIRYRANGEE": "Ends between (incl. barriers)",
    "EXPIRYMISS": "Ends outside two barriers", "EXPIRYMISSE": "Ends outside (incl. barriers)",
    "RANGE": "Stays between two barriers", "UPORDOWN": "Breaks out of two barriers",
    "ASIANU": "Exit above the tick average", "ASIAND": "Exit below the tick average",
    "RESETCALL": "Rise, barrier may reset", "RESETPUT": "Fall, barrier may reset",
    "RUNHIGH": "Only Ups — every tick higher", "RUNLOW": "Only Downs — every tick lower",
    "TICKHIGH": "Chosen tick is the highest", "TICKLOW": "Chosen tick is the lowest",
    "DIGITMATCH": "Last digit matches", "DIGITDIFF": "Last digit differs",
    "DIGITOVER": "Last digit over N", "DIGITUNDER": "Last digit under N",
    "DIGITEVEN": "Last digit even", "DIGITODD": "Last digit odd",
    "VANILLALONGCALL": "Vanilla call", "VANILLALONGPUT": "Vanilla put",
    "TURBOSLONG": "Turbo long (knock-out)", "TURBOSSHORT": "Turbo short (knock-out)",
    "MULTUP": "Multiplier up", "MULTDOWN": "Multiplier down", "ACCU": "Accumulator",
}
# Contracts the War Room can price honestly (win probability × live payout).
WAR_ROOM_PRICEABLE = {
    "CALL", "PUT", "HIGHER", "LOWER", "ONETOUCH", "NOTOUCH", "EXPIRYRANGE", "EXPIRYMISS",
    "RANGE", "UPORDOWN", "ASIANU", "ASIAND", "RESETCALL", "RESETPUT", "RUNHIGH", "RUNLOW",
    "TICKHIGH", "TICKLOW", "DIGITMATCH", "DIGITDIFF", "DIGITOVER", "DIGITUNDER",
    "DIGITEVEN", "DIGITODD"}


def parse_selection(raw: Any) -> List[str]:
    """'CALL, put' / ['CALL'] → ['CALL', 'PUT'] (validated, catalogue order)."""
    if isinstance(raw, (list, tuple, set)):
        items = [str(x) for x in raw]
    else:
        items = str(raw or "").replace(";", ",").replace(" ", ",").split(",")
    want = {i.strip().upper() for i in items if i.strip()}
    bad = sorted(w for w in want if w not in CATALOGUE)
    if bad:
        raise ValueError(f"not a tradeable Deriv contract: {', '.join(bad)}")
    return [c for c in CATALOGUE if c in want]


def selected_contracts() -> List[str]:
    """Your selection from the dashboard ([] = every contract)."""
    from config import settings
    try:
        return parse_selection(settings.allowed_contracts)
    except ValueError:
        return []


def is_allowed(contract_type: str) -> bool:
    sel = selected_contracts()
    return not sel or str(contract_type or "").upper() in sel
DIGIT_TYPES = [k for k, v in CATALOGUE.items() if v.family == "digits"]


def family(contract_type: str) -> Optional[str]:
    s = CATALOGUE.get(contract_type.upper())
    return s.family if s else None


def direction(contract_type: str) -> Optional[str]:
    s = CATALOGUE.get(contract_type.upper())
    return s.direction if s else None


def format_offset(value: Any) -> str:
    """Relative barrier as Deriv expects: '+1.25' / '-0.8' (strings, signed)."""
    s = str(value).strip()
    if s and s[0] in "+-":
        float(s)                                   # validates
        return s
    v = float(s)
    return f"{v:+.6f}".rstrip("0").rstrip(".") if v else "+0"


def build_proposal(contract_type: str, symbol: str, stake: float, currency: str,
                   params: Optional[Dict[str, Any]] = None, *,
                   default_duration: int = 5, default_unit: str = "t",
                   default_multiplier: int = 100,
                   default_growth_rate: float = 0.02) -> Dict[str, Any]:
    """
    Validated `proposal` payload. Raises ContractError (human-readable) for
    anything Deriv would reject, instead of discovering it in a failed request.
    """
    ct = contract_type.upper()
    if ct in UNAVAILABLE:
        raise ContractError(f"{ct} (lookback) isn't offered by Deriv's current API.")
    spec = CATALOGUE.get(ct)
    if spec is None:
        raise ContractError(f"Unknown contract type {contract_type!r}.")
    if stake is None or float(stake) <= 0:
        raise ContractError("Stake must be positive.")
    p = dict(params or {})
    out: Dict[str, Any] = {"contract_type": ct, "symbol": symbol,
                           "amount": round(float(stake), 2), "basis": "stake",
                           "currency": currency}

    if spec.duration:
        dur = int(p.get("duration", default_duration))
        unit = str(p.get("duration_unit", default_unit)).lower()
        if spec.ticks_only:
            unit = "t"
            lo, hi = spec.tick_range
            if not lo <= dur <= hi:
                if lo == hi:
                    dur = lo
                else:
                    raise ContractError(f"{ct} runs {lo}–{hi} ticks (got {dur}).")
        if unit not in ("t", "s", "m", "h", "d"):
            raise ContractError(f"Bad duration unit {unit!r}.")
        if dur < 1:
            raise ContractError("Duration must be at least 1.")
        out["duration"], out["duration_unit"] = dur, unit

    if spec.barrier == "digit":
        raw = p.get("barrier", p.get("prediction", p.get("digit")))
        if raw is None:
            raise ContractError(f"{ct} needs a digit prediction (0–9).")
        d = int(float(raw))
        lo, hi = spec.digit_range
        if not lo <= d <= hi:
            raise ContractError(f"{ct} prediction must be {lo}–{hi} (got {d}).")
        out["barrier"] = str(d)
    elif spec.barrier == "relative" and spec.family in ("vanilla", "turbos") \
            and p.get("barrier") is None and p.get("payout_per_point") is not None:
        out["payout_per_point"] = float(p["payout_per_point"])     # Deriv derives the barrier
    elif spec.barrier == "relative":
        if p.get("barrier") is None:
            raise ContractError(f"{ct} needs a barrier offset like '+1.5'.")
        out["barrier"] = format_offset(p["barrier"])
        if spec.barrier2:
            if p.get("barrier2") is None:
                raise ContractError(f"{ct} needs a low barrier (barrier2) like '-1.5'.")
            out["barrier2"] = format_offset(p["barrier2"])
            if float(out["barrier2"]) >= float(out["barrier"]):
                raise ContractError("barrier2 (low) must be below barrier (high).")

    if "selected_tick" in spec.extra:
        k = int(p.get("selected_tick", 1))
        if not 1 <= k <= 5:
            raise ContractError("selected_tick must be 1–5.")
        out["selected_tick"] = k
    if "multiplier" in spec.extra:
        out["multiplier"] = int(p.get("multiplier", default_multiplier))
        if out["multiplier"] < 1:
            raise ContractError("Multiplier must be ≥ 1.")
        if p.get("cancellation"):
            out["cancellation"] = str(p["cancellation"])
    if "growth_rate" in spec.extra:
        g = float(p.get("growth_rate", default_growth_rate))
        if not 0.01 <= g <= 0.05:
            raise ContractError("Accumulator growth rate must be 0.01–0.05.")
        out["growth_rate"] = g
    if spec.family in ("multipliers", "accumulators") and p.get("limit_order"):
        lo = {k: float(v) for k, v in dict(p["limit_order"]).items()
              if k in ("take_profit", "stop_loss") and v}
        if spec.family == "accumulators":
            lo.pop("stop_loss", None)
        if lo:
            out["limit_order"] = lo
    return out


def offered(contracts_for: Dict[str, Any]) -> List[str]:
    """Contract types the current symbol actually offers (from contracts_for)."""
    return sorted({str(c.get("contract_type", "")).upper()
                   for c in (contracts_for or {}).get("available", []) or []
                   if str(c.get("contract_type", "")).upper() in CATALOGUE})
