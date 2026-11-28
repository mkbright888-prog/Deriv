"""
engine.autopilot
────────────────
When Autopilot is ON, the *tactical* choices that decide whether a trade wins
or loses are made by the agents (and adapt to results) instead of fixed
settings. The user's *guardrails* — account, live/paper, risk per trade, daily
loss limit, stake limits, max open positions — are never touched.

Pieces
  PerformanceMemory   every closed trade (paper + live) → per contract/symbol
                      stats the agents see before choosing; persisted.
  adaptive_threshold  how picky the swarm is, from the recent win rate vs the
                      break-even win rate implied by actual payouts.
  expected_value_ok   payout check: approve only if win-prob × payout beats the
                      stake (with a small margin), instead of a fixed ratio.
  clamp_params        agent-chosen duration / multiplier / growth rate / barrier
                      / exits, forced inside what Deriv offers for that contract.
  native_limit_order  multiplier & accumulator take-profit / stop-loss sent to
                      Deriv as limit orders, so Deriv closes them even if the
                      bot is down.

None of this guarantees profit; it makes the swarm adjust to evidence instead
of fixed guesses.
"""
from __future__ import annotations

import math
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from utils.logger import get_logger

log = get_logger(__name__)

# Settings the agents take over when Autopilot is on (shown as "agent-decided").
TACTICAL_KEYS = (
    "focus_symbol", "analytical_confidence_threshold", "min_payout_ratio",
    "take_profit_pct", "stop_loss_pct", "default_duration", "default_duration_unit",
    "default_multiplier", "default_growth_rate", "war_room_support_pct",
)

# Parameter keys agents may set per trade.
PARAM_KEYS = ("duration", "duration_unit", "barrier", "multiplier", "growth_rate",
              "take_profit_pct", "stop_loss_pct")


# ══════════════════════════════════════════════════════════════════════════════
#  Performance memory
# ══════════════════════════════════════════════════════════════════════════════
class PerformanceMemory:
    MAX = 300

    def __init__(self, store=None) -> None:
        self.store = store
        self.trades: List[Dict[str, Any]] = []

    async def load(self) -> None:
        if self.store is None:
            return
        try:
            data = await self.store.get("performance")
            self.trades = list(data.get("trades", []))[-self.MAX:]
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not load trade history: %s", exc)

    async def record(self, pos) -> None:
        stake = float(pos.stake or 0)
        payout = float(pos.payout) if pos.payout else None
        self.trades.append({
            "t": time.time(), "symbol": pos.symbol,
            "contract": str(pos.contract_type).upper(), "stake": stake,
            "profit": round(float(pos.profit), 2), "win": pos.profit > 0,
            "paper": bool(pos.is_paper),
            "payout_ratio": round(payout / stake, 3) if payout and stake else None,
            "params": {k: pos.overrides.get(k) for k in PARAM_KEYS if k in pos.overrides},
        })
        self.trades = self.trades[-self.MAX:]
        if self.store is not None:
            try:
                await self.store.set("performance", {"trades": self.trades})
            except Exception as exc:  # noqa: BLE001
                log.debug("Saving trade history failed: %s", exc)

    # ── stats ────────────────────────────────────────────────────────────────
    @staticmethod
    def _stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(rows)
        wins = sum(1 for r in rows if r["win"])
        pnl = sum(r["profit"] for r in rows)
        ratios = [r["payout_ratio"] for r in rows if r.get("payout_ratio")]
        return {"trades": n, "wins": wins, "losses": n - wins,
                "win_rate": round(wins / n, 3) if n else None,
                "pnl": round(pnl, 2),
                "avg_payout_ratio": round(sum(ratios) / len(ratios), 3) if ratios else None}

    def recent(self, n: int = 20) -> Dict[str, Any]:
        rows = self.trades[-n:]
        st = self._stats(rows)
        streak = 0
        for r in reversed(rows):
            if streak == 0:
                streak = 1 if r["win"] else -1
            elif (streak > 0) == r["win"]:
                streak += 1 if r["win"] else -1
            else:
                break
        st["streak"] = streak            # +3 = three wins in a row, −2 = two losses
        return st

    def by_contract(self, symbol: Optional[str] = None, last: int = 100) -> Dict[str, Any]:
        rows = [r for r in self.trades[-last:] if symbol is None or r["symbol"] == symbol]
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            groups.setdefault(r["contract"], []).append(r)
        return {k: self._stats(v) for k, v in groups.items()}

    def brief(self, symbol: Optional[str]) -> Dict[str, Any]:
        """Compact summary injected into agent prompts."""
        return {"recent_20": self.recent(20),
                "by_contract_on_symbol": self.by_contract(symbol),
                "by_contract_all_symbols": self.by_contract(None)}


# ══════════════════════════════════════════════════════════════════════════════
#  Adaptive selectivity & expected value
# ══════════════════════════════════════════════════════════════════════════════
def breakeven_win_rate(avg_payout_ratio: Optional[float]) -> float:
    """Win rate needed to break even on binary-style payouts (1.9x → 52.6%)."""
    r = avg_payout_ratio or 1.9
    return 1.0 / r if r > 1 else 0.55


def adaptive_threshold(memory: PerformanceMemory, *, floor: float = 50.0,
                       ceiling: float = 92.0, base: float = 65.0) -> Tuple[float, str]:
    """
    How much weighted agreement the swarm needs before trading.
      * < 8 recent trades  → base (no evidence yet)
      * winning above break-even → relax toward the floor (take more trades)
      * losing below break-even  → tighten toward the ceiling (be pickier)
      * a losing streak of 3+    → extra +3 per loss (cool down)
    """
    rec = memory.recent(20)
    n, wr = rec["trades"], rec["win_rate"]
    if n < 8 or wr is None:
        return base, (f"{base:.0f}% (starting level — " +
                      ("no closed trades yet)" if n == 0 else
                       f"needs 8 closed trades to adapt, has {n})"))
    be = breakeven_win_rate(rec["avg_payout_ratio"])
    edge = wr - be                                    # +0.10 = 10 pts above break-even
    thr = base - edge * 120.0                         # each +1 pt edge → −1.2 pt threshold
    if rec["streak"] <= -3:
        thr += min(15.0, 3.0 * (-rec["streak"] - 2))   # cool down, capped
    thr = max(floor, min(ceiling, thr))
    why = (f"{thr:.0f}% — recent win rate {wr*100:.0f}% vs break-even "
           f"{be*100:.0f}% over {n} trades" +
           (f", {-rec['streak']} losses in a row" if rec["streak"] <= -3 else ""))
    return round(thr, 1), why


def expected_value_ok(win_prob: float, payout: float, stake: float,
                      margin: float = 0.02) -> Tuple[bool, float]:
    """EV per unit stake = p·payout/stake − 1. Approve if above `margin`."""
    if stake <= 0:
        return False, -1.0
    ev = win_prob * (payout / stake) - 1.0
    return ev > margin, round(ev, 4)


# ══════════════════════════════════════════════════════════════════════════════
#  Parameter validation against Deriv's contract offer
# ══════════════════════════════════════════════════════════════════════════════
_DUR_RE = re.compile(r"^\s*(\d+)\s*([tsmhd])\s*$")
_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def _parse_dur(text: Any) -> Optional[Tuple[int, str]]:
    m = _DUR_RE.match(str(text or ""))
    return (int(m.group(1)), m.group(2)) if m else None


def _num(v: Any) -> Optional[float]:
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _nearest(value: float, options: List[Any]) -> Optional[float]:
    nums = [x for x in (_num(o) for o in options) if x is not None]
    return min(nums, key=lambda x: abs(x - value)) if nums else None


def offer_for(contracts_for: Dict[str, Any], contract_type: str) -> Dict[str, Any]:
    for c in (contracts_for or {}).get("available", []) or []:
        if str(c.get("contract_type", "")).upper() == contract_type.upper():
            return c
    return {}


def clamp_params(contract_type: str, params: Dict[str, Any],
                 offer: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """
    Make agent-chosen parameters valid for Deriv. Returns (params, notes) where
    notes explain any adjustment (shown in the dashboard log).
    """
    ct = contract_type.upper()
    out: Dict[str, Any] = {}
    notes: List[str] = []

    # ── duration ──
    if ct not in ("MULTUP", "MULTDOWN", "ACCU"):
        dur = _num(params.get("duration"))
        unit = str(params.get("duration_unit") or "").lower()[:1]
        lo, hi = _parse_dur(offer.get("min_contract_duration")), \
            _parse_dur(offer.get("max_contract_duration"))
        if dur is not None and unit in ("t", "s", "m", "h", "d"):
            dur = max(1, int(round(dur)))
            if unit == "t":
                if lo and lo[1] != "t":
                    dur, unit = lo
                    notes.append(f"ticks not offered — using minimum {dur}{unit}")
                else:
                    tmax = hi[0] if hi and hi[1] == "t" else 10
                    tmin = lo[0] if lo else 1
                    if not tmin <= dur <= tmax:
                        notes.append(f"duration {dur}t outside {tmin}–{tmax}t")
                        dur = min(max(dur, tmin), tmax)
            else:
                secs = dur * _SECONDS[unit]
                min_s = lo[0] * _SECONDS[lo[1]] if lo and lo[1] != "t" else 15
                max_s = hi[0] * _SECONDS[hi[1]] if hi and hi[1] != "t" else 365 * 86400
                if secs < min_s or secs > max_s:
                    secs = min(max(secs, min_s), max_s)
                    notes.append(f"duration adjusted to Deriv's {min_s}s–{max_s}s range")
                    unit = "m" if secs % 60 == 0 and secs >= 60 else "s"
                    dur = int(secs // _SECONDS[unit])
            out["duration"], out["duration_unit"] = dur, unit

    # ── multiplier ──
    if ct in ("MULTUP", "MULTDOWN"):
        m = _num(params.get("multiplier"))
        rng = offer.get("multiplier_range") or []
        if m is not None:
            near = _nearest(m, rng) if rng else m
            if near is not None:
                if near != m:
                    notes.append(f"multiplier {m:g} not offered — using {near:g}")
                out["multiplier"] = int(near)

    # ── accumulator growth ──
    if ct == "ACCU":
        g = _num(params.get("growth_rate"))
        if g is not None:
            g = g / 100.0 if g > 0.5 else g            # accept 3 or 0.03
            rng = offer.get("growth_rate_range") or [0.01, 0.02, 0.03, 0.04, 0.05]
            near = _nearest(g, rng)
            if near is not None:
                if abs(near - g) > 1e-9:
                    notes.append(f"growth rate {g:g} → {near:g}")
                out["growth_rate"] = near

    # ── barrier / digit ──
    if ct.startswith("DIGIT") and ct not in ("DIGITEVEN", "DIGITODD"):
        b = _num(params.get("barrier"))
        if b is not None:
            b = int(round(b))
            lo_d, hi_d = {"DIGITOVER": (0, 8), "DIGITUNDER": (1, 9)}.get(ct, (0, 9))
            if not lo_d <= b <= hi_d:
                notes.append(f"digit {b} → {min(max(b, lo_d), hi_d)} (Deriv allows {lo_d}–{hi_d})")
                b = min(max(b, lo_d), hi_d)
            out["barrier"] = b
    elif ct in ("ONETOUCH", "NOTOUCH", "HIGHER", "LOWER", "CALL", "PUT",
                "TURBOSLONG", "TURBOSSHORT"):
        b = params.get("barrier")
        if b not in (None, ""):
            if re.fullmatch(r"[+-]\d+(\.\d+)?", str(b).strip()):
                out["barrier"] = str(b).strip()
            elif ct in ("CALL", "PUT"):
                pass                                    # plain rise/fall: no barrier
            else:
                notes.append(f"ignored barrier {b!r} (use an offset like +1.5)")

    # ── exits (fractions of stake) ──
    tp, sl = _num(params.get("take_profit_pct")), _num(params.get("stop_loss_pct"))
    if tp is not None:
        tp = tp / 100.0 if tp > 20 else tp              # accept 60 or 0.6
        out["take_profit_pct"] = round(max(0.01, tp), 3)
    if sl is not None:
        sl = sl / 100.0 if sl > 1 else sl               # accept 80 or 0.8
        out["stop_loss_pct"] = round(min(1.0, max(0.01, sl)), 3)
    return out, notes


def native_limit_order(contract_type: str, stake: float,
                       params: Dict[str, Any]) -> Optional[Dict[str, float]]:
    """Deriv-side take-profit / stop-loss amounts for MULT* and ACCU."""
    ct = contract_type.upper()
    if ct not in ("MULTUP", "MULTDOWN", "ACCU"):
        return None
    lo: Dict[str, float] = {}
    if params.get("take_profit_pct"):
        lo["take_profit"] = round(max(0.1, stake * float(params["take_profit_pct"])), 2)
    if ct != "ACCU" and params.get("stop_loss_pct"):
        lo["stop_loss"] = round(max(0.1, min(stake, stake * float(params["stop_loss_pct"]))), 2)
    return lo or None
