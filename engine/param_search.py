"""
engine.param_search
───────────────────
Search the WHOLE contract-parameter matrix for profitable pockets.

For every Volatility-index market and every contract type it offers, the grid
covers every tick count (1–10), durations across the whole window (15 s, 30 s,
1, 2, 3, 4, 5 min … up to 1 h within Deriv's limits), barriers from 0.25σ to
3σ on both sides, every digit prediction, every selected tick.

1. Win probability for each grid point — exact for Deriv's per-tick barrier
   checks. On a driftless index it depends only on (contract, tick count,
   barrier in σ units), never on the market or price level, so ONE table
   (40 000 simulated paths per tick count) serves every market.

2. Deriv's price for each point is unknown until quoted, and quotes are
   rate-limited. So we LEARN Deriv's margin: every quote gives
   margin = 1/payout − p. A smooth model over (log ticks, barrier) predicts the
   margin everywhere else, with an uncertainty that grows away from what's been
   quoted. Each sweep quotes the points with the best predicted EV plus an
   exploration bonus — an adaptive search that ends up covering the matrix,
   concentrating on wherever Deriv's margin looks thinnest.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.contracts import CATALOGUE, format_offset, is_allowed
from quant import digits_and_options_math as qm

K_GRID = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0)        # barrier distance, σ units
INTRADAY_S = (15, 30, 60, 120, 180, 240, 300, 600, 900, 1800, 3600)
TICKS = tuple(range(1, 11))
PATHS = 40_000
MAX_SIM_TICKS = 200
DIGIT_TYPES = ("DIGITEVEN", "DIGITODD", "DIGITOVER", "DIGITUNDER", "DIGITMATCH", "DIGITDIFF")
BARRIER_TYPES = ("HIGHER", "LOWER", "ONETOUCH", "NOTOUCH", "EXPIRYRANGE", "EXPIRYMISS",
                 "RANGE", "UPORDOWN")
EXOTIC_TYPES = ("RUNHIGH", "RUNLOW", "TICKHIGH", "TICKLOW", "ASIANU", "ASIAND", "RESETCALL",
                "RESETPUT")


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _dur_seconds(d: Tuple[int, str]) -> float:
    return d[0] * {"t": 0, "s": 1, "m": 60, "h": 3600, "d": 86400}[d[1]]


def _fmt_dur(seconds: int) -> Tuple[int, str]:
    if seconds % 3600 == 0:
        return seconds // 3600, "h"
    if seconds % 60 == 0:
        return seconds // 60, "m"
    return seconds, "s"


class ProbTable:
    """Universal per-tick probabilities, computed once per tick count."""

    def __init__(self) -> None:
        self._paths: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._exotic: Dict[Tuple[str, int, Optional[int]], float] = {}

    def _sim(self, n: int):
        if n not in self._paths:
            rng = np.random.default_rng(1000 + n)
            # Standardised log-price path: total σ√T = 1 over n ticks.
            x = np.cumsum(rng.standard_normal((PATHS, n), dtype=np.float32), axis=1) / math.sqrt(n)
            mx, mn = x.max(axis=1), x.min(axis=1)
            self._paths[n] = (np.sort(mx), np.sort(mn), np.maximum(mx, -mn))
            del x
        return self._paths[n]

    def touch_up(self, n: int, k: float) -> float:
        if n > MAX_SIM_TICKS:                    # Broadie–Glasserman corrected, analytic
            return min(1.0, 2.0 * (1.0 - _phi(k + 0.5826 / math.sqrt(n))))
        smax, _, _ = self._sim(n)
        return float(1.0 - np.searchsorted(smax, k, side="left") / len(smax))

    def stay_inside(self, n: int, k: float) -> float:
        if n > MAX_SIM_TICKS:
            b = k + 0.5826 / math.sqrt(n)
            return qm.range_stay_probability(1.0, math.exp(-b), math.exp(b), 1.0, 1.0)
        _, _, absmax = self._sim(n)
        return float(np.mean(absmax < k))

    @staticmethod
    def above(k: float) -> float:                # terminal, exact
        return 1.0 - _phi(k)

    def exotic(self, ct: str, n: int, sel: Optional[int]) -> float:
        key = (ct, n, sel)
        if key not in self._exotic:
            r = qm.mc_contract_probability(ct, 1000.0, 0.5, n, "R_50", selected_tick=sel,
                                           n_paths=PATHS // 2, seed=17)
            self._exotic[key] = float(r["prob"])
        return self._exotic[key]


class ParamSearch:
    def __init__(self) -> None:
        self.table = ProbTable()
        # contract type → observations [(symbol, log ticks, k, margin)]
        self.obs: Dict[str, List[Tuple[str, float, float, float]]] = {}
        self.failed: Dict[Tuple[str, str], float] = {}       # (symbol, key) → until
        self.stats = {"grid_points": 0, "quoted": 0, "learned": 0}
        self.focus: List[Tuple[str, str, float, str]] = []     # set by the War Room floor

    # ── the grid ─────────────────────────────────────────────────────────────
    @staticmethod
    def _windows(offers: List[Dict[str, Any]], ct: str) -> Tuple[List[int], List[int]]:
        """Tick counts and intraday seconds Deriv allows for this contract."""
        from engine.autopilot import _parse_dur
        spec = CATALOGUE[ct]
        ticks: set = set()
        secs: set = set()
        entries = [o for o in offers if str(o.get("contract_type", "")).upper() == ct]
        if not entries:
            entries = [{}]
        for o in entries:
            lo = _parse_dur(o.get("min_contract_duration")) or (1, "t")
            hi = _parse_dur(o.get("max_contract_duration")) or ((10, "t") if spec.ticks_only else (1, "h"))
            if lo[1] == "t":
                tmax = hi[0] if hi[1] == "t" else 10
                lo_t, hi_t = max(lo[0], spec.tick_range[0]), min(tmax, spec.tick_range[1])
                ticks.update(t for t in TICKS if lo_t <= t <= hi_t)
            if not spec.ticks_only:
                lo_s = 1 if lo[1] == "t" else _dur_seconds(lo)
                hi_s = 0 if hi[1] == "t" else _dur_seconds(hi)
                secs.update(s for s in INTRADAY_S if lo_s <= s <= hi_s)
        return sorted(ticks), sorted(secs)

    def grid(self, symbol: str, spot: float, sigma: float, pip: int,
             offers: List[Dict[str, Any]], offered: set) -> List[Dict[str, Any]]:
        spt = qm.seconds_per_tick(symbol)
        out: List[Dict[str, Any]] = []

        def add(ct, params, p, key, n, k, family):
            if p is None or not (0.0005 < p < 0.9995):
                return
            out.append({"key": key, "contract": ct, "params": params, "family": family,
                        "n_ticks": n, "k": k,
                        "row": {"p_model": round(p, 5), "p_uniform": round(p, 5),
                                "p_estimate": round(p, 5), "p_sd": 0.0}})

        types = [c for c in CATALOGUE if (not offered or c in offered) and is_allowed(c)]
        for ct in types:
            if ct in DIGIT_TYPES:
                ticks, _ = self._windows(offers, ct)
                for n in ticks or [1]:
                    preds: List[Optional[int]] = [None]
                    if ct == "DIGITOVER":
                        preds = list(range(0, 9))
                    elif ct == "DIGITUNDER":
                        preds = list(range(1, 10))
                    elif ct in ("DIGITMATCH", "DIGITDIFF"):
                        preds = list(range(10))
                    for b in preds:
                        p = {"DIGITEVEN": 0.5, "DIGITODD": 0.5, "DIGITMATCH": 0.1, "DIGITDIFF": 0.9,
                             "DIGITOVER": (9 - b) / 10 if b is not None else None,
                             "DIGITUNDER": b / 10 if b is not None else None}[ct]
                        params = {"duration": n, "duration_unit": "t"}
                        if b is not None:
                            params["barrier"] = b
                        add(ct, params, p, f"{ct}:{'' if b is None else b}:{n}t", n, 0.0, "digits")
                continue
            if ct in ("CALL", "PUT") or ct in BARRIER_TYPES:
                ticks, secs = self._windows(offers, ct)
                durs = [(t, "t", t) for t in ticks] + \
                       [(*_fmt_dur(s), max(1, int(round(s / spt)))) for s in secs]
                for dur, unit, n in durs:
                    params0 = {"duration": dur, "duration_unit": unit}
                    tag = f"{dur}{unit}"
                    if ct in ("CALL", "PUT"):
                        add(ct, params0, 0.5, f"{ct}:{tag}", n, 0.0, "options")
                        continue
                    sd_price = spot * sigma * math.sqrt(n * spt / qm.SECONDS_PER_YEAR)
                    for k in K_GRID:
                        off = round(k * sd_price, pip)
                        if off <= 0:
                            continue
                        o = format_offset(off)
                        neg = format_offset(-off)
                        if ct == "HIGHER":
                            add(ct, {**params0, "barrier": o}, self.table.above(k), f"{ct}:{tag}:+{k}", n, k, "options")
                            add(ct, {**params0, "barrier": neg}, self.table.above(-k), f"{ct}:{tag}:-{k}", n, -k, "options")
                        elif ct == "LOWER":
                            add(ct, {**params0, "barrier": neg}, self.table.above(k), f"{ct}:{tag}:-{k}", n, k, "options")
                            add(ct, {**params0, "barrier": o}, self.table.above(-k), f"{ct}:{tag}:+{k}", n, -k, "options")
                        elif ct in ("ONETOUCH", "NOTOUCH"):
                            pt = self.table.touch_up(n, k)
                            for sign, bar in (("+", o), ("-", neg)):
                                p = pt if ct == "ONETOUCH" else 1 - pt
                                add(ct, {**params0, "barrier": bar}, p, f"{ct}:{tag}:{sign}{k}", n, k, "options")
                        elif ct in ("EXPIRYRANGE", "EXPIRYMISS"):
                            pin = 1 - 2 * self.table.above(k)
                            p = pin if ct == "EXPIRYRANGE" else 1 - pin
                            add(ct, {**params0, "barrier": o, "barrier2": neg}, p, f"{ct}:{tag}:{k}", n, k, "options")
                        else:                                   # RANGE / UPORDOWN
                            stay = self.table.stay_inside(n, k)
                            p = stay if ct == "RANGE" else 1 - stay
                            add(ct, {**params0, "barrier": o, "barrier2": neg}, p, f"{ct}:{tag}:{k}", n, k, "options")
                continue
            if ct in EXOTIC_TYPES:
                ticks, _ = self._windows(offers, ct)
                for n in ticks:
                    sels = list(range(1, n + 1)) if ct in ("TICKHIGH", "TICKLOW") else [None]
                    for sel in sels:
                        params = {"duration": n, "duration_unit": "t"}
                        if sel:
                            params["selected_tick"] = sel
                        add(ct, params, self.table.exotic(ct, n, sel),
                            f"{ct}:{n}t" + (f":{sel}" if sel else ""), n, float(sel or 0), "options")
        self.stats["grid_points"] = len(out)
        return out

    # ── learning Deriv's margin ──────────────────────────────────────────────
    def observe(self, symbol: str, cand: Dict[str, Any], ratio: float) -> None:
        p = cand["row"]["p_model"]
        if ratio <= 0:
            return
        margin = 1.0 / ratio - p
        self.obs.setdefault(cand["contract"], []).append(
            (symbol, math.log(max(1, cand["n_ticks"])), float(cand["k"]), margin))
        self.stats["learned"] += 1
        if len(self.obs[cand["contract"]]) > 4000:
            self.obs[cand["contract"]] = self.obs[cand["contract"]][-3000:]

    def predict(self, symbol: str, cand: Dict[str, Any]) -> Tuple[float, float]:
        """(predicted EV per 1 staked, uncertainty 0–1)."""
        p = cand["row"]["p_model"]
        rows = self.obs.get(cand["contract"]) or []
        if not rows:
            pooled = [m for v in self.obs.values() for (_, _, _, m) in v]
            d = float(np.median(pooled)) if pooled else 0.05
            return p / (p + d) - 1.0, 1.0
        ln, k = math.log(max(1, cand["n_ticks"])), float(cand["k"])
        wsum = dsum = 0.0
        for sym, ln2, k2, m in rows[-600:]:
            w = math.exp(-(((ln - ln2) / 0.6) ** 2 + ((k - k2) / 0.6) ** 2))
            if sym == symbol:
                w *= 2.0
            wsum += w
            dsum += w * m
        # Far from anything quoted, fall back to this contract type's typical margin
        # (a prior worth 0.5 nearby observations) instead of trusting distant points.
        prior = float(np.median([m for *_, m in rows]))
        w0 = 0.5
        d = (dsum + w0 * prior) / (wsum + w0)
        return p / max(1e-6, p + d) - 1.0, 1.0 / math.sqrt(1.0 + wsum)

    def select(self, symbol: str, cands: List[Dict[str, Any]], priced: set,
               budget: int) -> List[Dict[str, Any]]:
        now = time.time()
        pool = []
        for c in cands:
            if c["key"] in priced or self.failed.get((symbol, c["key"]), 0) > now:
                continue
            ev, unc = self.predict(symbol, c)
            c["pred_ev"], c["pred_unc"] = round(ev, 4), round(unc, 3)
            bonus = 0.0
            for ct, dur, until, _ in self.focus:
                if until > now and c["contract"] == ct and (not dur or f":{dur}" in c["key"]):
                    bonus = 0.05                   # the agents asked to look here
            pool.append((ev + 0.04 * unc + bonus, c))
        pool.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in pool[:budget]]

    def mark_failed(self, symbol: str, key: str, hours: float = 6.0) -> None:
        self.failed[(symbol, key)] = time.time() + hours * 3600
