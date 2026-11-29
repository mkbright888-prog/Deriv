"""
quant.digits_and_options_math
─────────────────────────────
The quantitative engine for the Digits Syndicate (Agents 21–25) and the Options
Veterans (Agents 26–30). Pure Python + numpy, no LLM, no network.

Design principle: **honest numbers.** Deriv's synthetic indices come from an
audited, cryptographically secure RNG, so last digits are uniform by design and
fixed-payout digit contracts carry a house margin. Short-window "anomalies" in
50–1,000 ticks are mostly noise, and scanning many windows/tests inflates false
alarms. So this module:
  * reports exact p-values and flags significance only after a Bonferroni
    correction for the number of tests actually run;
  * estimates digit probabilities with Bayesian shrinkage toward uniform, so a
    lucky 50-tick streak can't masquerade as an edge;
  * computes expected value against Deriv's *actual* payout, so a negative edge
    is visible as a negative number.

Contents
  Digits   decimals_from_pip, format_quote, last_digit, DigitBuffer (ring),
           chi_square_uniform (+ exact p), shannon_entropy, markov_* (orders 1–3),
           runs_test (Wald–Wolfowitz), streak_info, digit_win_probability,
           shrunk_probabilities, digit_ev, digit_report
  Options  synthetic_sigma, seconds_per_tick, duration_to_years, digital_probability,
           rise_fall_probability, touch_probability, range_stay_probability,
           expiry_range_probability, bs_vanilla (price + greeks),
           turbo_knockout_probability, simulate_paths, mc_contract_probability
  Sizing   option_ev, kelly_fraction, kelly_with_uncertainty
"""
from __future__ import annotations

import math
import re
from collections import Counter, deque
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

DIGITS = tuple(range(10))
MAX_ENTROPY_BITS = math.log2(10)          # 3.3219 bits for a uniform digit


# ══════════════════════════════════════════════════════════════════════════════
#  Special functions (no scipy dependency)
# ══════════════════════════════════════════════════════════════════════════════
def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _gammainc_lower(a: float, x: float) -> float:
    """Regularised lower incomplete gamma P(a, x) by series (x < a + 1)."""
    ap, s = a, 1.0 / a
    d = s
    for _ in range(10_000):
        ap += 1.0
        d *= x / ap
        s += d
        if abs(d) < abs(s) * 1e-15:
            break
    return s * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gammainc_upper(a: float, x: float) -> float:
    """Regularised upper incomplete gamma Q(a, x) by continued fraction (x ≥ a + 1)."""
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 10_000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def chi2_sf(x: float, df: int) -> float:
    """Survival function (p-value) of the chi-square distribution."""
    if x <= 0:
        return 1.0
    a, half = df / 2.0, x / 2.0
    if half < a + 1.0:
        return max(0.0, 1.0 - _gammainc_lower(a, half))
    return min(1.0, _gammainc_upper(a, half))


# ══════════════════════════════════════════════════════════════════════════════
#  Pip-aware last digit  (never float→str: 1250.40 must give 0, not 4)
# ══════════════════════════════════════════════════════════════════════════════
def decimals_from_pip(pip: Any, default: int = 2) -> int:
    """
    Deriv gives `pip` as a size (0.01) or, in some payloads, as a decimal count
    (2). Returns the number of decimals.
    """
    try:
        p = float(pip)
    except (TypeError, ValueError):
        return default
    if p <= 0:
        return default
    if p >= 1 and float(p).is_integer():
        return int(p)                              # already a decimal count
    return max(0, int(round(-math.log10(p))))


def format_quote(quote: Any, decimals: int) -> str:
    """
    Exact quote text at the asset's precision. Goes through Decimal(str(q)) so
    binary-float noise (e.g. 1250.3999999) can't flip the final digit.
    """
    try:
        d = Decimal(str(quote))
    except (InvalidOperation, ValueError):
        raise ValueError(f"not a number: {quote!r}")
    q = Decimal(1).scaleb(-decimals) if decimals > 0 else Decimal(1)
    return f"{d.quantize(q, rounding=ROUND_HALF_EVEN):.{decimals}f}"


def last_digit(quote: Any, decimals: int) -> int:
    """Last digit as Deriv settles it: the final character at full precision."""
    return int(format_quote(quote, decimals)[-1])


class DigitBuffer:
    """Rolling buffer of the last `size` ticks (quote, digit, epoch) for one symbol."""

    def __init__(self, decimals: int, size: int = 1000) -> None:
        self.decimals = decimals
        self.size = size
        self.quotes: Deque[float] = deque(maxlen=size)
        self.digits: Deque[int] = deque(maxlen=size)
        self.epochs: Deque[Optional[int]] = deque(maxlen=size)

    def push(self, quote: Any, epoch: Optional[int] = None) -> int:
        d = last_digit(quote, self.decimals)
        self.quotes.append(float(quote))
        self.digits.append(d)
        self.epochs.append(epoch)
        return d

    def extend(self, quotes: Iterable[Any], epochs: Optional[Iterable[Any]] = None) -> None:
        eps = list(epochs) if epochs is not None else None
        for i, q in enumerate(quotes):
            self.push(q, eps[i] if eps and i < len(eps) else None)

    def window(self, n: Optional[int] = None) -> List[int]:
        ds = list(self.digits)
        return ds if n is None else ds[-n:]

    def __len__(self) -> int:
        return len(self.digits)


# ══════════════════════════════════════════════════════════════════════════════
#  Randomness diagnostics
# ══════════════════════════════════════════════════════════════════════════════
def digit_counts(digits: Sequence[int]) -> List[int]:
    c = Counter(digits)
    return [c.get(d, 0) for d in DIGITS]


def chi_square_uniform(digits: Sequence[int]) -> Dict[str, Any]:
    """Pearson χ² goodness-of-fit vs uniform digits (df = 9), with exact p-value."""
    n = len(digits)
    counts = digit_counts(digits)
    if n == 0:
        return {"n": 0, "chi2": 0.0, "df": 9, "p_value": 1.0, "counts": counts}
    exp = n / 10.0
    chi2 = sum((c - exp) ** 2 / exp for c in counts)
    return {"n": n, "chi2": round(chi2, 4), "df": 9, "p_value": chi2_sf(chi2, 9),
            "counts": counts,
            # χ² is unreliable when expected counts are < 5 per digit
            "reliable": exp >= 5}


def shannon_entropy(digits: Sequence[int]) -> Dict[str, Any]:
    n = len(digits)
    if n == 0:
        return {"bits": 0.0, "normalized": 0.0, "max_bits": MAX_ENTROPY_BITS}
    h = -sum((c / n) * math.log2(c / n) for c in digit_counts(digits) if c)
    # Miller–Madow bias correction: plug-in entropy underestimates for small n.
    k = sum(1 for c in digit_counts(digits) if c)
    h_mm = h + (k - 1) / (2 * n * math.log(2))
    return {"bits": round(h, 4), "bits_bias_corrected": round(min(h_mm, MAX_ENTROPY_BITS), 4),
            "normalized": round(h / MAX_ENTROPY_BITS, 4), "max_bits": round(MAX_ENTROPY_BITS, 4)}


def markov_counts(digits: Sequence[int], order: int = 1) -> Dict[Tuple[int, ...], List[int]]:
    """Transition counts: state (last `order` digits) → counts of the next digit."""
    if order < 1:
        raise ValueError("order must be ≥ 1")
    out: Dict[Tuple[int, ...], List[int]] = {}
    ds = list(digits)
    for i in range(order, len(ds)):
        state = tuple(ds[i - order:i])
        out.setdefault(state, [0] * 10)[ds[i]] += 1
    return out


def markov_matrix(digits: Sequence[int], order: int = 1,
                  alpha: float = 1.0) -> Dict[Tuple[int, ...], List[float]]:
    """P(next | state) with Laplace smoothing `alpha` (pseudo-count per digit)."""
    return {s: [(c + alpha) / (sum(row) + 10 * alpha) for c in row]
            for s, row in markov_counts(digits, order).items()}


def markov_next(digits: Sequence[int], order: int = 1, alpha: float = 1.0) -> Dict[str, Any]:
    """
    Distribution of the next digit given the current last-`order` digits, plus how
    many times that state has been seen (the evidence behind it).
    """
    ds = list(digits)
    if len(ds) < order + 1:
        return {"state": None, "samples": 0, "probs": [0.1] * 10}
    state = tuple(ds[-order:])
    row = markov_counts(ds, order).get(state, [0] * 10)
    n = sum(row)
    probs = [(c + alpha) / (n + 10 * alpha) for c in row]
    chi = (sum((c - n / 10) ** 2 / (n / 10) for c in row) if n else 0.0)
    return {"state": list(state), "samples": n, "probs": [round(p, 4) for p in probs],
            "most_likely": int(np.argmax(probs)), "least_likely": int(np.argmin(probs)),
            "row_p_value": chi2_sf(chi, 9) if n >= 50 else None}


def markov_independence_test(digits: Sequence[int]) -> Dict[str, Any]:
    """χ² test that the next digit is independent of the previous one (df = 81)."""
    counts = markov_counts(digits, 1)
    table = np.array([counts.get((s,), [0] * 10) for s in DIGITS], dtype=float)
    n = table.sum()
    if n == 0:
        return {"n": 0, "chi2": 0.0, "df": 81, "p_value": 1.0}
    expected = np.outer(table.sum(1), table.sum(0)) / n
    mask = expected > 0
    chi2 = float((((table - expected) ** 2)[mask] / expected[mask]).sum())
    return {"n": int(n), "chi2": round(chi2, 3), "df": 81, "p_value": chi2_sf(chi2, 81),
            "reliable": n / 100 >= 5}


def runs_test(seq: Sequence[bool]) -> Dict[str, Any]:
    """
    Wald–Wolfowitz runs test on a binary sequence (e.g. even/odd).
    Too few runs → streaky (momentum); too many → alternating (mean reversion).
    """
    seq = [bool(x) for x in seq]
    n1 = sum(seq)
    n2 = len(seq) - n1
    n = n1 + n2
    if n1 == 0 or n2 == 0 or n < 3:
        return {"n": n, "runs": 1 if n else 0, "z": 0.0, "p_value": 1.0, "verdict": "insufficient"}
    runs = 1 + sum(1 for a, b in zip(seq, seq[1:]) if a != b)
    mu = 2.0 * n1 * n2 / n + 1.0
    var = 2.0 * n1 * n2 * (2.0 * n1 * n2 - n) / (n * n * (n - 1.0))
    z = (runs - mu) / math.sqrt(var) if var > 0 else 0.0
    p = math.erfc(abs(z) / math.sqrt(2.0))
    verdict = "random" if p >= 0.05 else ("streaky" if z < 0 else "alternating")
    return {"n": n, "n_true": n1, "n_false": n2, "runs": runs, "expected_runs": round(mu, 2),
            "z": round(z, 3), "p_value": p, "verdict": verdict}


def streak_info(seq: Sequence[bool]) -> Dict[str, Any]:
    """
    Current streak, plus the *empirical* chance that the next value repeats the
    previous one. Under independence this is ~0.5 regardless of streak length —
    the antidote to the gambler's fallacy.
    """
    seq = [bool(x) for x in seq]
    if not seq:
        return {"length": 0}
    last, length = seq[-1], 1
    for v in reversed(seq[:-1]):
        if v != last:
            break
        length += 1
    pairs = list(zip(seq, seq[1:]))
    same = sum(1 for a, b in pairs if a == b)
    # after streaks of at least this length, how often did it continue?
    cont = tot = 0
    run = 1
    for i in range(1, len(seq)):
        if run >= length:
            tot += 1
            cont += seq[i] == seq[i - 1]
        run = run + 1 if seq[i] == seq[i - 1] else 1
    return {"length": length, "value": last,
            "p_repeat_overall": round(same / len(pairs), 4) if pairs else None,
            "after_streaks_this_long": {"samples": tot,
                                        "p_continue": round(cont / tot, 4) if tot else None}}


# ══════════════════════════════════════════════════════════════════════════════
#  Digit contracts: probability & expected value
# ══════════════════════════════════════════════════════════════════════════════
DIGIT_CONTRACTS = ("DIGITMATCH", "DIGITDIFF", "DIGITOVER", "DIGITUNDER", "DIGITEVEN", "DIGITODD")


def _winning_digits(contract: str, barrier: Optional[int]) -> List[int]:
    c = contract.upper()
    b = int(barrier) if barrier is not None else None
    if c == "DIGITMATCH":
        return [b]
    if c == "DIGITDIFF":
        return [d for d in DIGITS if d != b]
    if c == "DIGITOVER":
        return [d for d in DIGITS if d > b]
    if c == "DIGITUNDER":
        return [d for d in DIGITS if d < b]
    if c == "DIGITEVEN":
        return [d for d in DIGITS if d % 2 == 0]
    if c == "DIGITODD":
        return [d for d in DIGITS if d % 2 == 1]
    raise ValueError(f"unknown digit contract {contract}")


def digit_win_probability(contract: str, barrier: Optional[int] = None,
                          probs: Optional[Sequence[float]] = None) -> float:
    """P(win) for a 1-digit-outcome contract given a digit distribution (uniform default)."""
    p = list(probs) if probs is not None else [0.1] * 10
    return float(sum(p[d] for d in _winning_digits(contract, barrier)))


def shrunk_probabilities(digits: Sequence[int], prior_strength: float = 200.0) -> List[float]:
    """
    Bayesian (Dirichlet) estimate of digit probabilities, shrunk toward uniform
    with `prior_strength` pseudo-ticks. With 50 ticks the estimate barely moves
    off 10%; it takes thousands of ticks of persistent skew to shift it.
    """
    counts = digit_counts(digits)
    n = sum(counts)
    return [(c + prior_strength / 10.0) / (n + prior_strength) for c in counts]


def digit_ev(contract: str, barrier: Optional[int], stake: float, payout: float,
             digits: Optional[Sequence[int]] = None,
             prior_strength: float = 200.0) -> Dict[str, Any]:
    """
    Expected value of a digit contract against Deriv's quoted payout.

    Returns the uniform-model EV (what the RNG design implies), the empirical
    shrunk EV, a z-score for the observed hit rate vs uniform, and the posterior
    standard deviation of the win probability (for uncertainty-aware Kelly).
    """
    q0 = digit_win_probability(contract, barrier)
    out: Dict[str, Any] = {
        "contract": contract.upper(), "barrier": barrier, "stake": stake, "payout": payout,
        "breakeven_prob": round(stake / payout, 5) if payout else None,
        "p_uniform": round(q0, 5),
        "ev_uniform": round(q0 * payout - stake, 4),
        "ev_uniform_pct": round((q0 * payout - stake) / stake, 5) if stake else None,
    }
    if digits:
        n = len(digits)
        win = set(_winning_digits(contract, barrier))
        hits = sum(1 for d in digits if d in win)
        q_obs = hits / n
        a = hits + prior_strength * q0
        b = n - hits + prior_strength * (1 - q0)
        q_post = a / (a + b)
        q_sd = math.sqrt(q_post * (1 - q_post) / (a + b + 1))
        z = (q_obs - q0) / math.sqrt(q0 * (1 - q0) / n) if 0 < q0 < 1 else 0.0
        out.update({
            "n": n, "hit_rate_observed": round(q_obs, 5), "z_vs_uniform": round(z, 3),
            "p_value_vs_uniform": math.erfc(abs(z) / math.sqrt(2)),
            "p_estimate": round(q_post, 5), "p_estimate_sd": round(q_sd, 5),
            "ev_estimate": round(q_post * payout - stake, 4),
            "ev_estimate_pct": round((q_post * payout - stake) / stake, 5) if stake else None,
        })
    out["positive_edge"] = (out.get("ev_estimate", out["ev_uniform"]) > 0)
    return out


def digit_report(digits: Sequence[int], windows: Sequence[int] = (50, 200, 1000),
                 alpha: float = 0.05) -> Dict[str, Any]:
    """
    Multi-window randomness report. Counts every hypothesis test it runs and
    applies a Bonferroni correction so the War Room can't cherry-pick noise.
    """
    ds = list(digits)
    report: Dict[str, Any] = {"total_ticks": len(ds), "windows": {}}
    p_values: List[float] = []
    for w in windows:
        seg = ds[-w:]
        if len(seg) < 20:
            continue
        chi = chi_square_uniform(seg)
        ent = shannon_entropy(seg)
        parity = runs_test([d % 2 == 0 for d in seg])
        hilo = runs_test([d >= 5 for d in seg])
        counts = chi["counts"]
        n = len(seg)
        hot = max(DIGITS, key=lambda d: counts[d])
        cold = min(DIGITS, key=lambda d: counts[d])
        report["windows"][str(w)] = {
            "n": n, "chi2": chi["chi2"], "chi2_p": chi["p_value"], "chi2_reliable": chi["reliable"],
            "entropy_bits": ent["bits"], "entropy_bits_corrected": ent["bits_bias_corrected"],
            "frequency": [round(c / n, 4) for c in counts],
            "hot_digit": {"digit": hot, "pct": round(counts[hot] / n, 4)},
            "cold_digit": {"digit": cold, "pct": round(counts[cold] / n, 4)},
            "even_pct": round(sum(counts[d] for d in DIGITS if d % 2 == 0) / n, 4),
            "over4_pct": round(sum(counts[d] for d in DIGITS if d >= 5) / n, 4),
            "parity_runs": parity, "high_low_runs": hilo,
        }
        p_values += [chi["p_value"], parity["p_value"], hilo["p_value"]]
    if len(ds) >= 100:
        mk = markov_independence_test(ds)
        report["markov_independence"] = mk
        p_values.append(mk["p_value"])
        report["markov_next"] = {f"order_{k}": markov_next(ds, k) for k in (1, 2, 3)}
    report["parity_streak"] = streak_info([d % 2 == 0 for d in ds])
    report["high_low_streak"] = streak_info([d >= 5 for d in ds])
    m = max(1, len(p_values))
    corrected = alpha / m
    report["tests_run"] = m
    report["significance_level_corrected"] = corrected
    report["min_p_value"] = min(p_values) if p_values else 1.0
    report["any_significant"] = bool(p_values) and min(p_values) < corrected
    report["verdict"] = ("non-random pattern detected (survives multiple-testing correction)"
                         if report["any_significant"] else
                         "consistent with a fair uniform RNG — no statistical edge")
    return report


# ══════════════════════════════════════════════════════════════════════════════
#  Options: volatility & time conventions for Deriv synthetics
# ══════════════════════════════════════════════════════════════════════════════
SECONDS_PER_YEAR = 365.0 * 24 * 3600
_SYN_RE = re.compile(r"^(?:R_|1HZ)(\d+)V?$", re.I)


def synthetic_sigma(symbol: str) -> Optional[float]:
    """Volatility Indices have a constant design volatility: R_75 → 0.75 (annual)."""
    m = _SYN_RE.match(symbol or "")
    return int(m.group(1)) / 100.0 if m else None


# Measured tick intervals (seconds) per symbol, set by the market sweep from
# real tick timestamps — real-market symbols don't tick on a fixed clock.
TICK_SECONDS: Dict[str, float] = {}
MAX_MC_TICKS = 200          # beyond this, barrier odds use the analytic correction


def seconds_per_tick(symbol: str) -> float:
    if symbol in TICK_SECONDS:
        return TICK_SECONDS[symbol]
    return 1.0 if (symbol or "").upper().startswith("1HZ") else 2.0


def duration_to_years(duration: float, unit: str, symbol: str = "") -> float:
    secs = {"t": seconds_per_tick(symbol), "s": 1, "m": 60, "h": 3600, "d": 86400}[unit.lower()]
    return duration * secs / SECONDS_PER_YEAR


def realized_sigma(prices: Sequence[float], seconds_per_obs: float) -> Optional[float]:
    """Annualised volatility from a price series sampled every `seconds_per_obs`."""
    p = np.asarray(prices, dtype=float)
    if p.size < 10 or np.any(p <= 0):
        return None
    r = np.diff(np.log(p))
    return float(r.std(ddof=1) * math.sqrt(SECONDS_PER_YEAR / seconds_per_obs))


# ══════════════════════════════════════════════════════════════════════════════
#  Options: closed-form probabilities (lognormal / GBM, risk-neutral drift ≈ 0)
# ══════════════════════════════════════════════════════════════════════════════
def _nu(sigma: float, mu: float) -> float:
    return mu - 0.5 * sigma * sigma            # drift of log-price


def digital_probability(S: float, K: float, sigma: float, T: float,
                        above: bool = True, mu: float = 0.0) -> float:
    """P(S_T > K) (above) or P(S_T < K)."""
    if T <= 0 or sigma <= 0:
        return float((S > K) if above else (S < K))
    d = (math.log(S / K) + _nu(sigma, mu) * T) / (sigma * math.sqrt(T))
    return norm_cdf(d) if above else norm_cdf(-d)


def rise_fall_probability(sigma: float, T: float, rise: bool = True, mu: float = 0.0) -> float:
    """Rise/Fall: exit vs entry spot (strict). Slightly below 0.5 from the −σ²/2 drift."""
    return digital_probability(1.0, 1.0, sigma, T, above=rise, mu=mu)


def touch_probability(S: float, H: float, sigma: float, T: float, mu: float = 0.0) -> float:
    """
    One-Touch probability: P(the price path hits barrier H before T) — exact
    first-passage result for Brownian motion with drift in log-price.
    """
    if H == S:
        return 1.0
    if T <= 0 or sigma <= 0:
        return 0.0
    nu, s = _nu(sigma, mu), sigma * math.sqrt(T)
    if H > S:
        b = math.log(H / S)
        return min(1.0, norm_cdf((nu * T - b) / s)
                   + math.exp(2 * nu * b / sigma ** 2) * norm_cdf((-nu * T - b) / s))
    b = math.log(S / H)
    return min(1.0, norm_cdf((-nu * T - b) / s)
               + math.exp(-2 * nu * b / sigma ** 2) * norm_cdf((nu * T - b) / s))


def range_stay_probability(S: float, low: float, high: float, sigma: float, T: float,
                           terms: int = 60) -> float:
    """
    Stays Between (RANGE): P(low < S_t < high for all t ≤ T). Exact method-of-
    images series for driftless log-price (drift is negligible over Deriv's
    minutes-scale durations).
    """
    if not low < S < high:
        return 0.0
    if T <= 0 or sigma <= 0:
        return 1.0
    W = math.log(high / low)
    y = math.log(S / low)
    s = sigma * math.sqrt(T)
    total = 0.0
    for n in range(-terms, terms + 1):
        total += (norm_cdf((W - y + 2 * n * W) / s) - norm_cdf((-y + 2 * n * W) / s)
                  - norm_cdf((W + y + 2 * n * W) / s) + norm_cdf((y + 2 * n * W) / s))
    return max(0.0, min(1.0, total))


def expiry_range_probability(S: float, low: float, high: float, sigma: float, T: float,
                             mu: float = 0.0) -> float:
    """Ends Between (EXPIRYRANGE): P(low < S_T < high). EXPIRYMISS = 1 − this."""
    return max(0.0, digital_probability(S, low, sigma, T, True, mu)
               - digital_probability(S, high, sigma, T, True, mu))


def bs_vanilla(S: float, K: float, sigma: float, T: float, call: bool = True) -> Dict[str, float]:
    """Black–Scholes (r = 0) price and Greeks per unit of underlying. Theta per day."""
    if T <= 0 or sigma <= 0:
        intrinsic = max(0.0, S - K) if call else max(0.0, K - S)
        return {"price": intrinsic, "delta": float((S > K) if call else -(S < K)),
                "gamma": 0.0, "vega": 0.0, "theta_per_day": 0.0}
    sq = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + 0.5 * sigma * sigma * T) / sq
    d2 = d1 - sq
    if call:
        price, delta = S * norm_cdf(d1) - K * norm_cdf(d2), norm_cdf(d1)
    else:
        price, delta = K * norm_cdf(-d2) - S * norm_cdf(-d1), norm_cdf(d1) - 1.0
    gamma = norm_pdf(d1) / (S * sq)
    vega = S * norm_pdf(d1) * math.sqrt(T)
    theta = -S * norm_pdf(d1) * sigma / (2 * math.sqrt(T))
    return {"price": price, "delta": delta, "gamma": gamma, "vega_per_1pct": vega / 100,
            "theta_per_day": theta / 365.0, "d1": d1, "d2": d2}


def turbo_knockout_probability(S: float, barrier: float, sigma: float, T: float,
                               atr: Optional[float] = None) -> Dict[str, Any]:
    """Chance a Turbo's knock-out barrier is touched before expiry, and distance in ATRs."""
    p = touch_probability(S, barrier, sigma, T)
    return {"knockout_prob": round(p, 5), "survival_prob": round(1 - p, 5),
            "distance": abs(S - barrier),
            "distance_atr": round(abs(S - barrier) / atr, 3) if atr else None}


# ══════════════════════════════════════════════════════════════════════════════
#  Monte Carlo for path-dependent / tick contracts
# ══════════════════════════════════════════════════════════════════════════════
def simulate_paths(S: float, sigma: float, n_steps: int, dt_years: float,
                   n_paths: int = 20_000, mu: float = 0.0,
                   seed: Optional[int] = None) -> np.ndarray:
    """GBM paths, shape (n_paths, n_steps + 1), column 0 = entry spot."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_paths, n_steps))
    inc = _nu(sigma, mu) * dt_years + sigma * math.sqrt(dt_years) * z
    logp = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(inc, axis=1)], axis=1)
    return S * np.exp(logp)


def discrete_barrier_probabilities(S: float, sigma: float, n_ticks: int, symbol: str = "",
                                   upper: Optional[float] = None, lower: Optional[float] = None,
                                   n_paths: int = 8000, seed: Optional[int] = 11) -> Dict[str, float]:
    """
    Barrier probabilities when the barrier is checked ONLY on each tick, as Deriv
    does. The continuous-monitoring formulas (touch_probability,
    range_stay_probability) overstate touches badly over a few ticks — e.g. a
    1σ One-Touch over 5 ticks is ~0.32 continuous but far less on 5 discrete
    ticks — which would show a fake "edge". Returns
    {touch_upper, touch_lower, touch_any, stay_inside} (inside = strictly between).
    """
    n_ticks = max(1, int(n_ticks))
    dt = seconds_per_tick(symbol) / SECONDS_PER_YEAR
    if n_ticks > MAX_MC_TICKS:
        # Many ticks: the Broadie–Glasserman continuity correction (shift the
        # barrier outward by 0.5826·σ·√Δt) is accurate and needs no memory —
        # a 3000-path × 3600-tick simulation would need ~300 MB.
        T = n_ticks * dt
        shift = math.exp(0.5826 * sigma * math.sqrt(dt))
        up_eff = upper * shift if upper is not None else None
        lo_eff = lower / shift if lower is not None else None
        tu = touch_probability(S, up_eff, sigma, T) if up_eff is not None else 0.0
        tl = touch_probability(S, lo_eff, sigma, T) if lo_eff is not None else 0.0
        stay = (range_stay_probability(S, lo_eff, up_eff, sigma, T)
                if up_eff is not None and lo_eff is not None else 1.0 - tu - tl)
        stay = min(1.0, max(0.0, stay))
        return {"touch_upper": tu, "touch_lower": tl, "touch_any": 1.0 - stay,
                "stay_inside": stay, "n_ticks": n_ticks, "n_paths": 0, "method": "bg-corrected"}
    P = simulate_paths(S, sigma, n_ticks, dt, n_paths, seed=seed)[:, 1:]
    up = (P >= upper).any(axis=1) if upper is not None else np.zeros(len(P), bool)
    dn = (P <= lower).any(axis=1) if lower is not None else np.zeros(len(P), bool)
    anyt = up | dn
    return {"touch_upper": float(up.mean()), "touch_lower": float(dn.mean()),
            "touch_any": float(anyt.mean()), "stay_inside": float(1.0 - anyt.mean()),
            "n_ticks": n_ticks, "n_paths": n_paths}


def mc_contract_probability(contract: str, S: float, sigma: float, ticks: int,
                            symbol: str = "", selected_tick: Optional[int] = None,
                            n_paths: int = 20_000, seed: Optional[int] = 7) -> Dict[str, Any]:
    """
    Win probability (± Monte-Carlo standard error) for tick-based exotics:
      ASIANU/ASIAND   exit tick above/below the average of all ticks
      RESETCALL/PUT   rise/fall, barrier resets to the midpoint spot if that helps
      RUNHIGH/RUNLOW  every tick strictly higher/lower than the previous (Only Ups/Downs)
      TICKHIGH/LOW    `selected_tick` (1-based) is the highest/lowest of the window
      CALL/PUT        plain rise/fall over `ticks`
    """
    dt = seconds_per_tick(symbol) / SECONDS_PER_YEAR
    P = simulate_paths(S, sigma, ticks, dt, n_paths, seed=seed)
    c = contract.upper()
    entry, exit_ = P[:, 0], P[:, -1]
    if c in ("CALL", "PUT"):
        win = exit_ > entry if c == "CALL" else exit_ < entry
    elif c in ("ASIANU", "ASIAND"):
        avg = P[:, 1:].mean(axis=1)
        win = exit_ > avg if c == "ASIANU" else exit_ < avg
    elif c in ("RESETCALL", "RESETPUT"):
        mid = P[:, max(1, ticks // 2)]
        if c == "RESETCALL":
            win = exit_ > np.minimum(entry, mid)
        else:
            win = exit_ < np.maximum(entry, mid)
    elif c in ("RUNHIGH", "RUNLOW"):
        d = np.diff(P, axis=1)
        win = np.all(d > 0, axis=1) if c == "RUNHIGH" else np.all(d < 0, axis=1)
    elif c in ("TICKHIGH", "TICKLOW"):
        k = int(selected_tick or 1)
        window = P[:, 1:]
        target = window[:, k - 1]
        win = target >= window.max(axis=1) if c == "TICKHIGH" else target <= window.min(axis=1)
    else:
        raise ValueError(f"no Monte Carlo model for {contract}")
    p = float(win.mean())
    return {"contract": c, "prob": round(p, 5),
            "std_error": round(math.sqrt(p * (1 - p) / n_paths), 5), "paths": n_paths}


# ══════════════════════════════════════════════════════════════════════════════
#  EV & position sizing for asymmetric payouts
# ══════════════════════════════════════════════════════════════════════════════
def option_ev(win_prob: float, stake: float, payout: float) -> Dict[str, float]:
    ev = win_prob * payout - stake
    return {"ev": round(ev, 4), "ev_pct": round(ev / stake, 5) if stake else 0.0,
            "breakeven_prob": round(stake / payout, 5) if payout else 1.0,
            "fair_payout": round(stake / win_prob, 4) if win_prob > 0 else float("inf")}


def kelly_fraction(p: float, stake: float, payout: float) -> float:
    """Kelly f* = (b·p − q) / b with b = net odds (payout/stake − 1); 0 if no edge."""
    b = payout / stake - 1.0 if stake > 0 else 0.0
    if b <= 0:
        return 0.0
    return max(0.0, (b * p - (1.0 - p)) / b)


def kelly_with_uncertainty(p: float, p_sd: float, stake: float, payout: float,
                           z: float = 1.0, cap: float = 0.25) -> Dict[str, float]:
    """
    Kelly on a *pessimistic* probability (p − z·sd), then capped. With a 9:1
    payout (DIGITMATCH) a tiny overestimate of p produces a large bet, so the
    uncertainty haircut matters most exactly where payouts are most asymmetric.
    """
    p_adj = max(0.0, p - z * p_sd)
    f_raw = kelly_fraction(p, stake, payout)
    f_adj = kelly_fraction(p_adj, stake, payout)
    return {"p": p, "p_pessimistic": round(p_adj, 5), "kelly_raw": round(f_raw, 5),
            "kelly_adjusted": round(f_adj, 5), "fraction": round(min(cap, f_adj), 5)}
