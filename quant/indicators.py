"""
quant.indicators
────────────────
Deterministic technical / statistical math for the swarm.  **No LLM calls** —
these are the ground-truth numbers the analytical agents reason *over*, so they
must be fast, vectorised and correct.

Everything is built on numpy/pandas.  Functions that need a price history accept
either a pandas Series/DataFrame or the raw payloads the Deriv client returns,
via the `candles_to_frame` / `ticks_to_series` adapters.

Scalar "snapshot" helpers (`*_last`, `summarize`) return plain Python floats/dicts
that are cheap to drop into an LLM prompt.

Conventions
───────────
* A "frame" is a DataFrame indexed by epoch with columns: open, high, low, close.
* All indicator functions return `float('nan')` (or dicts of nan) when there is
  not enough data, never an exception — agents degrade gracefully.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

Number = Union[int, float]
PriceInput = Union[pd.Series, Sequence[Number]]


# ══════════════════════════════════════════════════════════════════════════════
#  Adapters: Deriv payloads → pandas
# ══════════════════════════════════════════════════════════════════════════════
def candles_to_frame(candles: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Convert Deriv `candles` (list of {epoch, open, high, low, close}) to a frame.
    Robust to string numbers (Deriv sends OHLC as strings).
    """
    if not candles:
        return pd.DataFrame(columns=["open", "high", "low", "close"])
    rows = []
    for c in candles:
        try:
            rows.append({
                "epoch": int(c["epoch"]),
                "open": float(c["open"]),
                "high": float(c["high"]),
                "low": float(c["low"]),
                "close": float(c["close"]),
            })
        except (KeyError, TypeError, ValueError):
            continue
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close"])
    frame = pd.DataFrame(rows).set_index("epoch").sort_index()
    return frame


def ticks_to_series(history: Dict[str, Any]) -> pd.Series:
    """Convert Deriv ticks_history `history` ({prices:[], times:[]}) to a Series."""
    prices = history.get("prices") or []
    times = history.get("times") or list(range(len(prices)))
    try:
        s = pd.Series([float(p) for p in prices],
                      index=[int(t) for t in times], name="price")
    except (TypeError, ValueError):
        return pd.Series(dtype=float, name="price")
    return s.sort_index()


def _as_series(data: PriceInput) -> pd.Series:
    if isinstance(data, pd.Series):
        return data.astype(float)
    return pd.Series([float(x) for x in data], dtype=float)


def _last(x: Union[pd.Series, float]) -> float:
    if isinstance(x, pd.Series):
        return float(x.iloc[-1]) if len(x) and not pd.isna(x.iloc[-1]) else float("nan")
    return float(x)


# ══════════════════════════════════════════════════════════════════════════════
#  Momentum / oscillators
# ══════════════════════════════════════════════════════════════════════════════
def rsi(close: PriceInput, period: int = 14) -> pd.Series:
    """Wilder's RSI (0–100)."""
    s = _as_series(close)
    if len(s) < period + 1:
        return pd.Series([float("nan")] * len(s), index=s.index)
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    # Wilder smoothing (EMA with alpha = 1/period)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    out = out.where(avg_loss != 0.0, 100.0)   # all-gains → RSI 100
    return out


def macd(close: PriceInput, fast: int = 12, slow: int = 26,
         signal: int = 9) -> Dict[str, pd.Series]:
    """Returns {'macd', 'signal', 'hist'} series."""
    s = _as_series(close)
    ema_fast = s.ewm(span=fast, adjust=False).mean()
    ema_slow = s.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return {"macd": macd_line, "signal": signal_line, "hist": macd_line - signal_line}


def stochastic(high: PriceInput, low: PriceInput, close: PriceInput,
               k_period: int = 14, d_period: int = 3) -> Dict[str, pd.Series]:
    h, l, c = _as_series(high), _as_series(low), _as_series(close)
    lowest = l.rolling(k_period).min()
    highest = h.rolling(k_period).max()
    k = 100.0 * (c - lowest) / (highest - lowest).replace(0.0, np.nan)
    d = k.rolling(d_period).mean()
    return {"k": k, "d": d}


# ══════════════════════════════════════════════════════════════════════════════
#  Volatility
# ══════════════════════════════════════════════════════════════════════════════
def bollinger(close: PriceInput, period: int = 20,
              num_std: float = 2.0) -> Dict[str, pd.Series]:
    """Bollinger Bands + %B + bandwidth."""
    s = _as_series(close)
    mid = s.rolling(period).mean()
    sd = s.rolling(period).std(ddof=0)
    upper = mid + num_std * sd
    lower = mid - num_std * sd
    width = (upper - lower)
    pct_b = (s - lower) / width.replace(0.0, np.nan)
    bandwidth = width / mid.replace(0.0, np.nan)
    return {"upper": upper, "mid": mid, "lower": lower,
            "pct_b": pct_b, "bandwidth": bandwidth}


def atr(high: PriceInput, low: PriceInput, close: PriceInput,
        period: int = 14) -> pd.Series:
    """Average True Range (Wilder)."""
    h, l, c = _as_series(high), _as_series(low), _as_series(close)
    prev_close = c.shift(1)
    tr = pd.concat([
        (h - l),
        (h - prev_close).abs(),
        (l - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


# ══════════════════════════════════════════════════════════════════════════════
#  Trend / cloud
# ══════════════════════════════════════════════════════════════════════════════
def ichimoku(high: PriceInput, low: PriceInput, close: PriceInput,
             tenkan: int = 9, kijun: int = 26, senkou_b: int = 52
             ) -> Dict[str, pd.Series]:
    """
    Ichimoku Cloud components (current, un-shifted for easy snapshotting):
    tenkan, kijun, senkou_a, senkou_b, chikou.
    """
    h, l, c = _as_series(high), _as_series(low), _as_series(close)

    def _conv(period: int) -> pd.Series:
        return (h.rolling(period).max() + l.rolling(period).min()) / 2.0

    tenkan_s = _conv(tenkan)
    kijun_s = _conv(kijun)
    senkou_a = ((tenkan_s + kijun_s) / 2.0)
    senkou_b_s = _conv(senkou_b)
    chikou = c.shift(-kijun)
    return {"tenkan": tenkan_s, "kijun": kijun_s,
            "senkou_a": senkou_a, "senkou_b": senkou_b_s, "chikou": chikou}


def ema(close: PriceInput, period: int) -> pd.Series:
    return _as_series(close).ewm(span=period, adjust=False).mean()


def sma(close: PriceInput, period: int) -> pd.Series:
    return _as_series(close).rolling(period).mean()


# ══════════════════════════════════════════════════════════════════════════════
#  Statistics / mean reversion
# ══════════════════════════════════════════════════════════════════════════════
def zscore(series: PriceInput, period: int = 20) -> pd.Series:
    """Rolling z-score: (x - mean) / std."""
    s = _as_series(series)
    mean = s.rolling(period).mean()
    sd = s.rolling(period).std(ddof=0)
    return (s - mean) / sd.replace(0.0, np.nan)


def rolling_std(series: PriceInput, period: int = 20) -> pd.Series:
    return _as_series(series).rolling(period).std(ddof=0)


def returns(series: PriceInput) -> pd.Series:
    return _as_series(series).pct_change()


def realized_volatility(series: PriceInput, period: int = 20) -> float:
    """Std of log returns over the window (per-step, not annualised)."""
    s = _as_series(series)
    if len(s) < period + 1:
        return float("nan")
    log_ret = np.log(s / s.shift(1)).dropna()
    if len(log_ret) < period:
        return float("nan")
    return float(log_ret.tail(period).std(ddof=0))


# ══════════════════════════════════════════════════════════════════════════════
#  Tick micro-structure  (Agent 8)
# ══════════════════════════════════════════════════════════════════════════════
def tick_velocity(prices: PriceInput, window: int = 20) -> Dict[str, float]:
    """
    Raw tick-by-tick momentum metrics over the last `window` ticks:
      * velocity    — mean signed price change per tick
      * acceleration— change in velocity (2nd difference mean)
      * up_ratio    — fraction of up-ticks
      * net_move    — total move across the window
      * abs_move    — total absolute movement (choppiness)
    """
    s = _as_series(prices)
    if len(s) < 3:
        return {k: float("nan") for k in
                ("velocity", "acceleration", "up_ratio", "net_move", "abs_move")}
    tail = s.tail(window + 1)
    diffs = tail.diff().dropna()
    if diffs.empty:
        return {k: float("nan") for k in
                ("velocity", "acceleration", "up_ratio", "net_move", "abs_move")}
    accel = diffs.diff().dropna()
    up = (diffs > 0).sum()
    total = len(diffs)
    return {
        "velocity": float(diffs.mean()),
        "acceleration": float(accel.mean()) if len(accel) else 0.0,
        "up_ratio": float(up / total) if total else float("nan"),
        "net_move": float(tail.iloc[-1] - tail.iloc[0]),
        "abs_move": float(diffs.abs().sum()),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Digit statistics  (Agent 12 — Matches/Differs, Even/Odd, Over/Under)
# ══════════════════════════════════════════════════════════════════════════════
def last_digit(quote: Number, pip_decimals: int) -> int:
    """
    The trailing digit of a Deriv quote at the symbol's price precision.
    e.g. quote=1234.56, pip_decimals=2 → 6 ;  quote=9871.4, pip=3 → 0 (…1.400).
    """
    scaled = round(float(quote) * (10 ** pip_decimals))
    return int(abs(scaled) % 10)


def digit_stats(quotes: Sequence[Number], pip_decimals: int,
                over_under_barrier: int = 5) -> Dict[str, Any]:
    """
    Frequency distribution of last digits (0–9) over recent quotes, plus the
    aggregate stats the Digits agent needs.
    """
    if not quotes:
        return {"count": 0}
    digits = [last_digit(q, pip_decimals) for q in quotes]
    n = len(digits)
    counts = {d: 0 for d in range(10)}
    for d in digits:
        counts[d] += 1
    freq = {d: counts[d] / n for d in range(10)}
    even = sum(counts[d] for d in range(10) if d % 2 == 0)
    over = sum(counts[d] for d in range(10) if d > over_under_barrier)
    most = max(counts, key=lambda d: counts[d])
    least = min(counts, key=lambda d: counts[d])
    # Chi-square vs uniform (10% each) — high value ⇒ non-random skew worth noting.
    expected = n / 10.0
    chi_sq = sum((counts[d] - expected) ** 2 / expected for d in range(10)) if expected else float("nan")
    return {
        "count": n,
        "frequency": freq,
        "counts": counts,
        "even_pct": even / n,
        "odd_pct": (n - even) / n,
        "over_pct": over / n,            # digit > barrier
        "under_pct": (n - over) / n,     # digit <= barrier (incl. barrier)
        "over_under_barrier": over_under_barrier,
        "most_common": {"digit": most, "pct": counts[most] / n},
        "least_common": {"digit": least, "pct": counts[least] / n},
        "chi_square": chi_sq,
        "last_digit": digits[-1],
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Correlation  (Agent 17)
# ══════════════════════════════════════════════════════════════════════════════
def correlation(a: PriceInput, b: PriceInput, period: Optional[int] = None) -> float:
    """Pearson correlation of returns between two aligned price series."""
    sa, sb = _as_series(a), _as_series(b)
    n = min(len(sa), len(sb))
    if n < 3:
        return float("nan")
    sa, sb = sa.tail(n).reset_index(drop=True), sb.tail(n).reset_index(drop=True)
    ra, rb = sa.pct_change().dropna(), sb.pct_change().dropna()
    m = min(len(ra), len(rb))
    if period:
        m = min(m, period)
    if m < 2:
        return float("nan")
    ra, rb = ra.tail(m), rb.tail(m)
    if ra.std(ddof=0) == 0 or rb.std(ddof=0) == 0:
        return float("nan")
    return float(np.corrcoef(ra.values, rb.values)[0, 1])


# ══════════════════════════════════════════════════════════════════════════════
#  Snapshot for LLM prompts
# ══════════════════════════════════════════════════════════════════════════════
def _f(x: float, nd: int = 5) -> Optional[float]:
    """Round for prompt compactness; None if nan (so JSON stays clean)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(float(x), nd)


def summarize(frame: pd.DataFrame, *, rsi_period: int = 14,
              bb_period: int = 20) -> Dict[str, Any]:
    """
    Compact scalar snapshot of all core indicators for one OHLC frame — the block
    the Quantitative Indicator agent (Agent 7) feeds to its LLM.
    """
    if frame is None or frame.empty or "close" not in frame:
        return {"available": False, "bars": 0}

    close, high, low = frame["close"], frame["high"], frame["low"]
    bars = len(frame)
    macd_d = macd(close)
    bb = bollinger(close, bb_period)
    ich = ichimoku(high, low, close)
    price = _last(close)

    senkou_a, senkou_b = _last(ich["senkou_a"]), _last(ich["senkou_b"])
    cloud_pos = None
    if senkou_a is not None and senkou_b is not None and price is not None:
        top, bot = max(senkou_a, senkou_b), min(senkou_a, senkou_b)
        cloud_pos = "above" if price > top else "below" if price < bot else "inside"

    return {
        "available": True,
        "bars": bars,
        "price": _f(price),
        "rsi": _f(_last(rsi(close, rsi_period)), 2),
        "macd": _f(_last(macd_d["macd"])),
        "macd_signal": _f(_last(macd_d["signal"])),
        "macd_hist": _f(_last(macd_d["hist"])),
        "bb_upper": _f(_last(bb["upper"])),
        "bb_mid": _f(_last(bb["mid"])),
        "bb_lower": _f(_last(bb["lower"])),
        "bb_pct_b": _f(_last(bb["pct_b"]), 3),
        "bb_bandwidth": _f(_last(bb["bandwidth"]), 4),
        "atr": _f(_last(atr(high, low, close))),
        "zscore20": _f(_last(zscore(close, 20)), 3),
        "ema20": _f(_last(ema(close, 20))),
        "ema50": _f(_last(ema(close, 50))),
        "ichimoku_tenkan": _f(_last(ich["tenkan"])),
        "ichimoku_kijun": _f(_last(ich["kijun"])),
        "cloud_position": cloud_pos,
        "realized_vol20": _f(realized_volatility(close, 20), 6),
    }


if __name__ == "__main__":
    # Self-test on a synthetic random-walk series.
    rng = np.random.default_rng(42)
    steps = np.cumsum(rng.normal(0, 1, 300)) + 1000
    df = pd.DataFrame({
        "open": steps, "high": steps + rng.random(300),
        "low": steps - rng.random(300), "close": steps + rng.normal(0, 0.3, 300),
    }, index=range(300))
    import json
    print("summarize():")
    print(json.dumps(summarize(df), indent=2))
    quotes = [round(1000 + rng.normal(0, 2), 2) for _ in range(500)]
    ds = digit_stats(quotes, pip_decimals=2)
    print(f"\ndigit_stats: even={ds['even_pct']:.3f} over5={ds['over_pct']:.3f} "
          f"most_common={ds['most_common']} chi2={ds['chi_square']:.2f}")
    print("tick_velocity:", {k: round(v, 4) for k, v in tick_velocity(quotes).items()})
