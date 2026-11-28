"""
tests.test_math_offline — verifies quant.digits_and_options_math against
textbook reference values and independent Monte Carlo simulation.

Run:  python -m tests.test_math_offline
"""
from __future__ import annotations

import math

import numpy as np

from quant import digits_and_options_math as m


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    assert cond, f"{name}: {detail}"


def close(a, b, tol):
    return abs(a - b) <= tol


def run():
    print("== pip-aware last digit ==")
    check("1250.40 @2dp → 0 (trailing zero kept)", m.last_digit(1250.40, 2) == 0)
    check("1250.4 float @2dp → 0", m.last_digit(1250.4, 2) == 0)
    check("'43687.8972' @4dp → 2", m.last_digit("43687.8972", 4) == 2)
    check("float noise 0.1+0.2 @2dp → 0", m.last_digit(0.1 + 0.2, 2) == 0)
    check("1250.3999999999 @2dp → 0 (rounds to 1250.40)", m.last_digit(1250.3999999999, 2) == 0)
    check("pip 0.01 → 2 decimals", m.decimals_from_pip(0.01) == 2)
    check("pip 0.0001 → 4 decimals", m.decimals_from_pip(0.0001) == 4)
    check("pip given as count 3 → 3", m.decimals_from_pip(3) == 3)
    buf = m.DigitBuffer(decimals=2, size=1000)
    buf.extend([1000 + i * 0.01 for i in range(1500)])
    check("ring buffer keeps last 1000", len(buf) == 1000 and buf.window(3) == [7, 8, 9])

    print("\n== χ² p-values vs published critical values ==")
    check("χ²(9) = 16.919 → p ≈ 0.05", close(m.chi2_sf(16.919, 9), 0.05, 1e-4), f"{m.chi2_sf(16.919, 9):.5f}")
    check("χ²(9) = 21.666 → p ≈ 0.01", close(m.chi2_sf(21.666, 9), 0.01, 1e-4), f"{m.chi2_sf(21.666, 9):.5f}")
    check("χ²(81) = 103.010 → p ≈ 0.05", close(m.chi2_sf(103.010, 81), 0.05, 1e-3), f"{m.chi2_sf(103.010, 81):.5f}")
    check("χ²(1) = 3.841 → p ≈ 0.05", close(m.chi2_sf(3.841, 1), 0.05, 1e-4))

    print("\n== entropy, runs test, Markov ==")
    uni = list(range(10)) * 100
    check("uniform digits → entropy 3.3219 bits", close(m.shannon_entropy(uni)["bits"], 3.3219, 1e-3))
    check("constant digit → entropy 0", m.shannon_entropy([7] * 50)["bits"] == 0)
    check("alternating parity → 'alternating'",
          m.runs_test([i % 2 == 0 for i in range(100)])["verdict"] == "alternating")
    check("long blocks → 'streaky'",
          m.runs_test(([True] * 25 + [False] * 25) * 2)["verdict"] == "streaky")
    det = [(i * 3) % 10 for i in range(600)]           # perfectly predictable sequence
    nxt = m.markov_next(det, 1)
    check("Markov order-1 learns a deterministic sequence",
          nxt["most_likely"] == (det[-1] + 3) % 10 and nxt["probs"][nxt["most_likely"]] > 0.8,
          f"state {nxt['state']} → {nxt['most_likely']}")
    check("Markov independence test rejects a deterministic sequence",
          m.markov_independence_test(det)["p_value"] < 1e-6)

    print("\n== fair RNG vs biased stream (with multiple-testing correction) ==")
    rng = np.random.default_rng(1)
    fair_flags = 0
    for seed in range(30):
        r = np.random.default_rng(seed).integers(0, 10, 1000).tolist()
        fair_flags += m.digit_report(r)["any_significant"]
    check("fair RNG rarely flagged (≤ 2 of 30 streams)", fair_flags <= 2, f"{fair_flags}/30 flagged")
    biased = rng.choice(10, 1000, p=[0.08] * 7 + [0.30, 0.07, 0.07]).tolist()
    rep = m.digit_report(biased)
    check("real bias detected", rep["any_significant"], rep["verdict"])

    print("\n== digit EV (honest maths) ==")
    ev = m.digit_ev("DIGITMATCH", 7, stake=1.0, payout=9.5)
    check("DIGITMATCH at 9.5x on a fair RNG is negative EV", ev["ev_uniform"] < 0, f"{ev['ev_uniform_pct']:+.1%}")
    ev = m.digit_ev("DIGITDIFF", 7, 1.0, 1.06)
    check("DIGITDIFF at 1.06x on a fair RNG is negative EV", ev["ev_uniform"] < 0, f"{ev['ev_uniform_pct']:+.2%}")
    lucky = [7] * 12 + list(range(10)) * 4                 # 52 ticks with a hot 7
    ev = m.digit_ev("DIGITMATCH", 7, 1.0, 9.5, digits=lucky)
    check("a hot 50-tick streak barely moves the shrunk estimate",
          ev["p_estimate"] < 0.15 and ev["hit_rate_observed"] > 0.3,
          f"observed {ev['hit_rate_observed']:.0%} → estimate {ev['p_estimate']:.1%}")
    check("OVER 4 uniform prob = 50%", m.digit_win_probability("DIGITOVER", 4) == 0.5)
    check("UNDER 3 uniform prob = 30%", close(m.digit_win_probability("DIGITUNDER", 3), 0.3, 1e-12))

    print("\n== options closed forms vs Monte Carlo ==")
    S, sig = 1000.0, 0.75
    T = m.duration_to_years(30, "m")
    steps = 3000
    P = m.simulate_paths(S, sig, steps, T / steps, n_paths=20000, seed=3)
    H, L = 1003.0, 997.0
    mc_touch = float((P.max(axis=1) >= H).mean())
    cf_touch = m.touch_probability(S, H, sig, T)
    check("upper touch ≈ MC", close(cf_touch, mc_touch, 0.025), f"formula {cf_touch:.3f} vs MC {mc_touch:.3f}")
    mc_dtouch = float((P.min(axis=1) <= L).mean())
    cf_dtouch = m.touch_probability(S, L, sig, T)
    check("lower touch ≈ MC", close(cf_dtouch, mc_dtouch, 0.025), f"{cf_dtouch:.3f} vs {mc_dtouch:.3f}")
    stay = ((P.max(axis=1) < H) & (P.min(axis=1) > L)).mean()
    cf_stay = m.range_stay_probability(S, L, H, sig, T)
    check("stays-between ≈ MC", close(cf_stay, float(stay), 0.025), f"{cf_stay:.3f} vs {stay:.3f}")
    mc_dig = float((P[:, -1] > 1002).mean())
    cf_dig = m.digital_probability(S, 1002, sig, T)
    check("digital ≈ MC", close(cf_dig, mc_dig, 0.015), f"{cf_dig:.3f} vs {mc_dig:.3f}")
    er = m.expiry_range_probability(S, L, H, sig, T)
    mc_er = float(((P[:, -1] > L) & (P[:, -1] < H)).mean())
    check("ends-between ≈ MC", close(er, mc_er, 0.015), f"{er:.3f} vs {mc_er:.3f}")
    rf = m.rise_fall_probability(sig, T)
    check("rise probability just under 50%", 0.49 < rf < 0.5, f"{rf:.5f}")

    c = m.bs_vanilla(S, 1005, sig, T, call=True)
    p = m.bs_vanilla(S, 1005, sig, T, call=False)
    check("put–call parity C − P = S − K", close(c["price"] - p["price"], S - 1005, 1e-9))
    check("call delta − put delta = 1", close(c["delta"] - p["delta"], 1.0, 1e-12))

    mc = m.mc_contract_probability("RUNHIGH", S, sig, 5, "R_75", n_paths=40000)
    check("Only Ups over 5 ticks ≈ 1/32", close(mc["prob"], 1 / 32, 0.005), f"{mc['prob']:.4f}")
    th = [m.mc_contract_probability("TICKHIGH", S, sig, 5, "R_75", selected_tick=k, n_paths=40000)["prob"]
          for k in range(1, 6)]
    check("High Tick: probabilities over 5 ticks sum to ~1", close(sum(th), 1.0, 0.02), str(th))
    check("High Tick: last tick likelier than middle (arcsine law)", th[4] > th[2], str(th))

    print("\n== sizing ==")
    check("Kelly p=0.6 even money → 0.2", close(m.kelly_fraction(0.6, 1, 2), 0.2, 1e-12))
    check("no edge → Kelly 0", m.kelly_fraction(0.1, 1, 9.5) == 0.0)
    k = m.kelly_with_uncertainty(0.12, 0.02, 1, 9.5)
    check("uncertainty haircut shrinks an asymmetric bet",
          k["kelly_adjusted"] < k["kelly_raw"], str(k))
    ko = m.turbo_knockout_probability(S, 990, sig, T, atr=2.0)
    check("turbo knock-out = touch probability", close(ko["knockout_prob"], m.touch_probability(S, 990, sig, T), 1e-5))
    check("synthetic sigma R_75 = 0.75, 1HZ100V = 1.0",
          m.synthetic_sigma("R_75") == 0.75 and m.synthetic_sigma("1HZ100V") == 1.0)
    print("\n== discrete (per-tick) barrier monitoring ==")
    import math as _m
    T5 = m.duration_to_years(5, "t", "R_75")
    sd = 40000 * 0.75 * _m.sqrt(T5)
    cont = m.touch_probability(40000, 40000 + sd, 0.75, T5)
    disc = m.discrete_barrier_probabilities(40000, 0.75, 5, "R_75", upper=40000 + sd)["touch_upper"]
    check("5-tick 1σ One-Touch: discrete ≈0.22 < continuous 0.32 (no fake edge)",
          0.19 < disc < 0.25 and cont > 0.31, f"discrete {disc:.3f} vs continuous {cont:.3f}")
    check("…so a 3.71x payout is −EV on Deriv's tick monitoring", disc * 3.71 - 1 < -0.1)
    T5m = m.duration_to_years(5, "m", "R_75")
    sd5 = 40000 * 0.75 * _m.sqrt(T5m)
    r = m.discrete_barrier_probabilities(40000, 0.75, 150, "R_75", upper=40000 + sd5, lower=40000 - sd5)
    check("many ticks → converges toward continuous", abs(r["touch_upper"] - m.touch_probability(
        40000, 40000 + sd5, 0.75, T5m)) < 0.03 and abs(r["stay_inside"] + r["touch_any"] - 1) < 1e-9)
    print("\n✅ MATH ENGINE TEST PASSED")


def test_math_offline():
    run()


if __name__ == "__main__":
    run()
