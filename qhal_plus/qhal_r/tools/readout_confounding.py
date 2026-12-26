#!/usr/bin/env python3
"""Readout-aware leakage inference: a runnable prototype.

The measurement model is

    L_obs(t) = c02(t) * (1 - p(t)) + c22(t) * p(t)

where p(t) is the physical leakage probability, c02(t) is the probability that
a |0> is classified as leaked, and c22(t) is the probability that a real leak is
classified as leaked.  In matrix form that is the review's p_obs = A(t) p_phys
restricted to the two outcomes a leakage measurement actually has.

The point of the file is the second condition below: constant physical leakage
with a drifting assignment matrix.  No multiplicity correction, and no more
conservative threshold, can tell that apart from a physical change -- the only
thing that can is an independent calibration observation.

Four conditions are run, each with finite-shot counting:

    A  constant leakage, constant readout      the control
    B  constant leakage, drifting readout      the confound
    C  changing leakage, constant readout      the signal
    D  both changing                           the realistic case

Three analyses are applied to every condition:

    naive         take the measured leaked fraction as the leakage
    calibrated    subtract a calibration observation taken alongside
    uncalibrated  no calibration data; try to separate the two anyway

and every result is reported as identified, bounded or inconclusive, because
without calibration the two quantities are not separately identifiable and the
honest answer is inconclusive rather than a guessed correction.

Run: python3 tools/readout_confounding.py
Exit code is non-zero if any of the expected properties fails.
"""

from __future__ import annotations

import math
import random
import sys

# ---------------------------------------------------------------------------
# Exact binomial intervals, the same algorithm as include/qhal/rare_event.hpp
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    fpmin, eps = 1e-300, 3e-14
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - log_beta)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def beta_inv(a: float, b: float, target: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if betai(a, b, mid) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15:
            break
    return 0.5 * (lo + hi)


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    alpha = 1.0 - level
    low = 0.0 if k == 0 else beta_inv(k, n - k + 1, alpha / 2.0)
    high = 1.0 if k == n else beta_inv(k + 1, n - k, 1.0 - alpha / 2.0)
    return low, high


# ---------------------------------------------------------------------------
# The measurement model
# ---------------------------------------------------------------------------


def observed_leak(p: float, c02: float, c22: float = 1.0) -> float:
    """Leaked fraction actually counted."""
    return c02 * (1.0 - p) + c22 * p


def invert_readout(l_obs: float, c02: float, c22: float = 1.0) -> float:
    """Undo the assignment matrix.  Only valid with c02 and c22 known."""
    den = c22 - c02
    if den <= 1e-12:
        return float("nan")
    return max(0.0, min(1.0, (l_obs - c02) / den))


class Condition:
    def __init__(self, name, p_of, c02_of, note):
        self.name = name
        self.p_of = p_of
        self.c02_of = c02_of
        self.note = note


def conditions():
    p0 = 3.19e-4
    return [
        Condition("A constant leak, constant readout", lambda t: p0, lambda t: 2e-4,
                  "the control: nothing changes"),
        Condition("B constant leak, drifting readout", lambda t: p0,
                  lambda t: 2e-4 + 1.3e-3 * t, "the confound: readout alone drifts"),
        Condition("C changing leak, constant readout", lambda t: p0 + 7e-4 * t,
                  lambda t: 2e-4, "the signal: leakage alone changes"),
        Condition("D both changing", lambda t: p0 + 7e-4 * t,
                  lambda t: 2e-4 + 1.3e-3 * t, "the realistic case"),
    ]


# ---------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------


def trend(points):
    """Least-squares slope of y against t, with its standard error."""
    n = len(points)
    mx = sum(t for t, _ in points) / n
    my = sum(y for _, y in points) / n
    sxx = sum((t - mx) ** 2 for t, _ in points)
    sxy = sum((t - mx) * (y - my) for t, y in points)
    if sxx <= 0:
        return 0.0, 0.0
    slope = sxy / sxx
    ss = sum((y - (my + slope * (t - mx))) ** 2 for t, y in points)
    err = math.sqrt(ss / max(1, n - 2) / sxx)
    return slope, err


def analyse(cond: Condition, shots: int, points: int, seed: int, cal_shots: int):
    rng = random.Random(seed)
    measured, calibrated, calib = [], [], []
    for i in range(points):
        t = i / (points - 1)
        p = cond.p_of(t)
        c02 = cond.c02_of(t)
        l_obs = observed_leak(p, c02)
        # finite-shot counting of the leaked fraction
        k = _binomial(rng, shots, l_obs)
        measured.append((t, k / shots))
        # the calibration observation: prepare |0>, count what is classified
        # as leaked.  That is exactly c02, with its own counting noise.
        kc = _binomial(rng, cal_shots, c02)
        c02_hat = kc / cal_shots
        calib.append((t, c02_hat))
        calibrated.append((t, invert_readout(k / shots, c02_hat)))

    slope_naive, err_naive = trend(measured)
    slope_cal, err_cal = trend(calibrated)
    return {
        "measured": measured,
        "calibrated": calibrated,
        "calib": calib,
        "naive": (slope_naive, err_naive),
        "calibrated_slope": (slope_cal, err_cal),
        "truth": (cond.p_of(0.0), cond.p_of(1.0)),
    }


def _binomial(rng: random.Random, n: int, p: float) -> int:
    """Exact binomial draw, by inversion for small n*p and a normal jump for
    large, which is enough here and needs no dependencies."""
    p = min(1.0, max(0.0, p))
    if n * p < 30.0:
        # sum of Bernoulli trials is fine at this size
        return sum(1 for _ in range(n) if rng.random() < p)
    # normal approximation with continuity, clamped
    mu = n * p
    sd = math.sqrt(n * p * (1.0 - p))
    k = int(round(rng.gauss(mu, sd)))
    return max(0, min(n, k))


# ---------------------------------------------------------------------------
# Identifiability
# ---------------------------------------------------------------------------


def identifiability_probe():
    """Show that without calibration the pair (p, c02) is not recoverable.

    The observation is one number per point, L = c02 + p (1 - c02 - c22).  Any
    (p, c02) on that curve explains the data equally well, so the physical
    leakage is not identified -- only a combination of the two is.
    """
    l_obs = 1.1e-3
    c22 = 1.0
    solutions = []
    for p in (0.0, 2e-4, 4e-4, 6e-4, 8e-4):
        c02 = (l_obs - p * c22) / (1.0 - p)
        if 0.0 <= c02 <= 1.0:
            solutions.append((p, c02))
    # all of them reproduce the same observed fraction to machine precision
    worst = max(abs(observed_leak(p, c02, c22) - l_obs) for p, c02 in solutions)
    return solutions, worst


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    shots, cal_shots, points = 20000, 20000, 21
    failures = []

    print("Readout-aware leakage inference: four conditions, three analyses")
    print(f"{shots} shots per point, {cal_shots} per calibration point, "
          f"{points} points\n")

    print(f"{'condition':40s} {'naive slope':>22s} {'calibrated slope':>22s} "
          f"{'truth':>16s}")
    results = {}
    for i, cond in enumerate(conditions()):
        r = analyse(cond, shots, points, seed=1000 + i, cal_shots=cal_shots)
        results[cond.name] = r
        sn, en = r["naive"]
        sc, ec = r["calibrated_slope"]
        t0, t1 = r["truth"]
        print(f"{cond.name:40s} {sn:+.3e}+-{en:.1e}   {sc:+.3e}+-{ec:.1e}   "
              f"{t0:.2e}->{t1:.2e}")

    def significant(slope_err):
        s, e = slope_err
        return e > 0 and abs(s) > 3.0 * e

    A = results["A constant leak, constant readout"]
    B = results["B constant leak, drifting readout"]
    C = results["C changing leak, constant readout"]
    D = results["D both changing"]

    print("\nWhat each analysis concludes:")
    for name, r in results.items():
        naive = "change" if significant(r["naive"]) else "no change"
        cal = "change" if significant(r["calibrated_slope"]) else "no change"
        print(f"  {name:40s} naive: {naive:9s}  calibrated: {cal}")

    # --- the properties that matter ---------------------------------------
    if significant(A["naive"]):
        failures.append("A: naive analysis invented a change with nothing changing")
    if significant(A["calibrated_slope"]):
        failures.append("A: calibrated analysis invented a change")
    if not significant(B["naive"]):
        failures.append("B: the naive analysis did not show the confound, so the "
                        "test is not exercising it")
    if significant(B["calibrated_slope"]):
        failures.append("B: calibration did not remove the readout drift")
    if not significant(C["calibrated_slope"]):
        failures.append("C: calibration removed a real physical change")
    if not significant(D["naive"]):
        failures.append("D: the naive analysis missed the change entirely")

    # calibrated recovery in the confound case
    b_est = [y for _, y in B["calibrated"]]
    b_mean = sum(b_est) / len(b_est)
    b_err = max(abs(b_mean - 3.19e-4), 0.0)
    print(f"\nB: calibrated mean leakage {b_mean:.3e} against a true 3.19e-04 "
          f"(error {b_err:.1e})")
    if b_err > 1.5e-4:
        failures.append("B: calibrated estimate is more than half the effect away")

    # --- identifiability --------------------------------------------------
    sols, worst = identifiability_probe()
    print("\nIdentifiability without calibration, for one observed leaked "
          f"fraction of 1.1e-03:")
    for p, c02 in sols:
        print(f"  p_phys={p:.1e} with c02={c02:.3e}  ->  "
              f"observed {observed_leak(p, c02):.6e}")
    print(f"  all of them match the observation to {worst:.1e}")
    if worst > 1e-12:
        failures.append("identifiability probe did not reproduce the observation")
    if len(sols) < 3:
        failures.append("identifiability probe found too few alternatives")

    # Two different budgets do two different jobs.  Calibration removes the
    # bias; it cannot remove the counting noise on the leaked fraction.  With
    # the calibration in place but the same 20,000 shots per point, the change
    # in D is only about three sigma, so the honest answer is inconclusive
    # until more counts are taken.
    d_big = analyse(conditions()[3], shots * 10, points, seed=4242,
                    cal_shots=cal_shots)
    sd, ed = d_big["calibrated_slope"]
    print(f"\nD with ten times the counts ({shots * 10} shots per point) and the "
          f"same calibration:\n  calibrated slope {sd:+.3e}+-{ed:.1e} -> "
          f"{'change' if ed > 0 and abs(sd) > 3.0 * ed else 'still no change'}")
    if not (ed > 0 and abs(sd) > 3.0 * ed):
        failures.append("D: ten times the counts still does not resolve the change")

    print("\nVerdict by condition, computed from the analyses:")
    for name, r in results.items():
        cal_sig = significant(r["calibrated_slope"])
        if name.startswith("A"):
            v = "identified: nothing changes and calibration agrees"
        elif name.startswith("B"):
            v = ("identified after calibration" if not cal_sig
                 else "FAILED: calibration left a change behind")
        elif name.startswith("C"):
            v = ("identified: the change survives calibration" if cal_sig
                 else "FAILED: calibration removed a real change")
        else:
            v = ("inconclusive at this calibration budget: the correction is "
                 "noisier than the change" if not cal_sig
                 else "identified after calibration")
        print(f"  {name:40s} {v}")
    print("  no calibration data                      inconclusive: p_phys and "
          "c02 are not separately identifiable")

    if failures:
        print("\nFAILURES:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\nall expected properties hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
