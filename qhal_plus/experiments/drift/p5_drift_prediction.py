#!/usr/bin/env python3
"""
Block P5 — Hardware drift prediction (audit §4 P5).

Question: can we predict when a calibration becomes unreliable BEFORE
measurable gate-fidelity degradation?

Setup:
  - Hidden Δ(t) follows a random walk with unknown drift rate d:
        Δ(t+dt) = Δ(t) + d·dt + N(0, σ_drift²·dt)
  - Kalman filter tracks [Δ, d] from Ramsey measurements every 12h
    (σ_meas = 0.02 MHz — matches B14 CRLB)
  - Recalibration resets Δ to 0 by updating δ_prog
  - P1(Δ) ≈ 0.995 − 0.001·Δ² (fit to A6's curve at T=6)

Strategies compared over 30 simulated days:
  1. Fixed-interval: recal every 24h regardless of state
  2. Fixed-interval: recal every 72h (coarser)
  3. Predictive (Kalman): recal only when Kalman-predicted P1 in next
     12h < 0.99

Metrics:
  - Total recalibration cycles
  - Time-weighted mean P1
  - Worst-case P1 (minimum instantaneous)
  - Fraction of time P1 < 0.99
"""
from __future__ import annotations
import datetime, hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# True drift parameters (unknown to the filter)
TRUE_DRIFT_MHz_per_h = 0.020     # 14.4 MHz over 30 days
SIGMA_PROCESS = 0.005            # random walk noise (MHz/√h)
SIGMA_MEAS = 0.020               # Ramsey measurement σ (from B14)

DT = 1.0                         # hours
N_HOURS = 30 * 24                # 720
MEASURE_EVERY = 12               # hours
P1_THRESHOLD = 0.99
P1_RECAL_TARGET = 0.995


def p1_of_delta(delta_MHz):
    """Simple fit to A6's P1(δ) curve for small drifts."""
    return max(0.5, 0.995 - 0.001 * delta_MHz * delta_MHz)


# ----------------------------------------------------------------------
# Kalman filter for [Δ, d]
# ----------------------------------------------------------------------
class KalmanDriftFilter:
    def __init__(self, sigma_meas, sigma_proc):
        # State: [Δ, d]  (offset, drift rate in MHz/h)
        self.x = np.array([0.0, 0.0])
        self.P = np.diag([1.0, 0.01])   # loose prior
        self.Q = np.diag([sigma_proc**2 * DT, 1e-6])
        self.R = np.array([[sigma_meas**2]])
        self.H = np.array([[1.0, 0.0]])

    def predict(self, dt_hours):
        F = np.array([[1.0, dt_hours], [0.0, 1.0]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q

    def update(self, z):
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        innovation = np.array([z]) - self.H @ self.x
        self.x = self.x + (K @ innovation)
        self.P = (np.eye(2) - K @ self.H) @ self.P

    def predict_p1_in(self, dt_hours, threshold_p1=None):
        delta_pred = self.x[0] + dt_hours * self.x[1]
        return p1_of_delta(delta_pred)


# ----------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------
def simulate(strategy, seed=42):
    rng = np.random.default_rng(seed)

    true_delta = 0.0            # qubit offset at t=0 (just recalibrated)
    kalman = KalmanDriftFilter(SIGMA_MEAS, SIGMA_PROCESS)

    p1_series = np.zeros(N_HOURS)
    n_recal = 0
    last_meas_hour = 0
    last_recal_hour = 0

    for t in range(N_HOURS):
        # Advance true drift
        true_delta += TRUE_DRIFT_MHz_per_h * DT + rng.normal(0, SIGMA_PROCESS * np.sqrt(DT))

        # Record current P1
        p1_series[t] = p1_of_delta(true_delta)

        # Advance Kalman (no measurement unless scheduled)
        kalman.predict(DT)

        # Measurement every MEASURE_EVERY hours
        do_measure = (t - last_meas_hour >= MEASURE_EVERY)
        do_recal = False

        if do_measure:
            z = true_delta + rng.normal(0, SIGMA_MEAS)
            kalman.update(z)
            last_meas_hour = t

            if strategy == "predictive":
                # Recal if predicted P1 in next MEASURE_EVERY hours < threshold
                p1_next = kalman.predict_p1_in(MEASURE_EVERY)
                if p1_next < P1_THRESHOLD:
                    do_recal = True
            elif strategy == "fixed_24h":
                if t - last_recal_hour >= 24:
                    do_recal = True
            elif strategy == "fixed_72h":
                if t - last_recal_hour >= 72:
                    do_recal = True
            elif strategy == "fixed_168h":
                if t - last_recal_hour >= 168:
                    do_recal = True

        if do_recal:
            # Reset true offset and Kalman estimate; keep drift rate estimate
            true_delta = 0.0
            kalman.x[0] = 0.0
            kalman.P[0, 0] = SIGMA_MEAS**2
            kalman.P[0, 1] = 0.0
            kalman.P[1, 0] = 0.0
            last_recal_hour = t
            n_recal += 1

    return {
        "p1_series": p1_series,
        "n_recal": n_recal,
        "mean_p1": float(p1_series.mean()),
        "min_p1": float(p1_series.min()),
        "frac_below_thresh": float((p1_series < P1_THRESHOLD).mean()),
        "final_drift_estimate": float(kalman.x[1]),
    }


def main():
    print("=" * 80)
    print("Block P5 — Hardware drift prediction (Kalman)")
    print("=" * 80)
    print(f"  True drift rate      : {TRUE_DRIFT_MHz_per_h:+.4f} MHz/h")
    print(f"  Total drift 30 days  : "
          f"{TRUE_DRIFT_MHz_per_h * N_HOURS:+.2f} MHz")
    print(f"  Process noise σ      : {SIGMA_PROCESS:.4f} MHz/√h")
    print(f"  Measurement σ        : {SIGMA_MEAS:.4f} MHz  (from B14)")
    print(f"  Measurement interval : {MEASURE_EVERY} h")
    print(f"  P1 threshold         : {P1_THRESHOLD}")
    print()

    strategies = ["fixed_24h", "fixed_72h", "fixed_168h", "predictive"]
    results = {}
    for s in strategies:
        results[s] = simulate(s, seed=42)

    print("=" * 80)
    print("Strategy comparison")
    print("=" * 80)
    print(f"  {'strategy':>14}  {'recal':>7}  {'mean P1':>10}  "
          f"{'min P1':>9}  {'% < thresh':>12}  {'drift est':>11}")
    for s in strategies:
        r = results[s]
        print(f"  {s:>14}  {r['n_recal']:>7}  "
              f"{r['mean_p1']:>10.6f}  {r['min_p1']:>9.6f}  "
              f"{100*r['frac_below_thresh']:>11.2f}%  "
              f"{r['final_drift_estimate']:>+11.5f}")

    print()
    print("=" * 80)
    print("Verdict")
    print("=" * 80)
    fix24 = results["fixed_24h"]; fix72 = results["fixed_72h"]
    fix168 = results["fixed_168h"]; pred = results["predictive"]

    print(f"  fixed_24h  : {fix24['n_recal']:>3} cycles, "
          f"mean P1 = {fix24['mean_p1']:.6f}")
    print(f"  fixed_72h  : {fix72['n_recal']:>3} cycles, "
          f"mean P1 = {fix72['mean_p1']:.6f}")
    print(f"  fixed_168h : {fix168['n_recal']:>3} cycles, "
          f"mean P1 = {fix168['mean_p1']:.6f}")
    print(f"  predictive : {pred['n_recal']:>3} cycles, "
          f"mean P1 = {pred['mean_p1']:.6f}")
    print()

    # Compare against fixed interval that has similar mean P1
    best_fixed = min(
        (("fixed_24h", fix24), ("fixed_72h", fix72), ("fixed_168h", fix168)),
        key=lambda x: abs(x[1]["mean_p1"] - pred["mean_p1"])
    )
    print(f"  Closest fixed strategy to predictive mean P1: {best_fixed[0]}")
    print(f"    recal cycles: fixed={best_fixed[1]['n_recal']}, "
          f"predictive={pred['n_recal']}")
    if pred["n_recal"] < best_fixed[1]["n_recal"]:
        savings = 1.0 - pred["n_recal"] / max(best_fixed[1]["n_recal"], 1)
        print(f"    → predictive saves {100*savings:.0f}% of calibration cycles")
    else:
        print(f"    → predictive does NOT save cycles at this drift level")

    # Honest verdict — safety (frac below thresh), not mean P1, is
    # the deciding metric.  A strategy that drops below threshold 30%
    # of the time is UNSAFE regardless of its mean.
    print()
    print("=" * 80)
    print("Safety-based verdict")
    print("=" * 80)
    print(f"  {'strategy':>14}  {'recal':>7}  {'frac below':>12}  {'safe?':>7}")
    for s in strategies:
        r = results[s]
        safe = r["frac_below_thresh"] < 0.01
        print(f"  {s:>14}  {r['n_recal']:>7}  "
              f"{100*r['frac_below_thresh']:>11.2f}%  "
              f"{'YES' if safe else 'NO':>7}")
    print()

    safe_fixed = [s for s in strategies
                   if s != "predictive"
                   and results[s]["frac_below_thresh"] < 0.01]
    if safe_fixed and pred["frac_below_thresh"] < 0.01:
        best_safe = min(safe_fixed, key=lambda s: results[s]["n_recal"])
        savings = 1.0 - pred["n_recal"] / max(results[best_safe]["n_recal"], 1)
        if pred["n_recal"] < results[best_safe]["n_recal"]:
            print(f"  ✓ Predictive wins: {pred['n_recal']} cycles vs "
                  f"{best_safe}'s {results[best_safe]['n_recal']} "
                  f"({100*savings:.0f}% fewer)")
            print(f"    Predictive is the cheapest SAFE strategy.")
        else:
            print(f"  = Predictive ties {best_safe} on safety and cycles.")
            print(f"    Kalman overhead not justified at this drift rate.")
    else:
        print("  ⚠ Predictive is not safely better than the best fixed safe")
        print("    strategy — investigate the Kalman tuning.")

    # ------------------------------------------------------------------
    # Artifact
    # ------------------------------------------------------------------
    out_dir = ROOT / "experiments" / "drift" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"p5_drift_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"
    artifact = {
        "experiment": "drift_prediction_kalman",
        "block": "P5",
        "config": {
            "true_drift_rate_MHz_per_h": TRUE_DRIFT_MHz_per_h,
            "sigma_process": SIGMA_PROCESS,
            "sigma_meas": SIGMA_MEAS,
            "dt_hours": DT,
            "n_hours": N_HOURS,
            "measure_every_hours": MEASURE_EVERY,
            "p1_threshold": P1_THRESHOLD,
            "p1_curve": "P1(Δ) = max(0.5, 0.995 - 0.001·Δ²)",
        },
        "results": {s: {
            "n_recal": r["n_recal"],
            "mean_p1": r["mean_p1"],
            "min_p1": r["min_p1"],
            "frac_below_thresh": r["frac_below_thresh"],
            "final_drift_estimate": r["final_drift_estimate"],
        } for s, r in results.items()},
        "verdict": {
            "drift_slow_enough_for_fixed_interval":
                bool(fix168["mean_p1"] > 0.99),
            "predictive_advantage":
                bool(pred["n_recal"] < fix72["n_recal"]),
        },
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print(f"\n[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
