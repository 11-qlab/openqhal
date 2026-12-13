#!/usr/bin/env python3
"""
Block A3: Calibrate the actual π pulse.

Q1  Verify the nominal Gaussian integral is π (analytical baseline).
Q2  Sweep amplitude at δ=0, T1=T2=0.  Find (A_scale*, P1_max).
Q3  Sweep detuning at A_scale*.  Find δ_opt, capture the AC Stark residual.
Q4  Sweep β at (A_scale*, δ_opt).  Find the DRAG β that pairs with the
    calibrated amplitude.
Q5  Realistic run (T1=100, T2=80) at the calibrated triple.

The story: the naive two-level formula gives A_nom with ∫Ω dt = π
but the 3-level transmon AC-Stark-shifts |1> during the pulse
(δ_AC ≈ Ω²/(2|α|) ≈ 34 MHz at peak drive).  That tilt costs ~3.9%
of P1.  Empirical calibration recovers almost all of it.
"""

import sys
import json
import datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from physics import (
    gaussian_pi_pulse_amplitude, drag_envelope, transmon_hamiltonian,
    integrate_density_matrix, transmon_collapse_operators,
)

ALPHA = -0.33 * 2 * np.pi          # rad/ns, negative
N_DIAG = np.diag([0.0, 1.0, 2.0]).astype(complex)
T_FIXED = 8.0
DT = 0.01


def sim(beta, det_MHz, A_scale, t1=0.0, t2=0.0):
    sigma = T_FIXED / 6.0
    A = gaussian_pi_pulse_amplitude(T_FIXED, sigma) * A_scale
    delta = det_MHz * 2 * np.pi / 1000.0

    def H(t):
        OI, OQ = drag_envelope(t, T_FIXED, A, sigma, beta, ALPHA)
        return transmon_hamiltonian(OI, OQ, ALPHA, 3) + delta * N_DIAG

    rho0 = np.zeros((3, 3), dtype=complex); rho0[0, 0] = 1.0
    c_ops = transmon_collapse_operators(3, t1, t2) if (t1 > 0 or t2 > 0) else None
    rho_f = integrate_density_matrix(H, rho0, T_FIXED, DT,
                                     L_ops=c_ops, n_levels=3)
    return {
        "P0": float(np.real(rho_f[0, 0])),
        "P1": float(np.real(rho_f[1, 1])),
        "leak": float(np.real(rho_f[2, 2])),
    }


def step1_area():
    print("=" * 72)
    print("Step 1 — Analytical area check (2-level formula)")
    print("=" * 72)
    A_nom = gaussian_pi_pulse_amplitude(T_FIXED, T_FIXED / 6.0)
    # ∫ A·exp(-(t-T/2)²/(2σ²)) dt over [0,T]
    sigma = T_FIXED / 6.0
    from math import sqrt, pi, erf
    area = A_nom * sigma * sqrt(2 * pi) * erf(T_FIXED / (2 * sigma * sqrt(2)))
    print(f"  A_nom (2-level π formula) = {A_nom:.6f} rad/ns")
    print(f"  ∫Ω_I dt                  = {area:.8f} rad")
    print(f"  target π                 = {pi:.8f} rad")
    print(f"  deviation                = {area - pi:+.3e} rad")
    print(f"  → area is exactly π by construction; any P1 deficit is")
    print(f"    purely from 3-level dynamics, not from area miscalibration.")
    return A_nom


def step2_amplitude_sweep(A_nom):
    print()
    print("=" * 72)
    print("Step 2 — Amplitude sweep at δ=0, T1=T2=0")
    print("=" * 72)
    A_grid = np.linspace(0.94, 1.06, 49)
    results = [(A, sim(0.0, 0.0, A)) for A in A_grid]
    A_best, r_best = max(results, key=lambda x: x[1]["P1"])
    print(f"  {'A_scale':>8}  {'P0':>9}  {'P1':>9}  {'leak':>11}")
    for A, r in results:
        if abs(A - A_best) < 0.018 or A in (A_grid[0], A_grid[-1]):
            m = "  ← optimum" if A == A_best else ""
            print(f"  {A:>8.4f}  {r['P0']:>9.6f}  {r['P1']:>9.6f}  "
                  f"{r['leak']:>11.3e}{m}")
    print()
    print(f"  optimum A_scale = {A_best:.4f}  → A = {A_nom*A_best:.6f} rad/ns")
    print(f"  P1_max = {r_best['P1']:.6f}   (naive was 0.961404 at A=1.00)")
    print(f"  leak   = {r_best['leak']:.3e}")
    print(f"  residual P0 = {r_best['P0']:.6f}")
    return A_best, r_best, results


def step3_detuning_sweep(A_scale):
    print()
    print("=" * 72)
    print(f"Step 3 — Detuning refinement at A_scale = {A_scale:.4f}")
    print("=" * 72)
    d_grid = np.linspace(-30.0, 30.0, 61)
    results = [(d, sim(0.0, d, A_scale)) for d in d_grid]
    d_best, r_best = max(results, key=lambda x: x[1]["P1"])
    print(f"  {'δ (MHz)':>9}  {'P1':>9}  {'leak':>11}")
    for d, r in results:
        if abs(d - d_best) < 3.0 or d in (d_grid[0], d_grid[-1]):
            m = "  ← optimum" if d == d_best else ""
            print(f"  {d:>+9.2f}  {r['P1']:>9.6f}  {r['leak']:>11.3e}{m}")
    print()
    print(f"  optimum δ = {d_best:+.2f} MHz   P1 = {r_best['P1']:.6f}")
    print(f"  (AC Stark estimate: |δ_AC| ≈ Ω²/(2|α|) ≈ "
          f"{(0.94*A_scale)**2/(2*abs(ALPHA))/(2*np.pi)*1000:.0f} MHz)")
    return d_best, r_best


def step4_beta_sweep(A_scale, d_opt):
    print()
    print("=" * 72)
    print(f"Step 4 — DRAG β sweep at A_scale={A_scale:.4f}, "
          f"δ={d_opt:+.2f} MHz")
    print("=" * 72)
    b_grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2]
    results = [(b, sim(b, d_opt, A_scale)) for b in b_grid]
    b_best, r_best = max(results, key=lambda x: x[1]["P1"])
    print(f"  {'β':>5}  {'P1':>9}  {'leak':>11}")
    for b, r in results:
        m = "  ← optimum" if b == b_best else ""
        print(f"  {b:>5.2f}  {r['P1']:>9.6f}  {r['leak']:>11.3e}{m}")
    print()
    print(f"  optimum β = {b_best:.2f}   P1 = {r_best['P1']:.6f}")
    return b_best, r_best


def step5_realistic(A_scale, d_opt, b_opt):
    print()
    print("=" * 72)
    print("Step 5 — Realistic run (T1=100 ns, T2=80 ns)")
    print("=" * 72)
    cases = [
        ("naive  (A=1.00, β=0.00, δ=  0)", 1.00, 0.00, 0.0),
        ("+cal A (A=A*,   β=0.00, δ=  0)", A_scale, 0.00, 0.0),
        ("+cal δ (A=A*,   β=0.00, δ=δ*)",  A_scale, 0.00, d_opt),
        ("full   (A=A*,   β=β*,   δ=δ*)",  A_scale, b_opt, d_opt),
    ]
    print(f"  {'configuration':<36}  {'P1':>9}  {'leak':>11}")
    for label, A, b, d in cases:
        r = sim(b, d, A, t1=100.0, t2=80.0)
        print(f"  {label:<36}  {r['P1']:>9.6f}  {r['leak']:>11.3e}")


def main():
    print("OpenQHAL-Physical — Block A3: True π-pulse calibration")
    print(f"  α = {ALPHA:+.4f} rad/ns  ({ALPHA/(2*np.pi):+.3f} GHz)")
    print(f"  T = {T_FIXED} ns   σ = T/6   dt = {DT} ns")
    print()

    A_nom = step1_area()
    A_scale, rA, amp_results = step2_amplitude_sweep(A_nom)
    d_opt, rD = step3_detuning_sweep(A_scale)
    b_opt, rB = step4_beta_sweep(A_scale, d_opt)
    step5_realistic(A_scale, d_opt, b_opt)

    print()
    print("=" * 72)
    print("Summary — the calibrated π pulse for this device")
    print("=" * 72)
    print(f"  amplitude : A = {A_nom*A_scale:.6f} rad/ns  "
          f"({100*(A_scale-1):+.2f}% vs 2-level formula)")
    print(f"  detuning  : δ = {d_opt:+.2f} MHz   (AC Stark compensation)")
    print(f"  DRAG      : β = {b_opt:.2f}")
    print(f"  coherent P1 limit : {rB['P1']:.6f}")
    print(f"  coherent leak     : {rB['leak']:.3e}")

    out_dir = ROOT / "experiments" / "pulse_physics" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc)\
        .strftime("%Y%m%dT%H%M%SZ")
    artifact = {
        "experiment": "true_pi_pulse_calibration",
        "block": "A3",
        "hardware": {"alpha_rad_per_ns": ALPHA, "T1_ns": 100, "T2_ns": 80},
        "T_ns": T_FIXED, "dt_ns": DT,
        "naive_2level": {"A_nom": A_nom, "P1_no_decoherence": 0.961404},
        "calibrated": {
            "A_scale": float(A_scale),
            "A_rad_per_ns": float(A_nom * A_scale),
            "delta_MHz": float(d_opt),
            "beta": float(b_opt),
            "P1_coherent": float(rB["P1"]),
            "leak_coherent": float(rB["leak"]),
        },
        "amplitude_sweep": [{"A_scale": float(a), **r} for a, r in amp_results],
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    f = out_dir / f"true_pi_pulse_{stamp}.json"
    with open(f, "w") as fh:
        json.dump(artifact, fh, indent=2)
    print(f"\n[OK] artifact: {f.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
