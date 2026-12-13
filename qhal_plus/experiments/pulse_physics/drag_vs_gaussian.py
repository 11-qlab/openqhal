#!/usr/bin/env python3
"""
OpenQHAL-Physical — Block A experiment: DRAG vs Gaussian leakage.

Grid-sweeps pulse duration T and DRAG coefficient β over a three-level
transmon in the RWA frame. Measures:
  - leakage      = P(|2⟩) at end of pulse
  - P1           = state-preparation fidelity proxy (target: |0⟩ → |1⟩)
  - benefit      = leakage(β=0) / leakage(β)   [DRAG gain over Gaussian]

Uses the existing physics.{transmon, lindblad} modules (RK4 + Lindblad).
Writes a JSON artifact under experiments/pulse_physics/results/.
"""

from __future__ import annotations

import datetime
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

# --- locate project root and make `physics` importable ---
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from physics import (                                    # noqa: E402
    gaussian_pi_pulse_amplitude,
    drag_envelope,
    transmon_hamiltonian,
    integrate_density_matrix,
    transmon_collapse_operators,
)


# --- hardware parameters (typical fixed-frequency transmon) ---
ALPHA = -0.33 * 2.0 * np.pi        # anharmonicity, rad/ns  ≈ -330 MHz
T1_NS = 100.0
T2_NS = 80.0

# --- experiment grid ---
DURATIONS_NS = [4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 30.0]
BETAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]

# --- integration resolution ---
DT_NS = 0.005


def simulate(T: float, beta: float) -> dict:
    """Evolve the transmon under a Gaussian (β=0) or DRAG (β>0) pulse."""
    sigma = T / 6.0
    A = gaussian_pi_pulse_amplitude(T, sigma)

    def H_func(t: float) -> np.ndarray:
        OI, OQ = drag_envelope(t, T, A, sigma, beta, ALPHA)
        return transmon_hamiltonian(OI, OQ, ALPHA, n_levels=3)

    rho0 = np.zeros((3, 3), dtype=complex)
    rho0[0, 0] = 1.0

    L_ops = transmon_collapse_operators(3, T1_NS, T2_NS)

    rho_f = integrate_density_matrix(
        H_func, rho0, T, DT_NS, L_ops=L_ops, n_levels=3
    )
    tr = float(np.real(np.trace(rho_f)))
    if abs(tr - 1.0) > 1e-4:
        print(f"  WARN: trace drift at T={T} β={beta}: tr={tr:.6f}")

    P0 = float(np.real(rho_f[0, 0]))
    P1 = float(np.real(rho_f[1, 1]))
    P2 = float(np.real(rho_f[2, 2]))
    return {
        "T_ns": T, "beta": beta, "sigma_ns": sigma, "amplitude": A,
        "dt_ns": DT_NS, "P0": P0, "P1": P1, "leakage": P2,
        "trace": tr,
    }


def main() -> None:
    print("OpenQHAL-Physical — Block A: DRAG vs Gaussian leakage")
    print(f"  α = {ALPHA:+.4f} rad/ns  ({ALPHA / (2*np.pi):+.3f} GHz)")
    print(f"  T1 = {T1_NS} ns   T2 = {T2_NS} ns")
    print(f"  durations = {DURATIONS_NS} ns")
    print(f"  β grid    = {BETAS}")
    print(f"  dt        = {DT_NS} ns")
    print()

    # ---- calibration check ----
    calib = simulate(8.0, 0.0)
    T_chk = calib["T_ns"]
    t1_bound = np.exp(-T_chk / T1_NS)
    p_loss_total = 1.0 - calib["P1"]
    p_leak = calib["leakage"]
    p_t1 = 1.0 - t1_bound
    unexplained = p_loss_total - p_leak - p_t1
    print(f"Calibration (T={T_chk:.0f} ns, β=0): "
          f"P0={calib['P0']:.4f} P1={calib['P1']:.4f} "
          f"leakage={calib['leakage']:.2e}")
    print(f"  loss budget: total={p_loss_total:.4f}  "
          f"T1_upper_bound={p_t1:.4f}  leakage={p_leak:.4f}")
    print(f"  NOTE: T1 loss is an UPPER bound (assumes |1⟩ populated entire "
          "pulse). The remainder is coherent pulse error — see "
          "verify_detuning_anomaly.py Q1 (P1≈0.961 even with T1=T2=0).")
    print()

    # ---- grid sweep ----
    results = []
    for T in DURATIONS_NS:
        print(f"T = {T:4.1f} ns")
        print(f"  {'β':>5}  {'P1':>8}  {'leakage':>12}  {'benefit':>8}")
        per_T = []
        for beta in BETAS:
            r = simulate(T, beta)
            per_T.append(r)
            results.append(r)
        L0 = per_T[0]["leakage"]
        for r in per_T:
            benefit = (L0 / r["leakage"]) if r["leakage"] > 1e-300 else float("inf")
            print(f"  {r['beta']:5.2f}  {r['P1']:8.4f}  "
                  f"{r['leakage']:12.3e}  {benefit:8.2f}x")
        print()

    # ---- save artifact ----
    results_dir = ROOT / "experiments" / "pulse_physics" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    outfile = results_dir / f"drag_vs_gaussian_{stamp}.json"

    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        git_hash = None

    artifact = {
        "experiment": "drag_vs_gaussian",
        "block": "A_pulse_level_physics",
        "hardware": {
            "alpha_rad_per_ns": ALPHA,
            "alpha_GHz": ALPHA / (2 * np.pi),
            "T1_ns": T1_NS, "T2_ns": T2_NS,
        },
        "grid": {"durations_ns": DURATIONS_NS, "betas": BETAS, "dt_ns": DT_NS},
        "calibration_check": calib,
        "results": results,
        "git_commit": git_hash,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "numpy_version": np.__version__,
    }
    with open(outfile, "w") as f:
        json.dump(artifact, f, indent=2)
    print(f"[OK] Artifact written: {outfile.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
