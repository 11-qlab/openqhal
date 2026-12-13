#!/usr/bin/env python3
"""
OpenQHAL-Physical — Block A2: DRAG robustness under calibration uncertainty.

Three sweeps at fixed T = 8 ns:
  1. Amplitude error   A_scale ∈ [0.85, 1.15],  δ = 0
  2. Drive detuning    δ ∈ [-30, +30] MHz,       A_scale = 1
  3. 2D robustness map (A_scale × δ) at β ∈ {0, 0.5}

Sign convention: δ = ω_q − ω_drive > 0 means qubit sits above the drive
frame (i.e., the drive is red-detuned). Correction to the RWA-frame
Hamiltonian is +δ·n.

Research question (audit §4, P1): does DRAG expand the acceptable-fidelity
region under realistic hardware miscalibration?
"""

from __future__ import annotations

import datetime
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from physics import (                                        # noqa: E402
    gaussian_pi_pulse_amplitude,
    drag_envelope,
    transmon_hamiltonian,
    integrate_density_matrix,
    transmon_collapse_operators,
)

# --- hardware parameters (same as Block A) ---
ALPHA = -0.33 * 2.0 * np.pi          # rad/ns ≈ -330 MHz
T1_NS = 100.0
T2_NS = 80.0

T_FIXED = 8.0
DT_NS = 0.01

N_DIAG = np.diag([0.0, 1.0, 2.0]).astype(complex)


def simulate(T: float, beta: float, A_scale: float = 1.0,
             detuning_MHz: float = 0.0) -> dict:
    """Evolve the transmon under a (possibly miscalibrated) DRAG pulse."""
    sigma = T / 6.0
    A = gaussian_pi_pulse_amplitude(T, sigma) * A_scale
    delta = detuning_MHz * 2.0 * np.pi / 1000.0       # MHz -> rad/ns

    def H_func(t: float) -> np.ndarray:
        OI, OQ = drag_envelope(t, T, A, sigma, beta, ALPHA)
        return transmon_hamiltonian(OI, OQ, ALPHA, 3) + delta * N_DIAG

    rho0 = np.zeros((3, 3), dtype=complex)
    rho0[0, 0] = 1.0
    L_ops = transmon_collapse_operators(3, T1_NS, T2_NS)
    rho_f = integrate_density_matrix(H_func, rho0, T, DT_NS, L_ops=L_ops, n_levels=3)

    return {
        "T_ns": T, "beta": beta, "A_scale": A_scale,
        "detuning_MHz": detuning_MHz,
        "P0": float(np.real(rho_f[0, 0])),
        "P1": float(np.real(rho_f[1, 1])),
        "leakage": float(np.real(rho_f[2, 2])),
        "trace": float(np.real(np.trace(rho_f))),
    }


# --- sweeps --------------------------------------------------------------

def sweep_amplitude() -> list:
    A_grid = [0.85, 0.88, 0.91, 0.94, 0.97, 1.00, 1.03, 1.06, 1.09, 1.12, 1.15]
    betas = [0.0, 0.5, 0.75, 1.0]
    out = []
    for A_s in A_grid:
        for beta in betas:
            out.append(simulate(T_FIXED, beta, A_scale=A_s))
    return out


def sweep_detuning() -> list:
    delta_grid = [-30, -25, -20, -15, -10, -5, -2.5,
                  0, 2.5, 5, 10, 15, 20, 25, 30]
    betas = [0.0, 0.5, 0.75, 1.0]
    out = []
    for delta in delta_grid:
        for beta in betas:
            out.append(simulate(T_FIXED, beta, detuning_MHz=delta))
    return out


def sweep_2d() -> list:
    A_grid = [0.94, 0.97, 1.00, 1.03, 1.06]
    delta_grid = [-15, -7.5, 0, 7.5, 15]
    betas = [0.0, 0.5]
    out = []
    for A_s in A_grid:
        for delta in delta_grid:
            for beta in betas:
                out.append(simulate(T_FIXED, beta,
                                    A_scale=A_s, detuning_MHz=delta))
    return out


# --- analysis ------------------------------------------------------------

def robustness_region(results: list, threshold: float = 0.90) -> dict:
    by_beta = {}
    for r in results:
        by_beta.setdefault(r["beta"], []).append(r["P1"])
    return {
        b: sum(1 for p in v if p > threshold) / len(v)
        for b, v in by_beta.items()
    }


def print_pivot(results: list, row_key: str, col_values: list,
                col_key: str, value_key: str = "P1") -> None:
    row_values = sorted(set(r[row_key] for r in results))
    header = f"  {row_key:>10}  " + "  ".join(
        f"{col_key}={c:>6}" for c in col_values
    )
    print(header)
    for rv in row_values:
        cells = []
        for cv in col_values:
            match = [r for r in results
                     if r[row_key] == rv and r[col_key] == cv]
            if match:
                cells.append(f"{match[0][value_key]:14.4f}")
            else:
                cells.append(f"{'--':>14}")
        print(f"  {rv:>10.3f}  " + "  ".join(cells))


# --- main ----------------------------------------------------------------

def main() -> None:
    print("OpenQHAL-Physical — Block A2: DRAG robustness")
    print(f"  α = {ALPHA:+.4f} rad/ns  ({ALPHA/(2*np.pi):+.3f} GHz)")
    print(f"  T1 = {T1_NS} ns   T2 = {T2_NS} ns")
    print(f"  T  = {T_FIXED} ns   dt = {DT_NS} ns")
    print()

    # --- sanity ---
    base = simulate(T_FIXED, 0.0)
    print(f"Baseline (A=1, δ=0, β=0): "
          f"P1={base['P1']:.4f}  leak={base['leakage']:.3e}")
    print(f"  → should match Block A row T=8,β=0: P1=0.9196, leak=5.88e-03")
    print()

    # --- sweep 1: amplitude ---
    print("=" * 70)
    print("Sweep 1 — Amplitude error (δ = 0, T = 8 ns)")
    amp = sweep_amplitude()
    print_pivot(amp, "A_scale", [0.0, 0.5, 0.75, 1.0], "beta", "P1")
    print()
    print("Robustness region (fraction of A_scale grid with P1 > 0.90):")
    for beta, frac in sorted(robustness_region(amp).items()):
        print(f"  β = {beta:.2f}: {frac*100:5.1f}%")
    print()

    # --- sweep 2: detuning ---
    print("=" * 70)
    print("Sweep 2 — Drive detuning (A = 1, T = 8 ns)")
    det = sweep_detuning()
    print_pivot(det, "detuning_MHz",
                [0.0, 0.5, 0.75, 1.0], "beta", "P1")
    print()
    print("Robustness region (fraction of δ grid with P1 > 0.90):")
    for beta, frac in sorted(robustness_region(det).items()):
        print(f"  β = {beta:.2f}: {frac*100:5.1f}%")
    print()

    # --- sweep 3: 2D map ---
    print("=" * 70)
    print("Sweep 3 — 2D robustness map (P1, T = 8 ns)")
    grid = sweep_2d()
    for beta in [0.0, 0.5]:
        print(f"\n  β = {beta:.2f}")
        sub = [r for r in grid if r["beta"] == beta]
        A_vals = sorted(set(r["A_scale"] for r in sub))
        d_vals = sorted(set(r["detuning_MHz"] for r in sub))
        print(f"  {'A_scale':>8}  " +
              "  ".join(f"δ={d:>6.1f}" for d in d_vals))
        for A_s in A_vals:
            cells = []
            for d in d_vals:
                m = [r for r in sub
                     if r["A_scale"] == A_s and r["detuning_MHz"] == d]
                cells.append(f"{m[0]['P1']:8.4f}" if m else f"{'--':>8}")
            print(f"  {A_s:>8.3f}  " + "  ".join(cells))
    print()

    # --- artifact ---
    out_dir = ROOT / "experiments" / "pulse_physics" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc)\
        .strftime("%Y%m%dT%H%M%SZ")
    outfile = out_dir / f"drag_robustness_{stamp}.json"

    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        git_hash = None

    artifact = {
        "experiment": "drag_robustness",
        "block": "A2_pulse_level_physics",
        "hardware": {
            "alpha_rad_per_ns": ALPHA, "alpha_GHz": ALPHA / (2 * np.pi),
            "T1_ns": T1_NS, "T2_ns": T2_NS,
        },
        "fixed": {"T_ns": T_FIXED, "dt_ns": DT_NS,
                  "detuning_sign_convention": "δ = ω_q − ω_drive"},
        "sweeps": {
            "amplitude": amp,
            "detuning": det,
            "2d": grid,
        },
        "robustness_regions_p1_gt_0p90": {
            "amplitude": robustness_region(amp),
            "detuning": robustness_region(det),
            "2d": robustness_region(grid),
        },
        "git_commit": git_hash,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "numpy_version": np.__version__,
    }
    with open(outfile, "w") as f:
        json.dump(artifact, f, indent=2)
    print(f"[OK] Artifact written: {outfile.relative_to(ROOT)}")
    print(f"     Total simulations: {len(amp) + len(det) + len(grid)}")


if __name__ == "__main__":
    main()
