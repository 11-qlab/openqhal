#!/usr/bin/env python3
"""
Block A5: waveform comparison v2 — fixes two bugs from A4.

Fix 1: sech normalization.
    ∫₀ᵀ A·sech(6(t−T/2)/T) dt = A·T·0.4904  → A = π/(0.4904·T)
    (A4 used 0.981, factor-of-2 error, gave π/2 pulses)

Fix 2: δ search range.
    extended from [-50, +5] to [-150, +20] MHz, 40-point coarse + 25-point fine.
    At T=4 the AC Stark shift is ~4× that at T=8, so δ_opt ≈ −80–90 MHz.

New: for DRAG, also search β ∈ {0.0, 0.25, 0.5, 0.75, 1.0} jointly with δ.
    A4 fixed β=0.5; the true optimum may not be there.
"""
import sys, json, datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from physics import (
    gaussian_pi_pulse_amplitude, gaussian_envelope, drag_envelope,
    transmon_hamiltonian, integrate_density_matrix,
)

ALPHA = -0.33 * 2 * np.pi
N_DIAG = np.diag([0.0, 1.0, 2.0]).astype(complex)
DT = 0.005

SECH_INT = 0.4904    # ∫₀¹ sech(6(u−1/2)) du


def norm_amplitude(wf, T):
    if wf == "gaussian":
        return gaussian_pi_pulse_amplitude(T, T / 6.0)
    if wf == "hann":
        return 2.0 * np.pi / T                    # ∫ A/2(1−cos) dt = A·T/2
    if wf == "sech":
        return np.pi / (SECH_INT * T)             # ← FIXED (was 0.981)
    if wf == "drag":
        return gaussian_pi_pulse_amplitude(T, T / 6.0)
    raise ValueError(wf)


def drive_op(wf, T, A, beta, t):
    if wf == "gaussian":
        return transmon_hamiltonian(gaussian_envelope(t, T, A, T / 6.0), 0.0, ALPHA, 3)
    if wf == "hann":
        OI = A * 0.5 * (1.0 - np.cos(2.0 * np.pi * t / T))
        return transmon_hamiltonian(OI, 0.0, ALPHA, 3)
    if wf == "sech":
        OI = A / np.cosh(6.0 / T * (t - T / 2.0))
        return transmon_hamiltonian(OI, 0.0, ALPHA, 3)
    if wf == "drag":
        OI, OQ = drag_envelope(t, T, A, T / 6.0, beta, ALPHA)
        return transmon_hamiltonian(OI, OQ, ALPHA, 3)


def simulate(wf, T, beta, delta_MHz):
    A = norm_amplitude(wf, T)
    delta = delta_MHz * 2.0 * np.pi / 1000.0
    def H(t):
        return drive_op(wf, T, A, beta, t) + delta * N_DIAG
    rho0 = np.zeros((3, 3), dtype=complex); rho0[0, 0] = 1.0
    rho_f = integrate_density_matrix(H, rho0, T, DT, L_ops=None, n_levels=3)
    return {
        "P0": float(np.real(rho_f[0, 0])),
        "P1": float(np.real(rho_f[1, 1])),
        "leak": float(np.real(rho_f[2, 2])),
    }


def search_delta(wf, T, beta, d_lo=-150.0, d_hi=20.0,
                 n_coarse=30, n_fine=25):
    d_c = np.linspace(d_lo, d_hi, n_coarse)
    coarse = [(d, simulate(wf, T, beta, d)) for d in d_c]
    d0 = max(coarse, key=lambda x: x[1]["P1"])[0]
    half = (d_hi - d_lo) / (2.0 * (n_coarse - 1))
    d_f = np.linspace(d0 - half, d0 + half, n_fine)
    fine = [(d, simulate(wf, T, beta, d)) for d in d_f]
    return max(fine, key=lambda x: x[1]["P1"])


def main():
    T_grid = [4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0]
    betas = [0.0, 0.25, 0.5, 0.75, 1.0]

    print("Block A5 — waveform comparison v2 (sech fixed, δ range extended)")
    print(f"  α = {ALPHA:+.4f} rad/ns   T1,T2 = off (coherent limit)")
    print(f"  δ search: [-150, +20] MHz  (30 coarse + 25 fine)")
    print(f"  DRAG: β ∈ {betas} searched jointly with δ")
    print()

    all_results = {}
    for T in T_grid:
        print(f"T = {T:.1f} ns")
        print(f"  {'waveform':>10}  {'β':>5}  {'A_peak':>8}  "
              f"{'δ_opt':>9}  {'P1_max':>9}  {'leak':>10}")
        per_T = {}
        for wf in ["gaussian", "hann", "sech"]:
            A = norm_amplitude(wf, T)
            d_opt, r = search_delta(wf, T, 0.0)
            per_T[wf] = {"A": float(A), "beta": 0.0,
                         "delta_opt": float(d_opt), **r}
            print(f"  {wf:>10}  {'—':>5}  {A:>8.4f}  "
                  f"{d_opt:>+9.2f}  {r['P1']:>9.6f}  {r['leak']:>10.3e}")
        # DRAG: joint β × δ
        A = norm_amplitude("drag", T)
        best = None
        for beta in betas:
            d_opt, r = search_delta("drag", T, beta)
            if best is None or r["P1"] > best[2]["P1"]:
                best = (beta, d_opt, r)
        beta_b, d_b, r_b = best
        per_T["drag"] = {"A": float(A), "beta": float(beta_b),
                         "delta_opt": float(d_b), **r_b}
        print(f"  {'drag':>10}  {beta_b:>5.2f}  {A:>8.4f}  "
              f"{d_b:>+9.2f}  {r_b['P1']:>9.6f}  {r_b['leak']:>10.3e}")
        all_results[T] = per_T
        print()

    print("=" * 82)
    print("Summary — winner at each T, with parameters")
    print("=" * 82)
    print(f"  {'T (ns)':>8}  {'winner':>10}  {'β':>5}  {'δ_opt':>9}  "
          f"{'P1_max':>9}  {'ΔP1 vs Gaussian':>16}")
    for T in T_grid:
        per_T = all_results[T]
        gauss = per_T["gaussian"]
        best_wf = max(per_T, key=lambda w: per_T[w]["P1"])
        best = per_T[best_wf]
        delta = best["P1"] - gauss["P1"]
        print(f"  {T:>8.1f}  {best_wf:>10}  {best['beta']:>5.2f}  "
              f"{best['delta_opt']:>+9.2f}  {best['P1']:>9.6f}  {delta:>+16.6f}")
    print()

    out_dir = ROOT / "experiments" / "pulse_physics" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    artifact = {
        "experiment": "waveform_comparison_v2",
        "block": "A5",
        "notes": "fixes A4 sech normalization and δ range bugs",
        "hardware": {"alpha_rad_per_ns": ALPHA},
        "dt_ns": DT,
        "T_grid_ns": T_grid,
        "betas_searched": betas,
        "results": {str(k): v for k, v in all_results.items()},
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    f = out_dir / f"waveform_comp_v2_{stamp}.json"
    with open(f, "w") as fh:
        json.dump(artifact, fh, indent=2)
    print(f"[OK] artifact: {f.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
