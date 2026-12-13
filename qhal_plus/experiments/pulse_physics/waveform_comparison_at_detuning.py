#!/usr/bin/env python3
"""
Block A4: waveform comparison at optimal detuning across pulse durations.

Question: once (A, δ) are calibrated per waveform, does any waveform
beat the plain Gaussian?  A3 showed Gaussian+δ* beats Gaussian+DRAG.
Here we test whether that is true for the broader waveform family.

For each (T, waveform) we find δ_opt and P1_max with no decoherence,
then compare across waveforms at each T.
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


def norm_amplitude(wf, T):
    """Amplitude A such that ∫Ω(t) dt = π for each waveform."""
    if wf == "gaussian":
        return gaussian_pi_pulse_amplitude(T, T / 6.0)
    if wf == "hann":
        return 2.0 * np.pi / T                              # ∫ A/2(1−cos) = A·T/2
    if wf == "sech":
        # ∫ A sech(6(t-T/2)/T) dt ≈ 0.981·A·T
        return np.pi / (0.981 * T)
    if wf == "drag":
        return gaussian_pi_pulse_amplitude(T, T / 6.0)      # derivative integrates to 0
    raise ValueError(wf)


def H_at_t(wf, T, A, t):
    """Drive-quadrature operator at time t (no detuning term)."""
    if wf == "gaussian":
        OI = gaussian_envelope(t, T, A, T / 6.0)
        return transmon_hamiltonian(OI, 0.0, ALPHA, 3)
    if wf == "hann":
        OI = A * 0.5 * (1.0 - np.cos(2.0 * np.pi * t / T))
        return transmon_hamiltonian(OI, 0.0, ALPHA, 3)
    if wf == "sech":
        k = 6.0 / T
        OI = A / np.cosh(k * (t - T / 2.0))
        return transmon_hamiltonian(OI, 0.0, ALPHA, 3)
    if wf == "drag":
        OI, OQ = drag_envelope(t, T, A, T / 6.0, 0.5, ALPHA)
        return transmon_hamiltonian(OI, OQ, ALPHA, 3)
    raise ValueError(wf)


def simulate(wf, T, delta_MHz):
    A = norm_amplitude(wf, T)
    delta = delta_MHz * 2.0 * np.pi / 1000.0
    def H(t):
        return H_at_t(wf, T, A, t) + delta * N_DIAG
    rho0 = np.zeros((3, 3), dtype=complex); rho0[0, 0] = 1.0
    rho_f = integrate_density_matrix(H, rho0, T, DT, L_ops=None, n_levels=3)
    return {
        "P0": float(np.real(rho_f[0, 0])),
        "P1": float(np.real(rho_f[1, 1])),
        "leak": float(np.real(rho_f[2, 2])),
    }


def find_delta_opt(wf, T, d_range=(-50.0, 5.0), n_coarse=15, n_fine=15):
    d_c = np.linspace(*d_range, n_coarse)
    coarse = [(d, simulate(wf, T, d)) for d in d_c]
    d0 = max(coarse, key=lambda x: x[1]["P1"])[0]
    half = (d_range[1] - d_range[0]) / (2.0 * (n_coarse - 1))
    d_f = np.linspace(d0 - half, d0 + half, n_fine)
    fine = [(d, simulate(wf, T, d)) for d in d_f]
    return max(fine, key=lambda x: x[1]["P1"])


def main():
    T_grid = [4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0]
    waveforms = ["gaussian", "hann", "sech", "drag"]

    print("Block A4 — waveform comparison at optimal detuning")
    print(f"  α = {ALPHA:+.4f} rad/ns   T1,T2 = off (coherent limit)")
    print(f"  dt = {DT} ns   δ search: [-50, +5] MHz (coarse+fine)")
    print()

    all_results = {}
    for T in T_grid:
        print(f"T = {T:.1f} ns")
        print(f"  {'waveform':>10}  {'A_peak':>8}  {'δ_opt':>9}  "
              f"{'P1_max':>9}  {'leak':>11}  {'P0':>9}")
        per_T = {}
        for wf in waveforms:
            A = norm_amplitude(wf, T)
            d_opt, r = find_delta_opt(wf, T)
            per_T[wf] = {
                "A_rad_per_ns": float(A),
                "delta_opt_MHz": float(d_opt),
                "P1_max": r["P1"], "leak": r["leak"], "P0": r["P0"],
            }
            print(f"  {wf:>10}  {A:>8.4f}  {d_opt:>+9.2f}  "
                  f"{r['P1']:>9.6f}  {r['leak']:>11.3e}  {r['P0']:>9.6f}")
        all_results[T] = per_T
        print()

    print("=" * 78)
    print("Summary — winner at each T")
    print("=" * 78)
    print(f"  {'T (ns)':>8}  {'winner':>10}  {'P1_max':>9}  "
          f"{'δ_opt (MHz)':>12}  {'ΔP1 vs Gaussian':>16}")
    for T in T_grid:
        per_T = all_results[T]
        gauss = per_T["gaussian"]
        best_wf = max(per_T, key=lambda w: per_T[w]["P1_max"])
        best = per_T[best_wf]
        delta = best["P1_max"] - gauss["P1_max"]
        print(f"  {T:>8.1f}  {best_wf:>10}  {best['P1_max']:>9.6f}  "
              f"{best['delta_opt_MHz']:>+12.2f}  {delta:>+16.6f}")
    print()

    out_dir = ROOT / "experiments" / "pulse_physics" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    artifact = {
        "experiment": "waveform_comparison_at_detuning",
        "block": "A4",
        "hardware": {"alpha_rad_per_ns": ALPHA},
        "dt_ns": DT,
        "T_grid_ns": T_grid,
        "waveforms": waveforms,
        "results": {str(k): v for k, v in all_results.items()},
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    f = out_dir / f"waveform_comp_{stamp}.json"
    with open(f, "w") as fh:
        json.dump(artifact, fh, indent=2)
    print(f"[OK] artifact: {f.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
