#!/usr/bin/env python3
"""
Block B14 v9 — Ramsey calibration with corrected operating point and
joint Fisher uncertainty.

Fixes two remaining issues from B14 metadata repair:
  1. Operating-point criterion: use argmax(contrast), not argmin(RMS).
     contrast directly measures the π/2 pulse's ability to prepare |+⟩
     (the pulse fidelity); RMS measures fit quality.
  2. Cramér-Rao lower bound: compute joint 4-parameter Fisher for
     [Δ, A, φ, C] and use σ_Δ = sqrt((F⁻¹)_00), not the
     diagonal-only F_ΔΔ that assumes nuisances are known.

Also labels results as synthetic (per B14 metadata repair issue 3).

Structure identical to ramsey_v8.py:
  Part A: δ_prog scan, pick operating point by argmax(contrast)
  Part B: signed Δ recovery at the argmax-contrast operating point
  Part C: β observables at the argmax-contrast operating point

Model:
  X(τ) = C - A·cos(ωτ + φ)    with ω = Δ·2π/1000  (Δ in MHz, τ in ns)
  Y(τ) = C - A·sin(ωτ + φ)
  Observations: binomial at N = 4000 shots per τ, per quadrature.

Fisher for [Δ, A, φ, C]:
  F_ij = Σ_τ N · [ (∂p_X/∂θ_i)(∂p_X/∂θ_j)/(p_X(1-p_X))
                 + (∂p_Y/∂θ_i)(∂p_Y/∂θ_j)/(p_Y(1-p_Y)) ]
  σ_Δ  = sqrt((F⁻¹)_00)
"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from physics import (
    gaussian_pi_pulse_amplitude, drag_envelope,
    transmon_hamiltonian, integrate_density_matrix,
)

ALPHA = -0.33 * 2.0 * np.pi
N_DIAG = np.diag([0.0, 1.0, 2.0]).astype(complex)
DT = 0.005

T_CAL = 6.0
DELTA_PI_OPT_MHz = +21.39
BETA_REF = 0.80

TAU_NS = np.linspace(0.0, 400.0, 80)
N_SHOTS = 4000

DELTA_PROG_SCAN = [-50.0, -37.0, -25.0, -20.0, -15.0, -10.0, -5.0, 0.0]
DELTA_TRUTHS_B = [+7.0, -7.0, +20.0, -20.0, +35.0, -35.0]
BETA_SCAN_C = np.arange(0.40, 1.21, 0.10)

RMS_GOOD = 0.02
AMP_MAX = 0.50
MIN_CONTRAST = 0.30
EPS = 1e-9
NYQUIST_MHz = 1000.0 / (2.0 * (TAU_NS[1] - TAU_NS[0]))


def _safe_seed(*args) -> int:
    s = 42
    for a in args:
        s = (s * 1000003 + abs(int(round(a * 100)))) % (2**31 - 1)
    return int(s)


# ── Physics (identical to v8) ────────────────────────────────────────
def evolve_pi_half(rho, T, beta, delta_phys_MHz, phase_rad=0.0):
    sigma = T / 6.0
    A_half = gaussian_pi_pulse_amplitude(T, sigma) / 2.0
    delta = delta_phys_MHz * 2.0 * np.pi / 1000.0
    def H(t):
        OI, OQ = drag_envelope(t, T, A_half, sigma, beta, ALPHA)
        if phase_rad != 0.0:
            c, s = float(np.cos(phase_rad)), float(np.sin(phase_rad))
            OI, OQ = OI * c - OQ * s, OI * s + OQ * c
        return transmon_hamiltonian(OI, OQ, ALPHA, 3) + delta * N_DIAG
    return integrate_density_matrix(H, rho, T, DT, L_ops=None, n_levels=3)


def evolve_free(rho, tau_ns, delta_phys_MHz):
    delta = delta_phys_MHz * 2.0 * np.pi / 1000.0
    phases = np.exp(-1j * delta * tau_ns * np.array([0.0, 1.0, 2.0]))
    U = np.diag(phases).astype(complex)
    return U @ rho @ U.conj().T


def ramsey_state(T, beta, tau_ns, delta_prog_MHz, delta_true_MHz, phase_2):
    delta_phys = delta_prog_MHz + delta_true_MHz
    rho = np.zeros((3, 3), dtype=complex); rho[0, 0] = 1.0
    rho = evolve_pi_half(rho, T, beta, delta_phys, 0.0)
    rho = evolve_free(rho, tau_ns, delta_phys)
    rho = evolve_pi_half(rho, T, beta, delta_phys, phase_2)
    return rho


def measure_ramsey(taus, T, beta, delta_prog, delta_true, rng):
    kX = np.empty(len(taus), dtype=int)
    kY = np.empty(len(taus), dtype=int)
    for i, tau in enumerate(taus):
        rX = ramsey_state(T, beta, float(tau), delta_prog, delta_true, 0.0)
        rY = ramsey_state(T, beta, float(tau), delta_prog, delta_true,
                          np.pi / 2.0)
        pX = float(np.clip(np.real(rX[1, 1]), EPS, 1 - EPS))
        pY = float(np.clip(np.real(rY[1, 1]), EPS, 1 - EPS))
        kX[i] = rng.binomial(N_SHOTS, pX)
        kY[i] = rng.binomial(N_SHOTS, pY)
    return kX, kY


# ── Fit (identical to v8) ────────────────────────────────────────────
def fft_initial_guess(taus, kX, kY, N):
    C0 = 0.5 * (float(np.mean(kX)) + float(np.mean(kY))) / N
    C0 = float(np.clip(C0, 0.10, 0.90))
    zx = C0 - kX / N
    zy = C0 - kY / N
    z = zx + 1j * zy
    z = z - z.mean()
    dt_ns = float(taus[1] - taus[0])
    n_fft = 16 * len(taus)
    spec = np.fft.fft(z, n=n_fft)
    freqs_MHz = np.fft.fftfreq(n_fft, d=dt_ns) * 1000.0
    mask = np.abs(freqs_MHz) <= NYQUIST_MHz
    abs_spec = np.where(mask, np.abs(spec), 0.0)
    peak_idx = int(np.argmax(abs_spec))
    f_guess = float(freqs_MHz[peak_idx])
    phi_guess = float(np.angle(spec[peak_idx]))
    A_guess = float(np.sqrt(2.0) * np.std(z))
    A_guess = float(np.clip(A_guess, 0.05, AMP_MAX - 1e-3))
    return f_guess, A_guess, C0, phi_guess


def _model_xy(params, taus):
    d, A, phi, C = params
    w = d * 2.0 * np.pi / 1000.0
    arg = w * taus + phi
    return C - A * np.cos(arg), C - A * np.sin(arg)


def _neg_log_lik(params, taus, kX, kY, N):
    d, A, phi, C = params
    if abs(d) > 200.0:
        return 1e15
    X, Y = _model_xy((d, A, phi, C), taus)
    X = np.clip(X, EPS, 1.0 - EPS)
    Y = np.clip(Y, EPS, 1.0 - EPS)
    return float(-(binom.logpmf(kX, N, X).sum()
                   + binom.logpmf(kY, N, Y).sum()))


def _normalize_angle(a):
    return float(((a + np.pi) % (2.0 * np.pi)) - np.pi)


def fit_ramsey(taus, kX, kY, N):
    f0, A0, C0, phi_fft = fft_initial_guess(taus, kX, kY, N)
    phi_cands = {_normalize_angle(p) for p in
                 (phi_fft, phi_fft + np.pi, 0.0, np.pi)}
    A_cands = [A0, 0.35, 0.48]
    A_cands = [min(max(a, 0.05), AMP_MAX - 1e-4) for a in A_cands]
    best = None
    for phi_s in phi_cands:
        for A_s in A_cands:
            res = minimize(
                _neg_log_lik, [f0, A_s, phi_s, C0],
                args=(taus, kX, kY, N), method="L-BFGS-B",
                bounds=[(-NYQUIST_MHz, NYQUIST_MHz),
                        (0.0, AMP_MAX), (-4*np.pi, 4*np.pi), (0.0, 1.0)],
                options={"maxiter": 1000, "ftol": 1e-12},
            )
            if res.success and (best is None or res.fun < best.fun):
                best = res
    if best is None:
        raise RuntimeError("All multi-start fits failed")
    d, A, phi, C = best.x
    X_m, Y_m = _model_xy(best.x, taus)
    rms = float(np.sqrt(np.mean((X_m - kX / N)**2
                                + (Y_m - kY / N)**2) / 2.0))
    return {
        "delta_MHz": float(d), "amplitude": float(A),
        "phase_rad": float(phi), "offset": float(C),
        "contrast": float(2.0 * A), "rms_residual": rms,
        "trustworthy": bool(rms < RMS_GOOD and 2.0 * A > MIN_CONTRAST),
    }


# ── JOINT Fisher with nuisance parameters ────────────────────────────
def joint_fisher_4param(taus, d, A, phi, C, N):
    """4-param Fisher for [Δ, A, φ, C]; returns σ_Δ from (F⁻¹)_00.

    Also returns the diagonal-only σ_Δ for comparison (what v8 computed).
    """
    w = d * 2.0 * np.pi / 1000.0
    arg = w * taus + phi
    X = np.clip(C - A * np.cos(arg), EPS, 1 - EPS)
    Y = np.clip(C - A * np.sin(arg), EPS, 1 - EPS)

    # Derivatives of X, Y w.r.t. [Δ, A, φ, C]
    dX_dD = A * np.sin(arg) * (2.0 * np.pi / 1000.0) * taus
    dX_dA = -np.cos(arg)
    dX_dphi = A * np.sin(arg)
    dX_dC = np.ones_like(arg)

    dY_dD = -A * np.cos(arg) * (2.0 * np.pi / 1000.0) * taus
    dY_dA = -np.sin(arg)
    dY_dphi = -A * np.cos(arg)
    dY_dC = np.ones_like(arg)

    dX = np.stack([dX_dD, dX_dA, dX_dphi, dX_dC])   # shape (4, n_tau)
    dY = np.stack([dY_dD, dY_dA, dY_dphi, dY_dC])

    wx = N / (X * (1.0 - X))
    wy = N / (Y * (1.0 - Y))

    F = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            F[i, j] = float(np.sum(wx * dX[i] * dX[j]
                                   + wy * dY[i] * dY[j]))

    # Invert
    try:
        Finv = np.linalg.inv(F)
    except np.linalg.LinAlgError:
        return float("nan"), float("nan"), F

    sigma_delta_joint = float(np.sqrt(max(Finv[0, 0], 0.0)))
    sigma_delta_diag = float(1.0 / np.sqrt(max(F[0, 0], 1e-30)))

    return sigma_delta_joint, sigma_delta_diag, F


# ── Parts A / B / C ──────────────────────────────────────────────────
def part_A():
    print("=" * 88)
    print("Part A — δ_prog scan with contrast-based operating-point criterion")
    print("=" * 88)
    print(f"  Fixed: Δ_truth = +7.0 MHz, T = {T_CAL} ns, β = {BETA_REF:.2f}")
    print(f"  Criterion: argmax(contrast), NOT argmin(RMS)")
    print()
    print(f"  {'δ_prog':>8}  {'δ_phys':>8}  {'FFT f':>8}  {'fit Δ':>9}  "
          f"{'contrast':>9}  {'RMS':>8}  {'trust':>6}")
    scan = {}
    for dp in DELTA_PROG_SCAN:
        rng = np.random.default_rng(_safe_seed(dp))
        kX, kY = measure_ramsey(TAU_NS, T_CAL, BETA_REF, dp, +7.0, rng)
        fit = fit_ramsey(TAU_NS, kX, kY, N_SHOTS)
        dp_phys = dp + 7.0
        err = abs(fit["delta_MHz"] - dp_phys)
        scan[dp] = {
            "delta_phys_MHz": dp_phys,
            "fit_delta_MHz": fit["delta_MHz"],
            "err_MHz": err,
            "contrast": fit["contrast"],
            "rms": fit["rms_residual"],
            "trustworthy": fit["trustworthy"],
        }
        print(f"  {dp:>+8.1f}  {dp_phys:>+8.2f}  {fit['delta_MHz']:>+9.3f}  "
              f"{fit['contrast']:>9.4f}  {fit['rms_residual']:>8.4f}  "
              f"{'Y' if fit['trustworthy'] else 'n':>6}")

    # Operating point by argmax contrast (among trustworthy)
    good = [k for k in scan if scan[k]["trustworthy"]]
    if not good:
        print("\n  No trustworthy fits — cannot select operating point")
        return scan, None
    dp_best = max(good, key=lambda k: scan[k]["contrast"])
    print()
    print(f"  → contrast-max δ_prog = {dp_best:+.1f} MHz")
    print(f"     fit Δ = {scan[dp_best]['fit_delta_MHz']:+.3f}, "
          f"contrast = {scan[dp_best]['contrast']:.4f}, "
          f"rms = {scan[dp_best]['rms']:.4f}")
    print(f"  Physical prediction: δ_prog ≈ δ_opt(π/2) − Δ_true "
          f"= +5.35 − 7 = −1.65 MHz")
    print()
    return scan, dp_best


def part_B(dp_best):
    if dp_best is None:
        print("Part B — SKIPPED (no valid operating point)\n")
        return {}
    print("=" * 88)
    print(f"Part B — signed Δ recovery at contrast-max δ_prog = {dp_best:+.1f}")
    print("=" * 88)
    print(f"  {'truth':>8}  {'δ_phys':>9}  {'fit Δ':>9}  {'Δ_est':>9}  "
          f"{'err':>8}  {'sign':>5}  {'contrast':>9}  "
          f"{'σ_Δ_joint':>10}  {'σ_Δ_diag':>10}")
    out = {}
    for dt in DELTA_TRUTHS_B:
        rng = np.random.default_rng(_safe_seed(dp_best, dt))
        kX, kY = measure_ramsey(TAU_NS, T_CAL, BETA_REF, dp_best, dt, rng)
        fit = fit_ramsey(TAU_NS, kX, kY, N_SHOTS)
        delta_est = fit["delta_MHz"] - dp_best
        sign_ok = fit["trustworthy"] and np.sign(delta_est) == np.sign(dt)

        sigma_j, sigma_d, F = joint_fisher_4param(
            TAU_NS, fit["delta_MHz"], fit["amplitude"],
            fit["phase_rad"], fit["offset"], N_SHOTS)

        out[float(dt)] = {
            "delta_phys_MHz": dp_best + dt,
            "fit_f_MHz": fit["delta_MHz"],
            "delta_est_MHz": delta_est,
            "err_MHz": delta_est - dt,
            "sign_correct": bool(sign_ok),
            "contrast": fit["contrast"],
            "rms": fit["rms_residual"],
            "trustworthy": fit["trustworthy"],
            "sigma_delta_joint_MHz": sigma_j,
            "sigma_delta_diag_MHz": sigma_d,
        }
        print(f"  {dt:>+8.2f}  {dp_best+dt:>+9.2f}  {fit['delta_MHz']:>+9.3f}  "
              f"{delta_est:>+9.3f}  {delta_est-dt:>+8.3f}  "
              f"{'✓' if sign_ok else '—':>5}  {fit['contrast']:>9.4f}  "
              f"{sigma_j:>10.4f}  {sigma_d:>10.4f}")

    good = [v for v in out.values() if v["trustworthy"]]
    print(f"\n  {len(good)}/{len(out)} trustworthy")
    if good:
        ratios = [v["sigma_delta_joint_MHz"] / max(v["sigma_delta_diag_MHz"], 1e-15)
                  for v in good]
        print(f"  Joint/diag σ_Δ ratio: mean {np.mean(ratios):.3f}, "
              f"range [{min(ratios):.3f}, {max(ratios):.3f}]")
        print(f"  (v8 reported diag-only; joint is larger by this factor)")
    print()
    return out


def part_C(dp_best):
    if dp_best is None:
        print("Part C — SKIPPED\n")
        return {}
    print("=" * 88)
    print(f"Part C — β observables at contrast-max δ_prog = {dp_best:+.1f}")
    print("=" * 88)
    print(f"  {'β':>5}  {'P1(π)':>10}  {'contrast':>10}  "
          f"{'RMS':>8}  {'trust':>6}")
    p1_s, c_s, trust_s = [], [], []
    for b in BETA_SCAN_C:
        # P1 of a π pulse (single pulse, not Ramsey)
        sigma_p = T_CAL / 6.0
        A_p = gaussian_pi_pulse_amplitude(T_CAL, sigma_p)
        delta = DELTA_PI_OPT_MHz * 2.0 * np.pi / 1000.0
        def H_pi(t):
            OI, OQ = drag_envelope(t, T_CAL, A_p, sigma_p,
                                     float(b), ALPHA)
            return transmon_hamiltonian(OI, OQ, ALPHA, 3) + delta * N_DIAG
        rho = np.zeros((3, 3), dtype=complex); rho[0, 0] = 1.0
        rho = integrate_density_matrix(H_pi, rho, T_CAL, DT,
                                        L_ops=None, n_levels=3)
        p1 = float(np.real(rho[1, 1]))
        rng = np.random.default_rng(_safe_seed(b, 777))
        kX, kY = measure_ramsey(TAU_NS, T_CAL, float(b), dp_best, +7.0, rng)
        fit = fit_ramsey(TAU_NS, kX, kY, N_SHOTS)
        p1_s.append(p1); c_s.append(fit["contrast"]); trust_s.append(fit["trustworthy"])
        print(f"  {b:>5.2f}  {p1:>10.6f}  {fit['contrast']:>10.4f}  "
              f"{fit['rms_residual']:>8.4f}  "
              f"{'Y' if fit['trustworthy'] else 'n':>6}")

    p1_s = np.array(p1_s); c_s = np.array(c_s); trust_s = np.array(trust_s)
    b_p1 = float(BETA_SCAN_C[np.argmax(p1_s)])
    if trust_s.any():
        idx = np.where(trust_s)[0]
        c_good = c_s[idx]
        c_spread = float(c_good.max() - c_good.min())
        b_c = float(BETA_SCAN_C[idx[np.argmax(c_good)]])
    else:
        c_spread = float("nan"); b_c = float("nan")

    print(f"\n  β_P1      = {b_p1:.2f}")
    print(f"  β_contrast = {b_c:.2f}  spread = {c_spread:.4f}")
    if not np.isnan(c_spread) and c_spread < 0.05:
        print(f"  → contrast is FLAT in β (spread < 0.05)")
        print(f"    Confirms contrast is not a β observable")
    print()
    return {"beta_scan": BETA_SCAN_C.tolist(),
            "p1": p1_s.tolist(), "contrast": c_s.tolist(),
            "trustworthy": trust_s.tolist(),
            "beta_from_P1": b_p1, "beta_from_contrast": b_c,
            "contrast_spread": c_spread}


def main():
    print("=" * 88)
    print("Block B14 v9 — Ramsey with argmax-contrast criterion and joint Fisher")
    print("=" * 88)
    print(f"  Nyquist: {NYQUIST_MHz:.1f} MHz")
    print(f"  Data source: SYNTHETIC (physics.transmon DM simulation)")
    print(f"  Hardware validation: not attempted")
    print(f"  Criterion: argmax(contrast) — physical, not argmin(RMS) — fit-quality")
    print(f"  Uncertainty: joint 4-param Fisher (Δ, A, φ, C) with nuisances")
    print()

    scan, dp_best = part_A()
    res_B = part_B(dp_best)
    res_C = part_C(dp_best)

    print("=" * 88)
    print("Summary")
    print("=" * 88)
    if dp_best is not None:
        good_A = [k for k in scan if scan[k]["trustworthy"]]
        n_B = sum(1 for v in res_B.values() if v["trustworthy"])
        print(f"  Part A: {len(good_A)}/{len(scan)} trustworthy")
        print(f"  contrast-max δ_prog = {dp_best:+.1f} MHz  "
              f"(physical prediction ~ -1.65 MHz)")
        print(f"  Part B: {n_B}/{len(res_B)} trustworthy")
        print(f"  Part C: β_P1={res_C['beta_from_P1']:.2f}, "
              f"β_contrast={res_C['beta_from_contrast']:.2f}")
    print()

    out_dir = ROOT / "experiments" / "calibration" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"ramsey_v9_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"

    artifact = {
        "experiment": "ramsey_v9_corrected",
        "block": "B14_v9",
        "supersedes": ["ramsey_v8_*.json (withdrawn operating point)"],
        "data_source": "synthetic_simulation",
        "hardware_validation": "not_attempted",
        "hardware_requirements": {
            "shots_per_tau": N_SHOTS,
            "tau_grid_points": len(TAU_NS),
            "tau_range_ns": [float(TAU_NS[0]), float(TAU_NS[-1])],
            "measurement_channels": ["X_ramsey", "Y_ramsey"],
            "hardware_precision_target_MHz": 0.005,
        },
        "config": {
            "T_cal_ns": T_CAL, "delta_pi_opt_MHz": DELTA_PI_OPT_MHz,
            "beta_ref": BETA_REF,
            "tau_grid_ns": [float(TAU_NS[0]), float(TAU_NS[-1]), len(TAU_NS)],
            "n_shots": N_SHOTS,
            "nyquist_MHz": float(NYQUIST_MHz),
            "rms_good": RMS_GOOD,
            "min_contrast": MIN_CONTRAST,
        },
        "part_A": {str(k): v for k, v in scan.items()},
        "operating_point_criterion": "argmax_contrast",
        "delta_prog_best_MHz": dp_best,
        "physical_prediction_MHz": -1.65,
        "part_B": {str(k): v for k, v in res_B.items()},
        "part_C": res_C,
        "corrections_from_v8": {
            "operating_point": (
                "v8 used argmin(RMS) = -25 MHz (fit-quality criterion). "
                f"v9 uses argmax(contrast) = {dp_best:+.1f} MHz "
                "(physical criterion). Physical prediction: ~-1.65 MHz."
            ),
            "uncertainty": (
                "v8 computed CRLB σ_Δ with only F_ΔΔ, assuming A, φ, C "
                "known. v9 computes 4-param joint Fisher for [Δ, A, φ, C] "
                "and uses σ_Δ = sqrt((F⁻¹)_00)."
            ),
            "data_source_label": (
                "v9 explicitly labels data_source=synthetic_simulation "
                "and lists hardware validation requirements."
            ),
        },
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print(f"[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
