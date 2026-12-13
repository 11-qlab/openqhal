#!/usr/bin/env python3
"""
Block G2 — Does robust optimization actually buy robustness?

G1 showed: Fourier (robust-optimized) beats DRAG by 0.45 pts on a
9-point cloud.  But the gain was the SAME at nominal as at robust, which
suggests the win comes from Fourier-family flexibility, not from
robust optimization.

G2 tests three specific things:

  1. Nominal-Fourier vs robust-Fourier:
     Optimize Fourier for P1 at (A=1.0, δ_unc=0) only.
     Compare to G1's robust-optimized Fourier on the cloud.
     If robust > nominal on cloud → robust optimization works.
     If robust ≈ nominal        → Fourier flexibility is the win.

  2. Out-of-cloud generalization:
     Test both Fourier variants on adversarial points outside the
     training cloud: A_scale ∈ {0.94, 1.06}, δ_unc ∈ {±10 MHz}.
     If robust Fourier > nominal Fourier here → real robustness gain.

  3. Leave-one-out cross-validation:
     Fit robust Fourier on 8 cloud points, evaluate on the 9th.
     Repeat 9 times.  Report CV mean.
     If CV mean << in-sample mean → overfitting the cloud.
"""
from __future__ import annotations
import datetime, hashlib, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from physics import (
    gaussian_pi_pulse_amplitude, drag_envelope,
    transmon_hamiltonian, integrate_density_matrix,
)

ALPHA = -0.33 * 2.0 * np.pi
N_DIAG = np.diag([0.0, 1.0, 2.0]).astype(complex)
T = 6.0
SIGMA = T / 6.0
DT = 0.01
DELTA_CALIB = 21.39
N_HARM = 3

A_SCALES = (0.97, 1.00, 1.03)
DELTA_UNC = (-5.0, 0.0, 5.0)
CLOUD = [(a, d) for a in A_SCALES for d in DELTA_UNC]
ADVERSARIAL = [(0.94, -10.0), (0.94, +10.0), (1.06, -10.0), (1.06, +10.0)]


def sim_p1(env_I, env_Q, delta_phys_MHz):
    delta = delta_phys_MHz * 2.0 * np.pi / 1000.0
    def H(t):
        return (transmon_hamiltonian(env_I(t), env_Q(t), ALPHA, 3)
                + delta * N_DIAG)
    rho = np.zeros((3, 3), dtype=complex); rho[0, 0] = 1.0
    rho = integrate_density_matrix(H, rho, T, DT, L_ops=None, n_levels=3)
    return float(np.real(rho[1, 1]))


def drag_envs(beta):
    A = gaussian_pi_pulse_amplitude(T, SIGMA)
    def eI(t):
        OI, _ = drag_envelope(t, T, A, SIGMA, beta, ALPHA)
        return OI
    def eQ(t):
        _, OQ = drag_envelope(t, T, A, SIGMA, beta, ALPHA)
        return OQ
    return eI, eQ


def fourier_envs(a_coeffs, b_coeffs):
    ts = np.linspace(0.0, T, 1500)
    w = np.exp(-0.5 * ((ts - T/2.0) / SIGMA) ** 2)
    mod = 1.0 + sum(c * np.cos(2.0 * np.pi * (k+1) * ts / T)
                    for k, c in enumerate(a_coeffs))
    integral = float(np.trapezoid(w * mod, ts))
    A = np.pi / max(integral, 1e-9)
    def eI(t):
        ww = np.exp(-0.5 * ((t - T/2.0) / SIGMA) ** 2)
        mm = 1.0 + sum(c * np.cos(2.0 * np.pi * (k+1) * t / T)
                       for k, c in enumerate(a_coeffs))
        return A * ww * mm
    def eQ(t):
        ww = np.exp(-0.5 * ((t - T/2.0) / SIGMA) ** 2)
        mm = sum(c * np.sin(2.0 * np.pi * (k+1) * t / T)
                 for k, c in enumerate(b_coeffs))
        return A * ww * mm
    return eI, eQ


def metrics_on(eI, eQ, points):
    p1s = np.array([sim_p1(lambda t, s=A: s * eI(t),
                            lambda t, s=A: s * eQ(t),
                            DELTA_CALIB + d) for A, d in points])
    return {"mean": float(p1s.mean()), "worst": float(p1s.min()),
            "best": float(p1s.max())}


def optimize_fourier(points, maxiter=400, seed=0, x0_override=None):
    """Optimize Fourier coeffs for mean P1 over `points`."""
    rng = np.random.default_rng(seed)
    if x0_override is not None:
        x0 = np.array(x0_override)
    else:
        x0 = np.array([0.0, 0.0, 0.0, -0.48, 0.08, 0.23]) \
             + rng.normal(0, 0.05, 6)
    def loss(params):
        try:
            eI, eQ = fourier_envs(params[:N_HARM], params[N_HARM:])
            r = metrics_on(eI, eQ, points)
            reg = 0.01 * float(np.sum(params**2))
            return (1.0 - r["mean"]) + reg
        except Exception:
            return 1e6
    res = minimize(loss, x0, method="Nelder-Mead",
                   options={"maxiter": maxiter, "xatol": 1e-5,
                            "fatol": 1e-7})
    return res


def main():
    print("=" * 88)
    print("Block G2 — Robustness validation of G1's Fourier result")
    print("=" * 88)
    print(f"  Cloud ({len(CLOUD)} pts): {A_SCALES} × {DELTA_UNC}")
    print(f"  Adversarial ({len(ADVERSARIAL)} pts, outside cloud)")
    print()

    # ------------------------------------------------------------------
    # Baselines
    # ------------------------------------------------------------------
    print("=" * 84); print("Baselines"); print("=" * 84)
    eI_d, eQ_d = drag_envs(0.80)   # robust-optimal β from G1
    m_drag_cloud = metrics_on(eI_d, eQ_d, CLOUD)
    m_drag_adv   = metrics_on(eI_d, eQ_d, ADVERSARIAL)
    print(f"  DRAG β=0.80")
    print(f"    cloud    mean={m_drag_cloud['mean']:.6f}  "
          f"worst={m_drag_cloud['worst']:.6f}")
    print(f"    adversarial mean={m_drag_adv['mean']:.6f}  "
          f"worst={m_drag_adv['worst']:.6f}")
    print()

    # ------------------------------------------------------------------
    # Test 1: Nominal-Fourier vs Robust-Fourier
    # ------------------------------------------------------------------
    print("=" * 84)
    print("Test 1 — Nominal optimization vs Robust optimization")
    print("=" * 84)
    NOMINAL_POINT = [(1.0, 0.0)]
    print("  Optimizing Fourier on nominal only (A=1.0, δ_unc=0)...")
    res_nom = optimize_fourier(NOMINAL_POINT, maxiter=400, seed=0)
    eI_n, eQ_n = fourier_envs(res_nom.x[:N_HARM], res_nom.x[N_HARM:])
    m_nom_cloud = metrics_on(eI_n, eQ_n, CLOUD)
    m_nom_adv   = metrics_on(eI_n, eQ_n, ADVERSARIAL)
    print(f"    coeffs: cI={np.round(res_nom.x[:N_HARM], 3).tolist()}, "
          f"cQ={np.round(res_nom.x[N_HARM:], 3).tolist()}")
    print(f"    cloud    mean={m_nom_cloud['mean']:.6f}  "
          f"worst={m_nom_cloud['worst']:.6f}")
    print(f"    adversarial mean={m_nom_adv['mean']:.6f}  "
          f"worst={m_nom_adv['worst']:.6f}")
    print()

    print("  Optimizing Fourier on robust cloud (G1 rerun with better init)...")
    res_rob = optimize_fourier(CLOUD, maxiter=500, seed=1)
    eI_r, eQ_r = fourier_envs(res_rob.x[:N_HARM], res_rob.x[N_HARM:])
    m_rob_cloud = metrics_on(eI_r, eQ_r, CLOUD)
    m_rob_adv   = metrics_on(eI_r, eQ_r, ADVERSARIAL)
    print(f"    coeffs: cI={np.round(res_rob.x[:N_HARM], 3).tolist()}, "
          f"cQ={np.round(res_rob.x[N_HARM:], 3).tolist()}")
    print(f"    cloud    mean={m_rob_cloud['mean']:.6f}  "
          f"worst={m_rob_cloud['worst']:.6f}")
    print(f"    adversarial mean={m_rob_adv['mean']:.6f}  "
          f"worst={m_rob_adv['worst']:.6f}")
    print()

    delta_cloud = m_rob_cloud["mean"] - m_nom_cloud["mean"]
    delta_adv   = m_rob_adv["mean"]   - m_nom_adv["mean"]
    print(f"  Robust vs Nominal:")
    print(f"    on cloud    : Δmean = {delta_cloud:+.6f}  "
          f"({100*delta_cloud:+.3f} pts)")
    print(f"    on adversarial: Δmean = {delta_adv:+.6f}  "
          f"({100*delta_adv:+.3f} pts)")
    verdict_1 = "PASS" if delta_cloud > 0.001 else "FAIL"
    verdict_1b = "PASS" if delta_adv > 0.001 else "FAIL"
    print(f"  Verdict — robust > nominal on cloud:       {verdict_1}")
    print(f"           robust > nominal on adversarial:  {verdict_1b}")
    print()

    # ------------------------------------------------------------------
    # Test 2: Leave-one-out cross-validation
    # ------------------------------------------------------------------
    print("=" * 84)
    print("Test 2 — Leave-one-out cross-validation")
    print("=" * 84)
    loo_scores = []
    for i, held_out in enumerate(CLOUD):
        train = [p for j, p in enumerate(CLOUD) if j != i]
        res_i = optimize_fourier(train, maxiter=250, seed=100 + i,
                                  x0_override=res_rob.x)
        eI_i, eQ_i = fourier_envs(res_i.x[:N_HARM], res_i.x[N_HARM:])
        m_i = metrics_on(eI_i, eQ_i, [held_out])
        loo_scores.append(m_i["mean"])
    loo_mean = float(np.mean(loo_scores))
    in_sample = m_rob_cloud["mean"]
    gap = in_sample - loo_mean
    print(f"  In-sample mean     : {in_sample:.6f}")
    print(f"  LOO CV mean        : {loo_mean:.6f}")
    print(f"  Generalization gap : {gap:+.6f}  ({100*gap:+.3f} pts)")
    if abs(gap) < 0.002:
        print(f"  Verdict: no significant overfitting (gap < 0.2 pts)")
    elif gap > 0.005:
        print(f"  Verdict: OVERFIT — the in-sample gain won't transfer")
    else:
        print(f"  Verdict: mild overfitting, gain partially generalizes")
    print()

    # ------------------------------------------------------------------
    # Test 3: Physical sanity of the robust-Fourier waveform
    # ------------------------------------------------------------------
    print("=" * 84)
    print("Test 3 — Physical sanity of the robust-Fourier waveform")
    print("=" * 84)
    ts = np.linspace(0, T, 300)
    envI = np.array([eI_r(float(t)) for t in ts])
    envQ = np.array([eQ_r(float(t)) for t in ts])
    print(f"  Ω_I: min={envI.min():+.4f}, max={envI.max():+.4f}  "
          f"{'NEGATIVE' if envI.min() < 0 else 'non-negative'}")
    print(f"  Ω_Q: min={envQ.min():+.4f}, max={envQ.max():+.4f}")
    print(f"  |Ω_Q| peak / |Ω_I| peak = "
          f"{np.abs(envQ).max() / max(np.abs(envI).max(), 1e-9):.3f}")
    if envI.min() < 0:
        print(f"  ⚠  Ω_I goes negative — the pulse envelope has "
              f"phase flips; achievable but unusual")
    print()

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("=" * 84)
    print("Summary")
    print("=" * 84)
    print(f"  DRAG β=0.80 (best robust) cloud mean:  {m_drag_cloud['mean']:.6f}")
    print(f"  Fourier nominal      cloud mean:       {m_nom_cloud['mean']:.6f}")
    print(f"  Fourier robust       cloud mean:       {m_rob_cloud['mean']:.6f}")
    print(f"  Fourier robust       LOO CV mean:      {loo_mean:.6f}")
    print()

    fourier_any = max(m_nom_cloud["mean"], m_rob_cloud["mean"])
    print(f"  Fourier over DRAG  (in-sample):        "
          f"{100*(fourier_any - m_drag_cloud['mean']):+.3f} pts")
    print(f"  Fourier over DRAG  (LOO CV):           "
          f"{100*(loo_mean - m_drag_cloud['mean']):+.3f} pts")
    print()
    print("  Interpretation:")
    if delta_cloud < 0.001 and delta_adv < 0.001:
        print("    Robust optimization adds nothing over nominal optimization.")
        print("    → Fourier family wins because it's more expressive than DRAG,")
        print("      not because robustness was optimized for.")
        print("    → Audit §2.G claim 'prioritize robustness' is NOT validated;")
        print("      the gain comes from waveform-family expressiveness.")
    else:
        print("    Robust optimization genuinely helps.")
        print("    → Audit §2.G claim 'prioritize robustness' is validated.")
    if gap > 0.005:
        print(f"    BUT: LOO CV drops {100*gap:.2f} pts vs in-sample — the")
        print(f"    specific waveform may not transfer to new points.")
        print(f"    The mechanism (Fourier expressiveness) is real; the")
        print(f"    particular coefficients are overfit.")

    # ------------------------------------------------------------------
    # Artifact
    # ------------------------------------------------------------------
    out_dir = ROOT / "experiments" / "pulse_discovery" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_now = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"g2_validation_{ts_now.strftime('%Y%m%dT%H%M%SZ')}.json"
    artifact = {
        "experiment": "robustness_validation",
        "block": "G2",
        "baseline_drag": {"beta": 0.80,
                           "cloud": m_drag_cloud,
                           "adversarial": m_drag_adv},
        "fourier_nominal": {
            "coeffs_I": res_nom.x[:N_HARM].tolist(),
            "coeffs_Q": res_nom.x[N_HARM:].tolist(),
            "cloud": m_nom_cloud, "adversarial": m_nom_adv,
        },
        "fourier_robust": {
            "coeffs_I": res_rob.x[:N_HARM].tolist(),
            "coeffs_Q": res_rob.x[N_HARM:].tolist(),
            "cloud": m_rob_cloud, "adversarial": m_rob_adv,
        },
        "test_1_robust_vs_nominal": {
            "delta_cloud": delta_cloud, "delta_adv": delta_adv,
            "robust_better_on_cloud": bool(delta_cloud > 0.001),
            "robust_better_on_adv": bool(delta_adv > 0.001),
        },
        "test_2_loo": {
            "in_sample_mean": in_sample,
            "loo_mean": loo_mean, "gap": gap,
        },
        "test_3_sanity": {
            "envI_min": float(envI.min()), "envI_max": float(envI.max()),
            "envQ_min": float(envQ.min()), "envQ_max": float(envQ.max()),
        },
        "timestamp_utc": ts_now.isoformat(),
    }
    with open(outfile, "w") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print(f"\n[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
