#!/usr/bin/env python3
"""
Block A-CR v3 — cross-resonance Hamiltonian (RWA-frame fix).

v1 bug: Hamiltonian used absolute frequencies (ω₀=31.4 rad/ns) with
baseband drives → drive 5 GHz off-resonance → P1=0 everywhere.

v2 fix: work in RWA frame rotating at ω₀.
  - q0: |0⟩↔|1⟩ resonant (ω_q0 − ω₀ = 0)
  - q1: |0⟩↔|1⟩ detuned by Δ = ω₁ − ω₀ = 200 MHz
  - Both: |1⟩↔|2⟩ detuned by α from own |0⟩↔|1⟩
  - Drives: q0 at ω₀ (baseband in frame);
            q1 at ω₁ = ω₀ + Δ (envelope × exp(iΔt))
"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from physics import gaussian_pi_pulse_amplitude, gaussian_envelope

ALPHA = -0.33 * 2.0 * np.pi
DT = 0.005
T_PI = 6.0
SIGMA_PI = T_PI / 6.0

I3 = np.eye(3, dtype=complex)
I9 = np.eye(9, dtype=complex)


def op1_2q(op, q):
    return np.kron(op, I3) if q == 0 else np.kron(I3, op)


def n_op():
    return np.diag([0.0, 1.0, 2.0]).astype(complex)


def a_op():
    a = np.zeros((3, 3), dtype=complex)
    a[0, 1] = 1.0
    a[1, 2] = np.sqrt(2.0)
    return a


def x_op():
    a = a_op()
    return a + a.conj().T


def y_op():
    a = a_op()
    return 1j * (a.conj().T - a)


def p1_proj():
    return np.diag([0.0, 1.0, 0.0]).astype(complex)


def build_cr_H_RWA(J_MHz, drive_q0=None, drive_q1=None,
                    delta_MHz=200.0, alpha_MHz=-330.0):
    """RWA-frame two-qubit Hamiltonian with ZZ coupling."""
    J = J_MHz * 2.0 * np.pi / 1000.0
    delta = delta_MHz * 2.0 * np.pi / 1000.0
    alpha = alpha_MHz * 2.0 * np.pi / 1000.0

    n0 = op1_2q(n_op(), 0)
    n1 = op1_2q(n_op(), 1)

    # q0 in RWA at ω₀: energies [0, 0, α]
    H_q0 = (alpha / 2.0) * (n0 @ (n0 - I9))
    # q1 in RWA at ω₀ (q1 at ω₁ = ω₀ + Δ): energies [0, Δ, 2Δ + α]
    H_q1 = delta * n1 + (alpha / 2.0) * (n1 @ (n1 - I9))
    # ZZ coupling: +J when both in |1⟩
    H_ZZ = J * (op1_2q(p1_proj(), 0) @ op1_2q(p1_proj(), 1))

    X0 = op1_2q(x_op(), 0); Y0 = op1_2q(y_op(), 0)
    X1 = op1_2q(x_op(), 1); Y1 = op1_2q(y_op(), 1)

    def H(t):
        H_static = H_q0 + H_q1 + H_ZZ
        drive = np.zeros((9, 9), dtype=complex)

        if drive_q0 is not None:
            OI, OQ = drive_q0(t)
            drive = drive + 0.5 * OI * X0 + 0.5 * OQ * Y0

        if drive_q1 is not None:
            OI, OQ = drive_q1(t)
            # q1 is at frame + Δ: rotate envelope by exp(i·Δ·t)
            c, s = np.cos(delta * t), np.sin(delta * t)
            drive = drive + 0.5 * OI * (c * X1 - s * Y1) + 0.5 * OQ * (s * X1 + c * Y1)

        return H_static + drive

    return H


def rk4_evolution(H_func, rho0, T, dt):
    rho = rho0
    n_steps = int(np.ceil(T / dt))
    for step in range(n_steps):
        t = step * dt
        k1 = -1j * (H_func(t) @ rho - rho @ H_func(t))
        k2 = -1j * (H_func(t + 0.5 * dt) @ (rho + 0.5 * dt * k1)
                     - (rho + 0.5 * dt * k1) @ H_func(t + 0.5 * dt))
        k3 = -1j * (H_func(t + 0.5 * dt) @ (rho + 0.5 * dt * k2)
                     - (rho + 0.5 * dt * k2) @ H_func(t + 0.5 * dt))
        k4 = -1j * (H_func(t + dt) @ (rho + dt * k3)
                     - (rho + dt * k3) @ H_func(t + dt))
        rho = rho + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return rho


def simultaneous_drive(J_MHz, delta_MHz=200.0):
    """Drive both qubits with π pulses at their own frequencies."""
    A_pi = gaussian_pi_pulse_amplitude(T_PI, SIGMA_PI)

    def env_0(t):
        return (gaussian_envelope(t, T_PI, A_pi, SIGMA_PI), 0.0)

    def env_1(t):
        # Same Gaussian envelope; the Hamiltonian handles q1's modulation
        return (gaussian_envelope(t, T_PI, A_pi, SIGMA_PI), 0.0)

    H = build_cr_H_RWA(J_MHz, drive_q0=env_0, drive_q1=env_1,
                        delta_MHz=delta_MHz, alpha_MHz=ALPHA * 1000 / (2*np.pi))

    rho0 = np.zeros((9, 9), dtype=complex)
    rho0[0, 0] = 1.0  # |00⟩
    rho_f = rk4_evolution(H, rho0, T_PI, DT)

    P_11 = float(np.real(rho_f[4, 4]))
    P_comp = float(np.real(sum(rho_f[i, i] for i in [0, 1, 3, 4])))
    return {"J_MHz": J_MHz, "P_11": P_11, "P_comp": P_comp,
            "leakage": 1.0 - P_comp}


def cross_resonance(J_MHz, delta_MHz=200.0, T_CR=200.0):
    """Drive q0 only, measure q1's CR-mediated rotation."""
    A_drive = gaussian_pi_pulse_amplitude(T_PI, SIGMA_PI)
    A_cr = A_drive * T_PI / T_CR

    def env_0(t):
        return (gaussian_envelope(t, T_CR, A_cr, T_CR / 6.0), 0.0)

    H = build_cr_H_RWA(J_MHz, drive_q0=env_0, drive_q1=None,
                        delta_MHz=delta_MHz, alpha_MHz=ALPHA * 1000 / (2*np.pi))

    rho0 = np.zeros((9, 9), dtype=complex)
    rho0[0, 0] = 1.0
    rho_f = rk4_evolution(H, rho0, T_CR, DT)

    # q1 population in |1⟩ (summed over q0)
    P1_q1 = float(np.real(rho_f[1, 1] + rho_f[4, 4] + rho_f[7, 7]))
    # q0 population in |1⟩ (summed over q1)
    P1_q0 = float(np.real(rho_f[3, 3] + rho_f[4, 4] + rho_f[5, 5]))
    # |11⟩ population specifically
    P_11 = float(np.real(rho_f[4, 4]))
    return {"J_MHz": J_MHz, "P1_q1": P1_q1, "P1_q0": P1_q0,
            "P_11": P_11, "T_CR_ns": T_CR}


def main():
    print("=" * 88)
    print("Block A-CR v3 — cross-resonance crosstalk (RWA-frame fix)")
    print("=" * 88)
    print(f"  Frame: rotating at ω₀ (q0 resonant)")
    print(f"  q0: |0⟩↔|1⟩ resonant;  q1: |0⟩↔|1⟩ detuned by Δ=200 MHz")
    print(f"  α = {ALPHA/(2*np.pi)*1000:+.0f} MHz (anharmonicity)")
    print()

    # ─── Part 1: simultaneous-drive crosstalk ────────────────────────
    print("=" * 88)
    print("Part 1 — Simultaneous drive: both qubits get π pulses")
    print("=" * 88)
    print(f"  {'J (MHz)':>10}  {'P(|11⟩)':>10}  {'P_comp':>10}  {'leakage':>10}")
    j_grid = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
    sweep_1 = []
    for J in j_grid:
        r = simultaneous_drive(J)
        sweep_1.append(r)
        print(f"  {J:>10.1f}  {r['P_11']:>10.6f}  {r['P_comp']:>10.6f}  "
              f"{r['leakage']:>10.6f}")
    print()

    # ─── Part 2: cross-resonance gate ────────────────────────────────
    print("=" * 88)
    print("Part 2 — CR gate: drive q0 only, measure q1's induced rotation")
    print("=" * 88)
    print(f"  {'J (MHz)':>10}  {'P1_q1':>10}  {'P1_q0':>10}  {'P(|11⟩)':>10}")
    sweep_2 = []
    for J in j_grid:
        r = cross_resonance(J)
        sweep_2.append(r)
        print(f"  {J:>10.1f}  {r['P1_q1']:>10.6f}  {r['P1_q0']:>10.6f}  "
              f"{r['P_11']:>10.6f}")
    print()

    # ─── Verdict ─────────────────────────────────────────────────────
    print("=" * 88)
    print("Verdict")
    print("=" * 88)

    P1_q1_at_0 = sweep_2[0]["P1_q1"]
    P1_q1_at_10 = sweep_2[-1]["P1_q1"]
    P11_at_0 = sweep_1[0]["P_11"]
    P11_at_10 = sweep_1[-1]["P_11"]

    print(f"  Simultaneous drive:")
    print(f"    P(|11⟩) at J=0:   {P11_at_0:.6f}  (should be ≈1 — both flip cleanly)")
    print(f"    P(|11⟩) at J=10:  {P11_at_10:.6f}  (crosstalk reduces this)")
    print(f"    Reduction:        {1 - P11_at_10 / max(P11_at_0, 1e-12):.4f} "
          f"({100*(1-P11_at_10/max(P11_at_0,1e-12)):.2f}%)")
    print()
    print(f"  Cross-resonance:")
    print(f"    P1_q1 at J=0:     {P1_q1_at_0:.6e}  (should be ~0 — no CR)")
    print(f"    P1_q1 at J=10MHz: {P1_q1_at_10:.6e}  (CR drives q1)")
    print(f"    Ratio:            {P1_q1_at_10 / max(P1_q1_at_0, 1e-12):.1f}×")
    print()

    if P1_q1_at_0 < 1e-3 and P1_q1_at_10 > 1e-3:
        verdict = "CR mechanism confirmed"
        note = (
            f"At J=0 target q1 shows no spurious rotation "
            f"(P1_q1={P1_q1_at_0:.2e}). At J=10 MHz the CR interaction "
            f"drives q1 to P1_q1={P1_q1_at_10:.3e}. Mechanism present."
        )
    elif P11_at_0 < 0.9:
        verdict = "drives not calibrated"
        note = (
            f"Even at J=0 the simultaneous drive fails to reach |11⟩ "
            f"(P|11⟩={P11_at_0:.3f}). The π pulses on the two qubits "
            "are not independent — check the q1 modulation phase."
        )
    else:
        verdict = "CR visible but weak"
        note = (
            f"P1_q1 at J=10 MHz is only {P1_q1_at_10:.3e}. "
            "The CR rate scales with J·Ω/Δ — check whether the "
            "parameters are in the perturbative regime."
        )

    print(f"  → {verdict}")
    print(f"  {note}")
    print()

    # ─── Analytic expectation ────────────────────────────────────────
    print("=" * 88)
    print("Analytic expectation for CR rate")
    print("=" * 88)
    print("  Effective CR rate on q1:  Ω_cr ≈ Ω_d · J / Δ")
    print(f"  With Ω_d ~ {gaussian_pi_pulse_amplitude(T_PI, SIGMA_PI)*T_PI/T_PI:.2f} rad/ns,")
    print(f"  J = 10 MHz, Δ = 200 MHz:")
    print(f"    Ω_cr ≈ {1.885 * 10/200:.4f} rad/ns (rough)")
    print(f"  Over T_CR = 200 ns:    accumulated angle ~ 0.094 × 200 / (2π) ~ 3 cycles")
    print(f"  Expected P1_q1 ~ sin²(angle/2) ~ moderate transfer")
    print()

    # ─── Artifact ────────────────────────────────────────────────────
    out_dir = ROOT / "experiments" / "crosstalk" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"cr_hamiltonian_v3_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"

    artifact = {
        "experiment": "cr_hamiltonian_crosstalk_v3",
        "block": "A-CR_v2",
        "fixes_v1": (
            "v1 used absolute frequencies with baseband drives "
            "(5 GHz off-resonance → P1=0). v2 uses RWA frame at ω₀; "
            "q0 resonant, q1 detuned by Δ=200 MHz."
        ),
        "config": {
            "T_pi_ns": T_PI, "sigma_pi_ns": SIGMA_PI,
            "alpha_MHz": float(ALPHA / (2*np.pi) * 1000),
            "delta_MHz": 200.0,
            "J_grid_MHz": j_grid,
            "dt_ns": DT,
        },
        "part_1_simultaneous_drive": sweep_1,
        "part_2_cross_resonance": sweep_2,
        "verdict": {
            "verdict": verdict, "note": note,
            "P1_q1_at_J_0": P1_q1_at_0,
            "P1_q1_at_J_10MHz": P1_q1_at_10,
            "P11_at_J_0": P11_at_0,
            "P11_at_J_10MHz": P11_at_10,
        },
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print(f"[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
