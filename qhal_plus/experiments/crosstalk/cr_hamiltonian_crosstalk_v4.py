#!/usr/bin/env python3
"""
Block A-CR v4 — proper cross-resonance protocol.

v3 bugs:
  1. Drive applied at ω₀ (baseband) — that's a regular π pulse on q0,
     not CR.  CR requires drive at ω₁ (target frequency) → modulate
     envelope by exp(i·Δt) in the RWA frame.
  2. Started in |00⟩ — CR effect is the ZZ-mediated q1 rotation that
     depends on q0's state.  With q0=|0⟩ and drive at ω₀, nothing
     reaches q1.

v4 fixes:
  1. Modulate q0 drive by exp(i·Δt) → drives at ω₁ = ω₀ + Δ
  2. Prepare q0 in |1⟩ (control-on) vs |0⟩ (control-off)
  3. CR signal = P1_q1(control-on) − P1_q1(control-off)
  4. Use A6's δ_opt = +21.39 MHz for both qubits to suppress leakage

Expected: at J=10 MHz, P1_q1(control-on) ~ 1e-3 to 1e-2 (CR rotation);
at J=0, P1_q1 = 0 for both.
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
DELTA_OPT_MHz = 21.39   # A6 π-pulse AC Stark compensation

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


def n_diag_9():
    """Global number operator n₀ + n₁ (for AC Stark δ·n term)."""
    return op1_2q(n_op(), 0) + op1_2q(n_op(), 1)


def build_cr_H_RWA(J_MHz, drive_q0=None, drive_q1=None,
                    delta_MHz=200.0, delta_opt_MHz=0.0):
    """RWA-frame two-qubit H with ZZ coupling and optional δ_opt compensation."""
    J = J_MHz * 2.0 * np.pi / 1000.0
    delta = delta_MHz * 2.0 * np.pi / 1000.0
    alpha = ALPHA
    delta_opt = delta_opt_MHz * 2.0 * np.pi / 1000.0

    n0 = op1_2q(n_op(), 0)
    n1 = op1_2q(n_op(), 1)

    H_q0 = (alpha / 2.0) * (n0 @ (n0 - I9))
    H_q1 = delta * n1 + (alpha / 2.0) * (n1 @ (n1 - I9))
    H_ZZ = J * (op1_2q(p1_proj(), 0) @ op1_2q(p1_proj(), 1))
    H_detune = delta_opt * (n0 + n1)

    X0 = op1_2q(x_op(), 0); Y0 = op1_2q(y_op(), 0)
    X1 = op1_2q(x_op(), 1); Y1 = op1_2q(y_op(), 1)

    def H(t):
        H_static = H_q0 + H_q1 + H_ZZ + H_detune
        drive = np.zeros((9, 9), dtype=complex)

        if drive_q0 is not None:
            OI, OQ = drive_q0(t)
            drive = drive + 0.5 * OI * X0 + 0.5 * OQ * Y0

        if drive_q1 is not None:
            OI, OQ = drive_q1(t)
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


def prep_q0(q0_init):
    """Prepare q0 in |q0_init⟩ starting from |00⟩.  Uses proper π pulse
    with δ_opt compensation."""
    rho = np.zeros((9, 9), dtype=complex)
    rho[0, 0] = 1.0  # |00⟩

    if q0_init == 0:
        return rho

    A_pi = gaussian_pi_pulse_amplitude(T_PI, SIGMA_PI)

    def env_0(t):
        return (gaussian_envelope(t, T_PI, A_pi, SIGMA_PI), 0.0)

    H_prep = build_cr_H_RWA(0.0, drive_q0=env_0, drive_q1=None,
                             delta_MHz=200.0, delta_opt_MHz=DELTA_OPT_MHz)
    return rk4_evolution(H_prep, rho, T_PI, DT)


def cross_resonance_v4(J_MHz, q0_init=1, delta_MHz=200.0, T_CR=200.0):
    """Proper CR: prepare q0, drive q0 at ω₁ for T_CR, measure q1."""
    A_drive = gaussian_pi_pulse_amplitude(T_PI, SIGMA_PI)
    A_cr = A_drive * T_PI / T_CR
    delta = delta_MHz * 2.0 * np.pi / 1000.0

    def env_0_cr(t):
        # CR drive at ω₁: modulate baseband envelope by exp(i·Δt)
        # In RWA-frame-at-ω₀ this gives (cos(Δt), sin(Δt)) quadrature
        OI0 = gaussian_envelope(t, T_CR, A_cr, T_CR / 6.0)
        c, s = np.cos(delta * t), np.sin(delta * t)
        return (OI0 * c, OI0 * s)

    rho = prep_q0(q0_init)

    H_cr = build_cr_H_RWA(J_MHz, drive_q0=env_0_cr, drive_q1=None,
                           delta_MHz=delta_MHz, delta_opt_MHz=0.0)
    rho_f = rk4_evolution(H_cr, rho, T_CR, DT)

    P1_q1 = float(np.real(rho_f[1, 1] + rho_f[4, 4] + rho_f[7, 7]))
    P1_q0 = float(np.real(rho_f[3, 3] + rho_f[4, 4] + rho_f[5, 5]))
    P_11 = float(np.real(rho_f[4, 4]))
    return {"J_MHz": J_MHz, "q0_init": q0_init,
            "P1_q1": P1_q1, "P1_q0": P1_q0, "P_11": P_11,
            "T_CR_ns": T_CR}


def main():
    print("=" * 88)
    print("Block A-CR v4 — proper CR protocol (drive at ω₁, prepare q0)")
    print("=" * 88)
    print(f"  q0 control at ω₀ = 5.0 GHz, q1 target at ω₁ = 5.2 GHz (Δ=200 MHz)")
    print(f"  Drive q0 with envelope × exp(i·Δt) → drives at ω₁")
    print(f"  Prepare q0 in |1⟩ (control-on) or |0⟩ (control-off)")
    print(f"  CR signal = P1_q1(control-on) − P1_q1(control-off)")
    print()

    j_grid = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]

    print("=" * 88)
    print("Per-J sweep: q0=|0⟩ vs q0=|1⟩")
    print("=" * 88)
    print(f"  {'J (MHz)':>10}  {'P1_q1 (|0⟩)':>13}  {'P1_q1 (|1⟩)':>13}  "
          f"{'CR signal':>12}  {'P1_q0':>10}")

    sweep = []
    for J in j_grid:
        r_off = cross_resonance_v4(J, q0_init=0)
        r_on = cross_resonance_v4(J, q0_init=1)
        cr_signal = r_on["P1_q1"] - r_off["P1_q1"]
        sweep.append({"J_MHz": J,
                       "P1_q1_control_off": r_off["P1_q1"],
                       "P1_q1_control_on": r_on["P1_q1"],
                       "CR_signal": cr_signal,
                       "P1_q0_after_CR": r_on["P1_q0"]})
        print(f"  {J:>10.1f}  {r_off['P1_q1']:>13.6f}  "
              f"{r_on['P1_q1']:>13.6f}  {cr_signal:>12.6f}  "
              f"{r_on['P1_q0']:>10.6f}")

    print()

    # Verdict
    print("=" * 88)
    print("Verdict")
    print("=" * 88)
    cr_0 = sweep[0]["CR_signal"]
    cr_10 = next(s["CR_signal"] for s in sweep if s["J_MHz"] == 10.0)
    cr_20 = next(s["CR_signal"] for s in sweep if s["J_MHz"] == 20.0)

    print(f"  CR signal at J=0:    {cr_0:.6f}  (should be ≈0)")
    print(f"  CR signal at J=10:   {cr_10:.6f}  (expected ~1e-3 to 1e-2)")
    print(f"  CR signal at J=20:   {cr_20:.6f}  (should scale ∝ J)")
    print(f"  Ratio (20/10):       {cr_20/max(cr_10, 1e-12):.2f}  "
          f"(expect ≈2 if linear)")
    print()

    if abs(cr_0) < 1e-4 and cr_10 > 1e-4:
        verdict = "CR confirmed"
        note = (
            f"At J=0 the CR signal is {cr_0:.2e} (no spurious rotation). "
            f"At J=10 MHz it's {cr_10:.2e} — the ZZ-mediated effective "
            f"drive reaches the target.  Ratio 20/10 = "
            f"{cr_20/max(cr_10, 1e-12):.2f}, consistent with linear-in-J "
            "scaling from the perturbative CR formula Ω_cr = Ω_d·J/Δ."
        )
    elif abs(cr_0) > 1e-3:
        verdict = "baseline shifted"
        note = (
            f"At J=0 the CR signal is {cr_0:.3e} — the control-off "
            "baseline is not zero, suggesting drive leakage or a "
            "frame-convention issue."
        )
    else:
        verdict = "CR signal not visible"
        note = (
            f"CR signal at J=10 MHz is only {cr_10:.3e}. "
            "Check whether the ZZ coupling is actually included in the "
            "Hamiltonian — check H_ZZ eigenvalues or the drive modulation "
            "phase."
        )

    print(f"  → {verdict}")
    print(f"  {note}")
    print()

    # Save artifact
    out_dir = ROOT / "experiments" / "crosstalk" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"cr_hamiltonian_v4_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"

    artifact = {
        "experiment": "cr_hamiltonian_crosstalk_v4",
        "block": "A-CR_v4",
        "fixes_v3": (
            "v3 drove q0 at ω₀ (baseband) — not CR.  v4 modulates the "
            "drive by exp(i·Δt) to reach ω₁, and prepares q0 in |1⟩ "
            "for the control-on condition.  δ_opt = +21.39 MHz applied "
            "during q0 prep to suppress leakage."
        ),
        "config": {
            "T_pi_ns": T_PI, "sigma_pi_ns": SIGMA_PI,
            "T_CR_ns": 200.0,
            "delta_MHz": 200.0,
            "delta_opt_MHz": DELTA_OPT_MHz,
            "alpha_rad_per_ns": ALPHA,
            "J_grid_MHz": j_grid,
            "dt_ns": DT,
        },
        "sweep": sweep,
        "verdict": {
            "verdict": verdict, "note": note,
            "CR_at_J0": cr_0, "CR_at_J10": cr_10, "CR_at_J20": cr_20,
            "ratio_20_over_10": cr_20 / max(cr_10, 1e-12),
        },
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print(f"[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
