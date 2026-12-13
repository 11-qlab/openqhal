#!/usr/bin/env python3
"""
Verification of two anomalies from drag_robustness.py:
  Q1: Is the pulse a clean π at δ=0 with no decoherence (P1=1.000)?
  Q2: Does the δ<0 anomaly survive finer dt?
  Q3: Is the ±δ asymmetry physical (three-level) or numerical?
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from physics import (
    gaussian_pi_pulse_amplitude, drag_envelope, transmon_hamiltonian,
    integrate_density_matrix, transmon_collapse_operators,
)

ALPHA = -0.33 * 2 * np.pi
N_DIAG = np.diag([0.0, 1.0, 2.0]).astype(complex)


def sim(T, beta, det_MHz, dt, t1, t2):
    sigma = T / 6.0
    A = gaussian_pi_pulse_amplitude(T, sigma)
    delta = det_MHz * 2 * np.pi / 1000.0

    def H(t):
        OI, OQ = drag_envelope(t, T, A, sigma, beta, ALPHA)
        return transmon_hamiltonian(OI, OQ, ALPHA, 3) + delta * N_DIAG

    rho0 = np.zeros((3, 3), dtype=complex); rho0[0, 0] = 1.0
    c_ops = transmon_collapse_operators(3, t1, t2) if (t1 > 0 or t2 > 0) else None
    rho_f = integrate_density_matrix(H, rho0, T, dt, L_ops=c_ops, n_levels=3)
    return (float(np.real(rho_f[1, 1])),
            float(np.real(rho_f[2, 2])),
            float(np.real(np.trace(rho_f))))


print("=" * 70)
print("Q1: pulse quality at δ=0, NO decoherence (T1=T2=0)")
print("    Expected if pure π: P1 → 1.000, leakage → 0")
print("=" * 70)
for dt in [0.01, 0.005, 0.0025]:
    p1, p2, tr = sim(8.0, 0.0, 0, dt, 0, 0)
    print(f"  dt={dt:.4f}: P1={p1:.6f}  leak={p2:.3e}  trace={tr:.6f}")

print()
print("=" * 70)
print("Q2: does δ<0 exceeding baseline survive finer dt? (T1=100, T2=80)")
print("=" * 70)
for dt in [0.01, 0.005, 0.0025]:
    for d in [-30, 0, +30]:
        p1, p2, tr = sim(8.0, 0.0, d, dt, 100, 80)
        print(f"  dt={dt:.4f}  δ={d:+4d} MHz: "
              f"P1={p1:.6f}  leak={p2:.3e}  trace={tr:.6f}")
    print()

print("=" * 70)
print("Q3: ±δ symmetry with NO decoherence (isolates level-structure physics)")
print("    Symmetric ⇒ two-level-like; asymmetric ⇒ three-level |2⟩ channel")
print("=" * 70)
for d in [-30, -15, -5, +5, +15, +30]:
    p1, p2, _ = sim(8.0, 0.0, d, 0.005, 0, 0)
    print(f"  δ={d:+4d} MHz: P1={p1:.6f}  leak={p2:.3e}")
