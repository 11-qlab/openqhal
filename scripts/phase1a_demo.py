"""Phase 1A end-to-end demo.

1. Build a NoiseModel from a calibration dict.
2. Bell state decoherence curve (DM vs MC).
3. DRAG X-gate fidelity: sweep beta and amplitude.
4. Random search over (amplitude_scale, beta) against the DRAG simulator.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.simulation import (  # noqa: E402
    DensityMatrixSimulator,
    MonteCarloSimulator,
    NoiseModel,
)
from qhal_plus.ai import GateFidelityEnv, random_search  # noqa: E402


CALIBRATION = {
    "qubits": [
        {"id": 0, "t1_ns": 60_000.0, "t2_ns": 90_000.0, "drag_beta": 0.42},
        {"id": 1, "t1_ns": 55_000.0, "t2_ns": 85_000.0, "drag_beta": 0.38},
    ]
}


def bell() -> np.ndarray:
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0 / math.sqrt(2.0)
    psi[3] = 1.0 / math.sqrt(2.0)
    return psi


def main() -> None:
    nm = NoiseModel.from_calibration(CALIBRATION, source="demo-calibration")
    psi = bell()

    print("== Noise model ==")
    for q in range(nm.n_qubits):
        qn = nm.for_qubit(q)
        print(f"  q{q}: T1={qn.t1_ns:.0f} ns  T2={qn.t2_ns:.0f} ns")

    print("\n== Bell decoherence ==")
    for dur_ns in (0.0, 500.0, 2_000.0, 10_000.0):
        dm = DensityMatrixSimulator(2, nm)
        dm.set_state_vector(psi)
        dm.apply_noise(dur_ns)
        fid_dm = dm.fidelity_pure(psi)

        mc = MonteCarloSimulator(2, nm, n_traj=2048, seed=7)
        mc.set_state_vector(psi)
        rho_mc = mc.run(U=None, duration_ns=dur_ns)
        fid_mc = float(np.real(psi.conj() @ rho_mc @ psi))
        print(f"t={dur_ns:7.0f} ns  dm={fid_dm:.5f}  mc={fid_mc:.5f}  "
              f"|dm-mc|={abs(fid_dm - fid_mc):.5f}")

    print("\n== DRAG X-gate fidelity (T=15 ns, alpha=-300 MHz) ==")
    env = GateFidelityEnv(noise_model=None)
    print(f"{'beta':>8} | {'F_total':>9} {'F_coh':>9} {'P_leak':>10}")
    for beta in (-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0):
        b = env.breakdown((1.0, beta))
        print(f"{beta:+8.2f} | {b['F_total']:9.5f} {b['F_coherent']:9.5f} "
              f"{b['P_leak']:10.2e}")

    print("\n== Random search: (amplitude_scale, beta) ==")
    (amp, beta), fid = random_search(
        env, n_iter=300,
        amp_range=(0.8, 1.2),
        beta_range=(-0.5, 1.5),
        seed=1, verbose=False,
    )
    b = env.breakdown((amp, beta))
    print(f"  best amplitude_scale = {amp:.4f}  (ideal 1.0)")
    print(f"  best beta            = {beta:+.4f}")
    print(f"  F_total              = {b['F_total']:.5f}")
    print(f"  F_coherent           = {b['F_coherent']:.5f}")
    print(f"  P_leak               = {b['P_leak']:.2e}")
    print("\n  Note: pulse envelope is analytic Gaussian+DRAG, not yet "
          "produced by the OpenQHAL compiler.")


if __name__ == "__main__":
    main()
