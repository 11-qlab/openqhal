"""Phase 4A: 3-qubit repetition code against bit-flip noise.

Compares analytic formula to Monte-Carlo sampled from the density matrix
simulator. The point is to demonstrate the code suppresses X errors by
O(p) and to establish the infrastructure for Phase 4B (syndrome extraction
with ancillas) and Phase 4C (surface code).
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from qhal_plus.simulation.channels import bit_flip_kraus
from qhal_plus.simulation.density_matrix import DensityMatrixSimulator
from qhal_plus.error_correction import RepetitionCode


def simulate_logical_error(p: float, n_trials: int = 20000, seed: int = 0) -> float:
    """Prepare |0>_L, apply independent bit-flip X(p), measure all 3, majority vote."""
    rng = np.random.default_rng(seed)
    errors = 0
    for _ in range(n_trials):
        # Fresh density matrix
        sim = DensityMatrixSimulator(3)
        sim.set_state_vector(np.array([1.0, 0, 0, 0, 0, 0, 0, 0], dtype=complex))

        # Apply bit-flip channel per qubit
        for q in range(3):
            sim.apply_kraus_single(bit_flip_kraus(p), q)

        # Sample a measurement outcome from the diagonal
        probs = np.real(np.diag(sim.rho))
        probs = np.clip(probs, 0.0, None)
        probs /= probs.sum()
        outcome_idx = int(rng.choice(8, p=probs))
        bits = [(outcome_idx >> (2 - q)) & 1 for q in range(3)]

        # Majority vote
        if RepetitionCode.decode_majority(bits) != 0:
            errors += 1
    return errors / n_trials


def main() -> None:
    print("== 3-qubit repetition code: bit-flip (X) noise ==")
    print(f"  {'p':>8}  {'uncoded':>10}  {'analytic':>10}  {'sampled':>10}  "
          f"{'improve':>8}")

    for p in (0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50):
        analytic = RepetitionCode.analytic_logical_error_bitflip(p)
        sampled = simulate_logical_error(p, n_trials=4000, seed=int(p * 1e6))
        uncoded = p
        improvement = uncoded / analytic if analytic > 0 else float("inf")
        print(f"  {p:8.4f}  {uncoded:10.4f}  {analytic:10.6f}  "
              f"{sampled:10.6f}  {improvement:8.2f}x")

    # Threshold check
    print(f"\n== Threshold ==")
    print(f"  For p > 0.5, repetition code cannot help (majority vote fails).")

    # Dephasing comparison: repetition code does NOT protect against Z
    print(f"\n== Against phase-flip (Z) noise: repetition code fails ==")
    print(f"  A single Z on any qubit collapses |+>_L to a mixture; majority")
    print(f"  vote on Z-basis measurement gives no phase information.")
    print(f"  Bit-flip code is not a dephasing code. Phase 4B will add")
    print(f"  syndrome extraction with ancillas for both X and Z errors.")


if __name__ == "__main__":
    main()
