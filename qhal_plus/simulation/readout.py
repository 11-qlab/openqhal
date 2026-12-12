"""Readout assignment-error model.

For each qubit, the readout returns the correct outcome with probability
(1 - p_err) and flips it otherwise. Readout errors on different qubits
are assumed independent, so the joint assignment matrix is the Kronecker
product of per-qubit assignment matrices.

For a Bell state |Phi+>, the "target probability" IBM reports as
98.24% is  P(readout = 00) + P(readout = 11), i.e., the probability of
measuring the two basis states the Bell state occupies.
"""
from __future__ import annotations

import numpy as np


def single_qubit_assignment(p_err: float) -> np.ndarray:
    """2x2: rows = true, cols = reported. P(reported=j | true=i)."""
    return np.array([
        [1.0 - p_err, p_err],
        [p_err,     1.0 - p_err],
    ])


def two_qubit_assignment(p_err_q0: float, p_err_q1: float) -> np.ndarray:
    """4x4 joint assignment matrix in the (q0, q1) basis order 00, 01, 10, 11."""
    A0 = single_qubit_assignment(p_err_q0)
    A1 = single_qubit_assignment(p_err_q1)
    return np.kron(A0, A1)


def projected_populations(rho: np.ndarray) -> np.ndarray:
    """Project a 9x9 (3-level per qubit) density matrix onto the 4x4
    computational subspace {|00>,|01>,|10>,|11>}.

    Leakage to |2> is dropped (its population contributes nothing to the
    reported outcome). The 4x4 submatrix is re-normalized to unit trace,
    which is the correct physical treatment: any leakage results in a
    readout that neither looks like 0 nor 1, and by convention gets
    assigned to whichever threshold bin it falls in — here we conservatively
    count it as "not the target", which corresponds to keeping the submatrix
    unnormalized and letting readout reduce the target probability.
    """
    idx = [0, 1, 3, 4]  # |00>, |01>, |10>, |11> in 9-dim
    rho_4 = np.zeros((4, 4), dtype=complex)
    for a, ia in enumerate(idx):
        for b, ib in enumerate(idx):
            rho_4[a, b] = rho[ia, ib]
    return rho_4


def bell_target_probability(
    rho: np.ndarray,
    p_err_q0: float,
    p_err_q1: float,
) -> float:
    """P(readout = 00 or 11) for |Phi+> input state.

    1. Project 9x9 -> 4x4 (drop leakage)
    2. Extract populations (00) and (11)
    3. Apply 4x4 assignment matrix
    4. Sum reported populations at 00 and 11
    """
    rho_4 = projected_populations(rho)
    pops_true = np.real(np.diag(rho_4))  # [p00, p01, p10, p11]
    A = two_qubit_assignment(p_err_q0, p_err_q1)
    # rows = reported, cols = true when transposing:
    pops_reported = A.T @ pops_true
    return float(pops_reported[0] + pops_reported[3])  # 00 and 11
