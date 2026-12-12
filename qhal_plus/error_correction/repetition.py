"""3-qubit repetition code for bit-flip (X) errors.

Logical states:
    |0>_L = |000>
    |1>_L = |111>
    |+>_L = (|000> + |111>)/sqrt(2)   # not protected by this code

Decoding: measure all 3 data qubits in Z, majority vote.
Corrects: 0 or 1 X errors per 3-qubit block.
Fails:    2 or 3 X errors.

Analytic logical error rate under independent X(p):
    P_fail = 3 p^2 (1-p) + p^3 = p^2 (3 - 2p)
Uncoded rate: P_fail_uncoded = p.
Improvement: P_fail_uncoded / P_fail = 1 / (p (3 - 2p)).

Threshold: at p = 0.5, repetition code is no better than uncoded.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


class RepetitionCode:
    """3-qubit repetition code. Logical states and decode logic."""

    n_data = 3

    @staticmethod
    def state_0_logical() -> np.ndarray:
        """|0>_L = |000> as an 8x8 density matrix."""
        rho = np.zeros((8, 8), dtype=complex)
        rho[0, 0] = 1.0
        return rho

    @staticmethod
    def state_1_logical() -> np.ndarray:
        """|1>_L = |111>."""
        rho = np.zeros((8, 8), dtype=complex)
        rho[7, 7] = 1.0
        return rho

    @staticmethod
    def state_plus_logical() -> np.ndarray:
        """|+>_L = (|000> + |111>)/sqrt(2). Phase-error sensitive."""
        psi = np.zeros(8, dtype=complex)
        psi[0] = 1.0 / math.sqrt(2.0)
        psi[7] = 1.0 / math.sqrt(2.0)
        return np.outer(psi, psi.conj())

    @staticmethod
    def encode_plus_circuit_unitary() -> np.ndarray:
        """Unitary that maps |000> -> |+>_L = (|000> + |111>)/sqrt(2).

        H on q0, then CNOT(q0, q1), CNOT(q0, q2), in 8x8 (q0 = MSB).
        """
        H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2.0)
        I = np.eye(2, dtype=complex)
        H_q0 = np.kron(H, np.kron(I, I))

        CNOT_q0q1 = _cnot_8x8(control=0, target=1)
        CNOT_q0q2 = _cnot_8x8(control=0, target=2)
        return CNOT_q0q2 @ CNOT_q0q1 @ H_q0

    @staticmethod
    def decode_majority(measurement: Sequence[int]) -> int:
        """Given 3 classical bits, return the majority value."""
        return 1 if sum(measurement) >= 2 else 0

    @staticmethod
    def analytic_logical_error_bitflip(p: float) -> float:
        """P(logical error) after independent X(p) on each qubit."""
        p_2 = 3 * p * p * (1 - p)
        p_3 = p * p * p
        return p_2 + p_3


def _cnot_8x8(control: int, target: int) -> np.ndarray:
    """CNOT on 3 qubits (q0 = MSB). Implemented as a permutation matrix."""
    if control == target:
        raise ValueError("control and target must differ")
    U = np.eye(8, dtype=complex)
    for i in range(8):
        bit_c = (i >> (2 - control)) & 1
        if bit_c:
            j = i ^ (1 << (2 - target))
            if j > i:
                # swap rows i and j
                U[[i, j], :] = U[[j, i], :]
    return U


# ---- General-distance analytic rate ---------------------------------------

def analytic_logical_error_general(d: int, p: float) -> float:
    """P(L) for distance-d repetition code (ideal decoder, bit-flip only).

    Corrects up to t = (d-1)/2 errors. Formula:
        P_L = sum_{k=t+1}^{d} C(d,k) p^k (1-p)^(d-k)

    d=3: 3 p^2 (1-p) + p^3
    d=5: 10 p^3 (1-p)^2 + 5 p^4 (1-p) + p^5
    d=7: 35 p^4 (1-p)^3 + 21 p^5 (1-p)^2 + 7 p^6 (1-p) + p^7

    Note: the ideal-decoder formula is an upper bound for the actual
    min-weight decoder on a repetition code (some weight-(t+1) errors
    give the same syndrome as weight-t errors, see _build_decoder).
    """
    if d % 2 != 1:
        raise ValueError(f"distance must be odd, got {d}")
    t = (d - 1) // 2
    from math import comb
    return sum(
        comb(d, k) * p ** k * (1.0 - p) ** (d - k)
        for k in range(t + 1, d + 1)
    )
