"""Two-qubit coupled transmon.

Effective model for a CZ-style gate (what IBM tunable-coupler devices use):
during the gate window T_gate, the ZZ interaction produces

    H_eff(t) = H_q0 + H_q1 + (pi / (4 T_gate)) * Z0 Z1

so that |00>, |01>, |10> pick up phase 0 and |11> picks up phase pi
(up to single-qubit Z corrections). Kraus T1/T2 for each qubit run
concurrently via integrate_density_matrix.

Levels: each qubit is 3-level -> full Hilbert = 9-dim (3 x 3).
Qubit ordering: q0 is the more significant qubit.
"""
from __future__ import annotations

import math
from typing import Callable, List, Tuple

import numpy as np

from .transmon import _lowering, gaussian_envelope, gaussian_derivative


_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_I2 = np.eye(2, dtype=complex)
_I3 = np.eye(3, dtype=complex)


def _lift_2level_to_3level(op_2x2: np.ndarray) -> np.ndarray:
    """Lift a 2x2 qubit operator into 3-level qutrit space.

    Pads the top-left 2x2 block with the operator, zeros elsewhere.
    This makes the operator act on {|0>, |1>} and leave |2> invariant
    (as the identity requires) — the |2>↔|2> entry is 0 for traceless
    Pauli operators.
    """
    out = np.zeros((3, 3), dtype=complex)
    m, n = op_2x2.shape
    out[:m, :n] = op_2x2
    # Physical lift: identity on |2>.  Without this, Pauli X/Y/Z lift
    # as singular (rank-2) operators that annihilate |2> instead of
    # leaving it invariant.
    if m == 2 and n == 2:
        out[2, 2] = 1.0
    return out


def _embed_2q(op_2x2: np.ndarray, on_qubit: int) -> np.ndarray:
    """Embed a 2x2 qubit operator as a 9x9 operator on (q0 ⊗ q1), 3 levels each.

    Fixed 2026-12-14: previous version did np.kron(2x2, 2x2) which produced
    a 4x4 matrix in a 9-dim Hilbert space.  Now lifts each 2x2 to 3x3 first,
    then krons 3x3 ⊗ 3x3 = 9x9.
    """
    op_3 = _lift_2level_to_3level(op_2x2)
    if on_qubit == 0:
        return np.kron(op_3, _I3)
    elif on_qubit == 1:
        return np.kron(_I3, op_3)
    raise ValueError("qubit must be 0 or 1")


def _zz_9() -> np.ndarray:
    """9x9 Z0 Z1, using the two-level projection of each 3-level qubit.

    For the 3-level case we define Z on the first two levels and treat
    |2> as having Z=0 (leakage state). This is the standard effective
    treatment: the ZZ gate is designed to act on the computational subspace.
    """
    Z_eff = np.diag([1.0, -1.0, 0.0]).astype(complex)
    return np.kron(Z_eff, Z_eff)


def two_qubit_hamiltonian_during_cz(
    T_gate_ns: float,
    alpha0_rad_ns: float = -1.885,
    alpha1_rad_ns: float = -1.885,
) -> Callable[[float], np.ndarray]:
    """Return H(t) for the CZ window: static anharmonicity + ZZ(t).

    ZZ coupling ramps in/out over the gate window (flat-top approximation).
    """
    zz_strength = math.pi / (4.0 * T_gate_ns)
    Z0Z1 = _zz_9() * zz_strength

    E = np.zeros(9, dtype=float)
    # anharmonicity of each qubit in the 3-level basis, embedded as diagonal
    a_abs = _lowering(3)
    n_op = a_abs.conj().T @ a_abs
    H0_0 = np.kron(alpha0_rad_ns * n_op, np.eye(3, dtype=complex))
    H0_1 = np.kron(np.eye(3, dtype=complex), alpha1_rad_ns * n_op)
    H_static = H0_0 + H0_1

    def H(t: float) -> np.ndarray:
        # flat-top: ZZ is active for the whole window
        return H_static + Z0Z1

    return H


def cz_collapse_operators(
    n_levels: int,
    t1_q0_ns: float, t2_q0_ns: float,
    t1_q1_ns: float, t2_q1_ns: float,
) -> List[np.ndarray]:
    """T1/T2 collapse operators for the 2-qubit system (9x9)."""
    from .lindblad import transmon_collapse_operators
    ops_0 = transmon_collapse_operators(3, t1_q0_ns, t2_q0_ns)
    ops_1 = transmon_collapse_operators(3, t1_q1_ns, t2_q1_ns)

    out: List[np.ndarray] = []
    for op in ops_0:
        out.append(np.kron(op, np.eye(3, dtype=complex)))
    for op in ops_1:
        out.append(np.kron(np.eye(3, dtype=complex), op))
    return out


def single_qubit_drive_hamiltonian(
    Omega_I: float, Omega_Q: float, target: int,
    alpha_rad_ns: float = -1.885,
) -> np.ndarray:
    """H_drive on one qubit of the 2q system, embedded in 9-dim."""
    a = _lowering(3)
    a_dag = a.conj().T
    H_drive_3 = 0.5 * (Omega_I * (a + a_dag) + 1j * Omega_Q * (a - a_dag))
    if target == 0:
        return np.kron(H_drive_3, np.eye(3, dtype=complex))
    return np.kron(np.eye(3, dtype=complex), H_drive_3)


def single_qubit_static_hamiltonian(
    alpha0_rad_ns: float = -1.885,
    alpha1_rad_ns: float = -1.885,
) -> np.ndarray:
    """Static anharmonicity of both qubits in 9-dim."""
    from .transmon import _lowering as _l3
    a = _l3(3)
    n_op = a.conj().T @ a
    H0_0 = np.kron(alpha0_rad_ns * n_op, np.eye(3, dtype=complex))
    H0_1 = np.kron(np.eye(3, dtype=complex), alpha1_rad_ns * n_op)
    return H0_0 + H0_1
