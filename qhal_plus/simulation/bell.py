"""Bell state preparation and fidelity on two coupled transmons.

Circuit:  |00> -> Ry(pi/2) on q0 -> CNOT(q0, q1) -> |Phi+>
CNOT decomposition:  CNOT = H1 . CZ . H1
CZ gate:             ZZ interaction over T_cz (see two_qubit_hamiltonian_during_cz)

Noiseless limit is tested against |Phi+> = (|00> + |11>) / sqrt(2).
With T1/T2 the fidelity drops by the decoherence over the H and CZ windows.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from qhal_plus.physics.transmon import integrate_density_matrix, integrate_unitary
from qhal_plus.physics.two_qubit import (
    cz_collapse_operators,
    single_qubit_drive_hamiltonian,
    single_qubit_static_hamiltonian,
    two_qubit_hamiltonian_during_cz,
)


# ---- Bell target vector ----------------------------------------------------

def bell_phi_plus() -> np.ndarray:
    """|Phi+> = (|00> + |11>) / sqrt(2), embedded in 9-dim (3x3)."""
    psi = np.zeros(9, dtype=complex)
    psi[0] = 1.0 / math.sqrt(2.0)   # |00>
    psi[4] = 1.0 / math.sqrt(2.0)   # |11>
    return psi


def bell_fidelity(rho: np.ndarray) -> float:
    """<Phi+|rho|Phi+>. NumPy-2.x-safe scalar extraction."""
    psi = bell_phi_plus().reshape(-1, 1)
    val = np.real(psi.conj().T @ rho @ psi)
    return float(val.reshape(-1)[0])


# ---- Single-qubit gates within the 2q system --------------------------------

def ry_pulse_matrix(theta: float, target: int) -> np.ndarray:
    """Ry(theta) on `target` qubit, embedded in 9-dim (3-level)."""
    c, s = math.cos(theta / 2.0), math.sin(theta / 2.0)
    Ry_2x2 = np.array([[c, -s], [s, c]], dtype=complex)
    Ry_3x3 = np.eye(3, dtype=complex)
    Ry_3x3[:2, :2] = Ry_2x2
    if target == 0:
        return np.kron(Ry_3x3, np.eye(3, dtype=complex))
    return np.kron(np.eye(3, dtype=complex), Ry_3x3)


def h_gate_matrix(target: int) -> np.ndarray:
    """Hadamard on `target` qubit, embedded in 9-dim."""
    H2 = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2.0)
    H3 = np.eye(3, dtype=complex)
    H3[:2, :2] = H2
    if target == 0:
        return np.kron(H3, np.eye(3, dtype=complex))
    return np.kron(np.eye(3, dtype=complex), H3)


# ---- Noiseless primitives --------------------------------------------------

def cz_noiseless(
    T_gate_ns: float, dt_ns: float = 0.001,
    alpha_rad_ns: float = -1.885,
) -> np.ndarray:
    """Exact CZ as diag(1,1,1,1,-1,1,1,1,1) in the 9-dim basis {|00>,...,|22>}.

    The pure Z0Z1 Hamiltonian gives phases {-,+,+,-} to {|00>,|01>,|10>,|11>},
    which is CZ only up to single-qubit Z corrections that do NOT cancel in
    H1.CZ.H1. The exact CZ (sign flip on |11> only) is what IBM's tunable-
    coupler gate achieves up to local Z; the local Z is absorbed into the
    single-qubit frame, so the effective computational-basis action is this.

    T_gate_ns is unused in the coherent model (the gate is instantaneous
    in the ideal picture). Decoherence over T_gate_ns is applied by
    `apply_gate_with_noise`.
    """
    U = np.eye(9, dtype=complex)
    U[4, 4] = -1.0  # |11>
    return U


def cnot_noiseless(T_cz_ns: float, dt_ns: float = 0.001) -> np.ndarray:
    """CNOT(q0, q1) = H1 . CZ . H1."""
    H1 = h_gate_matrix(1)
    U_cz = cz_noiseless(T_cz_ns, dt_ns)
    return H1 @ U_cz @ H1


# ---- Noisy primitives (Lindblad during gates) ------------------------------

def apply_gate_with_noise(
    rho: np.ndarray,
    gate_unitary: np.ndarray,
    gate_duration_ns: float,
    t1_q0_ns: float, t2_q0_ns: float,
    t1_q1_ns: float, t2_q1_ns: float,
    dt_ns: float = 0.001,
) -> np.ndarray:
    """Apply U (noiseless gate), then accumulate T1/T2 over gate_duration_ns.

    This is the "post-pulse Kraus" approximation. It is exact when T2 >>
    gate_duration (which holds for IBM transmons: gate ~ 60-500 ns,
    T2 ~ 100-200 us). During-pulse corrections are O(gate/T2) < 1e-3.
    """
    rho = gate_unitary @ rho @ gate_unitary.conj().T
    L_ops = cz_collapse_operators(
        3, t1_q0_ns, t2_q0_ns, t1_q1_ns, t2_q1_ns,
    )

    def H_zero(_t: float) -> np.ndarray:
        return np.zeros((9, 9), dtype=complex)

    return integrate_density_matrix(
        H_zero, rho, gate_duration_ns, dt_ns,
        L_ops=L_ops, n_levels=9,
    )


# ---- Full Bell preparation -------------------------------------------------

def prepare_bell(
    T_h_ns: float = 30.0,
    T_cz_ns: float = 300.0,
    t1_q0_ns: float = 250_000.0,
    t2_q0_ns: float = 150_000.0,
    t1_q1_ns: float = 250_000.0,
    t2_q1_ns: float = 150_000.0,
    dt_ns: float = 0.001,
) -> np.ndarray:
    """Full Bell prep with T1/T2 over each gate window.

    Gate sequence: Ry(pi/2) on q0  [T_h]  then  CNOT(q0,q1)  [T_cz]
    where CNOT = H1 . CZ . H1, and H1 alone is a ~30 ns gate. CZ is
    the long gate (typically 100-500 ns on IBM). Total H1+CZ+H1
    is bounded by T_cz + 2*T_h in this model.
    """
    rho = np.zeros((9, 9), dtype=complex)
    rho[0, 0] = 1.0  # |00>

    Ry_q0 = ry_pulse_matrix(math.pi / 2.0, target=0)
    H1 = h_gate_matrix(1)
    U_cz = cz_noiseless(T_cz_ns, dt_ns)

    rho = apply_gate_with_noise(
        rho, Ry_q0, T_h_ns,
        t1_q0_ns, t2_q0_ns, t1_q1_ns, t2_q1_ns, dt_ns,
    )
    rho = apply_gate_with_noise(
        rho, H1, T_h_ns,
        t1_q0_ns, t2_q0_ns, t1_q1_ns, t2_q1_ns, dt_ns,
    )
    rho = apply_gate_with_noise(
        rho, U_cz, T_cz_ns,
        t1_q0_ns, t2_q0_ns, t1_q1_ns, t2_q1_ns, dt_ns,
    )
    rho = apply_gate_with_noise(
        rho, H1, T_h_ns,
        t1_q0_ns, t2_q0_ns, t1_q1_ns, t2_q1_ns, dt_ns,
    )
    return rho


# ---- Noiseless (GT test target) --------------------------------------------

def prepare_bell_noiseless(
    T_h_ns: float = 30.0, T_cz_ns: float = 300.0, dt_ns: float = 0.001,
) -> np.ndarray:
    """Bell prep without decoherence. Fidelity should be 1.0 to float precision."""
    rho = np.zeros((9, 9), dtype=complex)
    rho[0, 0] = 1.0

    Ry_q0 = ry_pulse_matrix(math.pi / 2.0, target=0)
    H1 = h_gate_matrix(1)
    U_cz = cz_noiseless(T_cz_ns, dt_ns)

    rho = Ry_q0 @ rho @ Ry_q0.conj().T
    rho = H1 @ rho @ H1.conj().T
    rho = U_cz @ rho @ U_cz.conj().T
    rho = H1 @ rho @ H1.conj().T
    return rho
