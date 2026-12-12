"""Density-matrix simulator (mixed states, decoherence, thermal init).

Scaling note: full density matrix scales as 4^n. This class hard-caps at
MAX_QUBITS to prevent accidental OOM. For larger systems, use
MonteCarloSimulator (statevector sampling, 2^n per trajectory) or a
tensor-network backend (Phase 4).

Qubit ordering: qubit 0 is the most significant bit.

NumPy 2.x note: all scalar returns go through `.item()` on a 0-d array
to avoid the removed implicit (1,1)-array -> float conversion.
"""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from .noise_models import (
    NoiseModel,
    amplitude_damping_kraus,
    phase_damping_kraus,
)


def _as_scalar(x) -> float:
    """Convert any 0-d / (1,1) / scalar-like numpy value to a Python float."""
    arr = np.asarray(x)
    if arr.size != 1:
        raise ValueError(f"expected scalar, got shape {arr.shape}")
    return float(np.real(arr.reshape(-1)[0]))


class DensityMatrixSimulator:
    MAX_QUBITS = 10

    def __init__(self, n_qubits: int, noise: Optional[NoiseModel] = None):
        if n_qubits < 1:
            raise ValueError("n_qubits must be >= 1")
        if n_qubits > self.MAX_QUBITS:
            raise ValueError(
                f"DensityMatrixSimulator capped at {self.MAX_QUBITS} qubits "
                f"(got {n_qubits}). Use MonteCarloSimulator for larger systems."
            )
        self.n = n_qubits
        self.dim = 1 << n_qubits
        self.noise = noise
        self.rho = np.zeros((self.dim, self.dim), dtype=complex)
        self.rho[0, 0] = 1.0  # |0...0>

    # ---- state management ---------------------------------------------------

    def reset(self) -> None:
        self.rho = np.zeros((self.dim, self.dim), dtype=complex)
        self.rho[0, 0] = 1.0

    def set_state_vector(self, psi: np.ndarray) -> None:
        psi = np.asarray(psi, dtype=complex).reshape(-1)
        if psi.size != self.dim:
            raise ValueError(f"state vector size {psi.size} != {self.dim}")
        self.rho = np.outer(psi, psi.conj())

    def set_thermal(self, temperature_kelvin: float, qubit_freq_hz: float) -> None:
        """Initialize as a product thermal state (Phase 1A: single-qubit ground bias)."""
        kb = 1.380649e-23
        h = 6.62607015e-34
        if temperature_kelvin <= 0:
            return  # already ground
        ratio = h * qubit_freq_hz / (kb * temperature_kelvin)
        p_excited = 1.0 / (math.exp(ratio) + 1.0) if ratio < 700 else 0.0
        rho1 = np.array([[1.0 - p_excited, 0.0],
                         [0.0, p_excited]], dtype=complex)
        rho_full = np.array([[1.0]], dtype=complex)
        for _ in range(self.n):
            rho_full = np.kron(rho_full, rho1)
        self.rho = rho_full

    # ---- operators ----------------------------------------------------------

    def apply_unitary(self, U: np.ndarray) -> None:
        U = np.asarray(U, dtype=complex)
        if U.shape != (self.dim, self.dim):
            raise ValueError(f"U must be {self.dim}x{self.dim}, got {U.shape}")
        self.rho = U @ self.rho @ U.conj().T

    def apply_cnot(self, control: int, target: int) -> None:
        """CNOT(control, target). In-place. Qubit 0 is MSB."""
        if control == target:
            raise ValueError("control and target must differ")
        if not (0 <= control < self.n and 0 <= target < self.n):
            raise ValueError("qubit out of range")
        U = np.eye(self.dim, dtype=complex)
        for i in range(self.dim):
            if (i >> (self.n - 1 - control)) & 1:
                j = i ^ (1 << (self.n - 1 - target))
                if j > i:
                    U[[i, j], :] = U[[j, i], :]
        self.rho = U @ self.rho @ U.conj().T

    def measure_qubit_z(self, qubit: int, rng=None) -> int:
        """Projective Z measurement of one qubit. Collapses self.rho.

        Returns 0 or 1 (the sampled outcome). Deterministic when the
        marginal probability is 0 or 1 (avoids numerical noise on
        certain outcomes)."""
        if not (0 <= qubit < self.n):
            raise ValueError("qubit out of range")
        P0 = np.array([[1, 0], [0, 0]], dtype=complex)
        P1 = np.array([[0, 0], [0, 1]], dtype=complex)
        P0f = self._embed_single(P0, qubit)
        P1f = self._embed_single(P1, qubit)
        rho0 = P0f @ self.rho @ P0f
        rho1 = P1f @ self.rho @ P1f
        p0 = float(np.real(np.trace(rho0)))
        p1 = float(np.real(np.trace(rho1)))

        if p0 >= 1.0 - 1e-12:
            self.rho = rho0 / p0
            return 0
        if p1 >= 1.0 - 1e-12:
            self.rho = rho1 / p1
            return 1

        if rng is None:
            rng = np.random.default_rng()
        if rng.random() < p0:
            if p0 > 1e-15:
                self.rho = rho0 / p0
            return 0
        if p1 > 1e-15:
            self.rho = rho1 / p1
        return 1

    def apply_single_qubit_gate(self, U: np.ndarray, target: int) -> None:
        full = self._embed_single(U, target)
        self.rho = full @ self.rho @ full.conj().T

    def apply_kraus_single(self, kraus: List[np.ndarray], target: int) -> None:
        out = np.zeros_like(self.rho)
        for K in kraus:
            full = self._embed_single(K, target)
            out += full @ self.rho @ full.conj().T
        self.rho = out

    def _embed_single(self, op: np.ndarray, target: int) -> np.ndarray:
        op = np.asarray(op, dtype=complex)
        if op.shape != (2, 2):
            raise ValueError(f"single-qubit op must be 2x2, got {op.shape}")
        if not (0 <= target < self.n):
            raise ValueError(f"target qubit {target} out of range")
        left = np.eye(1 << target, dtype=complex)
        right = np.eye(1 << (self.n - target - 1), dtype=complex)
        return np.kron(np.kron(left, op), right)

    # ---- noise --------------------------------------------------------------

    def apply_noise(self, duration_ns: float, qubits: Optional[List[int]] = None) -> None:
        if self.noise is None or duration_ns <= 0:
            return
        qs = qubits if qubits is not None else list(range(self.n))
        for q in qs:
            qn = self.noise.for_qubit(q)
            if qn.t1_ns > 0:
                p = 1.0 - math.exp(-duration_ns / qn.t1_ns)
                self.apply_kraus_single(amplitude_damping_kraus(p), q)
            gamma_phi = qn.pure_dephasing_rate()
            if gamma_phi > 0:
                lam = 1.0 - math.exp(-2.0 * duration_ns * gamma_phi)  # ×2: Kraus -> rate γφ
                self.apply_kraus_single(phase_damping_kraus(lam), q)

    # ---- measurement --------------------------------------------------------

    def fidelity_pure(self, psi: np.ndarray) -> float:
        """<psi|rho|psi>. Returns a Python float (NumPy 2.x safe)."""
        psi = np.asarray(psi, dtype=complex).reshape(-1, 1)
        if psi.shape[0] != self.dim:
            raise ValueError(f"psi size {psi.shape[0]} != {self.dim}")
        return _as_scalar(psi.conj().T @ self.rho @ psi)

    def purity(self) -> float:
        """Tr(rho^2). Returns a Python float (NumPy 2.x safe)."""
        return _as_scalar(np.trace(self.rho @ self.rho))

    def populations(self) -> np.ndarray:
        return np.real(np.diag(self.rho))
