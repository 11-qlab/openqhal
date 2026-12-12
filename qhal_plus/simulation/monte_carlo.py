"""Quantum-trajectory Monte-Carlo simulator.

Scales as O(n_traj * 2^n) instead of O(4^n), so it reaches larger qubit
counts than the full density matrix. Agreement with DensityMatrixSimulator
is verified in tests/test_phase1a.py.
"""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from .noise_models import (
    NoiseModel,
    QubitNoise,
    amplitude_damping_kraus,
    phase_damping_kraus,
)


class MonteCarloSimulator:
    def __init__(self, n_qubits: int, noise: Optional[NoiseModel] = None,
                 n_traj: int = 512, seed: int = 0):
        if n_qubits < 1:
            raise ValueError("n_qubits must be >= 1")
        self.n = n_qubits
        self.dim = 1 << n_qubits
        self.noise = noise
        self.n_traj = n_traj
        self.seed = seed
        self.initial_psi = np.zeros(self.dim, dtype=complex)
        self.initial_psi[0] = 1.0

    def set_state_vector(self, psi: np.ndarray) -> None:
        psi = np.asarray(psi, dtype=complex).reshape(-1)
        if psi.size != self.dim:
            raise ValueError(f"state vector size {psi.size} != {self.dim}")
        norm = np.linalg.norm(psi)
        if norm < 1e-15:
            raise ValueError("state vector is zero")
        self.initial_psi = psi / norm

    def _embed_single(self, op: np.ndarray, target: int) -> np.ndarray:
        left = np.eye(1 << target, dtype=complex)
        right = np.eye(1 << (self.n - target - 1), dtype=complex)
        return np.kron(np.kron(left, op), right)

    def _sample_kraus(self, psi: np.ndarray, kraus: List[np.ndarray],
                      target: int, rng: np.random.Generator) -> np.ndarray:
        branches = []
        probs = []
        for K in kraus:
            full = self._embed_single(K, target)
            b = full @ psi
            p = float(np.vdot(b, b).real)
            branches.append(b)
            probs.append(p)
        probs = np.asarray(probs, dtype=float)
        total = probs.sum()
        if total < 1e-15:
            return psi
        probs = probs / total
        idx = int(rng.choice(len(kraus), p=probs))
        return branches[idx] / math.sqrt(total)

    def run(self, U: Optional[np.ndarray], duration_ns: float) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        rho_acc = np.zeros((self.dim, self.dim), dtype=complex)
        for _ in range(self.n_traj):
            psi = self.initial_psi.copy()
            if U is not None:
                psi = U @ psi
            for q in range(self.n):
                qn = self.noise.for_qubit(q) if self.noise else QubitNoise()
                if qn.t1_ns > 0:
                    p = 1.0 - math.exp(-duration_ns / qn.t1_ns)
                    psi = self._sample_kraus(psi, amplitude_damping_kraus(p), q, rng)
                gamma_phi = qn.pure_dephasing_rate()
                if gamma_phi > 0:
                    lam = 1.0 - math.exp(-2.0 * duration_ns * gamma_phi)  # ×2: Kraus -> rate γφ
                    psi = self._sample_kraus(psi, phase_damping_kraus(lam), q, rng)
            rho_acc += np.outer(psi, psi.conj())
        return rho_acc / self.n_traj
