"""TFIM quench dynamics: Kibble-Zurek defect generation.

Linear quench schedule: g(t) = g_i + (g_f - g_i) * t / T_Q, t in [0, T_Q].

Evolution: RK4 on |psi> under H(t) = H_ZZ + g(t) * H_X.
Both parts precomputed once, so each step is 2 sparse-dense matvecs.

KZ prediction for (1+1)D TFIM:
    n_dw / L  ~  T_Q^(-1/2)   (in the KZ regime)
Defect = number of i with Z_i Z_{i+1} = -1 (periodic boundary).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .tfim import _single_site, _two_site, X, Z


def build_parts(L: int) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Return (H_ZZ, H_X) such that H(g) = H_ZZ + g * H_X."""
    H_ZZ = sp.csr_matrix((2 ** L, 2 ** L), dtype=complex)
    for i in range(L):
        j = (i + 1) % L
        H_ZZ = H_ZZ - _two_site(L, Z, i, Z, j)
    H_X = sp.csr_matrix((2 ** L, 2 ** L), dtype=complex)
    for i in range(L):
        H_X = H_X - _single_site(L, X, i)
    return H_ZZ.tocsr(), H_X.tocsr()


def ground_state_at(L: int, g: float, J: float = 1.0):
    """Ground state |psi_0(g)> at fixed transverse field."""
    from .tfim import tfim_hamiltonian
    H = tfim_hamiltonian(L, J=J, g=g)
    vals, vecs = spla.eigsh(H.real, k=1, which="SA")
    return vecs[:, 0].astype(complex), float(vals[0])


def rk4_evolve(psi_0, H_ZZ, H_X, g_func, T, dt):
    """Time-dependent RK4: d|psi>/dt = -i H(t) |psi>."""
    psi = psi_0.astype(complex).copy()
    n_steps = max(1, int(round(T / dt)))
    dt = T / n_steps

    def H_apply(vec, t_):
        g_t = g_func(t_)
        return H_ZZ @ vec + g_t * (H_X @ vec)

    for step in range(n_steps):
        t = step * dt
        k1 = -1j * H_apply(psi, t)
        k2 = -1j * H_apply(psi + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = -1j * H_apply(psi + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = -1j * H_apply(psi + dt * k3, t + dt)
        psi = psi + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    # Renormalize (drift from finite precision)
    return psi / np.linalg.norm(psi)


def expected_domain_walls(psi: np.ndarray, L: int) -> float:
    """<N_dw> for periodic TFIM: sum over i of (1 - Z_i Z_{i+1})/2."""
    probs = np.abs(psi) ** 2
    total = 0.0
    for idx in range(2 ** L):
        bits = [(idx >> (L - 1 - k)) & 1 for k in range(L)]
        walls = sum(1 for i in range(L) if bits[i] != bits[(i + 1) % L])
        total += probs[idx] * walls
    return total


def quench(
    L: int, T_Q: float, g_i: float = 2.0, g_f: float = 0.5,
    dt: float = 0.02,
) -> tuple[np.ndarray, float]:
    """Run a linear quench from g_i to g_f over total time T_Q.

    Returns (psi_final, n_dw) where n_dw = <N_domain_walls>.
    """
    H_ZZ, H_X = build_parts(L)
    psi_0, _ = ground_state_at(L, g_i)

    def g_func(t):
        return g_i + (g_f - g_i) * (t / T_Q)

    psi_f = rk4_evolve(psi_0, H_ZZ, H_X, g_func, T_Q, dt)
    return psi_f, expected_domain_walls(psi_f, L)
