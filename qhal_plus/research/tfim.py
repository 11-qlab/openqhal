"""Transverse-field Ising model (TFIM) — quantum phase transition.

Hamiltonian:
    H(g) = -J Σ_{i} Z_i Z_{i+1}  -  g Σ_{i} X_i

with periodic boundary conditions (Z_L Z_0 in the first sum).

Phases:
    g << J: ferromagnetic (Z-ordered, two-fold degenerate ground state)
    g >> J: paramagnetic (X-polarized, unique ground state)
    g = J  : quantum phase transition (thermodynamic limit)

For finite L, the gap Δ(g) = E_1 - E_0 has a minimum near g/J = 1
whose value scales as Δ_min ∝ 1/L (finite-size scaling).

Implementation uses sparse matrices + scipy eigsh (Lanczos) so L up to
~14 qubits is tractable on CPU. Reference: Sachdev, "Quantum Phase
Transitions" (2011), Ch. 5.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def _single_site(L: int, op: np.ndarray, i: int) -> sp.csr_matrix:
    """Sparse (2^L x 2^L) operator = identity ⊗ ... ⊗ op at site i ⊗ ... ⊗ identity.

    Convention: site 0 = MSB (leftmost factor).
    """
    I = sp.identity(2, format="csr")
    op_sp = sp.csr_matrix(op.astype(complex))
    factors = [op_sp if k == i else I for k in range(L)]
    out = factors[0]
    for f in factors[1:]:
        out = sp.kron(out, f, format="csr")
    return out


def _two_site(L: int, op_a: np.ndarray, i: int,
              op_b: np.ndarray, j: int) -> sp.csr_matrix:
    """Sparse op_a ⊗ op_b at sites i and j."""
    I = sp.identity(2, format="csr")
    factors = []
    for k in range(L):
        if k == i:
            factors.append(sp.csr_matrix(op_a.astype(complex)))
        elif k == j:
            factors.append(sp.csr_matrix(op_b.astype(complex)))
        else:
            factors.append(I)
    out = factors[0]
    for f in factors[1:]:
        out = sp.kron(out, f, format="csr")
    return out


X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def tfim_hamiltonian(L: int, J: float = 1.0, g: float = 1.0,
                     periodic: bool = True) -> sp.csr_matrix:
    """Build sparse TFIM Hamiltonian for L spins."""
    H = sp.csr_matrix((2**L, 2**L), dtype=complex)
    # ZZ interactions
    n_bonds = L if periodic else L - 1
    for i in range(n_bonds):
        j = (i + 1) % L
        H = H - J * _two_site(L, Z, i, Z, j)
    # Transverse field
    for i in range(L):
        H = H - g * _single_site(L, X, i)
    return H.tocsr()


def ground_state(L: int, g_over_J: float, J: float = 1.0,
                 k: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Return (eigenvalues[:k], eigenvectors[:, :k]) for H(g_over_J)."""
    H = tfim_hamiltonian(L, J=J, g=g_over_J * J)
    # eigsh returns ascending eigenvalues
    vals, vecs = spla.eigsh(H.real, k=k, which="SA")
    order = np.argsort(vals)
    return vals[order], vecs[:, order]


def gap(L: int, g_over_J: float, J: float = 1.0) -> float:
    """Energy gap Δ = E_1 - E_0."""
    vals, _ = ground_state(L, g_over_J, J=J, k=2)
    return float(vals[1] - vals[0])


def ground_state_energy(L: int, g_over_J: float, J: float = 1.0) -> float:
    vals, _ = ground_state(L, g_over_J, J=J, k=2)
    return float(vals[0])
