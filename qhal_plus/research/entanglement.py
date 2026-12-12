"""Entanglement entropy of pure states under a spatial bipartition.

For a pure state |ψ⟩ on L qubits, split into subsystem A (first `l` qubits)
and B (rest). The reduced density matrix ρ_A = Tr_B(|ψ⟩⟨ψ|) has eigenvalues
{λ_i}. The von Neumann entropy is

    S(l) = -Σ_i λ_i log λ_i

At a quantum critical point, S(l) satisfies a universal scaling law
determined by the underlying conformal field theory. For periodic
boundary conditions:

    S(l) = (c/3) · log( (L/π) · sin(π l / L) ) + const

where c is the central charge of the CFT. For the 1D TFIM at g=J=1,
c = 1/2 (Ising universality class).
"""
from __future__ import annotations

import numpy as np


def von_neumann_entropy(rho: np.ndarray) -> float:
    """S = -Tr(ρ log ρ), natural log. Clips tiny negative eigenvalues
    from numerical noise."""
    lambdas = np.linalg.eigvalsh(rho)
    lambdas = lambdas[lambdas > 1e-12]
    return -float(np.sum(lambdas * np.log(lambdas)))


def entropy_first_l_qubits(psi: np.ndarray, L: int, l: int) -> float:
    """Von Neumann entropy of the first `l` qubits of an L-qubit pure state.

    Qubit convention: qubit 0 = MSB (matches qhal_plus.research.tfim).
    """
    psi = psi.reshape(-1).astype(complex)
    if psi.size != 2 ** L:
        raise ValueError(f"psi size {psi.size} != 2^{L}")
    if not (0 <= l <= L):
        raise ValueError(f"l={l} out of range [0,{L}]")
    if l == 0 or l == L:
        return 0.0  # entropy of pure state with trivial bipartition

    psi_2d = psi.reshape(2 ** l, 2 ** (L - l))
    rho_A = psi_2d @ psi_2d.conj().T
    return von_neumann_entropy(rho_A)


def cft_entropy_ising_periodic(L: int, l: int, c: float = 0.5) -> np.ndarray:
    """CFT prediction for S(l), periodic BC. Returns array over l."""
    l = np.asarray(l, dtype=float)
    return (c / 3.0) * np.log((L / np.pi) * np.sin(np.pi * l / L))


def fit_central_charge(L: int, ls: list[int], S_ls: list[float]) -> dict:
    """Fit S(l) = (c/3) x_l + b where x_l = log((L/π) sin(π l/L)).

    Returns dict with c, intercept, r_squared, x values, S values.
    """
    x = np.array([np.log((L / np.pi) * np.sin(np.pi * l / L)) for l in ls])
    S = np.array(S_ls, dtype=float)

    # 2-parameter linear least squares: S = slope * x + intercept
    A = np.vstack([x, np.ones_like(x)]).T
    coeffs, _, _, _ = np.linalg.lstsq(A, S, rcond=None)
    slope, intercept = float(coeffs[0]), float(coeffs[1])
    c = 3.0 * slope

    # R²
    S_pred = slope * x + intercept
    ss_res = float(np.sum((S - S_pred) ** 2))
    ss_tot = float(np.sum((S - S.mean()) ** 2))
    r_sq = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {
        "c": c,
        "intercept": intercept,
        "r_squared": r_sq,
        "x": x,
        "S": S,
        "S_pred": S_pred,
    }
