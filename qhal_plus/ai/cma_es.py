"""Minimal CMA-ES (Hansen 2016 version). ~100 lines, no external deps.

Reference: N. Hansen, "The CMA Evolution Strategy: A Tutorial" (2016).
Not the state-of-the-art Sep-CMA-ES, but functional and numerically stable.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def cma_es(
    objective: Callable[[np.ndarray], float],
    x0: np.ndarray,
    sigma0: float,
    n_iter: int = 200,
    popsize: int = None,
    seed: int = 0,
    verbose: bool = False,
) -> tuple[np.ndarray, float, list[float]]:
    """Minimize `objective` from x0 using CMA-ES.

    Returns (x_best, f_best, f_history).
    """
    x0 = np.asarray(x0, dtype=float)
    n = x0.size
    lam = popsize or 4 + int(3 * np.log(n))
    mu = lam // 2
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights /= weights.sum()
    mu_eff = 1.0 / (weights ** 2).sum()

    c_sigma = (mu_eff + 2) / (n + mu_eff + 5)
    d_sigma = 1 + 2 * max(0.0, np.sqrt((mu_eff - 1) / (n + 1)) - 1) + c_sigma
    c_c = (4 + mu_eff / n) / (n + 4 + 2 * mu_eff / n)
    c_1 = 2 / ((n + 1.3) ** 2 + mu_eff)
    c_mu = min(1 - c_1, 2 * (mu_eff - 2 + 1 / mu_eff) / ((n + 2) ** 2 + mu_eff))
    chi_n = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))

    m = x0.copy()
    pc = np.zeros(n)
    ps = np.zeros(n)
    B = np.eye(n)
    D = np.ones(n)
    C = np.eye(n)
    sigma = sigma0
    rng = np.random.default_rng(seed)

    best_x = x0.copy()
    best_f = objective(x0)
    hist = [best_f]

    for it in range(n_iter):
        Z = rng.standard_normal((lam, n))
        Y = Z @ (B * D).T
        X = m + sigma * Y
        f = np.array([objective(x) for x in X])
        order = np.argsort(f)
        f_best_iter = f[order[0]]
        if f_best_iter < best_f:
            best_f = f_best_iter
            best_x = X[order[0]].copy()
        hist.append(best_f)

        m_old = m.copy()
        m = weights @ X[order[:mu]]

        y_w = (m - m_old) / sigma
        C_inv_sqrt = B @ np.diag(1.0 / D) @ B.T
        ps = (1 - c_sigma) * ps + \
             np.sqrt(c_sigma * (2 - c_sigma) * mu_eff) * (C_inv_sqrt @ y_w)
        h_sigma = np.linalg.norm(ps) / \
                  np.sqrt(1 - (1 - c_sigma) ** (2 * (it + 1))) / chi_n
        h_sigma = float(h_sigma < (1.4 + 2 / (n + 1)) * chi_n)

        pc = (1 - c_c) * pc + h_sigma * np.sqrt(c_c * (2 - c_c) * mu_eff) * y_w

        Y_mu = (X[order[:mu]] - m_old) / sigma
        C = (1 - c_1 - c_mu) * C \
            + c_1 * (np.outer(pc, pc) + (1 - h_sigma) * c_c * (2 - c_c) * C) \
            + c_mu * (Y_mu.T @ np.diag(weights) @ Y_mu)

        sigma = sigma * np.exp((c_sigma / d_sigma) *
                               (np.linalg.norm(ps) / chi_n - 1))

        # Eigendecomposition every few iterations (cheap for small n)
        if it % 5 == 0:
            C = 0.5 * (C + C.T)
            eigvals, B = np.linalg.eigh(C)
            eigvals = np.maximum(eigvals, 1e-14)
            D = np.sqrt(eigvals)
            C = B @ np.diag(eigvals) @ B.T

        if verbose and (it % 20 == 0 or it == n_iter - 1):
            print(f"  iter {it:4d}  best f = {best_f:.6f}  sigma = {sigma:.4e}")

    return best_x, best_f, hist
