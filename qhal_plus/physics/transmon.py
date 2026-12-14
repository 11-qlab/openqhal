"""3-level transmon under a Gaussian + DRAG drive, in the RWA frame.

Units: angular frequency in rad/ns, time in ns.

Conventions:
- Transmon lowering operator a = |0><1| + sqrt(2) |1><2|.
- Rotating frame at omega_d = omega_q. Level energies: [0, 0, alpha].
- Drive: H_drive = (Omega_I/2)(a + a^dag) + i (Omega_Q/2)(a - a^dag).
- DRAG: Omega_Q(t) = +(beta / alpha) * dOmega_I/dt.
  The '+' is the convention our sign tests verify empirically (beta > 0
  improves fidelity). Flipping it is the classic off-by-sign bug.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np


def _lowering(n_levels: int = 3) -> np.ndarray:
    a = np.zeros((n_levels, n_levels), dtype=complex)
    for i in range(n_levels - 1):
        a[i, i + 1] = math.sqrt(i + 1)
    return a


def gaussian_envelope(t: float, T: float, A: float, sigma: float) -> float:
    return A * math.exp(-((t - 0.5 * T) ** 2) / (2.0 * sigma * sigma))


def gaussian_derivative(t: float, T: float, A: float, sigma: float) -> float:
    dt = t - 0.5 * T
    return -A * dt / (sigma * sigma) * math.exp(-(dt * dt) / (2.0 * sigma * sigma))


def gaussian_pi_pulse_amplitude(T: float, sigma: float) -> float:
    """Peak A of a truncated Gaussian whose integrated area equals pi."""
    erf_arg = T / (2.0 * sigma * math.sqrt(2.0))
    return math.pi / (sigma * math.sqrt(2.0 * math.pi) * math.erf(erf_arg))


def drag_envelope(t: float, T: float, A: float, sigma: float,
                  beta: float, alpha: float) -> tuple[float, float]:
    oi = gaussian_envelope(t, T, A, sigma)
    doi = gaussian_derivative(t, T, A, sigma)
    oq = (beta / alpha) * doi
    return oi, oq


def transmon_hamiltonian(Omega_I: float, Omega_Q: float, alpha: float,
                         n_levels: int = 3) -> np.ndarray:
    """n-level transmon Hamiltonian in the RWA frame at ω_q.

    Level energies (Duffing): E_k = (alpha/2)·k(k−1)
        k=0: 0   k=1: 0   k=2: alpha   k=3: 3·alpha   k=4: 6·alpha

    Drive: H_drive = (Omega_I/2)(a + a†) + i·(Omega_Q/2)(a − a†)

    Note: fixed 2026-12-15 — the previous version set E[2]=alpha but
    left E[3]=E[4]=0, so n_levels=5 gave diag(0,0,alpha,0,0) instead
    of diag(0,0,alpha,3alpha,6alpha).  3-level results were unaffected
    (E[0..2] identical); 5-level was wrong.
    """
    a = _lowering(n_levels)
    a_dag = a.conj().T
    n = a_dag @ a

    H_static = 0.5 * alpha * (n @ (n - np.eye(n_levels)))
    H_drive = 0.5 * (Omega_I * (a + a_dag) + 1j * Omega_Q * (a - a_dag))
    return H_static + H_drive



def integrate_unitary(H_func: Callable[[float], np.ndarray],
                      T: float, dt: float, n_levels: int = 3) -> np.ndarray:
    """RK4 integration of dU/dt = -i H(t) U, from U(0) = I.

    Adapts dt to the largest Hamiltonian element to guarantee stability,
    and raises with a clear message if the problem is too stiff for RK4
    at reasonable step counts. This prevents silent NaN propagation.
    """
    H0 = H_func(0.0)
    omega_max = float(np.max(np.abs(H0)))
    if omega_max < 1e-15:
        omega_max = 1.0

    dt_eff = min(dt, 0.05 / omega_max)
    if dt_eff < 1e-6:
        raise ValueError(
            f"RK4 stability: |H|max={omega_max:.3e} rad/ns requires "
            f"dt <= {dt_eff:.2e} ns, which exceeds step budget. "
            f"Reduce |alpha|, increase T, or use n_levels=2 for the "
            f"true 2-level limit (no |2> level to be detuned from)."
        )

    U = np.eye(n_levels, dtype=complex)
    t = 0.0
    n_steps = 0
    while t < T - 1e-12:
        t_next = min(t + dt_eff, T)
        h = t_next - t
        H1 = H_func(t)
        H2 = H_func(t + 0.5 * h)
        H4 = H_func(t_next)
        k1 = -1j * H1 @ U
        k2 = -1j * H2 @ (U + 0.5 * h * k1)
        k3 = -1j * H2 @ (U + 0.5 * h * k2)
        k4 = -1j * H4 @ (U + h * k3)
        U = U + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t = t_next
        n_steps += 1
        if n_steps > 5_000_000:
            raise RuntimeError(
                f"RK4 exceeded 5e6 steps at t={t:.3f} ns. "
                f"Problem is too stiff. Reduce |alpha| or use n_levels=2."
            )
    if not np.all(np.isfinite(U)):
        raise RuntimeError("RK4 result is non-finite; numerical instability.")
    return U


def integrate_density_matrix(
    H_func: Callable[[float], np.ndarray],
    rho0: np.ndarray,
    T: float,
    dt: float,
    L_ops: list = None,
    n_levels: int = 3,
) -> np.ndarray:
    """RK4 on dρ/dt = -i[H,ρ] + Σ (LρL† - ½{L†L, ρ}).

    Same adaptive-dt policy as `integrate_unitary`. Symmetrizes ρ at the end
    (drift from floating-point accumulation), and raises if ρ is non-finite.
    """
    rho = np.array(rho0, dtype=complex, copy=True)
    L_list = list(L_ops or [])
    LdL = [L.conj().T @ L for L in L_list]

    def rhs(rho_in: np.ndarray, t: float) -> np.ndarray:
        H = H_func(t)
        d = -1j * (H @ rho_in - rho_in @ H)
        for L, LL in zip(L_list, LdL):
            d = d + L @ rho_in @ L.conj().T - 0.5 * (LL @ rho_in + rho_in @ LL)
        return d

    H0 = H_func(0.0)
    omega_max = float(np.max(np.abs(H0)))
    if omega_max < 1e-15:
        omega_max = 1.0
    dt_eff = min(dt, 0.05 / omega_max)
    if dt_eff < 1e-6:
        raise ValueError(
            f"RK4 stability: |H|max={omega_max:.3e} rad/ns requires "
            f"dt <= {dt_eff:.2e}; use n_levels=2 or reduce |alpha|."
        )

    t = 0.0
    n_steps = 0
    while t < T - 1e-12:
        t_next = min(t + dt_eff, T)
        h = t_next - t
        k1 = rhs(rho, t)
        k2 = rhs(rho + 0.5 * h * k1, t + 0.5 * h)
        k3 = rhs(rho + 0.5 * h * k2, t + 0.5 * h)
        k4 = rhs(rho + h * k3, t_next)
        rho = rho + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t = t_next
        n_steps += 1
        if n_steps > 5_000_000:
            raise RuntimeError("integrate_density_matrix exceeded 5e6 steps.")
    if not np.all(np.isfinite(rho)):
        raise RuntimeError("RK4 result is non-finite; numerical instability.")
    return 0.5 * (rho + rho.conj().T)
