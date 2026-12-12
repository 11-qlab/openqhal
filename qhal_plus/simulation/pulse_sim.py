"""Pulse-level X-gate simulation with leakage accounting.

`amplitude_scale=1.0` means "true pi pulse for the truncated Gaussian".

Fidelity definitions:
- F_coherent = (|Tr(X^dag U_2)|^2 + 2) / 6, U_2 = U[:2, :2].
- P_leak = |U[2, 0]|^2 for n_levels >= 3; 0 for n_levels == 2.
- F_total = F_coherent * (1 - P_leak).

For n_levels=2, P_leak is exactly 0 by construction and F_total == F_coherent.
This is the correct way to test the "ideal pi pulse" limit; pushing
alpha -> -inf numerically explodes RK4 and is the wrong approach.
"""
from __future__ import annotations

import numpy as np

from qhal_plus.physics.transmon import (
    drag_envelope,
    gaussian_pi_pulse_amplitude,
    integrate_unitary,
    transmon_hamiltonian,
)


_X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)


def simulate_x_gate(
    amplitude_scale: float,
    beta: float,
    T_ns: float = 15.0,
    alpha_rad_ns: float = -1.8849556,   # -2*pi*0.3 rad/ns (~ -300 MHz)
    sigma_frac: float = 0.25,
    dt_ns: float = 0.1,
    n_levels: int = 3,
) -> np.ndarray:
    """Return the n_levels x n_levels propagator for a Gaussian+DRAG X pulse.

    amplitude_scale = 1.0 -> peak A = gaussian_pi_pulse_amplitude(T, sigma).
    n_levels = 2 -> clean 2-level X, no leakage by construction.
    n_levels = 3 -> 3-level transmon; leakage and AC Stark phase are real.
    """
    if n_levels not in (2, 3):
        raise ValueError(f"n_levels must be 2 or 3, got {n_levels}")
    if n_levels == 2 and beta != 0.0 and alpha_rad_ns == 0.0:
        raise ValueError("beta != 0 requires alpha != 0 (DRAG divides by alpha)")

    sigma = sigma_frac * T_ns
    A_max = gaussian_pi_pulse_amplitude(T_ns, sigma)
    A = amplitude_scale * A_max

    def H_func(t: float) -> np.ndarray:
        if n_levels == 2:
            # In a true 2-level system there is no AC Stark phase from |2>
            # to correct, so DRAG is inactive regardless of beta.
            oi = float(np.real(
                transmon_hamiltonian(
                    _envelope_only(t, T_ns, A, sigma), 0.0,
                    alpha_rad_ns, n_levels=2,
                )[0, 1].real * 2.0
            ))
            return transmon_hamiltonian(oi, 0.0, alpha_rad_ns, n_levels=2)
        oi, oq = drag_envelope(t, T_ns, A, sigma, beta, alpha_rad_ns)
        return transmon_hamiltonian(oi, oq, alpha_rad_ns, n_levels=n_levels)

    return integrate_unitary(H_func, T_ns, dt_ns, n_levels=n_levels)


def _envelope_only(t: float, T: float, A: float, sigma: float) -> float:
    import math
    return A * math.exp(-((t - 0.5 * T) ** 2) / (2.0 * sigma * sigma))


def x_gate_fidelity(U: np.ndarray) -> tuple[float, float, float]:
    """Return (F_total, F_coherent, P_leak). Works for 2x2 and 3x3 U."""
    U_2 = U[:2, :2]
    tr = np.trace(_X2.conj().T @ U_2)
    F_coherent = (float(np.abs(tr) ** 2) + 2.0) / 6.0
    if U.shape[0] >= 3:
        P_leak = float(np.abs(U[2, 0]) ** 2)
    else:
        P_leak = 0.0
    F_total = F_coherent * (1.0 - P_leak)
    return F_total, F_coherent, P_leak


def simulate_x_gate_lindblad(
    amplitude_scale: float,
    beta: float,
    T_ns: float = 15.0,
    alpha_rad_ns: float = -1.8849556,
    sigma_frac: float = 0.25,
    dt_ns: float = 0.001,
    n_levels: int = 3,
    t1_ns: float = None,
    t2_ns: float = None,
) -> np.ndarray:
    """Density matrix after a Gaussian+DRAG X gate, with T1/T2 DURING the pulse.

    Returns ρ (n_levels × n_levels), starting from |0><0|.
    """
    from qhal_plus.physics.lindblad import transmon_collapse_operators
    from qhal_plus.physics.transmon import integrate_density_matrix

    sigma = sigma_frac * T_ns
    A_max = gaussian_pi_pulse_amplitude(T_ns, sigma)
    A = amplitude_scale * A_max

    def H_func(t: float) -> np.ndarray:
        if n_levels == 2:
            # A true 2-level system has no AC Stark phase to correct; DRAG
            # must be disabled here. Applying it would inject artificial
            # phase error and invalidate the pure-decoherence convergence test.
            from qhal_plus.physics.transmon import gaussian_envelope as _env
            oi = _env(t, T_ns, A, sigma)
            return transmon_hamiltonian(oi, 0.0, alpha_rad_ns, n_levels=2)
        oi, oq = drag_envelope(t, T_ns, A, sigma, beta, alpha_rad_ns)
        return transmon_hamiltonian(oi, oq, alpha_rad_ns, n_levels=n_levels)

    L_ops = transmon_collapse_operators(n_levels, t1_ns or 0.0, t2_ns or 0.0)
    rho0 = np.zeros((n_levels, n_levels), dtype=complex)
    rho0[0, 0] = 1.0
    return integrate_density_matrix(H_func, rho0, T_ns, dt_ns, L_ops=L_ops,
                                    n_levels=n_levels)


def simulate_x_gate_from_samples(
    i_samples: np.ndarray,
    q_samples: np.ndarray,
    dt_sample_ns: float,
    alpha_rad_ns: float,
    n_levels: int = 3,
    dt_rk4: float = 0.001,
    t1_ns: float = None,
    t2_ns: float = None,
) -> np.ndarray:
    """Compiler bridge: I/Q samples -> final density matrix.

    Samples may come from any source (OpenQHAL compiler, scheduler, AWG
    trace, analytic envelope). Linear interpolation onto the RK4 grid.

    Closure: feeding analytic samples generated from
    `gaussian_envelope`/`drag_envelope` must match `simulate_x_gate_lindblad`
    to RK4 precision. This is the pipeline-validity test.
    """
    from qhal_plus.physics.lindblad import transmon_collapse_operators
    from qhal_plus.physics.transmon import (
        integrate_density_matrix, integrate_unitary,
    )

    i_s = np.asarray(i_samples, dtype=float)
    q_s = np.asarray(q_samples, dtype=float)
    if i_s.shape != q_s.shape:
        raise ValueError("i/q sample shapes must match")
    if i_s.ndim != 1:
        raise ValueError("i/q samples must be 1-D")
    n_samples = i_s.shape[0]
    if n_samples < 2:
        raise ValueError("need at least 2 samples")
    T_ns = (n_samples - 1) * dt_sample_ns

    def _interp(samples: np.ndarray, t: float) -> float:
        idx_f = t / dt_sample_ns
        i0 = int(np.clip(np.floor(idx_f), 0, n_samples - 1))
        i1 = min(i0 + 1, n_samples - 1)
        frac = idx_f - i0
        return float((1.0 - frac) * samples[i0] + frac * samples[i1])

    def H_func(t: float) -> np.ndarray:
        oi = _interp(i_s, t)
        oq = _interp(q_s, t)
        return transmon_hamiltonian(oi, oq, alpha_rad_ns, n_levels=n_levels)

    rho0 = np.zeros((n_levels, n_levels), dtype=complex)
    rho0[0, 0] = 1.0

    if (t1_ns or 0.0) > 0 or (t2_ns or 0.0) > 0:
        L_ops = transmon_collapse_operators(n_levels, t1_ns or 0.0, t2_ns or 0.0)
        return integrate_density_matrix(H_func, rho0, T_ns, dt_rk4,
                                        L_ops=L_ops, n_levels=n_levels)
    U = integrate_unitary(H_func, T_ns, dt_rk4, n_levels=n_levels)
    return U @ rho0 @ U.conj().T


def x_gate_state_fidelity(rho: np.ndarray, target: int = 1) -> float:
    """<target|ρ|target>. For an X gate from |0>, target=1."""
    return float(np.real(rho[target, target]))


def x_gate_breakdown(rho: np.ndarray) -> dict:
    """Return P0, P1, P_leak(=Σ_{i>=2} ρ_ii)."""
    diag = np.real(np.diag(rho))
    return {
        "P0": float(diag[0]),
        "P1": float(diag[1]) if len(diag) > 1 else 0.0,
        "P_leak": float(diag[2:].sum()) if len(diag) > 2 else 0.0,
    }
