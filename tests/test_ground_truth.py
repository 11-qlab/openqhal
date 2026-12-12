"""Ground-truth validation for the Lindblad, density-matrix pulse, and
compiler-bridge paths.

Each test has a specific, documented expectation:

  GT1  Lindblad (H=0) matches DensityMatrixSimulator Kraus path exactly.
  GT2  Lindblad with T1=T2=inf matches pure unitary exactly.
  GT3  Lindblad-during-pulse -> post-pulse-Kraus as T_gate shrinks.
  GT4  Sampled I/Q (analytic source) closes back to analytic pulse result.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.simulation import DensityMatrixSimulator, NoiseModel  # noqa: E402
from qhal_plus.physics.transmon import (  # noqa: E402
    integrate_density_matrix, gaussian_envelope, gaussian_derivative,
    gaussian_pi_pulse_amplitude,
)
from qhal_plus.physics.lindblad import transmon_collapse_operators  # noqa: E402
from qhal_plus.simulation.pulse_sim import (  # noqa: E402
    simulate_x_gate_lindblad, simulate_x_gate_from_samples,
    x_gate_state_fidelity,
)


# ---- GT1: Lindblad (H=0) == DensityMatrixSimulator ------------------------

def test_gt1_lindblad_matches_kraus_for_t1_only():
    t1, t2 = 50_000.0, 100_000.0  # T2 = 2 T1 -> no pure dephasing
    duration = 2_000.0

    # DM path
    nm = NoiseModel.from_calibration({"qubits": [
        {"id": 0, "t1_ns": t1, "t2_ns": t2},
    ]})
    psi = np.array([1.0, 0.0], dtype=complex)
    dm = DensityMatrixSimulator(1, nm)
    dm.set_state_vector(psi)
    dm.apply_noise(duration)
    rho_dm = dm.rho

    # Lindblad path
    L_ops = transmon_collapse_operators(2, t1, t2)
    rho0 = np.outer(psi, psi.conj())
    rho_lin = integrate_density_matrix(
        lambda _t: np.zeros((2, 2), dtype=complex),
        rho0, duration, dt=1.0, L_ops=L_ops, n_levels=2,
    )
    assert np.allclose(rho_dm, rho_lin, atol=1e-10), \
        f"T1-only diff = {np.max(np.abs(rho_dm - rho_lin)):.3e}"


def test_gt1_lindblad_matches_kraus_for_t1_and_t2():
    t1, t2 = 60_000.0, 90_000.0
    duration = 2_000.0

    nm = NoiseModel.from_calibration({"qubits": [
        {"id": 0, "t1_ns": t1, "t2_ns": t2},
    ]})
    # Start with a superposition so coherences are non-zero.
    psi = np.array([1.0, 1.0], dtype=complex) / math.sqrt(2.0)
    dm = DensityMatrixSimulator(1, nm)
    dm.set_state_vector(psi)
    dm.apply_noise(duration)
    rho_dm = dm.rho

    L_ops = transmon_collapse_operators(2, t1, t2)
    rho0 = np.outer(psi, psi.conj())
    rho_lin = integrate_density_matrix(
        lambda _t: np.zeros((2, 2), dtype=complex),
        rho0, duration, dt=1.0, L_ops=L_ops, n_levels=2,
    )
    assert np.allclose(rho_dm, rho_lin, atol=1e-6), \
        f"T1+T2 diff = {np.max(np.abs(rho_dm - rho_lin)):.3e}"


# ---- GT2: T1=T2=inf -> pure unitary ---------------------------------------

def test_gt2_lindblad_noiseless_matches_unitary():
    """With no collapse operators, the density-matrix RK4 must reduce to
    the unitary propagator on |0><0|."""
    from qhal_plus.physics.transmon import integrate_unitary
    from qhal_plus.physics.transmon import drag_envelope, transmon_hamiltonian

    T_ns = 15.0
    sigma = 0.25 * T_ns
    A_max = gaussian_pi_pulse_amplitude(T_ns, sigma)
    A = 1.0 * A_max
    beta = 0.5
    alpha = -1.885

    def H_func(t):
        oi, oq = drag_envelope(t, T_ns, A, sigma, beta, alpha)
        return transmon_hamiltonian(oi, oq, alpha, n_levels=3)

    rho0 = np.zeros((3, 3), dtype=complex); rho0[0, 0] = 1.0
    rho_lin = integrate_density_matrix(H_func, rho0, T_ns, 0.001, L_ops=[],
                                       n_levels=3)

    U = integrate_unitary(H_func, T_ns, 0.001, n_levels=3)
    rho_uni = U @ rho0 @ U.conj().T

    assert np.allclose(rho_lin, rho_uni, atol=1e-10), \
        f"diff = {np.max(np.abs(rho_lin - rho_uni)):.3e}"


# ---- GT3: pure-decoherence convergence (n_levels=2) ----------------------

def _post_pulse_kraus_p1_2level(T_ns, t1_ns, t2_ns):
    """Ideal 2-level pi pulse, then T1/T2 Kraus for T_ns. Returns P1."""
    from qhal_plus.simulation.pulse_sim import simulate_x_gate
    U = simulate_x_gate(
        amplitude_scale=1.0, beta=0.0, T_ns=T_ns,
        alpha_rad_ns=-1.885, n_levels=2, dt_ns=0.001,
    )
    rho0 = np.zeros((2, 2), dtype=complex); rho0[0, 0] = 1.0
    rho_u = U @ rho0 @ U.conj().T
    nm = NoiseModel.from_calibration({"qubits": [
        {"id": 0, "t1_ns": t1_ns, "t2_ns": t2_ns},
    ]})
    dm = DensityMatrixSimulator(1, nm)
    dm.rho = rho_u
    dm.apply_noise(T_ns)
    return float(np.real(dm.rho[1, 1]))


def test_gt3_during_pulse_converges_to_post_pulse_pure_decoherence():
    """In a true 2-level system (no leakage to |2>), during-pulse Lindblad
    must converge to post-pulse Kraus as T_gate -> 0.

    This isolates the *decoherence-ordering* effect. The 3-level leakage
    story is tested separately in test_gt3b.
    """
    t1, t2 = 60_000.0, 90_000.0
    residuals = {}
    for T_ns in (15.0, 5.0, 1.5):
        rho_lin = simulate_x_gate_lindblad(
            amplitude_scale=1.0, beta=0.0, T_ns=T_ns,
            alpha_rad_ns=-1.885, dt_ns=0.001, n_levels=2,
            t1_ns=t1, t2_ns=t2,
        )
        p1_lin = x_gate_state_fidelity(rho_lin, target=1)
        p1_kraus = _post_pulse_kraus_p1_2level(T_ns, t1, t2)
        residuals[T_ns] = abs(p1_lin - p1_kraus)

    assert residuals[15.0] < 5e-4, f"residual too large at T=15: {residuals}"
    assert residuals[15.0] > residuals[5.0] > residuals[1.5], (
        f"residual should shrink monotonically with T_gate: {residuals}"
    )


# ---- GT3b: leakage dynamics are the real 3-level story -------------------

def test_gt3b_leakage_dominates_at_short_drag_pulses():
    """At short T_gate with DRAG, Omega/alpha > 1 and leakage dominates.
    Both during-pulse and post-pulse methods give bad P1 — this is a
    pulse-quality limit, not a numerical failure.

    At T=15 ns, leakage < 1e-3. At T=1.5 ns, leakage > 1e-2.
    """
    rho_long = simulate_x_gate_lindblad(
        amplitude_scale=1.0, beta=0.5, T_ns=15.0,
        alpha_rad_ns=-1.885, dt_ns=0.001, n_levels=3,
        t1_ns=None, t2_ns=None,
    )
    rho_short = simulate_x_gate_lindblad(
        amplitude_scale=1.0, beta=0.5, T_ns=1.5,
        alpha_rad_ns=-1.885, dt_ns=0.001, n_levels=3,
        t1_ns=None, t2_ns=None,
    )
    leak_long = float(np.real(rho_long[2, 2]))
    leak_short = float(np.real(rho_short[2, 2]))
    assert leak_long < 1e-3, f"leakage at T=15 should be < 1e-3: {leak_long:.2e}"
    assert leak_short > 1e-2, f"leakage at T=1.5 should be > 1e-2: {leak_short:.2e}"
    # State at T=1.5 is dominated by leakage + residual coherence, i.e. the
    # pulse is not a pi-pulse anymore. Record that fact explicitly.
    p1_short = x_gate_state_fidelity(rho_short, target=1)
    assert p1_short < 0.90, f"T=1.5 shouldn't be a working pi-pulse: P1={p1_short:.3f}"


# ---- GT4: sampled I/Q closure (compiler bridge) ---------------------------

def test_gt4_sampled_iq_closes_to_analytic_pulse():
    T_ns = 15.0
    sigma = 0.25 * T_ns
    A = gaussian_pi_pulse_amplitude(T_ns, sigma)
    beta, alpha = 0.5, -1.885

    rho_analytic = simulate_x_gate_lindblad(
        amplitude_scale=1.0, beta=beta, T_ns=T_ns, alpha_rad_ns=alpha,
        dt_ns=0.001, n_levels=3, t1_ns=None, t2_ns=None,
    )

    n_samples = 151
    dt_sample = T_ns / (n_samples - 1)
    times = np.linspace(0.0, T_ns, n_samples)
    i_s = np.array([gaussian_envelope(t, T_ns, A, sigma) for t in times])
    q_s = np.array([(beta / alpha) * gaussian_derivative(t, T_ns, A, sigma)
                    for t in times])
    rho_sampled = simulate_x_gate_from_samples(
        i_s, q_s, dt_sample, alpha_rad_ns=alpha,
        n_levels=3, dt_rk4=0.001, t1_ns=None, t2_ns=None,
    )

    diff = float(np.max(np.abs(rho_analytic - rho_sampled)))
    assert diff < 1e-4, f"closure residual = {diff:.2e}"


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"\n{len(tests)} ground-truth tests passed.")


if __name__ == "__main__":
    _run_all()
