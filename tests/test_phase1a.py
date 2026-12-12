"""Phase 1A correctness tests. Runnable with pytest or `python tests/test_phase1a.py`."""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.simulation import (  # noqa: E402
    DensityMatrixSimulator,
    MonteCarloSimulator,
    NoiseModel,
    amplitude_damping_kraus,
    phase_damping_kraus,
)
from qhal_plus.physics.transmon import (  # noqa: E402
    integrate_unitary, transmon_hamiltonian,
)
from qhal_plus.simulation.pulse_sim import simulate_x_gate, x_gate_fidelity  # noqa: E402
from qhal_plus.ai import GateFidelityEnv  # noqa: E402


def _bell() -> np.ndarray:
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0 / math.sqrt(2.0)
    psi[3] = 1.0 / math.sqrt(2.0)
    return psi


# ---- Phase 1A: density matrix / noise ---------------------------------------

def test_kraus_completeness():
    for gamma in (0.0, 0.1, 0.5, 1.0):
        total = sum(K.conj().T @ K for K in amplitude_damping_kraus(gamma))
        assert np.allclose(total, np.eye(2), atol=1e-10)
    for lam in (0.0, 0.1, 0.5, 1.0):
        total = sum(K.conj().T @ K for K in phase_damping_kraus(lam))
        assert np.allclose(total, np.eye(2), atol=1e-10)


def test_amplitude_damping_full_decay():
    sim = DensityMatrixSimulator(1)
    sim.rho = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
    sim.apply_kraus_single(amplitude_damping_kraus(1.0), 0)
    assert abs(sim.rho[0, 0] - 1.0) < 1e-10
    assert abs(sim.rho[1, 1]) < 1e-10


def test_ideal_bell_fidelity_is_one():
    sim = DensityMatrixSimulator(2)
    sim.set_state_vector(_bell())
    assert abs(sim.fidelity_pure(_bell()) - 1.0) < 1e-12


def test_purity_is_one_for_pure_state():
    sim = DensityMatrixSimulator(2)
    sim.set_state_vector(_bell())
    assert abs(sim.purity() - 1.0) < 1e-12


def test_calibration_parser_roundtrip():
    cal = {"qubits": [
        {"id": 0, "t1_ns": 50_000.0, "t2_ns": 80_000.0},
        {"id": 1, "t1_ns": 45_000.0, "t2_ns": 70_000.0},
    ]}
    nm = NoiseModel.from_calibration(cal)
    assert nm.n_qubits == 2
    assert nm.for_qubit(0).t1_ns == 50_000.0
    assert nm.for_qubit(1).t2_ns == 70_000.0
    assert nm.for_qubit(99).t1_ns == 0.0


def test_dm_and_mc_agree_within_sampling_error():
    cal = {"qubits": [
        {"id": 0, "t1_ns": 50_000.0, "t2_ns": 80_000.0},
        {"id": 1, "t1_ns": 50_000.0, "t2_ns": 80_000.0},
    ]}
    nm = NoiseModel.from_calibration(cal)
    psi = _bell()

    dm = DensityMatrixSimulator(2, nm)
    dm.set_state_vector(psi)
    dm.apply_noise(2_000.0)
    fid_dm = dm.fidelity_pure(psi)

    mc = MonteCarloSimulator(2, nm, n_traj=4000, seed=42)
    mc.set_state_vector(psi)
    rho_mc = mc.run(U=None, duration_ns=2_000.0)
    fid_mc = float(np.real(psi.conj() @ rho_mc @ psi))

    assert abs(fid_dm - fid_mc) < 0.02, (fid_dm, fid_mc)


# ---- DRAG integration tests -------------------------------------------------

def test_transmon_hamiltonian_hermitian():
    for n in (2, 3):
        H = transmon_hamiltonian(0.1, 0.05, alpha=-1.885, n_levels=n)
        assert np.allclose(H, H.conj().T)


def test_zero_amplitude_gives_identity():
    def H_func(_t):
        return np.zeros((3, 3), dtype=complex)

    U = integrate_unitary(H_func, T=5.0, dt=0.1, n_levels=3)
    assert np.allclose(U, np.eye(3), atol=1e-10)


def test_two_level_ideal_pi_pulse_is_perfect_x():
    """TRUE 2-level limit: no |2> level, so no leakage by construction.

    This is the physically-correct way to test the ideal pi-pulse. The
    previous test used alpha=-1e6 with n_levels=3, which is RK4-stiff
    and diverges; that was a test bug, not a physics bug.
    """
    U = simulate_x_gate(
        amplitude_scale=1.0, beta=0.0, T_ns=15.0,
        alpha_rad_ns=-1.885, n_levels=2, dt_ns=0.1,
    )
    F_total, F_coh, P_leak = x_gate_fidelity(U)
    assert F_coh > 0.9999, F_coh
    assert P_leak == 0.0, P_leak
    assert abs(F_total - F_coh) < 1e-15


def test_rk4_raises_on_stiff_problem():
    """alpha=-1e6 with n_levels=3 must fail loudly, not silently NaN."""
    import pytest
    with pytest.raises(ValueError, match="RK4 stability"):
        simulate_x_gate(
            amplitude_scale=1.0, beta=0.0, T_ns=15.0,
            alpha_rad_ns=-1.0e6, n_levels=3, dt_ns=0.1,
        )


def test_drag_reduces_coherent_error_at_realistic_alpha():
    """In this regime (T=15 ns, Omega/alpha ~ 0.18), DRAG's dominant effect
    is AC-Stark-phase suppression. Leakage stays near the ~3e-4 envelope floor.
    """
    U0 = simulate_x_gate(amplitude_scale=1.0, beta=0.0, T_ns=15.0)
    U1 = simulate_x_gate(amplitude_scale=1.0, beta=0.5, T_ns=15.0)
    f_tot0, coh0, _ = x_gate_fidelity(U0)
    f_tot1, coh1, _ = x_gate_fidelity(U1)
    assert coh1 > coh0 + 1e-3, (coh0, coh1)
    assert f_tot1 > f_tot0, (f_tot0, f_tot1)


def test_env_reward_has_nonzero_beta_optimum():
    env = GateFidelityEnv(noise_model=None)
    f0 = env.step((1.0, 0.0))
    beta_grid = np.linspace(-0.5, 1.5, 21)
    scores = [env.step((1.0, float(b))) for b in beta_grid]
    best = max(scores)
    best_beta = float(beta_grid[int(np.argmax(scores))])
    assert best > f0 + 1e-4, (f0, best, best_beta)
    assert best_beta > 0.0, best_beta


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"\n{len(tests)} tests passed.")


if __name__ == "__main__":
    _run_all()
