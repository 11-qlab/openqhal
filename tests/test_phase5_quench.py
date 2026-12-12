"""Phase 5 quench tests: RK4 correctness + KZ scaling."""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.research.quench import (
    build_parts, expected_domain_walls, ground_state_at, quench, rk4_evolve,
)


def test_norm_preserved():
    """RK4 on -iH preserves the norm."""
    L = 4
    H_ZZ, H_X = build_parts(L)
    rng = np.random.default_rng(0)
    psi_0 = rng.normal(size=2**L) + 1j * rng.normal(size=2**L)
    psi_0 /= np.linalg.norm(psi_0)

    def g_func(t): return 1.0 + 0.5 * np.sin(t)

    psi_f = rk4_evolve(psi_0, H_ZZ, H_X, g_func, T=2.0, dt=0.01)
    assert abs(np.linalg.norm(psi_f) - 1.0) < 1e-10


def test_rk4_matches_exact_for_time_independent_H():
    """For H constant in t, RK4 should match scipy.linalg.expm."""
    from scipy.linalg import expm
    L = 4
    H_ZZ, H_X = build_parts(L)
    H_full = (H_ZZ + 1.0 * H_X).toarray()

    rng = np.random.default_rng(1)
    psi_0 = rng.normal(size=2**L) + 1j * rng.normal(size=2**L)
    psi_0 /= np.linalg.norm(psi_0)

    def g_const(t): return 1.0

    psi_rk4 = rk4_evolve(psi_0, H_ZZ, H_X, g_const, T=1.0, dt=0.01)
    psi_exact = expm(-1j * H_full * 1.0) @ psi_0
    psi_exact /= np.linalg.norm(psi_exact)

    # Compare up to global phase
    overlap = abs(np.vdot(psi_exact, psi_rk4))
    assert abs(overlap - 1.0) < 1e-6, overlap


def test_ground_state_at_high_g_is_paramagnetic():
    """At g=2, ground state is close to |+>^L, so <N_dw>/L ~ 1/2."""
    L = 6
    psi, _ = ground_state_at(L, g=2.0)
    rho = expected_domain_walls(psi, L) / L
    assert 0.3 < rho < 0.6, rho


def test_ground_state_at_low_g_is_ferromagnetic():
    """At g=0.1, ground state is close to |0...0>, so <N_dw>/L ~ 0."""
    L = 6
    psi, _ = ground_state_at(L, g=0.1)
    rho = expected_domain_walls(psi, L) / L
    assert rho < 0.05, rho


def test_quench_fast_gives_many_defects():
    """Very fast quench (T_Q << 1) leaves state in initial paramagnet,
    defect density ~1/2."""
    L = 6
    _, n_dw = quench(L, T_Q=0.1, dt=0.005)
    rho = n_dw / L
    assert rho > 0.3, rho


def test_quench_slow_gives_few_defects():
    """Slow quench (T_Q >> 1) is closer to adiabatic, fewer defects."""
    L = 6
    _, n_dw = quench(L, T_Q=200.0, dt=0.05)
    rho = n_dw / L
    assert rho < 0.2, rho


def test_quench_defects_decrease_with_slower_quench():
    """Defects decrease monotonically as T_Q grows (direction correct).

    HONEST LIMITATION: at L=8, the KZ regime is narrow — saturation
    occurs around T_Q~8 when xi_KZ ~ sqrt(T_Q) ~ L. Only 2-3 points
    are truly in the pre-saturation regime, so a precise power-law
    exponent cannot be extracted at L=8. Larger L is needed (L>=12)
    for a clean KZ fit.
    """
    L = 8
    T_Qs = [2.0, 4.0, 8.0]
    rho_rho = []
    for T_Q in T_Qs:
        _, n_dw = quench(L, T_Q)
        rho_rho.append(n_dw / L)
    # Defects should decrease with T_Q
    for i in range(1, len(rho_rho)):
        assert rho_rho[i] < rho_rho[i - 1], rho_rho
    # Power-law magnitude should be steeper than "flat" (-0.2)
    # but not absurdly steep
    x = np.log(T_Qs[:2])
    y = np.log(rho_rho[:2])
    alpha = (y[1] - y[0]) / (x[1] - x[0])
    assert alpha < -0.25, f"alpha = {alpha:.3f}"


def test_quench_saturates_at_large_T_Q():
    """At very slow quench, defect density plateaus at the finite-size
    ground-state value. This is the saturation regime, expected and real."""
    L = 8
    T_Qs = [16.0, 32.0, 64.0]
    rho_rho = []
    for T_Q in T_Qs:
        _, n_dw = quench(L, T_Q)
        rho_rho.append(n_dw / L)
    # All plateau values should agree within 20%
    mean = np.mean(rho_rho)
    for r in rho_rho:
        assert abs(r - mean) / mean < 0.2, (rho_rho, mean)


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"\n{len(tests)} Phase-5 quench tests passed.")


if __name__ == "__main__":
    _run_all()
