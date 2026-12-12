"""Phase 5 TFIM tests: Hamiltonian correctness + phase transition."""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.research.tfim import (
    gap, ground_state, ground_state_energy, tfim_hamiltonian,
)


def test_hamiltonian_is_hermitian():
    for L in (3, 5, 7):
        H = tfim_hamiltonian(L, J=1.0, g=0.5).toarray()
        assert np.allclose(H, H.conj().T), L


def test_hamiltonian_dimensions():
    for L in (3, 5, 8):
        H = tfim_hamiltonian(L)
        assert H.shape == (2**L, 2**L)


def test_g_zero_degenerate_ground_state():
    """At g=0, ferromagnetic ground state is 2-fold degenerate."""
    L = 4
    vals, _ = ground_state(L, g_over_J=0.0, k=3)
    # Two degenerate ground states |0...0> and |1...1>
    assert abs(vals[0] - vals[1]) < 1e-8, vals


def test_g_zero_single_flip_gap():
    """At g=0, a single spin flip creates TWO domain walls (periodic BC).
    Each wall costs 2J, so gap to first excited = 4J = 4.0 for J=1.
    (For open boundaries it would be 2J — periodic doubles it.)
    """
    for L in (4, 6, 8):
        vals, _ = ground_state(L, g_over_J=0.0, k=3)
        assert abs((vals[2] - vals[0]) - 4.0) < 1e-8, (L, vals)


def test_large_g_paramagnetic_limit():
    """For g >> J, E_0 ≈ -g*L (each spin in |+> state)."""
    L = 6
    g = 10.0
    E0 = ground_state_energy(L, g_over_J=g)
    # Exact to first order: -g*L + small correction
    assert abs(E0 - (-g * L)) < 0.5, f"E0={E0} vs {-g*L}"


def test_gap_at_criticality_scales_as_inverse_L():
    """At g/J = 1 (critical point), finite-size gap ~ c/L, so L*gap ~ const.
    This is the correct finite-size signature of the 1D TFIM transition.
    (The gap is NOT minimized at g=1 for finite L — it's minimized at g=0.)
    """
    Ls = [6, 8, 10, 12]
    Lg = [L * gap(L, 1.0) for L in Ls]
    # L*gap(1) should be roughly constant — allow 30% variation
    mean = sum(Lg) / len(Lg)
    for v in Lg:
        assert abs(v - mean) / mean < 0.30, (Ls, Lg)


def test_gap_scales_down_with_L():
    """Finite-size scaling: min gap decreases as L grows."""
    g_at_critical = 1.0
    gaps_by_L = {L: gap(L, g_at_critical) for L in (4, 6, 8)}
    assert gaps_by_L[6] < gaps_by_L[4], gaps_by_L
    assert gaps_by_L[8] < gaps_by_L[6], gaps_by_L


def test_energy_decreases_with_g():
    """E_0(g) should decrease monotonically in g (variational principle)."""
    L = 6
    gs = [0.1, 0.5, 1.0, 1.5, 2.0]
    es = [ground_state_energy(L, g) for g in gs]
    for i in range(1, len(es)):
        assert es[i] < es[i - 1], (es, i)


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"\n{len(tests)} Phase-5 TFIM tests passed.")


if __name__ == "__main__":
    _run_all()
