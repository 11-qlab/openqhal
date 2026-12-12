"""Phase 5 entanglement tests: entropy primitive + CFT scaling."""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.research.entanglement import (
    von_neumann_entropy, entropy_first_l_qubits,
    cft_entropy_ising_periodic, fit_central_charge,
)
from qhal_plus.research.tfim import ground_state


# ---- Core primitive tests ------------------------------------------------

def test_pure_state_entropy_is_zero():
    """A product state has zero entanglement entropy."""
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0   # |00>
    assert abs(entropy_first_l_qubits(psi, L=2, l=1)) < 1e-12


def test_bell_state_entropy_is_ln2():
    """A Bell state has S(l=1) = ln(2) for L=2."""
    psi = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    S = entropy_first_l_qubits(psi, L=2, l=1)
    assert abs(S - np.log(2)) < 1e-10, S


def test_full_bipartition_is_zero():
    """Entropy of l = L (or l = 0) is zero."""
    psi = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    assert abs(entropy_first_l_qubits(psi, L=2, l=2)) < 1e-12
    assert abs(entropy_first_l_qubits(psi, L=2, l=0)) < 1e-12


def test_purity_symmetry():
    """S(l) = S(L-l) for pure bipartite states."""
    L = 4
    vals, vecs = ground_state(L, g_over_J=1.0, k=1)
    psi = vecs[:, 0]
    for l in range(1, L):
        Sl  = entropy_first_l_qubits(psi, L, l)
        SLm = entropy_first_l_qubits(psi, L, L - l)
        assert abs(Sl - SLm) < 1e-10, (l, Sl, SLm)


def test_entropy_monotone_increasing_at_criticality():
    """S(l) monotone in l for l ≤ L/2 at TFIM criticality."""
    L = 10
    vals, vecs = ground_state(L, g_over_J=1.0, k=1)
    psi = vecs[:, 0]
    S = [entropy_first_l_qubits(psi, L, l) for l in range(1, L // 2 + 1)]
    for i in range(1, len(S)):
        assert S[i] > S[i - 1], (i, S)


def test_entropy_in_gapped_phase_is_ghz_cat():
    """In the gapped ferromagnetic phase (g << 1) with PERIODIC BC, the
    two degenerate ground states |0...0> and |1...1> form a GHZ-like cat.
    Any proper subsystem has MAXIMAL entropy S(l) = ln(2) ~= 0.693.

    This is the opposite of the intuitive "gapped => low entanglement"
    statement, which only holds for OPEN boundaries or with a symmetry-
    breaking field. Periodic + degenerate = cat.
    """
    L = 8
    vals, vecs = ground_state(L, g_over_J=0.1, k=1)
    psi = vecs[:, 0]
    for l in (1, 2, 3):
        S_l = entropy_first_l_qubits(psi, L, l)
        assert abs(S_l - np.log(2)) < 0.05, (l, S_l)


# ---- CFT predictions ------------------------------------------------------

def test_cft_formula_at_half_partition():
    """For l = L/2 (periodic), CFT: S = (c/3) ln(L/π) + const."""
    L = 12
    S = cft_entropy_ising_periodic(L, L // 2, c=0.5)
    # x = ln((L/π) sin(π/2)) = ln(L/π)
    expected = (0.5 / 3) * np.log(L / np.pi)
    assert abs(S - expected) < 1e-12, (S, expected)


# ---- End-to-end: extract c from TFIM ground state ----------------------

def test_extracted_central_charge_close_to_ising():
    """L=12 TFIM ground state entropy fit should give c within 0.2 of 0.5.

    Finite-size corrections are significant at L=12, but c should be
    clearly between 0.3 and 0.7, inconsistent with free boson (c=1).
    """
    L = 12
    vals, vecs = ground_state(L, g_over_J=1.0, k=1)
    psi = vecs[:, 0]
    ls = list(range(1, L // 2 + 1))
    S_ls = [entropy_first_l_qubits(psi, L, l) for l in ls]
    fit = fit_central_charge(L, ls, S_ls)
    c = fit["c"]
    assert 0.3 < c < 0.7, f"c = {c:.4f} outside [0.3, 0.7]"
    assert fit["r_squared"] > 0.95, fit["r_squared"]


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"\n{len(tests)} Phase-5 entanglement tests passed.")


if __name__ == "__main__":
    _run_all()
