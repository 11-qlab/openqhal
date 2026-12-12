"""Option 2 ground-truth tests: 2-qubit Bell prep, readout, IBM comparison."""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.simulation.bell import (
    bell_phi_plus, bell_fidelity,
    cz_noiseless, cnot_noiseless,
    h_gate_matrix, ry_pulse_matrix,
    prepare_bell, prepare_bell_noiseless,
)
from qhal_plus.simulation.readout import (
    bell_target_probability, two_qubit_assignment,
)


# ---- GT1: noiseless CZ gives exact CZ up to phases ----------------------

def test_cz_noiseless_is_diagonal_in_computational_basis():
    U_cz = cz_noiseless(T_gate_ns=300.0, dt_ns=0.001)
    # computational subspace indices 0, 1, 3, 4
    idx = [0, 1, 3, 4]
    for i in idx:
        for j in idx:
            if i != j:
                assert abs(U_cz[i, j]) < 1e-6, (i, j, U_cz[i, j])


def test_cz_noiseless_phase_on_11_is_minus_one():
    U_cz = cz_noiseless(T_gate_ns=300.0, dt_ns=0.001)
    # |11> = index 4
    phase_11 = U_cz[4, 4]
    assert abs(phase_11 - (-1.0)) < 1e-3, phase_11


# ---- GT2: noiseless Bell prep gives |Phi+> exactly ----------------------

def test_bell_noiseless_fidelity_is_one():
    rho = prepare_bell_noiseless(T_h_ns=30.0, T_cz_ns=300.0, dt_ns=0.001)
    f = bell_fidelity(rho)
    assert abs(f - 1.0) < 1e-6, f


def test_bell_noiseless_matches_phi_plus_state():
    """Compare full 9x9 rho to |Phi+><Phi+| in the computational subspace."""
    rho = prepare_bell_noiseless(T_h_ns=30.0, T_cz_ns=300.0, dt_ns=0.001)
    psi = bell_phi_plus()
    rho_expected = np.outer(psi, psi.conj())
    # Only check computational-basis elements; higher levels should be ~0
    idx = [0, 4]
    for a in idx:
        for b in idx:
            assert abs(rho[a, b] - rho_expected[a, b]) < 1e-6, (a, b)


# ---- GT3: noiseless readout gives 100% target ----------------------------

def test_readout_noiseless_gives_100_percent():
    rho = prepare_bell_noiseless(T_h_ns=30.0, T_cz_ns=300.0, dt_ns=0.001)
    p = bell_target_probability(rho, p_err_q0=0.0, p_err_q1=0.0)
    assert abs(p - 1.0) < 1e-6, p


# ---- GT4: readout error reduces target monotonically --------------------

def test_readout_error_reduces_target():
    rho = prepare_bell_noiseless(T_h_ns=30.0, T_cz_ns=300.0, dt_ns=0.001)
    p0 = bell_target_probability(rho, 0.0, 0.0)
    p1 = bell_target_probability(rho, 0.01, 0.01)
    p2 = bell_target_probability(rho, 0.05, 0.05)
    assert p0 > p1 > p2, (p0, p1, p2)
    # Bell state populations are half in 00, half in 11. A readout error of
    # p on each qubit gives (1-p)^2 + p^2 probability of landing in 00 or 11.
    for p_err, expected in [(0.01, 0.99**2 + 0.01**2),
                            (0.05, 0.95**2 + 0.05**2)]:
        got = bell_target_probability(rho, p_err, p_err)
        assert abs(got - expected) < 1e-6, (p_err, got, expected)


# ---- GT5: T1/T2 reduces fidelity slightly -------------------------------

def test_bell_with_decoherence_reduces_fidelity():
    rho_ideal = prepare_bell_noiseless(T_h_ns=30.0, T_cz_ns=300.0)
    rho_noisy = prepare_bell(
        T_h_ns=30.0, T_cz_ns=300.0,
        t1_q0_ns=250_000.0, t2_q0_ns=150_000.0,
        t1_q1_ns=250_000.0, t2_q1_ns=150_000.0,
    )
    f_ideal = bell_fidelity(rho_ideal)
    f_noisy = bell_fidelity(rho_noisy)
    assert f_noisy < f_ideal, (f_ideal, f_noisy)
    # With T1=250 us and gates totaling ~400 ns, fidelity should stay above 0.99
    assert f_noisy > 0.99, f_noisy


# ---- GT6: realistic IBM parameters reproduce ~98.24% --------------------

def test_ibm_parameters_reproduce_reported_target():
    """Using published IBM Kingston parameters, target probability should
    be within 1% of the reported 98.24%.

    Parameters:
      T1 = 250 us, T2 = 150 us (typical Kingston median)
      T_h = 35 ns (per single-qubit gate)
      T_cz = 350 ns (typical tunable-coupler CZ)
      readout error = 0.7% per qubit (typical Kingston)
    """
    rho = prepare_bell(
        T_h_ns=35.0, T_cz_ns=350.0,
        t1_q0_ns=250_000.0, t2_q0_ns=150_000.0,
        t1_q1_ns=250_000.0, t2_q1_ns=150_000.0,
        dt_ns=0.001,
    )
    p = bell_target_probability(rho, p_err_q0=0.007, p_err_q1=0.007)
    # Reported IBM target = 0.9824
    assert abs(p - 0.9824) < 0.01, f"IBM model gives {p:.4f}, expected 0.9824 +- 0.01"


# ---- GT7: readout assignment matrix is valid ----------------------------

def test_assignment_matrix_is_stochastic():
    A = two_qubit_assignment(0.01, 0.02)
    for i in range(4):
        assert abs(A[i, :].sum() - 1.0) < 1e-12, (i, A[i, :].sum())


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"\n{len(tests)} Option-2 tests passed.")


if __name__ == "__main__":
    _run_all()
