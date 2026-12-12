"""Repetition code tests: channels, decoding, analytic vs sampled."""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.simulation.channels import (
    bit_flip_kraus, depolarizing_kraus, phase_flip_kraus,
)
from qhal_plus.error_correction import RepetitionCode


def test_bit_flip_kraus_completeness():
    for p in (0.0, 0.1, 0.5, 0.9, 1.0):
        ops = bit_flip_kraus(p)
        total = sum(K.conj().T @ K for K in ops)
        assert np.allclose(total, np.eye(2), atol=1e-12), p


def test_phase_flip_kraus_completeness():
    for p in (0.0, 0.1, 0.5, 1.0):
        ops = phase_flip_kraus(p)
        total = sum(K.conj().T @ K for K in ops)
        assert np.allclose(total, np.eye(2), atol=1e-12), p


def test_depolarizing_kraus_completeness():
    for p in (0.0, 0.1, 0.5, 1.0):
        ops = depolarizing_kraus(p)
        total = sum(K.conj().T @ K for K in ops)
        assert np.allclose(total, np.eye(2), atol=1e-12), p


def test_majority_vote():
    decode = RepetitionCode.decode_majority
    assert decode([0, 0, 0]) == 0
    assert decode([0, 0, 1]) == 0
    assert decode([0, 1, 0]) == 0
    assert decode([1, 0, 0]) == 0
    assert decode([1, 1, 0]) == 1
    assert decode([1, 0, 1]) == 1
    assert decode([0, 1, 1]) == 1
    assert decode([1, 1, 1]) == 1


def test_analytic_formula_small_p():
    # For very small p, analytic ~ 3 p^2
    for p in (0.001, 0.005, 0.01):
        got = RepetitionCode.analytic_logical_error_bitflip(p)
        expected = 3 * p * p * (1 - p) + p ** 3
        assert abs(got - expected) < 1e-15, (p, got, expected)


def test_analytic_formula_p_half():
    # At p=0.5, code equals uncoded
    got = RepetitionCode.analytic_logical_error_bitflip(0.5)
    assert abs(got - 0.5) < 1e-12, got


def test_code_suppresses_error_at_p_001():
    """At p=0.01, code should reduce logical error by ~33x."""
    p = 0.01
    uncoded = p
    coded = RepetitionCode.analytic_logical_error_bitflip(p)
    improvement = uncoded / coded
    assert improvement > 30, improvement
    assert improvement < 40, improvement


def test_sampled_matches_analytic():
    """Monte Carlo should match analytic within sampling error."""
    from scripts.phase4_repetition import simulate_logical_error
    p = 0.05
    analytic = RepetitionCode.analytic_logical_error_bitflip(p)
    sampled = simulate_logical_error(p, n_trials=3000, seed=42)
    # 3-sigma for Binomial(3000, analytic)
    sigma = np.sqrt(analytic * (1 - analytic) / 3000)
    assert abs(sampled - analytic) < 3 * sigma, (sampled, analytic, sigma)


def test_encode_unitary_creates_bell_like_state():
    """Verify the encoder unitary is correct."""
    U = RepetitionCode.encode_plus_circuit_unitary()
    psi_000 = np.zeros(8, dtype=complex)
    psi_000[0] = 1.0
    psi_out = U @ psi_000
    # Should be |+>_L = (|000> + |111>)/sqrt(2)
    expected = np.zeros(8, dtype=complex)
    expected[0] = 1.0 / np.sqrt(2)
    expected[7] = 1.0 / np.sqrt(2)
    assert np.allclose(psi_out, expected, atol=1e-10), psi_out


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"\n{len(tests)} Phase-4A tests passed.")


if __name__ == "__main__":
    _run_all()
