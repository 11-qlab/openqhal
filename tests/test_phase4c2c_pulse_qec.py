"""Tests for pulse-level QEC: compiled vs ideal CNOT error."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.error_correction.pulse_qec import (
    cnot_error_from_gates, cz_gate_error_ideal,
    p_cnot_compiled, p_cnot_ideal, x_gate_error,
)


def test_x_gate_error_compiled_ge_ideal():
    """3-level (with leakage) should have >= error than 2-level (no leakage)."""
    T1, T2, T_h, alpha = 60_000.0, 90_000.0, 15.0, -1.885
    p_c = x_gate_error(T_h, T1, T2, alpha, n_levels=3)
    p_i = x_gate_error(T_h, T1, T2, alpha, n_levels=2)
    assert p_c >= p_i, (p_c, p_i)
    assert p_c < 1e-2, f"unexpectedly large X error: {p_c}"


def test_cz_error_zero_at_zero_T():
    assert cz_gate_error_ideal(0.0, 60_000.0, 90_000.0) < 1e-15


def test_cz_error_monotone_in_T():
    T1, T2 = 60_000.0, 90_000.0
    p1 = cz_gate_error_ideal(50.0, T1, T2)
    p2 = cz_gate_error_ideal(500.0, T1, T2)
    assert p2 > p1


def test_cnot_error_combines_multiplicatively():
    p_h, p_cz = 1e-4, 2e-4
    expected = 1 - (1 - p_h) ** 2 * (1 - p_cz)
    got = cnot_error_from_gates(p_h, p_cz)
    assert abs(got - expected) < 1e-15


def test_compiled_exceeds_ideal():
    """Compiled CNOT error > ideal CNOT error at realistic params."""
    comp = p_cnot_compiled(15.0, 50.0, 60_000.0, 90_000.0, -1.885)
    ideal = p_cnot_ideal(15.0, 50.0, 60_000.0, 90_000.0, -1.885)
    assert comp["p_cnot"] > ideal["p_cnot"], (comp, ideal)
    assert comp["p_cnot"] < 1e-2, comp["p_cnot"]


def test_leakage_gap_grows_for_shorter_pulses():
    """Shorter pulse -> higher Omega -> DRAG leakage is MORE important
    (DRAG is perturbative in Omega/alpha). So the relative gap between
    compiled and ideal grows as T_h shrinks. This is the correct physics.
    """
    T1, T2, alpha = 60_000.0, 90_000.0, -1.885
    p_c_short = p_cnot_compiled(5.0, 50.0, T1, T2, alpha)["p_cnot"]
    p_i_short = p_cnot_ideal(5.0, 50.0, T1, T2, alpha)["p_cnot"]
    p_c_long = p_cnot_compiled(30.0, 50.0, T1, T2, alpha)["p_cnot"]
    p_i_long = p_cnot_ideal(30.0, 50.0, T1, T2, alpha)["p_cnot"]
    rel_short = (p_c_short - p_i_short) / p_i_short
    rel_long = (p_c_long - p_i_long) / p_i_long
    # Shorter pulse -> LARGER relative leakage gap
    assert rel_short > rel_long, (rel_short, rel_long)
    assert rel_short > 0.5, f"expected >50% leakage gap at T=5ns, got {rel_short}"


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"\n{len(tests)} pulse-QEC tests passed.")


if __name__ == "__main__":
    _run_all()
