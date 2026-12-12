"""Phase 4B.2: noisy syndrome extraction and threshold tests."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.error_correction import run_one_round_noisy


def test_ideal_noiseless_is_exact():
    """p=0 everywhere -> no logical error, exact."""
    r = run_one_round_noisy("000", 0.0, 0.0, 0.0)
    assert r["p_logical"] < 1e-12, r["p_logical"]
    assert abs(r["trace"] - 1.0) < 1e-12, r["trace"]


def test_readout_only_is_harmless():
    """Readout errors alone are corrected by the majority vote.

    A single wrong syndrome gives exactly one X correction, which the
    majority vote then erases. So P_logical = 0 exactly for readout-only."""
    r = run_one_round_noisy("000", 0.0, 0.0, 0.05)
    assert r["p_logical"] < 1e-9, r["p_logical"]


def test_data_errors_alone_match_analytic():
    """Data errors only (noisy syndrome inactive) reproduce Phase 4A rate."""
    from qhal_plus.error_correction import analytic_logical_error_rate
    p = 0.02
    r = run_one_round_noisy("000", p, 0.0, 0.0)
    expected = analytic_logical_error_rate(p)
    assert abs(r["p_logical"] - expected) < 1e-6, (r["p_logical"], expected)


def test_cnot_errors_alone():
    """CNOT errors alone (data noise zero) produce nonzero logical errors."""
    r = run_one_round_noisy("000", 0.0, 0.05, 0.0)
    assert r["p_logical"] > 1e-4, r["p_logical"]
    # Should still be lower than 5% (the raw CNOT rate)
    assert r["p_logical"] < 0.05, r["p_logical"]


def test_noisy_worse_than_noiseless():
    """At fixed data error, adding syndrome noise increases P_logical."""
    p = 0.01
    clean = run_one_round_noisy("000", p, 0.0, 0.0)["p_logical"]
    noisy = run_one_round_noisy("000", p, p, p)["p_logical"]
    assert noisy > clean, (clean, noisy)


def test_code_helps_below_threshold():
    """At p=0.01 symmetric noise, code should still beat uncoded."""
    p = 0.01
    r = run_one_round_noisy("000", p, p, p)
    assert r["p_logical"] < p, (r["p_logical"], p)


def test_code_hurts_above_threshold():
    """At p=0.20, noisy syndrome makes the code worse than uncoded."""
    p = 0.20
    r = run_one_round_noisy("000", p, p, p)
    assert r["p_logical"] > p, (r["p_logical"], p)


def test_threshold_exists():
    """There is a threshold p in [0.01, 0.5] where code stops helping."""
    ps = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30]
    helps = [run_one_round_noisy("000", p, p, p)["p_logical"] < p for p in ps]
    # First one helps, last one hurts
    assert helps[0] is True, "p=0.001 should be below threshold"
    assert helps[-1] is False, "p=0.30 should be above threshold"
    # Monotone: once it stops helping, it stays that way
    crossed = False
    for h in helps:
        if not h:
            crossed = True
        if crossed:
            assert not h, f"unexpected re-crossing: helps={helps}"


def test_logical_1_symmetric():
    """|111> input has same P_logical as |000> under symmetric noise."""
    p = 0.02
    r0 = run_one_round_noisy("000", p, p, p)["p_logical"]
    r1 = run_one_round_noisy("111", p, p, p)["p_logical"]
    assert abs(r0 - r1) < 1e-9, (r0, r1)


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"\n{len(tests)} Phase-4B.2 tests passed.")


if __name__ == "__main__":
    _run_all()
