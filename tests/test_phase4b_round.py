"""Phase 4B: syndrome extraction + correction tests."""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.error_correction import (
    analytic_logical_error_rate, run_one_round,
)


# ---- Syndrome detection: deterministic cases -------------------------

def test_no_error_syndrome_is_00():
    r = run_one_round("000", errors=())
    assert r["syndrome"] == (0, 0)
    assert r["correction"] is None
    assert r["data_probabilities"]["000"] > 0.999


def test_x_on_q0_syndrome_10():
    r = run_one_round("000", errors=(0,))
    assert r["syndrome"] == (1, 0), r["syndrome"]
    assert r["correction"] == 0
    # After correction, data should be back to 000
    assert r["data_probabilities"]["000"] > 0.999, r["data_probabilities"]


def test_x_on_q1_syndrome_11():
    r = run_one_round("000", errors=(1,))
    assert r["syndrome"] == (1, 1), r["syndrome"]
    assert r["correction"] == 1
    assert r["data_probabilities"]["000"] > 0.999


def test_x_on_q2_syndrome_01():
    r = run_one_round("000", errors=(2,))
    assert r["syndrome"] == (0, 1), r["syndrome"]
    assert r["correction"] == 2
    assert r["data_probabilities"]["000"] > 0.999


# ---- Distance-3 failure mode: two errors produce logical error ----

def test_two_errors_q0_q1_logical_failure():
    """X on q0 AND q1 → syndrome (0,1), correction on q2 → |111>."""
    r = run_one_round("000", errors=(0, 1))
    assert r["syndrome"] == (0, 1), r["syndrome"]
    assert r["correction"] == 2
    # Logical error: data went from |000> to |111> = logical 1
    assert r["data_probabilities"]["111"] > 0.999, r["data_probabilities"]


def test_two_errors_q0_q2_logical_failure():
    r = run_one_round("000", errors=(0, 2))
    assert r["syndrome"] == (1, 1), r["syndrome"]
    assert r["correction"] == 1
    assert r["data_probabilities"]["111"] > 0.999


def test_two_errors_q1_q2_logical_failure():
    r = run_one_round("000", errors=(1, 2))
    assert r["syndrome"] == (1, 0), r["syndrome"]
    assert r["correction"] == 0
    assert r["data_probabilities"]["111"] > 0.999


def test_three_errors_logical_failure():
    r = run_one_round("000", errors=(0, 1, 2))
    assert r["syndrome"] == (0, 0), r["syndrome"]
    assert r["correction"] is None
    assert r["data_probabilities"]["111"] > 0.999


# ---- The correction actually corrects |1_L> too --------------------

def test_single_error_on_logical_1():
    """|1_L> = |111>. X on q0 gives |011>. Syndrome (1,0), correct on q0 → |111>."""
    r = run_one_round("111", errors=(0,))
    assert r["syndrome"] == (1, 0), r["syndrome"]
    assert r["correction"] == 0
    assert r["data_probabilities"]["111"] > 0.999


# ---- Analytic rate matches Phase 4A --------------------------------

def test_analytic_rate_matches_phase4a():
    from qhal_plus.error_correction import RepetitionCode
    for p in (0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5):
        a = analytic_logical_error_rate(p)
        b = RepetitionCode.analytic_logical_error_bitflip(p)
        assert abs(a - b) < 1e-15, (p, a, b)


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"\n{len(tests)} Phase-4B tests passed.")


if __name__ == "__main__":
    _run_all()
