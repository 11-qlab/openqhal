"""Phase 4C: surface code tests. Verify (n,k,d) params and decoder behaviour."""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.error_correction.surface_code import (
    _span_set,
    LOGICAL_X, LOGICAL_Z, N_DATA, X_CHECKS, Z_CHECKS,
    get_decoders, has_logical_x, has_logical_z,
    syndrome_x_checks, syndrome_z_checks,
    verify_parameters,
)
from qhal_plus.error_correction.surface_round import (
    logical_error_rate, run_one_shot, uncoded_error_rate,
)


# ---- Code parameters -------------------------------------------------------

def test_code_parameters():
    """Verify the code has (n=9, k=1, d=3)."""
    params = verify_parameters()
    assert params["n"] == 9
    assert params["k"] == 1
    assert params["d"] == 3


def test_commutation():
    """Every X-check must have even overlap with every Z-check."""
    for xc in X_CHECKS:
        for zc in Z_CHECKS:
            overlap = len(set(xc) & set(zc))
            assert overlap % 2 == 0, (xc, zc, overlap)


def test_logical_operators_anti_commute():
    """LOGICAL_X and LOGICAL_Z must have odd overlap."""
    overlap = len(set(LOGICAL_X) & set(LOGICAL_Z))
    assert overlap % 2 == 1, overlap


def test_logical_operators_commute_with_checks():
    """Logical X commutes with Z-checks; logical Z commutes with X-checks."""
    for zc in Z_CHECKS:
        assert len(set(LOGICAL_X) & set(zc)) % 2 == 0
    for xc in X_CHECKS:
        assert len(set(LOGICAL_Z) & set(xc)) % 2 == 0


# ---- Decoder behaviour -----------------------------------------------------

def test_decoder_corrects_single_x_errors():
    """All single X errors are correctly identified and corrected."""
    decoder_X, _ = get_decoders()
    for i in range(N_DATA):
        err = tuple(1 if j == i else 0 for j in range(N_DATA))
        s = syndrome_z_checks(err)
        corr = decoder_X[s]
        residual = tuple(a ^ b for a, b in zip(err, corr))
        # No logical error; residual should be all-zero (or a weight-0 stabilizer)
        assert not has_logical_x(residual), (i, residual)


def test_decoder_corrects_single_z_errors():
    _, decoder_Z = get_decoders()   # returns (X_dec, Z_dec)
    for i in range(N_DATA):
        err = tuple(1 if j == i else 0 for j in range(N_DATA))
        s = syndrome_x_checks(err)
        corr = decoder_Z[s]
        residual = tuple(a ^ b for a, b in zip(err, corr))
        assert not has_logical_z(residual), (i, residual)


def test_some_weight_2_x_errors_cause_logical_failure():
    """Distance 3: some weight-2 X errors are indistinguishable from
    weight-1 and cause a logical X after correction."""
    from qhal_plus.simulation.channels import bit_flip_kraus  # noqa: F401
    import itertools
    decoder_X, _ = get_decoders()
    failures = 0
    for positions in itertools.combinations(range(N_DATA), 2):
        err = tuple(1 if j in positions else 0 for j in range(N_DATA))
        s = syndrome_z_checks(err)
        corr = decoder_X[s]
        residual = tuple(a ^ b for a, b in zip(err, corr))
        if has_logical_x(residual):
            failures += 1
    # d=3 means at least some weight-2 errors fail; not necessarily all.
    assert failures > 0, "d=3 requires some weight-2 logical failures"
    # But not every weight-2 should fail (some are detectable and correctable).
    total = 9 * 8 // 2
    assert failures < total, "too many failures"


# ---- Noiseless limit -------------------------------------------------------

def test_noiseless_is_exact():
    r = run_one_shot(p=0.0, rng=np.random.default_rng(0))
    assert not r["logical_x"]
    assert not r["logical_z"]


# ---- Threshold behaviour ---------------------------------------------------

def test_code_helps_at_low_p():
    """At p=0.001, coded << uncoded. Shor's dominant failure is weight-2;
    rate ~ (9/36) * C(9,2) p^2 = 9 p^2, which at p=0.001 is ~9e-6."""
    p = 0.001
    coded = logical_error_rate(p, n_shots=10000, seed=1)
    uncoded = uncoded_error_rate(p)
    assert coded < uncoded / 5, (coded, uncoded)


def test_code_still_helps_at_1pct():
    """At p=0.01, coded < uncoded. The improvement is less dramatic than
    at p=0.001 because Shor has more weight-2 failure patterns than the
    surface code, but the code still helps below its single-round threshold."""
    p = 0.01
    coded = logical_error_rate(p, n_shots=5000, seed=1)
    uncoded = uncoded_error_rate(p)
    assert coded < uncoded, (coded, uncoded)


def test_enumeration_all_weight1_x_corrected():
    """Exhaustive: every single X error is corrected to a stabilizer
    (residual ∈ X-span, so it's a stabilizer, not a logical operator)."""
    decoder_X, _ = get_decoders()
    x_vecs = [tuple(1 if i in chk else 0 for i in range(N_DATA))
              for chk in X_CHECKS]
    x_span = _span_set(x_vecs)
    for i in range(N_DATA):
        err = tuple(1 if j == i else 0 for j in range(N_DATA))
        s = syndrome_z_checks(err)
        corr = decoder_X[s]
        residual = tuple(a ^ b for a, b in zip(err, corr))
        assert residual in x_span, \
            f"X on q{i}: residual {residual} not a stabilizer"
        assert not has_logical_x(residual), f"X on q{i}: logical X"


def test_enumeration_all_weight1_z_corrected():
    """Exhaustive: every single Z error is corrected to a stabilizer."""
    _, decoder_Z = get_decoders()   # returns (X_dec, Z_dec)
    z_vecs = [tuple(1 if i in chk else 0 for i in range(N_DATA))
              for chk in Z_CHECKS]
    z_span = _span_set(z_vecs)
    for i in range(N_DATA):
        err = tuple(1 if j == i else 0 for j in range(N_DATA))
        s = syndrome_x_checks(err)
        corr = decoder_Z[s]
        residual = tuple(a ^ b for a, b in zip(err, corr))
        assert residual in z_span, \
            f"Z on q{i}: residual {residual} not a stabilizer"
        assert not has_logical_z(residual), f"Z on q{i}: logical Z"


def test_weight2_x_errors_mixed_outcome():
    """d=3 boundary: some weight-2 X errors cause logical X, some are
    correctable. Correctable count must be >= 1 (else d < 3) and
    logical count must be >= 1 (else d > 3)."""
    import itertools
    decoder_X, _ = get_decoders()
    logical_count = 0
    correctable_count = 0
    for positions in itertools.combinations(range(N_DATA), 2):
        err = tuple(1 if j in positions else 0 for j in range(N_DATA))
        s = syndrome_z_checks(err)
        corr = decoder_X[s]
        residual = tuple(a ^ b for a, b in zip(err, corr))
        if has_logical_x(residual):
            logical_count += 1
        else:
            correctable_count += 1
    total = 9 * 8 // 2
    assert logical_count >= 1, "d=3 requires >= 1 weight-2 logical X"
    assert correctable_count >= 1, "not every weight-2 should fail"
    assert logical_count + correctable_count == total


def test_span_set_helper():
    """_span_set returns the full GF(2) span of two independent vectors."""
    gens = [
        (1, 1, 0, 0, 0, 0, 0, 0, 0),
        (0, 1, 1, 0, 0, 0, 0, 0, 0),
    ]
    span = _span_set(gens)
    assert (0,) * 9 in span
    assert (1, 1, 0, 0, 0, 0, 0, 0, 0) in span
    assert (0, 1, 1, 0, 0, 0, 0, 0, 0) in span
    assert (1, 0, 1, 0, 0, 0, 0, 0, 0) in span
    assert len(span) == 4


def test_code_hurts_above_threshold():
    """At p=0.30, coded error rate should be worse than uncoded."""
    p = 0.30
    coded = logical_error_rate(p, n_shots=3000, seed=2)
    uncoded = uncoded_error_rate(p)
    assert coded > uncoded, (coded, uncoded)


def test_error_rate_increases_with_p():
    """Monotone: P_L should increase with p."""
    ps = [0.01, 0.05, 0.10]
    rates = [logical_error_rate(p, n_shots=1500, seed=i) for i, p in enumerate(ps)]
    assert rates[0] < rates[1] < rates[2], rates


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"\n{len(tests)} Phase-4C tests passed.")


if __name__ == "__main__":
    _run_all()
