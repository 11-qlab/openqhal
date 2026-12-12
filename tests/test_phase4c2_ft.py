"""Phase 4C.2a: FT-realistic syndrome extraction on Shor [[9,1,3]]."""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.error_correction.surface_round_ft import (
    logical_error_rate_ft, run_one_shot_ft,
)
from qhal_plus.error_correction.surface_round import (
    logical_error_rate as logical_error_rate_baseline,
)


def test_ft_noiseless_is_exact():
    r = run_one_shot_ft(0.0, 0.0, 0.0)
    assert not r["logical_x"]
    assert not r["logical_z"]


def test_ft_data_only_matches_baseline():
    """With p_cnot=0, p_readout=0, the FT model reduces to the baseline."""
    p = 0.02
    ft = logical_error_rate_ft(p, n_shots=3000, seed=1)  # will use p for all
    # Can't easily set p_cnot=0 via the rate helper; do manual sample
    rng = np.random.default_rng(7)
    fails = 0
    n = 3000
    for _ in range(n):
        r = run_one_shot_ft(p_data=p, p_cnot=0.0, p_readout=0.0, rng=rng)
        if r["logical_x"] or r["logical_z"]:
            fails += 1
    manual = fails / n
    # Should be in the ballpark of the baseline Phase 4C rate
    base = logical_error_rate_baseline(p, n_shots=3000, seed=2)
    # Both are ~O(p^2), ratio should be within factor 3
    assert 0.3 < manual / base < 3.0, (manual, base)


def test_ft_cnot_noise_worsens():
    """Adding CNOT noise increases logical error."""
    p_data = 0.005
    rng1 = np.random.default_rng(11)
    rng2 = np.random.default_rng(11)
    n = 2000
    fails_clean = 0
    fails_noisy = 0
    for _ in range(n):
        if run_one_shot_ft(p_data, 0.0, 0.0, rng1)["logical_x"] or \
           run_one_shot_ft(p_data, 0.0, 0.0, rng1)["logical_z"]:
            pass  # this line is intentionally a no-op for state equality
    # Simpler: compare rates directly
    clean = logical_error_rate_ft(p_data, n_shots=n, seed=20)
    # The above uses p_cnot = p_data too, so we need manual for p_cnot=0
    rng = np.random.default_rng(20)
    f0 = 0
    for _ in range(n):
        r = run_one_shot_ft(p_data, 0.0, 0.0, rng)
        if r["logical_x"] or r["logical_z"]:
            f0 += 1
    f0 /= n
    # Now with p_cnot = p_data
    rng = np.random.default_rng(20)
    f1 = 0
    for _ in range(n):
        r = run_one_shot_ft(p_data, p_data, 0.0, rng)
        if r["logical_x"] or r["logical_z"]:
            f1 += 1
    f1 /= n
    assert f1 > f0, (f0, f1)


def test_ft_readout_noise_worsens():
    """Adding readout noise increases logical error."""
    p_data = 0.005
    n = 2000
    rng = np.random.default_rng(21)
    f0 = 0
    for _ in range(n):
        r = run_one_shot_ft(p_data, 0.0, 0.0, rng)
        if r["logical_x"] or r["logical_z"]:
            f0 += 1
    f0 /= n
    rng = np.random.default_rng(21)
    f1 = 0
    for _ in range(n):
        r = run_one_shot_ft(p_data, 0.0, p_data, rng)
        if r["logical_x"] or r["logical_z"]:
            f1 += 1
    f1 /= n
    assert f1 > f0, (f0, f1)


def test_ft_single_round_fails_at_p_0_001():
    """HONEST FINDING: naive single-round decoding with heavy syndrome noise
    fails even at p=0.001. 24 CNOTs x 2 error sites = 48 error opportunities
    per round, so the syndrome is too corrupted for single-round min-weight
    decoding to recover. This is exactly why real FT-QEC uses multi-round
    syndrome history + MWPM.

    If this test starts passing (coded < uncoded), something in the model
    has changed — investigate before assuming it's good news."""
    p = 0.001
    coded = logical_error_rate_ft(p, n_shots=3000, seed=30)
    uncoded = 1.0 - (1.0 - 2.0 * p / 3.0) ** 2
    # Single-round FT should be WORSE than uncoded at this noise level
    assert coded > uncoded, (coded, uncoded)
    # And it should be much worse — 10x or more
    assert coded > 10 * uncoded, (coded, uncoded)


def _ft_rate(p_data, p_synd, n, seed):
    rng = np.random.default_rng(seed)
    fails = 0
    for _ in range(n):
        r = run_one_shot_ft(p_data, p_synd, p_synd, rng)
        if r["logical_x"] or r["logical_z"]:
            fails += 1
    return fails / n


def test_ft_lighter_syndrome_improves_measured_rate():
    """Empirical observation for THIS circuit and decoder at p_data=0.005:
    the measured coded rate decreases as syndrome noise decreases.

    This is an empirical trend, not a universal monotonicity theorem.
    Additional syndrome noise could in principle help a finite code by
    coincidence at some parameter points; we test one seed and one
    physical-error point, which is enough to record the trend here but
    not to assert it as a law. Report, don't claim universality."""
    p_data = 0.005
    rate_heavy = _ft_rate(p_data, p_data, 3000, seed=40)
    rate_med   = _ft_rate(p_data, p_data / 10.0, 3000, seed=40)
    rate_light = _ft_rate(p_data, p_data / 100.0, 3000, seed=40)
    assert rate_light < rate_med < rate_heavy, (rate_light, rate_med, rate_heavy)


def test_ft_helps_at_one_very_low_syndrome_noise_point():
    """At p_data=0.001 and p_synd=p_data/100 = 1e-5, the measured coded rate
    is below uncoded for this specific configuration.

    This is ONE data point at which single-round decoding works, not
    evidence that p_synd = p_data/100 is a requirement. Different circuits,
    decoders, or noise models may need different thresholds. Do not
    generalize from this single observation."""
    p_data = 0.001
    p_synd = p_data / 100.0
    n = 5000
    coded = _ft_rate(p_data, p_synd, n, seed=42)
    uncoded = 1.0 - (1.0 - 2.0 * p_data / 3.0) ** 2
    # Report what we measured, WITH the upper bound when zero failures observed.
    # Rule of three: 0 failures in n trials -> 95% upper bound ~ 3/n.
    n_failures = round(coded * n)
    upper_95 = 3.0 / n if n_failures == 0 else None
    print(f"  [info] p_data=0.001, p_synd=1e-5: {n_failures}/{n} failures")
    if n_failures == 0:
        print(f"         coded <= {upper_95:.2e} (95% upper bound, rule of 3)")
    else:
        sigma = (coded * (1 - coded) / n) ** 0.5
        print(f"         coded={coded:.4e}, 1-sigma={sigma:.1e}")
    print(f"         uncoded={uncoded:.4e}")
    # Assertion is honest: coded <= upper_95 < uncoded, OR measured coded < uncoded
    if n_failures == 0:
        assert upper_95 < uncoded, (upper_95, uncoded)
    else:
        assert coded < uncoded, (coded, uncoded, n_failures)


def test_ft_hurts_at_high_p():
    """At p=0.20, coded rate should be much worse than uncoded."""
    p = 0.20
    coded = logical_error_rate_ft(p, n_shots=1000, seed=31)
    uncoded = 1.0 - (1.0 - 2.0 * p / 3.0) ** 2
    assert coded > uncoded, (coded, uncoded)


def test_ft_threshold_lower_than_baseline():
    """FT threshold (with p_cnot=p_readout=p) should be below the baseline
    single-round threshold of ~12%."""
    # Check at p = 0.10: baseline still helps (ratio 0.87), but FT should hurt
    p = 0.10
    coded_ft = logical_error_rate_ft(p, n_shots=1500, seed=40)
    uncoded = 1.0 - (1.0 - 2.0 * p / 3.0) ** 2
    assert coded_ft > uncoded, (coded_ft, uncoded)


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"\n{len(tests)} Phase-4C.2a tests passed.")


if __name__ == "__main__":
    _run_all()
