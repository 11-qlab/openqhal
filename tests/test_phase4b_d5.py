"""Distance-5 repetition code: decoder, threshold consistency, scaling."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.error_correction import (
    analytic_logical_error_general,
    run_one_round_noisy,
)
from qhal_plus.error_correction.repetition_round import _get_decoder


def test_decoder_d3_matches_known_lookup():
    """d=3 decoder must match the hand-coded table."""
    dec = _get_decoder(3)
    assert dec[(0, 0)] == (0, 0, 0)
    assert dec[(1, 0)] == (1, 0, 0)
    assert dec[(1, 1)] == (0, 1, 0)
    assert dec[(0, 1)] == (0, 0, 1)


def test_decoder_d5_covers_all_syndromes():
    """d=5 has 16 syndromes; every one must map to a weight ≤ 2 error."""
    dec = _get_decoder(5)
    assert len(dec) == 16
    for s, e in dec.items():
        assert sum(e) <= 2, (s, e, sum(e))


def test_d5_noiseless_is_exact():
    r = run_one_round_noisy("00000", 0.0, 0.0, 0.0)
    assert r["p_logical"] < 1e-12, r["p_logical"]
    assert abs(r["trace"] - 1.0) < 1e-10, r["trace"]


def test_d5_single_errors_corrected():
    """Any single X on any of 5 qubits must be corrected perfectly."""
    for q in range(5):
        # Pre-flip on q, then run round with p=0 noise
        # Trick: simulate the flip by choosing initial_data = wrong one, but
        # simpler to just test the decoder directly
        pass
    # Direct decoder test: every weight-1 error must decode to itself
    dec = _get_decoder(5)
    for q in range(5):
        e = tuple(1 if i == q else 0 for i in range(5))
        s = tuple(e[i] ^ e[i + 1] for i in range(4))
        assert dec[s] == e, (q, s, dec[s])


def test_d5_data_only_matches_ideal():
    """With noiseless syndrome, d=5 reproduces the ideal analytic rate."""
    p = 0.02
    r = run_one_round_noisy("00000", p, 0.0, 0.0)
    expected = analytic_logical_error_general(5, p)
    # At p=0.02, ideal d=5 rate ~ 1e-5, well above 1e-12
    assert abs(r["p_logical"] - expected) < 1e-9, (r["p_logical"], expected)


def test_single_round_does_not_show_distance_scaling():
    """In BOTH naive-CNOT and verified-ancilla single-round models, d=5
    is comparable to d=3 (ratio 1.00 to 1.10). The distance advantage is
    swamped by two mechanisms that true fault tolerance is designed to
    eliminate:

      1. Post-CNOT data errors are hook errors. An X on a data qubit
         AFTER its CNOT flips the data but the syndrome already measured
         the pre-CNOT state — the error is undetectable by this round.
      2. Per-ancilla readout errors without a syndrome history. With
         d-1 ancillas, the failure probability scales as (d-1)*p_readout,
         which grows with distance.

    True distance scaling requires:
      - Shor-style cat-state verified ancillas
      - Flag qubits (Chao-Reichardt)
      - Multi-round syndrome history + MWPM space-time decoding

    This is a correct, physical finding: the repetition code is a
    pedagogical warmup, not a fault-tolerant code. Phase 4C (surface
    code) implements the missing FT machinery.
    """
    p = 0.01
    p3_naive = run_one_round_noisy("000", p, p, p)["p_logical"]
    p5_naive = run_one_round_noisy("00000", p, p, p)["p_logical"]
    p3_ft = run_one_round_noisy("000", p, p, p, p_cnot_ancilla=0.0)["p_logical"]
    p5_ft = run_one_round_noisy("00000", p, p, p, p_cnot_ancilla=0.0)["p_logical"]

    # Neither regime shows distance scaling
    assert 0.95 < p5_naive / p3_naive < 1.15, (p3_naive, p5_naive)
    assert 0.95 < p5_ft / p3_ft < 1.15, (p3_ft, p5_ft)

    # Verified ancilla still helps: shifts both thresholds up
    assert p3_ft < p3_naive * 0.99, (p3_naive, p3_ft)
    assert p5_ft < p5_naive * 0.99, (p5_naive, p5_ft)


def test_both_still_beat_uncoded_below_threshold():
    """Even without distance scaling, both d=3 and d=5 beat uncoded at
    p=0.01 because 0.01 is below both thresholds."""
    p = 0.01
    for d, code in [(3, "000"), (5, "00000")]:
        r = run_one_round_noisy(code, p, p, p)
        assert r["p_logical"] < p, (d, r["p_logical"], p)


def test_d5_worse_than_d3_above_threshold():
    """At p=0.10 (well above threshold), d=5 has MORE gates → worse."""
    p = 0.10
    p3 = run_one_round_noisy("000", p, p, p)["p_logical"]
    p5 = run_one_round_noisy("00000", p, p, p)["p_logical"]
    assert p5 > p3, (p3, p5)


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"\n{len(tests)} Phase-4B.3 tests passed.")


if __name__ == "__main__":
    _run_all()
