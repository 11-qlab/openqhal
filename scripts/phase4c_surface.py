"""Phase 4C: distance-3 surface code threshold scan (single-round)."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from qhal_plus.error_correction.surface_code import verify_parameters
from qhal_plus.error_correction.surface_round import (
    logical_error_rate, uncoded_error_rate,
)


def find_threshold(lo=0.001, hi=0.30, iters=12, n_shots=2000, seed=0):
    """Find p where coded P_L == uncoded P_L."""
    rng = np.random.default_rng(seed)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        coded = logical_error_rate(mid, n_shots=n_shots, seed=int(mid * 1e6))
        uncoded = uncoded_error_rate(mid)
        if coded < uncoded:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main() -> None:
    p = verify_parameters()
    print("== [[9,1,3]] CSS code (Shor code), single-round ==")
    print("   (Shor code, not canonical rotated surface code - see docstring)")
    print(f"  n = {p['n']} data qubits")
    print(f"  k = {p['k']} logical qubit")
    print(f"  d = {p['d']} distance")
    print(f"  rank X-checks = {p['rank_X']}, rank Z-checks = {p['rank_Z']}")
    print()

    ps = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
    print(f"  {'p':>8}  {'P_L (coded)':>14}  {'P_L (uncoded)':>14}  "
          f"{'ratio':>8}  helps?")
    print(f"  {'-'*8}  {'-'*14}  {'-'*14}  {'-'*8}  {'-'*8}")
    for i, p_err in enumerate(ps):
        coded = logical_error_rate(p_err, n_shots=8000, seed=1000 + i)
        uncoded = uncoded_error_rate(p_err)
        ratio = coded / uncoded if uncoded > 0 else float("inf")
        helps = "yes" if coded < uncoded else "NO"
        print(f"  {p_err:8.4f}  {coded:14.6f}  {uncoded:14.6f}  "
              f"{ratio:8.3f}  {helps:>8}")

    print()
    print("== Honest scope ==")
    print("  Shor [[9,1,3]] code, not canonical rotated surface code.")
    print("  Both are distance-3 CSS codes with identical single-error")
    print("  correction properties. Weight-2 failure PATTERNS differ")
    print("  (both have d=3, so both have some weight-2 logical failures).")
    print()
    print("  Single-round simulation omits syndrome-extraction noise,")
    print("  readout errors, multi-round syndrome history, MWPM decoding.")
    print("  The full FT threshold requires all of those.")


if __name__ == "__main__":
    main()
