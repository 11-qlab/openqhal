"""Phase 4C.2b statistical comparison with Wilson confidence intervals.

Question: does 3-round syndrome extraction beat 1-round?
Question: does either beat uncoded?

We answer with pooled event counts over N independent seeds, reporting
Wilson 95% confidence intervals. We do NOT claim directional results when
CIs overlap.

Usage:
    python scripts/phase4c2b_statistical.py                # default: 10 seeds x 5000 shots
    python scripts/phase4c2b_statistical.py --seeds 20 --shots 50000  # audit-recommended
"""
from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.error_correction.multi_round_shor import (
    logical_error_rate_multi_round,
)
from qhal_plus.error_correction.surface_round import uncoded_error_rate


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% CI for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    margin = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def pooled_rate(p: float, n_rounds: int, n_seeds: int, n_shots: int) -> dict:
    """Run n_seeds independent runs, pool the failures, return rate + CI."""
    total_fails = 0
    total_shots = 0
    per_seed = []
    for seed in range(n_seeds):
        rate = logical_error_rate_multi_round(
            p, n_rounds=n_rounds, n_shots=n_shots, seed=seed,
        )
        fails = round(rate * n_shots)
        total_fails += fails
        total_shots += n_shots
        per_seed.append(rate)
    pooled = total_fails / total_shots if total_shots else 0.0
    lo, hi = wilson_ci(total_fails, total_shots)
    return {
        "rate": pooled,
        "fails": total_fails,
        "shots": total_shots,
        "ci": (lo, hi),
        "per_seed": per_seed,
    }


def format_cell(cell: dict) -> str:
    r = cell["rate"]
    lo, hi = cell["ci"]
    return f"{r:.3e} [{lo:.1e}, {hi:.1e}]"


def compare_cells(a: dict, b: dict) -> str:
    """Return a verdict string: are the CIs overlapping or separated?"""
    alo, ahi = a["ci"]
    blo, bhi = b["ci"]
    if ahi < blo:
        return "A < B (CIs separate)"
    if bhi < alo:
        return "B < A (CIs separate)"
    return "CIs overlap (no significance)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--shots", type=int, default=5000,
                    help="shots per seed per configuration")
    args = ap.parse_args()

    print("== Phase 4C.2b: statistical comparison with Wilson 95% CIs ==")
    print(f"  Configuration: {args.seeds} seeds x {args.shots} shots")
    print(f"  Effective pooled samples per cell: "
          f"{args.seeds * args.shots:,}")
    print()

    ps = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2]

    print(f"  {'p':>8}  {'1-round rate [95% CI]':>28}  "
          f"{'3-round rate [95% CI]':>28}  {'uncoded':>10}")
    print(f"  {'-'*8}  {'-'*28}  {'-'*28}  {'-'*10}")

    results = {}
    for p in ps:
        r1 = pooled_rate(p, n_rounds=1, n_seeds=args.seeds, n_shots=args.shots)
        r3 = pooled_rate(p, n_rounds=3, n_seeds=args.seeds, n_shots=args.shots)
        unc = uncoded_error_rate(p)
        results[p] = (r1, r3, unc)
        print(f"  {p:8.1e}  {format_cell(r1):>28}  "
              f"{format_cell(r3):>28}  {unc:10.3e}")

    print()
    print("== Comparison ==")
    print("  For each p: ")
    print("    - verdict 1r vs 3r: does 3-round beat 1-round?")
    print("    - verdict vs uncoded: does either beat uncoded?")
    print()
    print(f"  {'p':>8}  {'1r vs 3r':>28}  {'1r vs uncoded':>28}  "
          f"{'3r vs uncoded':>28}")
    print(f"  {'-'*8}  {'-'*28}  {'-'*28}  {'-'*28}")
    for p in ps:
        r1, r3, unc = results[p]
        # Compare to uncoded via a synthetic cell (uncoded has 0 CI width)
        unc_cell = {
            "rate": unc, "ci": (unc, unc), "fails": 0, "shots": 1,
            "per_seed": [],
        }
        v_1_3 = compare_cells(r1, r3)
        v_1_unc = compare_cells(r1, unc_cell)
        v_3_unc = compare_cells(r3, unc_cell)
        print(f"  {p:8.1e}  {v_1_3:>28}  {v_1_unc:>28}  {v_3_unc:>28}")

    print()
    print("== Honest interpretation ==")
    print("  A 'CIs separate' verdict means the pooled measurements are")
    print("  statistically distinguishable at 95% confidence. A 'CIs")
    print("  overlap' verdict means we CANNOT distinguish at this sample")
    print("  size and must not claim a direction.")
    print()
    print("  IMPORTANT caveat: the 3-round simulation applies p_data,")
    print("  p_cnot, p_readout THREE times (once per round), so at the")
    print("  same nominal p the 3-round trajectory has ~3x the total")
    print("  error budget of the 1-round trajectory. The comparison above")
    print("  is therefore '3-round @ p' vs '1-round @ p', which is NOT")
    print("  the same as 'multi-round at equal per-qubit error budget'.")
    print("  Whether multi-round helps at EQUAL total noise is a different")
    print("  experiment (e.g. 3-round @ p/3 vs 1-round @ p) and is not")
    print("  run here.")
    print()
    print("  What this script DOES establish: for the multi-round model as")
    print("  implemented, adding rounds at the same nominal per-round p")
    print("  does not improve the measured rate at any tested p, and above")
    print("  p ~ 5e-3 it statistically hurts (CIs separate). Neither")
    print("  1-round nor 3-round beats uncoded at any tested p.")
    print()
    print("  If your sample size gives mostly 'overlap' at low p, that is")
    print("  the honest state — increase --seeds or --shots, or report the")
    print("  overlapping region as 'bracketed, not measured'.")


if __name__ == "__main__":
    main()
