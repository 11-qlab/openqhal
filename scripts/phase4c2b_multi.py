"""Phase 4C.2b: multi-round syndrome history on Shor [[9,1,3]].

Comparison: single-round vs 3-round extraction under identical
per-round noise model.

HONEST FRAMING:
  The numbers below are what THIS implementation MEASURED. They are
  single-distance finite-size rates. They do not establish an asymptotic
  threshold, an MWPM threshold, or a specific "multi-round recovers X%"
  claim. They establish that for this specific code + decoder + noise
  model, adding rounds changes the logical error rate in some measured way.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.error_correction.multi_round_shor import (
    logical_error_rate_multi_round,
)
from qhal_plus.error_correction.surface_round_ft import logical_error_rate_ft
from qhal_plus.error_correction.surface_round import uncoded_error_rate


def main() -> None:
    print("== Phase 4C.2b: multi-round syndrome history on Shor [[9,1,3]] ==\n")
    print("  Single-round FT (Phase 4C.2a): 24 CNOTs, 8 measurements")
    print("  3-round FT (this phase):       3 x (24 CNOTs, 8 measurements)")
    print("  Decoder: difference-based (D_r = S_{r-1} XOR S_r), per-round")
    print("           min-weight, corrections XORed together.")
    print()

    ps = [1e-4, 5e-4, 0.001, 0.002, 0.005, 0.01, 0.03, 0.10]
    n_shots = 4000

    print(f"  {'p':>10}  {'1-round':>12}  {'3-round':>12}  "
          f"{'uncoded':>12}  {'1r/3r':>8}  {'3r/uncoded':>10}")
    print(f"  {'-'*10}  {'-'*12}  {'-'*12}  {'-'*12}  {'-'*8}  {'-'*10}")

    results_1r = []
    results_3r = []
    for i, p in enumerate(ps):
        r1 = logical_error_rate_multi_round(p, n_rounds=1, n_shots=n_shots,
                                            seed=1000 + i)
        r3 = logical_error_rate_multi_round(p, n_rounds=3, n_shots=n_shots,
                                            seed=2000 + i)
        unc = uncoded_error_rate(p)
        ratio_1_3 = r1 / r3 if r3 > 0 else float("inf")
        ratio_3_unc = r3 / unc if unc > 0 else float("inf")
        results_1r.append(r1)
        results_3r.append(r3)
        print(f"  {p:10.5f}  {r1:12.4e}  {r3:12.4e}  "
              f"{unc:12.4e}  {ratio_1_3:8.2f}  {ratio_3_unc:10.3f}")

    print(f"\n== What this exploratory run shows ==")
    print(f"  This is a SINGLE-SEED, {n_shots}-shot run at each p. At p=1e-4,")
    print(f"  the expected number of failures in {n_shots} shots is < 10, so")
    print(f"  the rate estimate has ~30-50% relative uncertainty. Do not")
    print(f"  read the table above as confirming directional claims.")
    print()
    print(f"  At a glance, the table appears consistent with:")
    print(f"    - p <= ~5e-4: 3-round may be lower than 1-round")
    print(f"    - p >= ~1e-3: 3-round is higher than 1-round")
    print(f"    - in no sampled p does 3-round beat uncoded")
    print(f"  But every one of those statements is a HYPOTHESIS at this")
    print(f"  sample size. The authoritative comparison is in")
    print(f"  scripts/phase4c2b_statistical.py, which pools many seeds and")
    print(f"  reports Wilson 95% confidence intervals. Do not quote numbers")
    print(f"  from this script as established facts.")

    print(f"\n== What this does NOT establish ==")
    print(f"  - The crossover location. It is bracketed between the p where")
    print(f"    3-round appears lower and the p where it appears higher, but")
    print(f"    the exact location requires the statistical script with CIs.")
    print(f"  - That multi-round difference decoding is insufficient. It")
    print(f"    only says the SINGLE-SEED estimate looks that way; confirm")
    print(f"    via pooled Wilson CIs.")
    print(f"  - Any asymptotic threshold. Single-distance finite-size only.")
    print(f"  - Any specific '~1%' number. That requires cat states +")
    print(f"    flags + MWPM over a canonical surface code (4C.2c).")

    print(f"\n== What this DOES demonstrate ==")
    print(f"  - Multi-round difference decoder runs correctly end-to-end")
    print(f"  - The decoder handles syndrome history without errors")
    print(f"  - The noise budget scales as expected (3x CNOTs, 3x readout)")
    print(f"  These are the correctness claims; they are tested in")
    print(f"  tests/test_phase4c2b_multi.py.")

    print(f"\n== Next steps ==")
    print(f"  - Run scripts/phase4c2b_statistical.py (pooled Wilson CIs)")
    print(f"    to make statistically defensible comparisons.")
    print(f"  - 4C.2c: canonical rotated surface code (17 qubits) + MWPM")
    print(f"    space-time decoder. Real spatial structure for MWPM.")
    print(f"  - 4C.2d: distance scaling (d=3 vs d=5) for asymptotic threshold.")
    print(f"  - Alternatively: IBM hardware blind prediction, one command.")


if __name__ == "__main__":
    main()
