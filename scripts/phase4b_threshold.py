"""Phase 4B.2: threshold scan for the 3-qubit repetition code with
noisy syndrome extraction.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.error_correction import (
    analytic_logical_error_rate, run_one_round_noisy,
)


def main() -> None:
    print("== Phase 4B.2: noisy syndrome extraction ==")
    print("   3 data qubits, 2 ancillas, 4 syndrome CNOTs")
    print("   Symmetric noise: p_data = p_cnot = p_readout = p\n")

    ps = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03,
          0.05, 0.07, 0.10, 0.15, 0.20, 0.30]

    print(f"  {'p':>8}  {'P_L(noiseless)':>16}  {'P_L(noisy)':>12}  "
          f"{'P_uncoded':>12}  {'ratio':>8}  {'helps?':>8}")
    print(f"  {'-'*8}  {'-'*16}  {'-'*12}  {'-'*12}  {'-'*8}  {'-'*8}")

    threshold_low = None
    threshold_high = None
    prev_helps = None

    for p in ps:
        p_ideal = analytic_logical_error_rate(p)
        r = run_one_round_noisy("000", p, p, p)
        p_noisy = r["p_logical"]
        helps = p_noisy < p
        ratio = p / p_noisy if p_noisy > 0 else float("inf")
        tag = "yes" if helps else "NO"
        print(f"  {p:8.4f}  {p_ideal:16.6e}  {p_noisy:12.6e}  "
              f"{p:12.6e}  {ratio:8.3f}  {tag:>8}")

        if prev_helps is True and not helps:
            threshold_low = prev_p
            threshold_high = p
        prev_helps = helps
        prev_p = p

    if threshold_low is not None:
        # Bisect for a tight estimate
        lo, hi = threshold_low, threshold_high
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            if run_one_round_noisy("000", mid, mid, mid)["p_logical"] < mid:
                lo = mid
            else:
                hi = mid
        p_thresh = 0.5 * (lo + hi)
        print(f"\n== Threshold ==")
        print(f"  Noisy coded P_L = P_uncoded at p* = {p_thresh*100:.2f}%")
        print(f"  Below p*: code improves reliability")
        print(f"  Above p*: code hurts reliability")
        print(f"\n  (3-qubit repetition code, symmetric depolarizing on each")
        print(f"   qubit + each CNOT. Real surface codes have threshold")
        print(f"   ~0.5-1%, much lower. The 3-qubit code's high threshold is")
        print(f"   because it has few gates, but it also protects against")
        print(f"   only bit flips, not phase errors, so it is not a real")
        print(f"   fault-tolerant code for general quantum computation.)")
    else:
        print(f"\n  No threshold found in [{ps[0]}, {ps[-1]}].")

    # Second comparison: keep data noise OFF, only syndrome noise
    print(f"\n== Sensitivity to noise type (at p=0.02) ==")
    p = 0.02
    p_data_only = run_one_round_noisy("000", p, 0.0, 0.0)["p_logical"]
    p_cnot_only = run_one_round_noisy("000", 0.0, p, 0.0)["p_logical"]
    p_ro_only = run_one_round_noisy("000", 0.0, 0.0, p)["p_logical"]
    p_all = run_one_round_noisy("000", p, p, p)["p_logical"]
    print(f"  data only    : {p_data_only:.6e}")
    print(f"  CNOT only    : {p_cnot_only:.6e}")
    print(f"  readout only : {p_ro_only:.6e}   (harmless — see test)")
    print(f"  all combined : {p_all:.6e}")
    print(f"\n  CNOT errors dominate: they corrupt the syndrome AND flip data,")
    print(f"  which the classical decoder cannot distinguish from real errors.")
    print(f"  Readout errors alone are tolerated because the majority vote")
    print(f"  corrects the single false-positive correction they trigger.")


if __name__ == "__main__":
    main()
