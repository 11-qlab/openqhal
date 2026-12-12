"""Phase 4B: one syndrome-extraction round for the 3-qubit repetition code.

Demonstrates:
  - Single X errors are detected and corrected
  - Two X errors produce a logical X (distance-3 failure mode)
  - Analytic logical error rate matches Phase 4A
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.error_correction import (
    analytic_logical_error_rate, run_one_round,
)


def show_case(label: str, initial: str, errors: tuple, expected_logical: str) -> None:
    r = run_one_round(initial, errors=errors)
    probs = r["data_probabilities"]
    dominant = max(probs, key=probs.get)
    diag = "  OK" if dominant == expected_logical else "  ** MISMATCH **"
    print(f"  {label:28s}  syndrome={r['syndrome']}  "
          f"corr={str(r['correction']):>4s}  "
          f"P(dominant) = {probs[dominant]:.4f}  "
          f"dominant = {dominant}{diag}")


def main() -> None:
    print("== Phase 4B: syndrome extraction, one round ==\n")

    print("== Single X errors: detected and corrected ==")
    show_case("no error", "000", (), "000")
    show_case("X on q0", "000", (0,), "000")
    show_case("X on q1", "000", (1,), "000")
    show_case("X on q2", "000", (2,), "000")
    print()
    print("== Two X errors: distance-3 failure (logical X) ==")
    show_case("X on q0,q1 -> |111>", "000", (0, 1), "111")
    show_case("X on q0,q2 -> |111>", "000", (0, 2), "111")
    show_case("X on q1,q2 -> |111>", "000", (1, 2), "111")
    show_case("X on q0,q1,q2 -> |111>", "000", (0, 1, 2), "111")
    print()
    print("== Logical 1 preserved under single error ==")
    show_case("|111> no error", "111", (), "111")
    show_case("|111> X on q0", "111", (0,), "111")
    show_case("|111> X on q1", "111", (1,), "111")
    show_case("|111> X on q2", "111", (2,), "111")

    print("\n== Analytic logical error rate (matches Phase 4A) ==")
    print(f"  {'p':>8}  {'P_logical':>12}  {'P_uncoded':>12}  {'improve':>10}")
    for p in (0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50):
        pl = analytic_logical_error_rate(p)
        print(f"  {p:8.4f}  {pl:12.6f}  {p:12.6f}  "
              f"{p / pl if pl > 0 else float('inf'):10.2f}x")


if __name__ == "__main__":
    main()
