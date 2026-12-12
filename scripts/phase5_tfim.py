"""Phase 5: TFIM quantum phase transition via finite-size gap scaling.

For each L in {6, 8, 10, 12}, compute gap Δ(g/J) and find the minimum.
The minimum should occur near g/J = 1 and its value should scale as ~1/L.
That's the finite-size signature of the 1D quantum phase transition.

Reference: Sachdev, Quantum Phase Transitions, Ch. 5. Exact critical
point g/J = 1 (thermodynamic limit, periodic boundaries).
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from qhal_plus.research.tfim import gap, ground_state_energy


def main() -> None:
    print("== Phase 5: TFIM quantum phase transition ==")
    print("  H(g) = -Σ Z_i Z_{i+1} - g Σ X_i, periodic boundaries")
    print("  Critical point in thermodynamic limit: g/J = 1")
    print()

    # 1. Energy landscape for L=8
    print("== 1. Ground state energy E_0(g) for L=8 qubits ==")
    print(f"  {'g/J':>6}  {'E_0':>12}")
    for g in [0.1, 0.5, 0.9, 1.0, 1.1, 1.5, 2.0, 3.0]:
        E0 = ground_state_energy(8, g)
        print(f"  {g:6.2f}  {E0:12.6f}")
    print()

    # 2. Gap curve for L=10 (shows approach to criticality, not a minimum)
    print("== 2. Energy gap Δ(g) = E_1 - E_0 for L=10 qubits ==")
    print("  For finite L, the gap is minimized at g=0 (degenerate ground")
    print("  state) and grows monotonically for g>0. The critical point")
    print("  g/J=1 is where L·gap(L,1) approaches a constant (see section 3).")
    gs = np.linspace(0.1, 2.0, 11)
    print(f"  {'g/J':>6}  {'Δ(g)':>12}")
    for g in gs:
        print(f"  {g:6.2f}  {gap(10, g):12.6f}")
    print()

    # 3. Finite-size scaling AT CRITICALITY (g=1) — the right measurement
    print("== 3. Finite-size scaling: gap at criticality g/J = 1 ==")
    print(f"  {'L':>4}  {'gap(1)':>12}  {'L·gap(1)':>10}")
    results = []
    for L in [6, 8, 10, 12]:
        d = gap(L, 1.0)
        results.append((L, d))
        print(f"  {L:4d}  {d:12.6f}  {L*d:10.4f}")

    print()
    print("== 4. Interpretation ==")
    print("  At the critical point g/J = 1, the finite-size gap scales as")
    print("  Δ(1) ~ c / L, so L·Δ(1) approaches a constant as L grows.")
    print("  That is the correct finite-size signature of the 1D TFIM")
    print("  quantum phase transition.")
    print()

    # 5. L·gap(1) should be roughly constant
    LdotD = [r[0] * r[1] for r in results]
    if len(LdotD) >= 2:
        mean = np.mean(LdotD)
        spread = max(LdotD) - min(LdotD)
        print(f"  L·gap(1) values: {[f'{x:.3f}' for x in LdotD]}")
        print(f"  mean = {mean:.3f}, spread = {spread:.3f}")
        if spread / mean < 0.30:
            print(f"  => L·gap(1) roughly constant (spread/mean = {spread/mean*100:.0f}%)")
            print(f"     confirms 1/L critical scaling at g/J = 1.")
        else:
            print(f"  => L·gap(1) varies ({spread/mean*100:.0f}%); finite-size")
            print(f"     effects still significant at these small L.")
            print(f"     Extrapolate to L→inf or use larger L for clean scaling.")

    print()
    print("== Scope ==")
    print("  - 1D TFIM, periodic boundaries, exact diagonalization (sparse)")
    print("  - L up to 12 qubits (4096-dim Hilbert space, tractable on CPU)")
    print("  - The critical point g/J = 1 is a textbook result, not novel.")
    print("  - This confirms the platform can do many-body quantum physics.")


if __name__ == "__main__":
    main()
