"""Phase 4C.2c (novel): pulse-level QEC.

Does the DRAG leakage from real compiled pulses change the Shor
logical error rate compared to the ideal-CNOT model?

Both models use the same Shor syndrome extraction (4C.2a). Only p_cnot
differs: derived from compiled vs ideal pulse simulation.
"""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from qhal_plus.error_correction.pulse_qec import (
    p_cnot_compiled, p_cnot_ideal,
)
from qhal_plus.error_correction.surface_round_ft import run_one_shot_ft


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / denom
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, c - m), min(1.0, c + m))


def shor_rate(p_cnot: float, p_data: float, p_readout: float,
              n_shots: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    fails = 0
    for _ in range(n_shots):
        r = run_one_shot_ft(p_data, p_cnot, p_readout, rng)
        if r["logical_x"] or r["logical_z"]:
            fails += 1
    lo, hi = wilson(fails, n_shots)
    return {"rate": fails / n_shots, "fails": fails, "shots": n_shots,
            "ci": (lo, hi)}


def main() -> None:
    # Realistic transmon (conservative side)
    T1 = 60_000.0     # ns = 60 µs
    T2 = 90_000.0     # ns = 90 µs
    alpha = -1.885    # rad/ns (-300 MHz)
    T_h = 15.0        # ns
    T_cz = 50.0       # ns

    print("== Phase 4C.2c (novel): pulse-level QEC on Shor [[9,1,3]] ==")
    print(f"  Calibration: T1={T1:.0f}ns, T2={T2:.0f}ns, "
          f"alpha={alpha} rad/ns")
    print(f"  Gate times: T_h={T_h}ns (X), T_cz={T_cz}ns (CZ)")
    print(f"  CNOT = H·CZ·H")
    print()

    print("== 1. Per-gate errors (compiled vs ideal) ==")
    comp = p_cnot_compiled(T_h, T_cz, T1, T2, alpha)
    ideal = p_cnot_ideal(T_h, T_cz, T1, T2, alpha)
    print(f"  Compiled (n_levels=3, includes DRAG leakage):")
    print(f"    p_h   = {comp['p_h']:.3e}")
    print(f"    p_cz  = {comp['p_cz']:.3e}")
    print(f"    p_CNOT = {comp['p_cnot']:.3e}")
    print(f"  Ideal (n_levels=2, no leakage):")
    print(f"    p_h   = {ideal['p_h']:.3e}")
    print(f"    p_cz  = {ideal['p_cz']:.3e}")
    print(f"    p_CNOT = {ideal['p_cnot']:.3e}")
    print(f"  Ratio: p_CNOT(compiled) / p_CNOT(ideal) = "
          f"{comp['p_cnot']/ideal['p_cnot']:.3f}x")
    print(f"  Leakage contribution to p_CNOT: "
          f"{comp['p_cnot'] - ideal['p_cnot']:.3e} "
          f"({(comp['p_cnot']-ideal['p_cnot'])/comp['p_cnot']*100:.1f}% of total)")
    print()

    # Shor syndrome at 3 test points (p_data, p_readout fixed)
    print("== 2. Shor logical error rate (p_data=1e-3, p_readout=1e-2) ==")
    print(f"  {'p_CNOT':>10}  {'model':>12}  {'fails/shots':>14}  "
          f"{'LER':>12}  {'95% CI':>22}")
    print(f"  {'-'*10}  {'-'*12}  {'-'*14}  {'-'*12}  {'-'*22}")

    p_data = 1e-3
    p_readout = 1e-2
    n_shots = 4000

    r_c = shor_rate(comp["p_cnot"], p_data, p_readout, n_shots, seed=100)
    r_i = shor_rate(ideal["p_cnot"], p_data, p_readout, n_shots, seed=100)

    for r, label in [(r_c, "compiled"), (r_i, "ideal")]:
        print(f"  {comp['p_cnot'] if label=='compiled' else ideal['p_cnot']:10.3e}  "
              f"{label:>12}  {r['fails']:>5}/{r['shots']:<8}  "
              f"{r['rate']:12.4e}  "
              f"[{r['ci'][0]:.2e},{r['ci'][1]:.2e}]")

    print()
    print("== 3. Interpretation ==")
    dP = abs(r_c["rate"] - r_i["rate"])
    ratio = r_c["rate"] / max(r_i["rate"], 1e-15)
    # Check CI separation
    overlap = not (r_c["ci"][1] < r_i["ci"][0] or r_i["ci"][1] < r_c["ci"][0])

    print(f"  p_CNOT shifts by a factor of {comp['p_cnot']/ideal['p_cnot']:.3f}x")
    print(f"  Shor LER shifts by a factor of {ratio:.3f}x")
    print(f"  Absolute difference: {dP:.3e}")
    print(f"  CIs {'overlap' if overlap else 'separate'} at 95% confidence")

    if overlap:
        print()
        print("  HONEST FINDING: the pulse-level leakage contribution to")
        print("  the CNOT error rate does NOT significantly shift the Shor")
        print("  logical error rate at this sample size. That is a real")
        print("  null result: at T_h << T2 and modest DRAG leakage, the")
        print("  pulse-level effect on QEC is below the statistical")
        print("  resolution of this experiment.")
    else:
        print()
        print("  FINDING: pulse-level DRAG leakage measurably shifts the")
        print("  Shor logical error rate. Ideal-CNOT models UNDERESTIMATE")
        print("  the logical error rate by the amount shown above.")

    print()
    print("== Honest scope ==")
    print("  - Single-round Shor syndrome extraction (4C.2a model)")
    print("  - No cat states, no flags, no multi-round MWPM")
    print("  - Only single-qubit gate leakage is modeled (CZ is ideal)")
    print("  - Shorter T_h -> HIGHER leakage gap (DRAG perturbative in Omega/alpha)")
    print("  - Longer T_h -> larger T1/T2 decoherence but SMALLER leakage")
    print("  - At T_h=15ns the leakage gap is ~30% of the CNOT error;")
    print("    at T_h=5ns the gap is >300% (see test_phase4c2c_pulse_qec.py)")
    print("  - The Shor LER effect is diluted by p_data and p_readout,")
    print("    which dominate the total syndrome error budget here")


if __name__ == "__main__":
    main()
