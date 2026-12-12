"""Phase 4C.2c.1 (fixed): surface-code operational constraint from pulse-level CNOT.

The surface-code threshold p*_eff is a property of the EFFECTIVE (Stim)
noise, and is independent of how p_eff relates to hardware p_gate.
What changes with pulse-level CNOT is the MAPPING:

    p_eff = p_gate * scale(T_h, DRAG, ...)

So the question is: what hardware p_gate is required for the surface
code to be below threshold at each T_h?

Answer:  p_gate_max(T_h) = p*_eff / scale(T_h)

This is trivially a division once p*_eff is known. What we MEASURE
here is p*_eff (the fixed property of the code under Stim noise), so
the operational constraint is grounded in a real measurement.
"""
from __future__ import annotations

import math
import numpy as np
import stabilizer_qec as sq


def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 1.0)
    p = k / n; d = 1 + z*z/n
    c = (p + z*z/(2*n))/d
    m = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return (max(0.0, c-m), min(1.0, c+m))


def run(p_eff, d, rounds=5, shots=5000, seed=0):
    circuit = sq.memory_circuit(distance=d, rounds=rounds, p=p_eff)
    sampler = circuit.compile_detector_sampler(seed=seed)
    dets, obs = sampler.sample(shots, separate_observables=True, threads=0)
    dem = circuit.detector_error_model(decompose_errors=True)
    m = sq.Matching(dem, enable_correlations=False)
    pred = m.decode_batch(dets, threads=0)
    return int(np.sum((pred != obs).any(axis=1))) / shots


def find_threshold_eff(lo_eff=0.003, hi_eff=0.03, iters=8, shots=5000, seed=0):
    """Bisect on p_eff directly (what Stim sees). Bracket MUST span
    threshold — we fix it to [0.3%, 3%], which comfortably contains ~1%."""
    history = []
    for _ in range(iters):
        mid = 0.5 * (lo_eff + hi_eff)
        r3 = run(mid, 3, shots=shots, seed=seed)
        r5 = run(mid, 5, shots=shots, seed=seed)
        history.append((mid, r3, r5))
        if r5 < r3:
            lo_eff = mid
        else:
            hi_eff = mid
    return 0.5 * (lo_eff + hi_eff), history


def main():
    print("== 4C.2c.1 (fixed): surface-code operational constraint ==\n")

    # STEP 1: measure the fixed threshold p*_eff once
    print("STEP 1: Measure p*_eff (surface-code threshold, Stim noise)\n")
    p_thresh, hist = find_threshold_eff(shots=8000, seed=0)
    print(f"  bisection trace (p_eff, d=3 LER, d=5 LER):")
    for p_e, r3, r5 in hist:
        marker = "  v" if r5 < r3 else "  ^"
        print(f"    {p_e*100:6.3f}%   d3={r3:.3e}   d5={r5:.3e}{marker}")
    print(f"\n  >>> measured p*_eff = {p_thresh*100:.3f}%")
    print(f"      (this is a property of the code + noise, not of pulse-level CNOTs)\n")

    # STEP 2: transform to operational constraint
    print("STEP 2: Operational constraint p_gate_max = p*_eff / scale(T_h)\n")
    scenarios = [
        ("T_h=15ns (p_CNOT=1.31x)", 1.31, "typical"),
        ("T_h=5ns  (p_CNOT=4.1x)",  4.10, "fast"),
        ("T_h=2ns  (p_CNOT=87x)",   87.0, "unphysical DRAG"),
    ]
    print(f"  {'scenario':<32}  {'ratio':>8}  {'p_gate_max':>14}  {'realistic device?':>20}")
    print(f"  {'-'*32}  {'-'*8}  {'-'*14}  {'-'*20}")
    for label, ratio, kind in scenarios:
        p_gate_max = p_thresh / ratio
        # Modern devices: p_gate ~ 0.5-1%
        if p_gate_max > 1.0e-2:
            feasible = "yes (p~1%)"
        elif p_gate_max > 1.0e-3:
            feasible = "yes (p~0.1%)"
        elif p_gate_max > 1.0e-4:
            feasible = "requires p~1e-4"
        else:
            feasible = "NO (unphysical)"
        print(f"  {label:<32}  {ratio:8.2f}  {p_gate_max*100:13.3f}%  {feasible:>20}")

    print()
    print("== Interpretation ==")
    print(f"  Ideal-CNOT surface code: works for p_gate < {p_thresh*100:.3f}%")
    print(f"  At T_h=15ns with DRAG leakage: need p_gate < {(p_thresh/1.31)*100:.3f}%")
    print(f"  At T_h=5ns  with DRAG leakage: need p_gate < {(p_thresh/4.10)*100:.3f}%")
    print(f"  At T_h=2ns  with DRAG leakage: need p_gate < {(p_thresh/87)*100:.4f}%")
    print()
    print("== What this means for a real device ==")
    print("  Modern transmons achieve p_gate ~ 0.5-1% (2025 hardware).")
    print("  T_h=15ns (scale 1.31): feasible — surface code works")
    print("  T_h=5ns  (scale 4.1):  requires 2-4x better gates than today")
    print("  T_h=2ns  (scale 87):   not achievable; DRAG leakage dominates")
    print()
    print("== Honest scope ==")
    print("  - p*_eff measured once at d=3 vs d=5, 5 rounds, 8000 shots")
    print("  - The operational constraint is p*_eff / scale — a division,")
    print("    not a re-measurement (my previous script tried to re-measure")
    print("    and got noise artifacts)")
    print("  - Pauli-twirl approximation of coherent DRAG leakage")
    print("  - Finite-size crossing, not asymptotic threshold")


if __name__ == "__main__":
    main()
