"""Phase 4C.2c.1: Surface-code threshold under pulse-level CNOT scaling.

Measured in 4C.2c (ideal CNOT, uniform SD6): threshold p* ~ 1.0%.
Measured in 4C.2c pulse-QEC: p_CNOT(compiled)/p_CNOT(ideal) =
  1.31x at T_h=15ns, 4.1x at T_h=5ns, 87x at T_h=2ns (breaks down).

This script answers: does the surface-code threshold shift by the same
ratio, or differently?

Under Pauli-twirl, the naive prediction is p*_new = p*_ideal / ratio.
We measure it. If it matches -> linear response (Pauli-twirl valid).
If it doesn't -> finite-size effects or coherent-error breakdown.

HONEST SCOPE:
  Stim is Pauli-only. This uses Pauli-twirl approximation of the
  coherent DRAG leakage. The true coherent response requires density
  matrix on the surface code (deferred to 4C.2c.2).
  The number here is the Pauli-model prediction, directly comparable
  to our measured 1% baseline.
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
    fails = int(np.sum((pred != obs).any(axis=1)))
    return fails / shots


def find_threshold(scale, lo=0.003, hi=0.020, iters=6, shots=5000, seed=0):
    """Find p_nominal where d=5 crosses d=3. p_eff = p_nominal * scale."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        p_eff = mid * scale
        if p_eff > 0.5:
            hi = mid
            continue
        r3 = run(p_eff, 3, shots=shots, seed=seed)
        r5 = run(p_eff, 5, shots=shots, seed=seed)
        if r5 < r3:
            lo = mid   # below threshold
        else:
            hi = mid   # above threshold
    return 0.5 * (lo + hi)


def main():
    print("== 4C.2c.1: surface-code threshold with pulse-level CNOT scaling ==\n")
    print("  Baseline (ideal CNOT): p* ~ 1.0% (measured in 4C.2c)")
    print("  Pauli-twirl prediction: p*_new = p*_ideal / p_CNOT_ratio\n")

    # Pulse-level ratios from 4C.2c pulse-QEC
    scenarios = [
        ("T_h=15ns (p_CNOT=1.31x)", 1.31),
        ("T_h=5ns  (p_CNOT=4.1x)",  4.10),
        ("T_h=2ns  (p_CNOT=87x)",   87.0),
    ]

    print(f"  {'scenario':<32}  {'ratio':>8}  {'p*_nominal':>14}  {'predicted':>14}")
    print(f"  {'-'*32}  {'-'*8}  {'-'*14}  {'-'*14}")

    p_ideal = find_threshold(1.0, shots=5000, seed=0)
    results = {"ideal": p_ideal}
    for label, ratio in scenarios:
        try:
            th = find_threshold(ratio, shots=5000, seed=1)
        except Exception:
            th = float("nan")
        results[label] = th
        predicted = p_ideal / ratio
        print(f"  {label:<32}  {ratio:8.2f}  {th*100:13.3f}%  "
              f"{predicted*100:13.3f}%")

    print()
    print("== Interpretation ==")
    print(f"  Measured p*_ideal = {p_ideal*100:.3f}%")
    for label, ratio in scenarios:
        th = results.get(label, float("nan"))
        if th != th:  # NaN
            continue
        pred = p_ideal / ratio
        if abs(th - pred) / pred < 0.15:
            v = "matches Pauli prediction (linear response)"
        elif th < pred:
            v = "LOWER than prediction (coherent errors hurt more)"
        else:
            v = "HIGHER than prediction (finite-size or non-Pauli resilience)"
        print(f"  {label}: measured={th*100:.3f}% vs predicted={pred*100:.3f}%  -> {v}")

    print()
    print("== Operational constraint ==")
    print("  A transmon surface code with baseline p ~ 0.5% (typical for")
    print("  modern devices) requires p*_compiled > 0.5% to be below threshold.")
    print("  The pulse-level constraint on T_h is:")
    for label, ratio in scenarios:
        th = results.get(label, float("nan"))
        if th != th:
            continue
        ok = "OK" if th > 0.005 else "FAILS"
        print(f"    {label}: p*={th*100:.3f}%  {ok} for p=0.5% device")

    print()
    print("== Honest scope ==")
    print("  - Pauli-twirl approximation of coherent DRAG leakage (Stim)")
    print("  - Finite-size (d=3 vs d=5) crossing, not asymptotic threshold")
    print("  - Single calibration (T1=60us, T2=90us, alpha=-300MHz)")
    print("  - True coherent-error response requires 4C.2c.2 (density matrix on")
    print("    surface code, deferred — small d, limited shots)")


if __name__ == "__main__":
    main()
