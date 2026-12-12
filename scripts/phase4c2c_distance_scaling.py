"""Phase 4C.2c (correct closure): surface-code distance scaling.

Below threshold: larger distance -> lower logical error (good).
Above threshold: larger distance -> higher logical error (bad).
The crossing is the threshold.

This is the actual surface-code test. The previous script's `rate/p`
column was misleading: p applies to every gate in a ~40-gate circuit,
so rate/p is not "coded vs uncoded."
"""
from __future__ import annotations

import math
import numpy as np
import stabilizer_qec as sq


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def run(p: float, d: int, r: int, shots: int, seed: int) -> tuple[int, int]:
    circuit = sq.memory_circuit(distance=d, rounds=r, p=p)
    sampler = circuit.compile_detector_sampler(seed=seed)
    dets, obs = sampler.sample(shots, separate_observables=True, threads=0)
    dem = circuit.detector_error_model(decompose_errors=True)
    matching = sq.Matching(dem, enable_correlations=False)
    pred = matching.decode_batch(dets, threads=0)
    fails = int(np.sum((pred != obs).any(axis=1)))
    return fails, shots


def main() -> None:
    ps = [2e-3, 5e-3, 8e-3, 1e-2, 1.5e-2]
    distances = [3, 5, 7]
    rounds = 5
    shots = 20_000
    seed = 0

    print("== 4C.2c: surface-code distance scaling (MWPM) ==")
    print(f"  rounds={rounds}, shots={shots}, decoder=stabilizer-qec MWPM")
    print()

    # Header
    hdr = f"  {'p':>8}"
    for d in distances:
        hdr += f"  {'d=' + str(d):>22}"
    print(hdr)
    print("  " + "-" * 8 + ("  " + "-" * 22) * len(distances))

    data = {}
    for p in ps:
        row = f"  {p:8.4f}"
        for d in distances:
            try:
                k, n = run(p, d, rounds, shots, seed)
                rate = k / n
                lo, hi = wilson(k, n)
                data[(p, d)] = (rate, lo, hi, k, n)
                cell = f"{rate:.2e} [{lo:.1e},{hi:.1e}]"
            except Exception as e:
                data[(p, d)] = None
                cell = f"n/a ({type(e).__name__})"
            row += f"  {cell:>22}"
        print(row)

    print()
    print("== Interpretation ==")
    for p in ps:
        vals = [(d, data[(p, d)]) for d in distances if data[(p, d)]]
        if len(vals) < 2:
            continue
        smaller_d = vals[0]
        larger_d = vals[-1]
        lo_a = smaller_d[1][1]
        lo_b = larger_d[1][2]
        hi_a = smaller_d[1][2]
        hi_b = larger_d[1][1]
        # CI overlap check: [a_lo, a_hi] vs [b_lo, b_hi]
        if smaller_d[1][2] > larger_d[1][1] and larger_d[1][2] > smaller_d[1][1]:
            verdict = "CIs overlap -- at or near threshold (no significant ordering)"
        elif larger_d[1][0] < smaller_d[1][0]:
            verdict = f"d={larger_d[0]} < d={smaller_d[0]}  (below threshold: distance helps)"
        else:
            verdict = f"d={larger_d[0]} > d={smaller_d[0]}  (above threshold: distance hurts)"
        print(f"  p={p:8.4f}: {verdict}")

    print()
    print("  Literature threshold for SD6 circuit-level noise: ~0.5-1%.")
    print("  The row where the ordering flips is the measured threshold.")


if __name__ == "__main__":
    main()
