"""Phase 4C.2c: rotated surface code d=3 with MWPM via stabilizer-qec.

Uses stabilizer-qec's Stim-compatible API (v1.0+):
  circuit = sq.memory_circuit(distance=3, rounds=3, p=p)
  sampler = circuit.compile_detector_sampler(seed=seed)
  dets, obs = sampler.sample(shots, separate_observables=True)
  dem = circuit.detector_error_model(decompose_errors=True)
  pred = sq.Matching(dem).decode_batch(dets)
  rate = (pred != obs).any(axis=1).mean()

stabilizer-qec implements the same sparse-blossom MWPM as PyMatching
("agreeing shot for shot except for ties") and ships prebuilt aarch64
wheels, so no CMake build is required.

This is a verification exercise: the threshold is known (~1% for
circuit-level noise). The goal is to confirm the platform reproduces it.
"""
from __future__ import annotations

import numpy as np
import stabilizer_qec as sq


def threshold_scan(ps, distance=3, rounds=3, shots=10_000, seed=0):
    results = []
    for p in ps:
        # Build the rotated-surface-code memory circuit (SD6 noise model)
        circuit = sq.memory_circuit(distance=distance, rounds=rounds, p=p)

        # Sample detection events + observable flips
        sampler = circuit.compile_detector_sampler(seed=seed)
        dets, obs = sampler.sample(
            shots, separate_observables=True, threads=0,
        )

        # Decode with sparse-blossom MWPM
        dem = circuit.detector_error_model(decompose_errors=True)
        matching = sq.Matching(dem, enable_correlations=False)
        pred = matching.decode_batch(dets, threads=0)

        # Logical error rate: any observable wrong
        fails = int(np.sum((pred != obs).any(axis=1)))
        results.append((p, fails / shots))
    return results


def main():
    ps = [1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2]
    print("== 4C.2c: rotated surface code d=3, 3 rounds, MWPM ==")
    print("   (decoder: stabilizer-qec sparse blossom, ~= PyMatching)")
    print(f"  {'p':>8}  {'logical rate':>14}  {'vs uncoded':>12}")
    print(f"  {'-'*8}  {'-'*14}  {'-'*12}")
    for p, rate in threshold_scan(ps):
        print(f"  {p:8.4f}  {rate:14.4e}  {rate/p:12.3f}")
    print("\n  Known literature threshold for this code: ~1%.")


if __name__ == "__main__":
    main()
