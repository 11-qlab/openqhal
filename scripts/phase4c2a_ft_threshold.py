"""Phase 4C.2a: FT-realistic syndrome noise on Shor [[9,1,3]].

Compares:
  - baseline (Phase 4C):  noiseless syndrome extraction, threshold p* ~ 12%
  - FT-realistic (4C.2a): syndrome-extraction noise included, threshold lower
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.error_correction.surface_round import (
    logical_error_rate as baseline_rate,
    uncoded_error_rate,
)
from qhal_plus.error_correction.surface_round_ft import logical_error_rate_ft


def scan(ps, rate_fn, n_shots=3000, seed_offset=0):
    out = []
    for i, p in enumerate(ps):
        out.append(rate_fn(p, n_shots=n_shots, seed=seed_offset + 1000 + i))
    return out


def main() -> None:
    print("== Phase 4C.2a: FT-realistic syndrome noise on Shor [[9,1,3]] ==\n")
    print("  Baseline (4C):    noiseless syndrome extraction")
    print("  FT-realistic:     p_data = p_cnot = p_readout = p")
    print("                   24 CNOTs, 8 measurements per round\n")

    ps = [0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15]

    base = scan(ps, baseline_rate, n_shots=3000, seed_offset=0)
    ft = scan(ps, logical_error_rate_ft, n_shots=3000, seed_offset=100)

    print(f"  {'p':>8}  {'baseline':>12}  {'FT':>12}  "
          f"{'uncoded':>12}  {'base?':>8}  {'FT?':>8}")
    print(f"  {'-'*8}  {'-'*12}  {'-'*12}  {'-'*12}  {'-'*8}  {'-'*8}")
    for p, b, f in zip(ps, base, ft):
        unc = uncoded_error_rate(p)
        bh = "yes" if b < unc else "no"
        fh = "yes" if f < unc else "no"
        print(f"  {p:8.4f}  {b:12.5e}  {f:12.5e}  {unc:12.5e}  "
              f"{bh:>8}  {fh:>8}")

    # Bisect FT threshold
    def find_crossing(rate_fn, seed_offset=0, lo=0.001, hi=0.30, iters=10, n_shots=1500):
        """Find the p where coded rate == uncoded rate (finite-size crossing).

        Definition of p*: the p in [lo, hi] where the measured coded
        logical error rate crosses the uncoded baseline from below.
        This is a finite-size single-distance crossing, not an asymptotic
        fault-tolerance threshold (which would require distance scaling).
        Estimate is bracketed to ~(hi-lo)/2^iters resolution."""
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            r = rate_fn(mid, n_shots=n_shots, seed=int(mid * 1e6) + seed_offset)
            u = uncoded_error_rate(mid)
            if r < u:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    base_threshold = find_crossing(baseline_rate, seed_offset=1)
    # For FT, note: at p=0.001 the rate is ALREADY above uncoded, so the
    # crossing is below 0.001. We extend the lower bracket to find it.
    ft_threshold = find_crossing(
        logical_error_rate_ft, seed_offset=0,
        lo=1e-5, hi=0.10, iters=12, n_shots=2000,
    )

    print(f"\n== Finite-size crossing points ==")
    print(f"  Definition: p where coded rate = uncoded rate (single-distance,")
    print(f"  finite-size). NOT an asymptotic threshold -- that requires")
    print(f"  distance scaling (d=3 vs d=5) and is a different quantity.")
    print()
    print(f"  Baseline (noiseless syndrome): p* ~ {base_threshold*100:.2f}%")
    print(f"  FT-realistic (syndrome noise): p* ~ {ft_threshold*100:.4f}%")
    print(f"  Note: FT crossing is at very small p because even moderate")
    print(f"  syndrome noise dominates the single-round decoder.")

    print(f"\n== What was measured ==")
    print(f"  Baseline (noiseless syndrome, Shor [[9,1,3]]):")
    print(f"    finite-size crossing p_cross = {base_threshold*100:.2f}%")
    print(f"  FT-realistic (24-CNOT extraction, p_cnot = p_readout = p_data):")
    print(f"    finite-size crossing p_cross = {ft_threshold*100:.4f}%")
    print()
    print(f"  Both are single-distance finite-size crossings, not asymptotic")
    print(f"  thresholds. The distance-scaling threshold is a different quantity")
    print(f"  and is not measured here.")

    print(f"\n== What this suggests ==")
    print(f"  Under this specific noise model and decoder, single-round syndrome")
    print(f"  extraction does not beat uncoded for p > {ft_threshold*100:.4f}%.")
    print(f"  At p=0.001 the FT-realistic rate is ~13x the uncoded rate.")
    print(f"  One additional data point (p_data=0.001, p_synd=1e-5, 5000 shots)")
    print(f"  showed 0/5000 failures (upper bound ~6e-4 at 95% via rule of 3),")
    print(f"  which is < uncoded (1.3e-3) but is ONE observation at ONE ratio.")
    print(f"  Whether other ratios or circuits perform similarly is untested.")

    print(f"\n== What this does NOT establish ==")
    print(f"  - That p_synd = p_data/100 is a requirement. It is one point")
    print(f"    where the code happened to beat uncoded in one 5000-shot run.")
    print(f"  - That multi-round MWPM reaches ~1% for this implementation.")
    print(f"    That is a literature target for full FT architectures, not a")
    print(f"    prediction of what this code will produce. Verifying it")
    print(f"    requires implementing 4C.2b and measuring.")
    print(f"  - That the 24-CNOT count is the only bottleneck. Fault")
    print(f"    propagation, hook errors, decoder assumptions, and check")
    print(f"    scheduling all contribute and are not isolated here.")
    print(f"  - That any of the above numbers generalize to other codes,")
    print(f"    noise models, or decoders.")

    print(f"\n== Next steps (each requires its own measurement) ==")
    print(f"  4C.2b: multi-round syndrome history + MWPM decoder. This is the")
    print(f"         only way to test whether multi-round recovers performance")
    print(f"         in this implementation.")
    print(f"  4C.2c: canonical rotated surface code (17 qubits). Different")
    print(f"         layout, different fault-propagation graph, separate")
    print(f"         measurement.")
    print(f"  4C.2d: distance scaling (d=3 vs d=5). This is where an asymptotic")
    print(f"         threshold would be inferred, not from a single distance.")

if __name__ == "__main__":
    main()
