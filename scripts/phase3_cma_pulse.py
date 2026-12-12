"""CMA-ES DRAG optimization under T1/T2 drift.

Baseline: DRAG nominal (amplitude_scale=1.0, drag_beta=0.5) at fixed
T = 15 ns. Optimize (amplitude_scale, drag_beta) to maximize E[P1]
over 10% T1/T2 drift.

For this pulse duration (15 ns) vs T1/T2 (60/90 us), decoherence over
the pulse is ~2e-4, and 10% drift shifts it by ~2e-5. DRAG is designed
for coherent leakage, not decoherence, so it should be drift-robust.
That is the honest expected result.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from qhal_plus.ai.cma_es import cma_es
from qhal_plus.ai.drift_env import DriftEnv


def evaluate(env: DriftEnv, x, label: str) -> float:
    f = -env.objective(np.asarray(x))
    print(f"  {label:44s}  P1 = {f:.6f}")
    return f


def main() -> None:
    print("== DRAG optimization under 10% T1/T2 drift ==")
    print(f"  Transmon: T1 = 60 us, T2 = 90 us, alpha = -300 MHz")
    print(f"  Pulse duration = 15 ns")
    print(f"  Baseline params: (amplitude_scale=1.00, drag_beta=0.50)\n")

    env_opt = DriftEnv(
        t1_nom_ns=60_000.0, t2_nom_ns=90_000.0,
        alpha_rad_ns=-1.885, T_ns=15.0,
        drift_sigma=0.10, n_drift=4, seed=11, dt_ns=0.005,
    )
    env_eval = DriftEnv(
        t1_nom_ns=60_000.0, t2_nom_ns=90_000.0,
        alpha_rad_ns=-1.885, T_ns=15.0,
        drift_sigma=0.10, n_drift=16, seed=1000, dt_ns=0.005,
    )

    print("== Baseline ==")
    nominal_x = np.array([1.00, 0.50])
    f_nom = evaluate(env_eval, nominal_x, "DRAG nominal (T1/T2 drift = +-10%)")

    print("\n== CMA-ES ==")
    best_x, best_neg_f, hist = cma_es(
        env_opt.objective, x0=nominal_x, sigma0=0.03,
        n_iter=15, popsize=4, seed=11, verbose=True,
    )
    print(f"\n  Optimized params:")
    print(f"    amplitude_scale = {best_x[0]:.4f}  (nominal 1.00)")
    print(f"    drag_beta       = {best_x[1]:.4f}  (nominal 0.50)")

    f_best = evaluate(env_eval, best_x, "CMA-ES optimized")

    print(f"\n== Result ==")
    print(f"  Nominal E[P1]   : {f_nom:.6f}")
    print(f"  Optimized E[P1] : {f_best:.6f}")
    print(f"  Improvement     : {f_best - f_nom:+.6f}")

    # Honest interpretation
    if abs(f_best - f_nom) < 1e-4:
        print("\n  FINDING: no significant improvement.")
        print("  At 15 ns pulse, T1/T2 decoherence contributes ~2e-4 to infidelity,")
        print("  and 10% drift shifts this by ~2e-5. DRAG's coherent-error correction")
        print("  is unaffected by T1/T2 drift. Nominal DRAG is near-optimal here.")
        print("  The interesting regime is T_pulse ~ T2/10 or longer.")
    elif f_best > f_nom:
        print(f"\n  FINDING: CMA-ES improves expected P1 by "
              f"{(f_best - f_nom)*100:.3f} pp.")
    else:
        print(f"\n  FINDING: CMA-ES finds equal or worse P1 than nominal.")
        print(f"  The drift-signal is within CMA sampling noise.")

    # Sensitivity scan to show the DRAG robustness
    print("\n== Sensitivity scan: P1 vs drag_beta at 15 ns ==")
    print(f"  {'amplitude':>10}  {'drag_beta':>10}  {'E[P1]':>10}")
    for amp in (0.98, 1.00, 1.02):
        for beta in (0.30, 0.50, 0.70):
            p = -env_eval.objective(np.array([amp, beta]))
            print(f"  {amp:10.3f}  {beta:10.3f}  {p:10.6f}")


if __name__ == "__main__":
    main()
