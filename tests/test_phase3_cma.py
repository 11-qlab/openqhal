"""Option 3 tests: CMA-ES convergence, drift env correctness."""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.ai.cma_es import cma_es
from qhal_plus.ai.drift_env import DriftEnv


def test_cma_converges_on_sphere():
    def f(x):
        return float(np.sum(x ** 2))
    best_x, best_f, _ = cma_es(
        f, x0=np.array([3.0, -2.0, 1.5]), sigma0=1.0,
        n_iter=100, seed=42,
    )
    assert best_f < 1e-6, best_f
    assert np.linalg.norm(best_x) < 1e-3, best_x


def test_cma_converges_on_rosenbrock():
    def f(x):
        return float((1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2)
    best_x, best_f, _ = cma_es(
        f, x0=np.array([-1.5, 1.5]), sigma0=0.5,
        n_iter=300, popsize=20, seed=42,
    )
    assert best_f < 1e-2, best_f
    assert abs(best_x[0] - 1.0) < 0.05, best_x
    assert abs(best_x[1] - 1.0) < 0.10, best_x


def test_drift_env_no_drift_peaks_at_nominal():
    env = DriftEnv(
        t1_nom_ns=60_000.0, t2_nom_ns=90_000.0,
        alpha_rad_ns=-1.885, T_ns=15.0,
        drift_sigma=0.0, n_drift=1, seed=0, dt_ns=0.005,
    )
    f_nominal = -env.objective(np.array([1.00, 0.50]))
    f_bad_amp = -env.objective(np.array([1.05, 0.50]))
    f_bad_beta = -env.objective(np.array([1.00, 1.20]))
    assert f_nominal > f_bad_amp, (f_nominal, f_bad_amp)
    assert f_nominal > f_bad_beta, (f_nominal, f_bad_beta)


def test_drift_env_amplitude_sensitivity():
    """Amplitude = 1.05 gives a ~0.5% area error -> P1 drops detectably."""
    env = DriftEnv(
        t1_nom_ns=60_000.0, t2_nom_ns=90_000.0,
        alpha_rad_ns=-1.885, T_ns=15.0,
        drift_sigma=0.0, n_drift=1, seed=0, dt_ns=0.005,
    )
    f_nom = -env.objective(np.array([1.00, 0.50]))
    f_off = -env.objective(np.array([1.05, 0.50]))
    # Area error 5% -> P1 ~ sin^2(1.05*pi/2) ~ 0.994, so drop ~0.006
    assert f_nom - f_off > 1e-3, (f_nom, f_off)


def test_drift_env_drift_reduces_mean_fidelity():
    """Under drift, mean P1 should be <= no-drift P1 for the same params."""
    env_drift = DriftEnv(
        t1_nom_ns=60_000.0, t2_nom_ns=90_000.0,
        alpha_rad_ns=-1.885, T_ns=15.0,
        drift_sigma=0.10, n_drift=8, seed=7, dt_ns=0.005,
    )
    env_nodrift = DriftEnv(
        t1_nom_ns=60_000.0, t2_nom_ns=90_000.0,
        alpha_rad_ns=-1.885, T_ns=15.0,
        drift_sigma=0.0, n_drift=1, seed=7, dt_ns=0.005,
    )
    f_drift = -env_drift.objective(np.array([1.00, 0.50]))
    f_nodrift = -env_nodrift.objective(np.array([1.00, 0.50]))
    # Drift should not increase the mean, only decrease (or leave unchanged)
    assert f_drift <= f_nodrift + 1e-6, (f_drift, f_nodrift)


def test_cma_does_not_degrade_under_drift():
    """Under mild drift, CMA-ES should find params no worse than nominal."""
    env = DriftEnv(
        t1_nom_ns=60_000.0, t2_nom_ns=90_000.0,
        alpha_rad_ns=-1.885, T_ns=15.0,
        drift_sigma=0.10, n_drift=4, seed=11, dt_ns=0.005,
    )
    nominal_x = np.array([1.00, 0.50])
    f_nominal = -env.objective(nominal_x)

    env_eval = DriftEnv(
        t1_nom_ns=60_000.0, t2_nom_ns=90_000.0,
        alpha_rad_ns=-1.885, T_ns=15.0,
        drift_sigma=0.10, n_drift=8, seed=100, dt_ns=0.005,
    )
    best_x, best_neg_f, _ = cma_es(
        env.objective, x0=nominal_x, sigma0=0.03,
        n_iter=10, popsize=4, seed=11,
    )
    f_best = -env_eval.objective(best_x)
    f_nom_eval = -env_eval.objective(nominal_x)
    # Both are near 1.0; ensure CMA didn't degrade the eval
    assert f_best >= f_nom_eval - 1e-3, (f_nom_eval, f_best)


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"\n{len(tests)} Option-3 tests passed.")


if __name__ == "__main__":
    _run_all()
