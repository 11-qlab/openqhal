#!/usr/bin/env python3
"""
Block B2 — Numerically stable active Bayesian detuning calibration.

Model:
    P(measurement | probe, offset) =
        Binomial(N_SHOTS, f_sim(probe + offset))

Unknown:
    offset Δ

Calibration target:
    δ_program* = δ_physical* - Δ

Important:
    - The estimator never receives TRUE_OFFSET_MHz.
    - The measurement simulator alone uses the true offset.
    - Posterior updates are performed in log space.
    - Probe selection uses posterior-averaged Fisher information.
    - A wider probe pool is used, and boundary selection is reported.
    - This is one illustrative trial, not a statistical comparison.

Run:
    python3 experiments/calibration/active_delta_calibration.py
"""

from __future__ import annotations

import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from physics import (
    gaussian_pi_pulse_amplitude,
    gaussian_envelope,
    transmon_hamiltonian,
    integrate_density_matrix,
)

# ---------------------------------------------------------------------------
# Physical model — keep consistent with Block A
# ---------------------------------------------------------------------------

ALPHA = -0.33 * 2.0 * np.pi
N_DIAG = np.diag([0.0, 1.0, 2.0]).astype(complex)

DT_NS = 0.005
T_PULSE = 8.0
SIGMA_NS = T_PULSE / 6.0
A_NOM = gaussian_pi_pulse_amplitude(T_PULSE, SIGMA_NS)

# A6 reported optimum. This is an input to the calibration target.
# It should eventually be replaced by an independently estimated value
# with an uncertainty interval.
DELTA_OPT_PHYSICS_MHz = -20.278

# ---------------------------------------------------------------------------
# Measurement simulator truth — NOT passed to the estimator
# ---------------------------------------------------------------------------

_TRUE_OFFSET_MHz = +7.0

# ---------------------------------------------------------------------------
# Calibration settings
# ---------------------------------------------------------------------------

N_SHOTS = 2000
N_EXPS = 20

PRIOR_MIN_MHz = -40.0
PRIOR_MAX_MHz = +40.0
N_GRID = 321

# Broader pool than the original [-60, +20] MHz.
PROBE_MIN_MHz = -100.0
PROBE_MAX_MHz = +100.0
N_ACTIVE_PROBES = 81

FINITE_DIFF_MHz = 0.25
POSTERIOR_WEIGHT_CUTOFF = 1e-12

SEED = 42

# ---------------------------------------------------------------------------
# Cached physical simulator
# ---------------------------------------------------------------------------

_SIM_CACHE: dict[float, float] = {}


def sim_p1(delta_physical_MHz: float) -> float:
    """Return simulated P1 at physical detuning in MHz."""

    key = round(float(delta_physical_MHz), 4)

    if key in _SIM_CACHE:
        return _SIM_CACHE[key]

    delta = key * 2.0 * np.pi / 1000.0

    def H(t: float) -> np.ndarray:
        omega = gaussian_envelope(
            t, T_PULSE, A_NOM, SIGMA_NS
        )
        return (
            transmon_hamiltonian(omega, 0.0, ALPHA, 3)
            + delta * N_DIAG
        )

    rho0 = np.zeros((3, 3), dtype=complex)
    rho0[0, 0] = 1.0

    rho_f = integrate_density_matrix(
        H,
        rho0,
        T_PULSE,
        DT_NS,
        L_ops=None,
        n_levels=3,
    )

    p1 = float(np.real(rho_f[1, 1]))

    if not np.isfinite(p1):
        raise FloatingPointError(
            f"Non-finite P1 at detuning {key} MHz"
        )

    # Permit only tiny numerical excursions beyond physical bounds.
    if p1 < -1e-8 or p1 > 1.0 + 1e-8:
        raise ValueError(
            f"Unphysical P1={p1} at detuning {key} MHz"
        )

    p1 = float(np.clip(p1, 0.0, 1.0))
    _SIM_CACHE[key] = p1
    return p1


# ---------------------------------------------------------------------------
# Estimator — no access to measurement truth
# ---------------------------------------------------------------------------

OFFSET_GRID = np.linspace(
    PRIOR_MIN_MHz, PRIOR_MAX_MHz, N_GRID
)

LOG_PRIOR = np.full(
    N_GRID, -np.log(float(N_GRID))
)


def normalize_log_weights(log_weights: np.ndarray) -> np.ndarray:
    """Normalize log probabilities safely."""

    z = logsumexp(log_weights)

    if not np.isfinite(z):
        raise FloatingPointError(
            "Posterior normalization failed: all weights non-finite."
        )

    result = log_weights - z

    if not np.all(np.isfinite(result)):
        raise FloatingPointError(
            "Posterior contains non-finite normalized weights."
        )

    return result


def bayes_update(
    log_posterior: np.ndarray,
    probe_MHz: float,
    observed_successes: int,
) -> np.ndarray:
    """Stable binomial Bayesian update in log space."""

    if not 0 <= observed_successes <= N_SHOTS:
        raise ValueError("Observed successes outside binomial range.")

    probabilities = np.array([
        sim_p1(probe_MHz + offset)
        for offset in OFFSET_GRID
    ])

    probabilities = np.clip(
        probabilities, 1e-12, 1.0 - 1e-12
    )

    log_likelihood = binom.logpmf(
        observed_successes,
        N_SHOTS,
        probabilities,
    )

    updated = normalize_log_weights(
        log_posterior + log_likelihood
    )

    return updated


def posterior_summary(log_posterior: np.ndarray) -> dict:
    """Calculate posterior moments, entropy and calibration target."""

    weights = np.exp(log_posterior)

    mean = float(np.sum(weights * OFFSET_GRID))
    variance = float(
        np.sum(weights * (OFFSET_GRID - mean) ** 2)
    )
    std = float(np.sqrt(max(variance, 0.0)))

    entropy = float(
        -np.sum(weights * log_posterior)
    )

    return {
        "offset_mean_MHz": mean,
        "offset_std_MHz": std,
        "entropy_nats": entropy,
        "delta_star_program_MHz": (
            DELTA_OPT_PHYSICS_MHz - mean
        ),
    }


# ---------------------------------------------------------------------------
# Probe selection
# ---------------------------------------------------------------------------

def fisher_information_at_probe(
    probe_MHz: float,
    log_posterior: np.ndarray,
) -> float:
    """
    Posterior-averaged expected Fisher information for one binomial
    experiment, with offset as the unknown parameter.
    """

    weights = np.exp(log_posterior)
    total = 0.0
    h = FINITE_DIFF_MHz

    for offset, weight in zip(OFFSET_GRID, weights):
        if weight < POSTERIOR_WEIGHT_CUTOFF:
            continue

        x = probe_MHz + float(offset)

        p = sim_p1(x)
        p_plus = sim_p1(x + h)
        p_minus = sim_p1(x - h)

        derivative = (p_plus - p_minus) / (2.0 * h)

        p = float(np.clip(p, 1e-12, 1.0 - 1e-12))

        conditional_fim = (
            N_SHOTS * derivative**2 / (p * (1.0 - p))
        )

        total += float(weight) * conditional_fim

    return float(total)


def choose_active_probe(
    probe_pool: np.ndarray,
    log_posterior: np.ndarray,
) -> tuple[float, float, bool]:
    """Choose the probe with maximum posterior-averaged Fisher information."""

    scores = np.array([
        fisher_information_at_probe(p, log_posterior)
        for p in probe_pool
    ])

    if not np.all(np.isfinite(scores)):
        raise FloatingPointError(
            "Non-finite Fisher information encountered."
        )

    best_index = int(np.argmax(scores))
    probe = float(probe_pool[best_index])

    at_boundary = (
        best_index == 0 or best_index == len(probe_pool) - 1
    )

    return probe, float(scores[best_index]), at_boundary


# ---------------------------------------------------------------------------
# Measurement layer — this is the only function using hidden truth
# ---------------------------------------------------------------------------

def make_measurement(
    probe_MHz: float,
    rng: np.random.Generator,
) -> tuple[int, float]:
    physical_detuning = probe_MHz + _TRUE_OFFSET_MHz
    true_p1 = sim_p1(physical_detuning)
    successes = int(rng.binomial(N_SHOTS, true_p1))

    return successes, true_p1


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

def run_active(
    probe_pool: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list]:

    log_post = LOG_PRIOR.copy()
    history = []

    for n in range(N_EXPS):
        probe, fim, at_boundary = choose_active_probe(
            probe_pool, log_post
        )

        k, p_true = make_measurement(probe, rng)

        log_post = bayes_update(
            log_post, probe, k
        )

        row = {
            "experiment": n + 1,
            "probe_MHz": probe,
            "observed_successes": k,
            "measurement_P1": p_true,
            "fisher_information": fim,
            "probe_at_pool_boundary": at_boundary,
            **posterior_summary(log_post),
        }

        history.append(row)

    return log_post, history


def run_fixed(
    probe_pool: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list]:

    log_post = LOG_PRIOR.copy()
    history = []

    for n, probe in enumerate(probe_pool[:N_EXPS]):
        probe = float(probe)

        k, p_true = make_measurement(probe, rng)

        log_post = bayes_update(
            log_post, probe, k
        )

        row = {
            "experiment": n + 1,
            "probe_MHz": probe,
            "observed_successes": k,
            "measurement_P1": p_true,
            "probe_at_pool_boundary": False,
            **posterior_summary(log_post),
        }

        history.append(row)

    return log_post, history


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_history(title: str, history: list, active: bool) -> None:

    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)

    if active:
        print(
            f"{'n':>3} {'probe':>9} {'k':>6} {'P1':>8} "
            f"{'offset':>9} {'sigma':>9} {'delta*':>10} "
            f"{'FIM':>10} {'edge':>6}"
        )
    else:
        print(
            f"{'n':>3} {'probe':>9} {'k':>6} {'P1':>8} "
            f"{'offset':>9} {'sigma':>9} {'delta*':>10}"
        )

    for row in history:
        base = (
            f"{row['experiment']:>3} "
            f"{row['probe_MHz']:>+9.2f} "
            f"{row['observed_successes']:>6} "
            f"{row['measurement_P1']:>8.4f} "
            f"{row['offset_mean_MHz']:>+9.3f} "
            f"{row['offset_std_MHz']:>9.3f} "
            f"{row['delta_star_program_MHz']:>+10.3f}"
        )

        if active:
            base += (
                f" {row['fisher_information']:>10.3f}"
                f" {str(row['probe_at_pool_boundary']):>6}"
            )

        print(base)


def main() -> None:

    print("=" * 100)
    print("Block B2 — Active Bayesian calibration")
    print("=" * 100)

    print(f"Pulse duration:             {T_PULSE:.2f} ns")
    print(f"Integration step:           {DT_NS:.5f} ns")
    print(f"Physics optimum input:      {DELTA_OPT_PHYSICS_MHz:+.3f} MHz")
    print(f"Shots per experiment:       {N_SHOTS}")
    print(f"Experiments per strategy:   {N_EXPS}")
    print(f"Offset prior:               [{PRIOR_MIN_MHz}, {PRIOR_MAX_MHz}] MHz")
    print(f"Active probe pool:          [{PROBE_MIN_MHz}, {PROBE_MAX_MHz}] MHz")
    print(f"Active pool size:           {N_ACTIVE_PROBES}")
    print()

    active_pool = np.linspace(
        PROBE_MIN_MHz,
        PROBE_MAX_MHz,
        N_ACTIVE_PROBES,
    )

    fixed_pool = np.linspace(
        PROBE_MIN_MHz,
        PROBE_MAX_MHz,
        N_EXPS,
    )

    # Independent random streams prevent accidental dependence on
    # how many random draws the other strategy makes.
    seed_sequence = np.random.SeedSequence(SEED)
    active_seed, fixed_seed = seed_sequence.spawn(2)

    active_rng = np.random.default_rng(active_seed)
    fixed_rng = np.random.default_rng(fixed_seed)

    print("Running active strategy...")
    active_log_post, active_history = run_active(
        active_pool, active_rng
    )

    print("Running fixed strategy...")
    fixed_log_post, fixed_history = run_fixed(
        fixed_pool, fixed_rng
    )

    print_history("ACTIVE STRATEGY", active_history, True)
    print_history("FIXED STRATEGY", fixed_history, False)

    active_final = posterior_summary(active_log_post)
    fixed_final = posterior_summary(fixed_log_post)

    target = (
        DELTA_OPT_PHYSICS_MHz - _TRUE_OFFSET_MHz
    )

    print("\n" + "=" * 100)
    print("FINAL COMPARISON")
    print("=" * 100)

    print(f"Target program detuning: {target:+.4f} MHz")

    for name, result in (
        ("Active", active_final),
        ("Fixed", fixed_final),
    ):
        error = (
            result["delta_star_program_MHz"] - target
        )

        print(
            f"{name:>8}: estimate="
            f"{result['delta_star_program_MHz']:+.4f} MHz, "
            f"sigma={result['offset_std_MHz']:.4f} MHz, "
            f"error={error:+.4f} MHz"
        )

    print(
        "\nActive boundary selections: "
        f"{sum(r['probe_at_pool_boundary'] for r in active_history)}"
        f"/{N_EXPS}"
    )

    print(
        "Active repeated-probe count: "
        f"{N_EXPS - len(set(round(r['probe_MHz'], 6) for r in active_history))}"
    )

    print(
        "\nWARNING: One trial is illustrative only. "
        "It does not establish statistical superiority."
    )

    # -----------------------------------------------------------------------
    # Artifact
    # -----------------------------------------------------------------------

    out_dir = ROOT / "experiments" / "calibration" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.datetime.now(
        datetime.timezone.utc
    )

    outfile = out_dir / (
        f"active_delta_b2_{timestamp.strftime('%Y%m%dT%H%M%SZ')}.json"
    )

    artifact = {
        "experiment": "active_delta_calibration",
        "block": "B2",
        "model": {
            "pulse": "Gaussian",
            "T_ns": T_PULSE,
            "sigma_ns": SIGMA_NS,
            "alpha_rad_per_ns": ALPHA,
            "dt_ns": DT_NS,
            "collapse_operators": None,
            "physics_optimum_input_MHz": DELTA_OPT_PHYSICS_MHz,
        },
        "calibration": {
            "n_shots": N_SHOTS,
            "n_experiments": N_EXPS,
            "prior_range_MHz": [
                PRIOR_MIN_MHz, PRIOR_MAX_MHz
            ],
            "prior_grid_points": N_GRID,
            "active_probe_range_MHz": [
                PROBE_MIN_MHz, PROBE_MAX_MHz
            ],
            "active_probe_points": N_ACTIVE_PROBES,
            "finite_difference_MHz": FINITE_DIFF_MHz,
            "seed": SEED,
        },
        "active": {
            "history": active_history,
            "final": active_final,
            "boundary_selections": sum(
                r["probe_at_pool_boundary"]
                for r in active_history
            ),
        },
        "fixed": {
            "history": fixed_history,
            "final": fixed_final,
        },
        "comparison": {
            "target_program_detuning_MHz": target,
            "active_absolute_error_MHz": abs(
                active_final["delta_star_program_MHz"] - target
            ),
            "fixed_absolute_error_MHz": abs(
                fixed_final["delta_star_program_MHz"] - target
            ),
            "single_trial_only": True,
            "statistical_superiority_claimed": False,
        },
        "simulation": {
            "cache_entries": len(_SIM_CACHE),
            "timestamp_utc": timestamp.isoformat(),
        },
    }

    with open(outfile, "w", encoding="utf-8") as fh:
        json.dump(
            artifact,
            fh,
            indent=2,
            allow_nan=False,
        )

    digest = hashlib.sha256(
        outfile.read_bytes()
    ).hexdigest()

    print(f"\n[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {digest}")
    print("[OK] Completed.")


if __name__ == "__main__":
    main()
