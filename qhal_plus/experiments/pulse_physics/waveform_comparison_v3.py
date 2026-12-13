#!/usr/bin/env python3
"""
Block A6 — Waveform comparison, corrected search and diagnostics.

Objectives:
1. Extend detuning search to [-150, +100] MHz.
2. Refine the beta grid around the previous optimum.
3. Use bounded local refinement without extrapolation.
4. Detect actual global and local search-edge maxima.
5. Save every beta/detuning candidate.
6. Add density-matrix numerical diagnostics.
7. Reuse the T=8 beta scan instead of repeating it.
8. Preserve reproducible experiment metadata.

Physics model:
- Three-level transmon.
- Closed-system evolution (L_ops=None).
- Initial state |0>.
- Target state |1>.
- Objective: maximize P1.

This is state-transfer optimization, not process-fidelity optimization.
"""

import sys
import json
import datetime
import platform
import hashlib
from pathlib import Path

import numpy as np


# ============================================================
# 1. PROJECT IMPORTS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physics import (
    gaussian_pi_pulse_amplitude,
    gaussian_envelope,
    drag_envelope,
    transmon_hamiltonian,
    integrate_density_matrix,
)


# ============================================================
# 2. EXPERIMENT PARAMETERS
# ============================================================

ALPHA = -0.33 * 2.0 * np.pi

N_DIAG = np.diag(
    [0.0, 1.0, 2.0]
).astype(complex)

DT = 0.005

SECH_INT = 0.4904

T_GRID = [
    4.0, 5.0, 6.0, 8.0,
    10.0, 12.0, 16.0
]

BETA_GRID = [
    0.40, 0.50, 0.60,
    0.70, 0.75, 0.80,
    0.85, 0.90, 1.00
]

DELTA_MIN_MHZ = -150.0
DELTA_MAX_MHZ = 100.0

COARSE_POINTS = 41
REFINE_POINTS = 31
REFINE_ROUNDS = 2

POPULATION_TOL = 1e-7


# ============================================================
# 3. WAVEFORM NORMALIZATION
# ============================================================

def norm_amplitude(wf, T):

    if wf in ("gaussian", "drag"):

        return gaussian_pi_pulse_amplitude(
            T,
            T / 6.0
        )

    if wf == "hann":

        return 2.0 * np.pi / T

    if wf == "sech":

        return np.pi / (SECH_INT * T)

    raise ValueError(
        f"Unknown waveform: {wf}"
    )


# ============================================================
# 4. DRIVE HAMILTONIAN
# ============================================================

def drive_op(wf, T, A, beta, t):

    if wf == "gaussian":

        envelope = gaussian_envelope(
            t, T, A, T / 6.0
        )

        return transmon_hamiltonian(
            envelope,
            0.0,
            ALPHA,
            3
        )

    if wf == "hann":

        OI = (
            A * 0.5
            * (1.0 - np.cos(2.0 * np.pi * t / T))
        )

        return transmon_hamiltonian(
            OI,
            0.0,
            ALPHA,
            3
        )

    if wf == "sech":

        OI = (
            A / np.cosh(
                6.0 / T * (t - T / 2.0)
            )
        )

        return transmon_hamiltonian(
            OI,
            0.0,
            ALPHA,
            3
        )

    if wf == "drag":

        OI, OQ = drag_envelope(
            t,
            T,
            A,
            T / 6.0,
            beta,
            ALPHA
        )

        return transmon_hamiltonian(
            OI,
            OQ,
            ALPHA,
            3
        )

    raise ValueError(
        f"Unknown waveform: {wf}"
    )


# ============================================================
# 5. DENSITY MATRIX DIAGNOSTICS
# ============================================================

def density_diagnostics(rho):

    rho = np.asarray(rho, dtype=complex)

    if rho.shape != (3, 3):

        raise ValueError(
            f"Expected 3x3 density matrix, got {rho.shape}"
        )

    if not np.all(np.isfinite(rho)):

        raise FloatingPointError(
            "Density matrix contains NaN or infinity"
        )

    hermiticity_error = float(
        np.linalg.norm(rho - rho.conj().T)
    )

    rho_sym = 0.5 * (
        rho + rho.conj().T
    )

    trace_value = float(
        np.trace(rho).real
    )

    eigenvalues = np.linalg.eigvalsh(
        rho_sym
    )

    populations = np.real(
        np.diag(rho)
    )

    return {

        "trace": trace_value,

        "trace_error": abs(
            trace_value - 1.0
        ),

        "hermiticity_error": hermiticity_error,

        "min_eigenvalue": float(
            eigenvalues.min()
        ),

        "P0": float(populations[0]),

        "P1": float(populations[1]),

        "leak": float(populations[2]),

        "population_sum": float(
            populations.sum()
        ),

        "population_error": abs(
            float(populations.sum()) - 1.0
        ),
    }


# ============================================================
# 6. PHYSICAL SIMULATION
# ============================================================

def simulate(
    wf,
    T,
    beta,
    delta_MHz
):

    A = norm_amplitude(
        wf,
        T
    )

    # MHz -> cycles/ns -> rad/ns
    delta = (
        delta_MHz
        * 2.0 * np.pi
        / 1000.0
    )

    def H(t):

        H_drive = drive_op(
            wf,
            T,
            A,
            beta,
            t
        )

        H_detuning = (
            delta * N_DIAG
        )

        return (
            H_drive + H_detuning
        )

    rho0 = np.zeros(
        (3, 3),
        dtype=complex
    )

    rho0[0, 0] = 1.0

    rho_f = integrate_density_matrix(
        H,
        rho0,
        T,
        DT,
        L_ops=None,
        n_levels=3
    )

    diagnostics = density_diagnostics(
        rho_f
    )

    if (
        diagnostics["trace_error"]
        > POPULATION_TOL
    ):

        diagnostics["numerical_warning"] = (
            "Trace preservation tolerance exceeded"
        )

    if (
        diagnostics["hermiticity_error"]
        > POPULATION_TOL
    ):

        diagnostics["hermiticity_warning"] = (
            "Hermiticity tolerance exceeded"
        )

    if (
        diagnostics["min_eigenvalue"]
        < -POPULATION_TOL
    ):

        diagnostics["positivity_warning"] = (
            "Density matrix has a significant negative eigenvalue"
        )

    if (
        min(
            diagnostics["P0"],
            diagnostics["P1"],
            diagnostics["leak"]
        ) < -POPULATION_TOL
    ):

        diagnostics["population_warning"] = (
            "Negative population detected"
        )

    return diagnostics


# ============================================================
# 7. BOUNDED DETUNING SEARCH
# ============================================================

def search_delta(
    wf,
    T,
    beta
):
    """
    Search detuning using:

    Stage 1: coarse grid across the declared range.
    Stage 2: bounded local refinement around the coarse maximum.
    Stage 3: repeat local refinement.

    No fine-grid extrapolation outside the declared range.

    All evaluated points are cached.
    """

    cache = {}

    def evaluate(d):

        d = float(d)

        key = round(d, 12)

        if key not in cache:

            cache[key] = simulate(
                wf,
                T,
                beta,
                d
            )

        return cache[key]

    # --------------------------------------------------------
    # Coarse search
    # --------------------------------------------------------

    coarse_grid = np.linspace(
        DELTA_MIN_MHZ,
        DELTA_MAX_MHZ,
        COARSE_POINTS
    )

    coarse_results = [
        evaluate(d)
        for d in coarse_grid
    ]

    coarse_scores = np.array([
        r["P1"]
        for r in coarse_results
    ])

    coarse_index = int(
        np.argmax(coarse_scores)
    )

    coarse_best_delta = float(
        coarse_grid[coarse_index]
    )

    # --------------------------------------------------------
    # Global boundary detection
    # --------------------------------------------------------

    global_boundary = (
        coarse_index == 0
        or coarse_index == len(coarse_grid) - 1
    )

    local_edge = False

    refinement_history = []

    if global_boundary:

        best_delta = coarse_best_delta

    else:

        lo = float(
            coarse_grid[coarse_index - 1]
        )

        hi = float(
            coarse_grid[coarse_index + 1]
        )

        # ----------------------------------------------------
        # Local refinement
        # ----------------------------------------------------

        for round_index in range(
            REFINE_ROUNDS
        ):

            fine_grid = np.linspace(
                lo,
                hi,
                REFINE_POINTS
            )

            fine_results = [
                evaluate(d)
                for d in fine_grid
            ]

            fine_scores = np.array([
                r["P1"]
                for r in fine_results
            ])

            fine_index = int(
                np.argmax(fine_scores)
            )

            refinement_history.append({

                "round": round_index + 1,

                "lo_MHz": float(lo),

                "hi_MHz": float(hi),

                "best_delta_MHz": float(
                    fine_grid[fine_index]
                ),

                "best_P1": float(
                    fine_scores[fine_index]
                ),

                "grid_points": REFINE_POINTS,
            })

            if (
                fine_index == 0
                or fine_index == len(fine_grid) - 1
            ):

                local_edge = True
                break

            lo = float(
                fine_grid[fine_index - 1]
            )

            hi = float(
                fine_grid[fine_index + 1]
            )

        # Select the best point among ALL evaluated samples.
        best_delta = max(
            cache,
            key=lambda d: cache[d]["P1"]
        )

    best_result = evaluate(
        best_delta
    )

    boundary_tolerance = 1e-10

    global_boundary = (
        global_boundary
        or abs(
            best_delta - DELTA_MIN_MHZ
        ) < boundary_tolerance
        or abs(
            best_delta - DELTA_MAX_MHZ
        ) < boundary_tolerance
    )

    metadata = {

        "global_boundary": bool(
            global_boundary
        ),

        "local_edge": bool(
            local_edge
        ),

        "coarse_best_delta_MHz": (
            coarse_best_delta
        ),

        "coarse_index": (
            coarse_index
        ),

        "coarse_points": (
            COARSE_POINTS
        ),

        "refine_points": (
            REFINE_POINTS
        ),

        "refine_rounds": (
            REFINE_ROUNDS
        ),

        "evaluations": len(cache),

        "refinement_history": (
            refinement_history
        ),

        "search_status": (
            "GLOBAL_BOUNDARY"
            if global_boundary
            else (
                "LOCAL_EDGE"
                if local_edge
                else "INTERIOR"
            )
        ),
    }

    return (
        float(best_delta),
        best_result,
        metadata
    )


# ============================================================
# 8. MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 88)

    print(
        "Block A6 — Corrected waveform comparison"
    )

    print("=" * 88)

    print(
        f"alpha = {ALPHA:+.8f} rad/ns"
    )

    print(
        f"delta range = "
        f"[{DELTA_MIN_MHZ}, {DELTA_MAX_MHZ}] MHz"
    )

    print(
        f"beta grid = {BETA_GRID}"
    )

    print(
        f"DT = {DT} ns"
    )

    print(
        f"Coarse points = {COARSE_POINTS}"
    )

    print(
        f"Refinement = "
        f"{REFINE_ROUNDS} rounds x {REFINE_POINTS} points"
    )

    print()

    all_results = {}

    # --------------------------------------------------------
    # Main T sweep
    # --------------------------------------------------------

    for T in T_GRID:

        print("-" * 88)

        print(
            f"T = {T:.2f} ns"
        )

        print(
            f"{'waveform':>10} "
            f"{'beta':>7} "
            f"{'delta MHz':>12} "
            f"{'P1':>12} "
            f"{'leak':>12} "
            f"{'status':>16}"
        )

        waveform_results = {}

        # ----------------------------------------------------
        # Fixed-beta waveforms
        # ----------------------------------------------------

        for wf in [
            "gaussian",
            "hann",
            "sech"
        ]:

            delta_opt, result, meta = search_delta(
                wf,
                T,
                0.0
            )

            waveform_results[wf] = {

                "beta": 0.0,

                "delta_opt_MHz": delta_opt,

                **result,

                "search": meta,
            }

            print(
                f"{wf:>10} "
                f"{'—':>7} "
                f"{delta_opt:>+12.4f} "
                f"{result['P1']:>12.8f} "
                f"{result['leak']:>12.4e} "
                f"{meta['search_status']:>16}"
            )

        # ----------------------------------------------------
        # DRAG beta x detuning search
        # ----------------------------------------------------

        beta_results = []

        for beta in BETA_GRID:

            delta_opt, result, meta = search_delta(
                "drag",
                T,
                beta
            )

            beta_results.append({

                "beta": float(beta),

                "delta_opt_MHz": delta_opt,

                **result,

                "search": meta,
            })

        # Maximize state-transfer fidelity P1.
        best_drag = max(
            beta_results,
            key=lambda r: r["P1"]
        )

        waveform_results["drag"] = best_drag

        print(
            f"{'drag':>10} "
            f"{best_drag['beta']:>7.2f} "
            f"{best_drag['delta_opt_MHz']:>+12.4f} "
            f"{best_drag['P1']:>12.8f} "
            f"{best_drag['leak']:>12.4e} "
            f"{best_drag['search']['search_status']:>16}"
        )

        all_results[str(T)] = {

            "waveforms": waveform_results,

            "drag_beta_scan": beta_results,
        }

        print()

    # ========================================================
    # 9. SUMMARY
    # ========================================================

    print("=" * 88)

    print(
        "SUMMARY — Best waveform by P1"
    )

    print("=" * 88)

    print(
        f"{'T ns':>8} "
        f"{'winner':>10} "
        f"{'beta':>7} "
        f"{'delta MHz':>12} "
        f"{'P1':>12} "
        f"{'leak':>12} "
        f"{'delta P1':>12}"
    )

    for T in T_GRID:

        data = all_results[str(T)][
            "waveforms"
        ]

        gaussian = data["gaussian"]

        winner_name = max(
            data,
            key=lambda wf: data[wf]["P1"]
        )

        winner = data[winner_name]

        improvement = (
            winner["P1"]
            - gaussian["P1"]
        )

        print(
            f"{T:>8.2f} "
            f"{winner_name:>10} "
            f"{winner['beta']:>7.2f} "
            f"{winner['delta_opt_MHz']:>+12.4f} "
            f"{winner['P1']:>12.8f} "
            f"{winner['leak']:>12.4e} "
            f"{improvement:>+12.8f}"
        )

    print()

    # ========================================================
    # 10. BETA CURVE AT T=8 ns
    # ========================================================

    print("=" * 88)

    print(
        "DRAG BETA DIAGNOSTIC — T = 8 ns"
    )

    print("=" * 88)

    beta_scan = all_results["8.0"][
        "drag_beta_scan"
    ]

    print(
        f"{'beta':>8} "
        f"{'delta MHz':>12} "
        f"{'P1':>12} "
        f"{'leak':>12} "
        f"{'status':>16}"
    )

    for row in beta_scan:

        print(
            f"{row['beta']:>8.2f} "
            f"{row['delta_opt_MHz']:>+12.4f} "
            f"{row['P1']:>12.8f} "
            f"{row['leak']:>12.4e} "
            f"{row['search']['search_status']:>16}"
        )

    print()

    # ========================================================
    # 11. NUMERICAL DIAGNOSTIC SUMMARY
    # ========================================================

    print("=" * 88)

    print(
        "NUMERICAL DIAGNOSTIC SUMMARY"
    )

    print("=" * 88)

    max_trace_error = 0.0
    max_hermiticity_error = 0.0
    min_eigenvalue = float("inf")
    warning_count = 0

    for T_data in all_results.values():

        for wf_data in T_data["waveforms"].values():

            max_trace_error = max(
                max_trace_error,
                wf_data["trace_error"]
            )

            max_hermiticity_error = max(
                max_hermiticity_error,
                wf_data["hermiticity_error"]
            )

            min_eigenvalue = min(
                min_eigenvalue,
                wf_data["min_eigenvalue"]
            )

            warning_count += sum(
                1
                for key in wf_data
                if key.endswith("_warning")
            )

        for beta_data in T_data["drag_beta_scan"]:

            max_trace_error = max(
                max_trace_error,
                beta_data["trace_error"]
            )

            max_hermiticity_error = max(
                max_hermiticity_error,
                beta_data["hermiticity_error"]
            )

            min_eigenvalue = min(
                min_eigenvalue,
                beta_data["min_eigenvalue"]
            )

            warning_count += sum(
                1
                for key in beta_data
                if key.endswith("_warning")
            )

    print(
        f"Maximum trace error:       {max_trace_error:.4e}"
    )

    print(
        f"Maximum Hermiticity error: {max_hermiticity_error:.4e}"
    )

    print(
        f"Minimum eigenvalue:        {min_eigenvalue:.4e}"
    )

    print(
        f"Numerical warning count:    {warning_count}"
    )

    print()

    # ========================================================
    # 12. ARTIFACT GENERATION
    # ========================================================

    out_dir = (
        ROOT
        / "experiments"
        / "pulse_physics"
        / "results"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.datetime.now(
        datetime.timezone.utc
    )

    stamp = timestamp.strftime(
        "%Y%m%dT%H%M%SZ"
    )

    artifact = {

        "experiment": "waveform_comparison_v3",

        "block": "A6",

        "description": (
            "Bounded detuning search, refined beta grid, "
            "density-matrix diagnostics and complete candidate storage."
        ),

        "model": {

            "levels": 3,

            "initial_state": "|0>",

            "target_state": "|1>",

            "objective": "maximize P1",

            "alpha_rad_per_ns": ALPHA,

            "L_ops": None,

            "open_system_dynamics": False,
        },

        "parameters": {

            "dt_ns": DT,

            "T_grid_ns": T_GRID,

            "beta_grid": BETA_GRID,

            "delta_min_MHz": DELTA_MIN_MHZ,

            "delta_max_MHz": DELTA_MAX_MHZ,

            "coarse_points": COARSE_POINTS,

            "refine_points": REFINE_POINTS,

            "refine_rounds": REFINE_ROUNDS,
        },

        "diagnostics": {

            "max_trace_error": max_trace_error,

            "max_hermiticity_error": max_hermiticity_error,

            "min_eigenvalue": min_eigenvalue,

            "warning_count": warning_count,
        },

        "environment": {

            "python": platform.python_version(),

            "numpy": np.__version__,

            "platform": platform.platform(),
        },

        "timestamp_utc": timestamp.isoformat(),

        "results": all_results,
    }

    output_file = (
        out_dir
        / f"waveform_comp_v3_{stamp}.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as fh:

        json.dump(
            artifact,
            fh,
            indent=2,
            allow_nan=False
        )

    # File checksum
    digest = hashlib.sha256(
        output_file.read_bytes()
    ).hexdigest()

    print("=" * 88)

    print(
        "[OK] Experiment completed."
    )

    print(
        f"[OK] Artifact: {output_file.relative_to(ROOT)}"
    )

    print(
        f"[OK] SHA256: {digest}"
    )

    print("=" * 88)


if __name__ == "__main__":

    main()

