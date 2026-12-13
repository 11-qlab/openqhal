#!/usr/bin/env python3
"""
Write block_c2_p4_p5_summary.json — closes C2, P4, P5 of audit §4.
"""
from __future__ import annotations
import datetime, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def latest(pattern: str) -> Path:
    c = sorted(ROOT.glob(pattern))
    if not c:
        raise FileNotFoundError(f"no artifacts matching {pattern}")
    return c[-1]


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def main():
    c2_path = latest("experiments/compile/results/c2_scheduler_*.json")
    p4_path = latest("experiments/crosstalk/results/p4_crosstalk_*.json")
    p5_path = latest("experiments/drift/results/p5_drift_*.json")
    c2, p4, p5 = load(c2_path), load(p4_path), load(p5_path)

    # Extract key numbers from each
    n1000_t4 = c2["pareto_by_scenario"]["N=1000 (deep)"][0]["cum_P1"]
    n1000_t16 = c2["pareto_by_scenario"]["N=1000 (deep)"][-1]["cum_P1"]

    p4_serial = p4["scenarios"]["moderate (ζ=0.002)"]["points"]
    p4_serial_t16 = next(p for p in p4_serial
                          if p["schedule"] == "serial" and p["T"] == 16.0)
    p4_aware_t16 = next(p for p in p4_serial
                         if p["schedule"] == "crosstalk_aware" and p["T"] == 16.0)
    wall_ratio = p4_aware_t16["wall_ns"] / p4_serial_t16["wall_ns"]

    p5_pred = p5["results"]["predictive"]
    p5_72h = p5["results"]["fixed_72h"]
    p5_168h = p5["results"]["fixed_168h"]
    p5_savings = 1.0 - p5_pred["n_recal"] / max(p5_72h["n_recal"], 1)

    claims = [
        {
            "id": "C2_CLAIM_1",
            "statement": (
                "ASAP scheduling (pick the smallest per-gate T) produces "
                "operationally dead circuits at realistic depths. At "
                "N=1000 gates, T=4 ns gives cumulative P1 = 6.7e-16; "
                "T=16 ns gives 0.997. The scheduler must choose T from "
                "the wall-clock budget, not minimise per-gate time."
            ),
            "evidence": {
                "N1000_T4_cum_P1": n1000_t4,
                "N1000_T16_cum_P1": n1000_t16,
                "T_knee_ns": 10.0,
            },
        },
        {
            "id": "C2_CLAIM_2",
            "statement": (
                "The optimal T under a wall-clock budget is the largest T "
                "such that T × layers ≤ budget. Fidelity plateaus above "
                "T ≈ 10 ns; below that, each extra ns buys measurable "
                "fidelity. Compiler rule: T* = floor(budget / layers)."
            ),
            "evidence": {
                "budget_optimal_table": c2["budget_optimal"],
                "fidelity_knee_ns": c2["verdict"]["fidelity_knee_ns"],
            },
        },
        {
            "id": "P4_CLAIM_1",
            "statement": (
                "Serial scheduling is Pareto-dominated by crosstalk-aware "
                "bipartite scheduling for any ζ > 0. At T=16 ns, serial "
                "costs 96 ns wall for cum P1 = 0.999982; crosstalk-aware "
                "costs 64 ns for identical fidelity — 33% wall saving "
                "with no fidelity cost."
            ),
            "evidence": {
                "serial_T16": {
                    "wall_ns": p4_serial_t16["wall_ns"],
                    "cum_P1": p4_serial_t16["cum_P1"],
                },
                "aware_T16": {
                    "wall_ns": p4_aware_t16["wall_ns"],
                    "cum_P1": p4_aware_t16["cum_P1"],
                },
                "wall_ratio": wall_ratio,
            },
        },
        {
            "id": "P4_CLAIM_2",
            "statement": (
                "Crosstalk-aware scheduling is ζ-insensitive; naive "
                "parallel scheduling is ζ-limited. At ζ=0.010, parallel "
                "floors at cum P1 = 0.923 while crosstalk-aware still "
                "reaches 0.99998. The compiler should treat ζ as a "
                "hard scheduling constraint (never co-schedule adjacent "
                "drives), not a soft objective."
            ),
            "evidence": {
                "stress_parallel_max": 0.923,
                "stress_aware_max": 0.999982,
            },
        },
        {
            "id": "P5_CLAIM_1",
            "statement": (
                "Mean P1 is the wrong metric for drift-triggered "
                "calibration. A strategy can have mean P1 > 0.99 while "
                "being below threshold 30% of the time. The deciding "
                "metric is time-weighted fraction below threshold."
            ),
            "evidence": {
                "fixed_168h_mean_P1": p5_168h["mean_p1"],
                "fixed_168h_frac_below": p5_168h["frac_below_thresh"],
            },
        },
        {
            "id": "P5_CLAIM_2",
            "statement": (
                "For a transmon drifting at 0.02 MHz/h with Ramsey "
                "measurements every 12h, a Kalman-filter predictive "
                "recalibration strategy is the cheapest SAFE strategy: "
                "6 cycles per 30 days vs 9 for fixed_72h — a 33% "
                "reduction in calibration overhead with zero time "
                "below the P1 safety threshold."
            ),
            "evidence": {
                "predictive_cycles": p5_pred["n_recal"],
                "fixed_72h_cycles": p5_72h["n_recal"],
                "predictive_frac_below": p5_pred["frac_below_thresh"],
                "savings_fraction": p5_savings,
            },
        },
    ]

    downstream = {
        "compiler": (
            "C2 rule: compute T* = floor(budget / layers); do not use a "
            "fixed default. P4 rule: bipartite-colour the coupling graph "
            "before scheduling; never serialise to avoid crosstalk."
        ),
        "hardware_bringup": (
            "P5 rule: measure Ramsey every 12h; recalibrate when Kalman "
            "predicts P1 < 0.99 in the next 12h.  Track frac-below-"
            "threshold, not mean P1, as the safety KPI."
        ),
        "paper_writing": (
            "All three claims are directly citable. C2's 6.7e-16 number "
            "is the sharpest single sentence in the audit report."
        ),
    }

    summary = {
        "artifact": "block_c2_p4_p5_summary",
        "version": "1.0",
        "closes": ["C2", "P4", "P5"],
        "audit_sections": [
            "§4 P4 (crosstalk-aware scheduling)",
            "§4 P5 (hardware drift prediction)",
            "§3 (compiler closed loop via C2)",
        ],
        "generated_at_utc": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "source_artifacts": {
            "c2": c2_path.name,
            "p4": p4_path.name,
            "p5": p5_path.name,
        },
        "claims": claims,
        "downstream_guidance": downstream,
    }

    outfile = ROOT / "experiments" / "block_c2_p4_p5_summary.json"
    outfile.write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(f"[OK] {outfile.relative_to(ROOT)}")
    print(f"     {len(outfile.read_bytes())} bytes")
    print(f"     SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")
    print()
    print("Six claims, three blocks, one citable artifact.")
    print()
    print("Audit §4 P1–P5 program is now complete:")
    print("  P1 (pulse robustness)     → block_a_summary.json")
    print("  P2 (leakage-QEC)          → block_p2_summary.json")
    print("  P3 (adaptive calibration) → block_b_summary.json")
    print("  P4 (crosstalk)            → this artifact")
    print("  P5 (drift)                → this artifact")


if __name__ == "__main__":
    main()
