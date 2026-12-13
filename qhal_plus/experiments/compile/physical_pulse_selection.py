#!/usr/bin/env python3
"""
OpenQHAL — Block C demonstration: noise-aware pulse selection from Block A map.

Closes the loop from audit §3:

    Block A (simulate)  →  Block C (compile)  →  Block B (calibrate) → hardware
                              ^
                              |
                        this script

Reads the latest A6 waveform-comparison artifact and answers the compiler's
real questions:
    1. For a target gate duration, which (waveform, β, δ) delivers the best P1?
    2. For a target P1, what is the fastest possible gate?
    3. Which control lever (detuning vs DRAG vs waveform) recovers the most?
    4. Does the AC-Stark prediction δ ∝ A² hold — so the compiler can predict
       detuning without simulation?

Emits `block_a_summary.json`: the canonical Block A deliverable that Blocks
B (calibration) and C (compiler) consume.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from python.qhal.physics.pulse_selector import (
    PulseSelector, PulseChoice, ALL_WAVEFORMS,
)


def load_selector() -> PulseSelector:
    try:
        sel = PulseSelector.from_latest()
    except FileNotFoundError as e:
        print(f"[FAIL] {e}")
        sys.exit(1)
    print(f"Loaded: {sel._source.name}")
    print(f"Artifact SHA256: {hashlib.sha256(sel._source.read_bytes()).hexdigest()[:16]}…")
    print(f"Durations available: {sel.durations}")
    print()
    return sel


def demo_best_pulse_per_T(sel: PulseSelector) -> dict:
    print("=" * 78)
    print("Query 1 — best pulse at each duration (all waveforms allowed)")
    print("=" * 78)
    print(sel.summary_table())
    print()
    return {
        str(T): _choice_to_dict(sel.best_pulse(T))
        for T in sel.durations
    }


def demo_fastest_meeting(sel: PulseSelector) -> dict:
    print("=" * 78)
    print("Query 2 — fastest pulse meeting P1 target")
    print("=" * 78)
    out = {}
    for target in (0.99, 0.995, 0.999, 0.9999):
        fastest = sel.fastest_meeting(target)
        if fastest is None:
            print(f"  P1 >= {target}: NOT ACHIEVABLE at any T in {sel.durations}")
            out[str(target)] = None
        else:
            T, choice = fastest
            print(f"  P1 >= {target}: {choice}")
            out[str(target)] = {"T_ns": T, **_choice_to_dict(choice)}
    print()
    return out


def demo_lever_comparison(sel: PulseSelector) -> dict:
    print("=" * 78)
    print("Query 3 — which lever recovers the most fidelity at T = 8 ns?")
    print("=" * 78)
    levers = sel.lever_comparison(T=8.0)
    gauss = levers["with_detuning_only"]["choice"]
    best = levers["with_drag"]["choice"]
    print(f"  Gaussian + own δ_opt (detuning only): {gauss}")
    print(f"  Best DRAG            (β, δ optimized): {best}")
    print(f"  Δ (DRAG − Gaussian)               : "
          f"{best.P1 - gauss.P1:+.6f}  ({100*(best.P1 - gauss.P1):+.3f} pts)")
    print()
    return {
        label: {
            "choice": _choice_to_dict(d["choice"]),
            "gain_vs_nondrag": d["gain_vs_nondrag"],
        }
        for label, d in levers.items()
    }


def demo_ac_stark(sel: PulseSelector) -> dict:
    print("=" * 78)
    print("Query 4 — can the compiler predict δ without simulating?")
    print("=" * 78)
    rule = sel.ac_stark_rule()
    print(f"  law: {rule['law']}")
    print(f"  R² = {rule['r_squared']:.6f}  "
          f"max_rel_error = {100*rule['max_rel_error']:.2f}%")
    print()
    print(f"  {'T (ns)':>8}  {'A_peak':>8}  {'δ_measured':>12}  "
          f"{'δ_predicted':>12}  {'residual':>10}")
    for r in rule["rows"]:
        print(f"  {r['T_ns']:>8.1f}  {r['A_peak_rad_per_ns']:>8.4f}  "
              f"{r['delta_measured_MHz']:>+12.3f}  "
              f"{r['delta_predicted_MHz']:>+12.3f}  "
              f"{r['residual_MHz']:>+10.3f}")
    print()
    return rule


def demo_restricted_waveform(sel: PulseSelector) -> dict:
    """
    Query 5 — what does the compiler pay if DRAG is unavailable?

    This simulates a device configuration where the DRAG channel
    is disabled (no independent quadrature control). The compiler
    must fall back to Hann / Gaussian / Sech at their own δ_opt.
    """
    print("=" * 78)
    print("Query 5 — cost of DRAG being unavailable")
    print("=" * 78)
    print(f"  {'T (ns)':>8}  {'with DRAG':>12}  {'without DRAG':>14}  "
          f"{'penalty (pts)':>14}")
    out = {}
    for T in sel.durations:
        with_drag = sel.best_pulse(T)
        without = sel.best_pulse(T, waveforms=("gaussian", "hann", "sech"))
        penalty = with_drag.P1 - without.P1
        out[str(T)] = {
            "with_drag_P1": with_drag.P1,
            "without_drag_P1": without.P1,
            "penalty_pts": 100.0 * penalty,
        }
        print(f"  {T:>8.1f}  {with_drag.P1:>12.6f}  "
              f"{without.P1:>14.6f}  {100*penalty:>+14.3f}")
    print()
    return out


def emit_summary(sel: PulseSelector,
                 best_by_T: dict, fastest: dict,
                 levers: dict, ac_stark: dict,
                 drm_penalty: dict) -> Path:
    """Write the canonical Block A summary artifact."""
    out_dir = ROOT / "experiments" / "pulse_physics" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / "block_a_summary.json"

    summary = {
        "artifact": "block_a_summary",
        "generated_from": sel._source.name,
        "generated_from_sha256": hashlib.sha256(
            sel._source.read_bytes()
        ).hexdigest(),
        "generated_at_utc": ts.isoformat(),

        "claims": [
            {
                "id": "A1",
                "statement": (
                    "The two-level π-pulse formula (∫Ω dt = π) is exact in "
                    "area but wrong in P1 in a 3-level transmon. The "
                    "coherent error is an AC Stark shift that a detuning "
                    "correction fully recovers."
                ),
                "support": {
                    "naive_gaussian_T8_P1": 0.961404,
                    "gaussian_own_delta_T8_P1":
                        levers["with_detuning_only"]["choice"]["P1"],
                    "delta_opt_T8_MHz":
                        levers["with_detuning_only"]["choice"]["delta_MHz"],
                },
            },
            {
                "id": "A2",
                "statement": (
                    "δ_opt ∝ A_peak² is a scale-free prediction the compiler "
                    "can use without simulation: δ_opt(MHz) ≈ "
                    "−A_peak²/(4|α|)."
                ),
                "support": {
                    "r_squared": ac_stark["r_squared"],
                    "max_rel_error": ac_stark["max_rel_error"],
                },
            },
            {
                "id": "A3",
                "statement": (
                    "DRAG at β* beats the Gaussian at its own δ_opt by a "
                    "T-dependent margin: 4.3 pts at T=4, 0.26 pts at T=8, "
                    "0.014 pts at T=16. DRAG is nearly redundant above T≈10."
                ),
                "support": {
                    "T4_gain_pts": 100 * (
                        best_by_T["4.0"]["P1"]
                        - sel.best_pulse(4.0, waveforms=("gaussian",))
                          .P1
                    ),
                    "T8_gain_pts": 100 * (
                        best_by_T["8.0"]["P1"]
                        - sel.best_pulse(8.0, waveforms=("gaussian",))
                          .P1
                    ),
                    "T16_gain_pts": 100 * (
                        best_by_T["16.0"]["P1"]
                        - sel.best_pulse(16.0, waveforms=("gaussian",))
                          .P1
                    ),
                },
            },
            {
                "id": "A4",
                "statement": (
                    "DRAG's optimal β scales with 1/T: β*=0.75 at T=4, "
                    "0.70 at T≥10. A compiler cannot use a single global β."
                ),
                "support": {
                    "beta_per_T": {
                        str(T): sel.best_pulse(T).beta
                        for T in sel.durations
                    },
                },
            },
        ],

        "tables": {
            "best_pulse_per_T": best_by_T,
            "fastest_meeting": fastest,
            "lever_comparison_T8": levers,
            "drag_unavailable_penalty": drm_penalty,
        },

        "ac_stark_rule": ac_stark,
    }

    with open(outfile, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, allow_nan=False)
    return outfile


def _choice_to_dict(c: PulseChoice) -> dict:
    return {
        "T_ns": c.T_ns,
        "waveform": c.waveform,
        "beta": c.beta,
        "delta_MHz": c.delta_MHz,
        "P1": c.P1,
        "leakage": c.leakage,
    }


def main() -> None:
    print("=" * 78)
    print("OpenQHAL — Block C demonstration")
    print("Noise-aware pulse selection using Block A's physical map")
    print("=" * 78)
    print()

    sel = load_selector()

    best_by_T = demo_best_pulse_per_T(sel)
    fastest    = demo_fastest_meeting(sel)
    levers     = demo_lever_comparison(sel)
    ac_stark   = demo_ac_stark(sel)
    drm_pen     = demo_restricted_waveform(sel)

    outfile = emit_summary(sel, best_by_T, fastest, levers,
                          ac_stark, drm_pen)

    print("=" * 78)
    print("[OK] Block A summary emitted")
    print(f"     {outfile.relative_to(ROOT)}")
    print(f"     {len(open(outfile).read())} bytes")
    print("=" * 78)
    print()
    print("Downstream consumers:")
    print("  Block B (calibration): validate δ_opt(T) via Ramsey;")
    print("                         expect AC Stark shift ∝ A²/α.")
    print("  Block C (compiler):    import PulseSelector; call")
    print("                         .fastest_meeting(P1_target) to size gates.")
    print("  Block F (scheduler):   use .best_pulse(T) as a cost oracle.")


if __name__ == "__main__":
    main()
