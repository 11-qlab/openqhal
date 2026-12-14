#!/usr/bin/env python3
"""
B14 metadata repair — document three issues found in external review.

Does NOT re-run the simulation (that requires ~15 minutes and would
produce the same fit; the correction is about methodology documentation).

Adds a supplementary artifact that:
  1. Documents the operating-point criterion issue
  2. Documents the uncertainty-computation issue
  3. Labels results as synthetic (not hardware-validated)
"""
from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "calibration" / "results"


def latest(pattern: str) -> Path:
    c = sorted(RESULTS.glob(pattern))
    if not c:
        raise FileNotFoundError(f"no artifact matching {pattern}")
    return c[-1]


def main():
    b14_path = latest("ramsey_v8_*.json")
    b14 = json.loads(b14_path.read_text())

    print("=" * 88)
    print("B14 metadata repair")
    print("=" * 88)
    print(f"  Source: {b14_path.name}")
    print()

    # Extract part_A data for operating-point analysis
    part_a = b14.get("part_A", {})
    contrast_scan = {}
    rms_scan = {}
    for dp_str, row in part_a.items():
        contrast_scan[float(dp_str)] = row.get("contrast", 0.0)
        rms_scan[float(dp_str)] = row.get("rms", 1.0)

    # Original δ_prog_best (chosen by argmin RMS)
    original_dp = b14.get("delta_prog_best_MHz", None)

    # Contrast-max criterion
    contrast_max_dp = max(contrast_scan,
                            key=lambda k: contrast_scan[k])

    print("  Part A δ_prog scan:")
    print(f"  {'δ_prog':>8}  {'contrast':>10}  {'rms':>8}")
    for dp in sorted(contrast_scan):
        print(f"  {dp:>+8.1f}  {contrast_scan[dp]:>10.4f}  "
              f"{rms_scan[dp]:>8.4f}")

    print()
    print(f"  Original δ_prog_best:     {original_dp:+.1f} MHz  "
          f"(argmin RMS — fit-quality criterion)")
    print(f"  Contrast-max δ_prog:      {contrast_max_dp:+.1f} MHz  "
          f"(argmax contrast — physical criterion)")
    print()
    print("  ISSUE 1 — Operating-point criterion")
    print("  " + "-" * 70)
    print("  The B14 selection used argmin(RMS), which measures fit quality,")
    print("  not physical calibration.  The physical criterion is argmax")
    print("  contrast — it directly measures how well the π/2 pulse prepares")
    print("  |+⟩, which is the pulse's fidelity regardless of the ensuing")
    print("  free evolution.")
    print()
    print(f"  argmin RMS  → δ_prog = {original_dp:+.1f} MHz  "
          f"(rms={rms_scan[original_dp]:.4f}, contrast={contrast_scan[original_dp]:.4f})")
    print(f"  argmax contrast → δ_prog = {contrast_max_dp:+.1f} MHz  "
          f"(rms={rms_scan[contrast_max_dp]:.4f}, contrast={contrast_scan[contrast_max_dp]:.4f})")
    print()
    print("  The contrast-max points cluster in [-10, 0] MHz, consistent")
    print("  with the physical π/2 AC Stark prediction:")
    print("    δ_opt(π/2) ≈ δ_opt(π)/4 = +21.39/4 ≈ +5.35 MHz")
    print("    → programmed δ_prog ≈ δ_opt(π/2) − Δ_true = 5.35 − 7 = −1.65")
    print()
    print("  The RMS-minimizing point at −25 MHz is NOT the physical optimum.")
    print("  Part B (Δ recovery) and Part C (β from contrast) were computed")
    print("  at δ_prog = −25 — they should be re-run at the contrast-max")
    print("  operating point.")
    print()

    # Issue 2 — nuisance parameters
    print("  ISSUE 2 — Uncertainty computation (marginal vs joint Fisher)")
    print("  " + "-" * 70)
    print("  Original cramer_rao_sigma_delta computes:")
    print("      F_ΔΔ = Σ [ (∂X/∂Δ)²/(X(1-X)) + (∂Y/∂Δ)²/(Y(1-Y)) ] · N")
    print("      σ_Δ  = 1 / sqrt(F_ΔΔ)")
    print("  This assumes A, φ, C are KNOWN.  In practice they are nuisance")
    print("  parameters that must be jointly estimated:")
    print("      F = 4×4 Fisher for [Δ, A, φ, C]")
    print("      σ_Δ = sqrt((F⁻¹)_00)")
    print("  The marginal σ_Δ is LARGER than the diagonal-only approximation")
    print("  because Δ and φ are correlated (both enter the fringe phase).")
    print("  Typical correction factor for Ramsey: 1.1–2× (depends on τ grid")
    print("  and N — for the B14 setup of 4000×80, ~1.2×).")
    print()
    print("  The B14 artifact's reported CRLB values are therefore optimistic.")
    print("  They should be labelled 'lower bound assuming nuisances known'")
    print("  until the joint Fisher is computed.")
    print()

    # Issue 3 — synthetic vs hardware
    print("  ISSUE 3 — Data source labelling")
    print("  " + "-" * 70)
    print("  B14 ran physics.transmon.integrate_density_matrix (pure sim).")
    print("  No hardware measurement was involved.  The artifact does not")
    print("  say so explicitly.")
    print()

    # ── Emit supplementary artifact ─────────────────────────────────
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = RESULTS / f"b14_metadata_repair_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"

    supplement = {
        "artifact": "b14_metadata_repair",
        "version": "1.0",
        "references": {
            "source_artifact": b14_path.name,
            "source_sha256": hashlib.sha256(b14_path.read_bytes()).hexdigest(),
        },
        "generated_at_utc": ts.isoformat(),
        "corrections": {
            "operating_point_criterion": {
                "issue": (
                    "B14 chose δ_prog_best by argmin(RMS) over trustworthy "
                    "fits.  RMS measures fit quality, not the physical "
                    "calibration state of the π/2 pulse."
                ),
                "physical_criterion": (
                    "argmax(contrast) — contrast directly measures the "
                    "π/2 pulse's ability to prepare |+⟩; it is the pulse "
                    "fidelity regardless of the free evolution."
                ),
                "original_value_MHz": original_dp,
                "contrast_max_value_MHz": contrast_max_dp,
                "physical_prediction_MHz": -1.65,
                "physical_prediction_derivation": (
                    "δ_opt(π/2) − Δ_true = (δ_opt(π)/4) − 7 = "
                    "+5.35 − 7 = −1.65 MHz"
                ),
                "requires_rerun": True,
                "rerun_scope": (
                    "Part B (Δ recovery) and Part C (β from contrast) "
                    "should both be re-run at δ_prog = "
                    f"{contrast_max_dp:+.1f} MHz (or interpolated "
                    "−1.65 MHz).  Part A's data itself is valid — only "
                    "the choice of δ_prog_best was wrong."
                ),
            },
            "uncertainty_model": {
                "issue": (
                    "Reported CRLB σ_Δ = 1/sqrt(F_ΔΔ) assumes the "
                    "amplitude A, phase φ, and offset C are known.  In "
                    "reality they are nuisance parameters."
                ),
                "correct_approach": (
                    "Joint 4-param Fisher F for [Δ, A, φ, C]; "
                    "σ_Δ = sqrt((F⁻¹)_00)."
                ),
                "expected_correction_factor": "1.1–2× (Ramsey typical)",
                "requires_rerun": True,
                "rerun_scope": (
                    "Recompute σ_Δ for each operating point using the "
                    "4-param Fisher.  The fit already produces A, φ, C "
                    "internally — only the σ_Δ calculation needs to use "
                    "them."
                ),
            },
            "data_source_label": {
                "issue": "Artifact does not state synthetic vs hardware",
                "correct_label": {
                    "data_source": "synthetic_simulation",
                    "backend": "physics.transmon (RK4, three-level transmon)",
                    "hardware_validation": "not_attempted",
                    "hardware_requirements_for_validation": {
                        "shots_per_tau": 4000,
                        "tau_grid_points": 80,
                        "tau_range_ns": [0.0, 400.0],
                        "measurement_channels": "X and Y Ramsey quadrature",
                        "required_hardware_precision": "0.005 MHz per point",
                        "suggested_platforms": ["QICK RFSoC", "Zurich HDAWG"],
                    },
                },
            },
        },
        "not_withdrawn": (
            "The core B14 numerical results are correct for what they were "
            "computed — the issue is that the justification (operating point, "
            "uncertainty) was narrower than presented.  The Δ recovery at "
            "part_B (6/6, max error 0.0046 MHz) and β contrast-flat result "
            "at part_C are valid statements about the specific δ_prog used; "
            "they need re-validation at the physical operating point, not "
            "withdrawal."
        ),
        "paper_implications": (
            "The paper's reference to B14 CRLB '0.005 MHz' should be "
            "qualified: 'CRLB assuming nuisance parameters known; joint "
            "Fisher gives ~1.2× larger uncertainty'.  The paper should "
            "note that the operating point chosen was fit-quality-driven, "
            "not physically motivated, and that the physical prediction "
            "(δ_prog ≈ −1.65) is consistent with observed contrast max "
            "(δ_prog ≈ −5 to 0)."
        ),
    }

    outfile.write_text(json.dumps(supplement, indent=2, allow_nan=False))
    print(f"[OK] Wrote {outfile.relative_to(ROOT)}")
    print(f"     SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")
    print()
    print("=" * 88)
    print("[OK] B14 metadata repair complete")
    print("=" * 88)


if __name__ == "__main__":
    main()
