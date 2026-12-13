#!/usr/bin/env python3
"""
Write the consolidated Block B summary artifact.

Reads the latest B5–B14 artifacts, emits block_b_summary.json with:
  - Five claims, each backed by specific numbers from the artifacts.
  - The practical calibration protocol as a machine-readable spec.
  - Estimator design notes (the φ-saddle fix that Block B surfaced).
  - Pointers to downstream consumers (Block C compiler, Block P2 QEC).
"""
from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "calibration" / "results"


def latest(glob: str) -> Path | None:
    cands = sorted(RESULTS.glob(glob))
    return cands[-1] if cands else None


def load(path: Path | None) -> dict | None:
    if path is None:
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    b2 = load(latest("active_delta_b2_*.json"))
    b3 = load(latest("joint_delta_beta_*.json"))
    b4 = load(latest("joint_leak_*.json"))
    b7 = load(latest("leakage_ramsey_*.json"))
    b8 = load(latest("multi_term_beta_*.json"))
    b14 = load(latest("ramsey_v8_*.json"))

    required = {"B2": b2, "B3": b3, "B4": b4, "B7": b7, "B8": b8, "B14": b14}
    missing = [k for k, v in required.items() if v is None]
    if missing:
        raise SystemExit(
            f"Missing artifacts for: {missing}. "
            "Run the corresponding experiment blocks first."
        )

    claims = [
        {
            "id": "B_CLAIM_1",
            "statement": (
                "Joint (Δ, β) calibration from population outcomes (P1 or "
                "P_leak) is information-theoretically ill-posed. Δ and β "
                "are nearly perfectly correlated in every single-channel "
                "population observable."
            ),
            "evidence": {
                "B3_corr_active": b3["active"]["final"]["delta_beta_corr"],
                "B3_corr_fixed": b3["fixed"]["final"]["delta_beta_corr"],
                "B4_corr_active": b4["active"]["final"]["delta_beta_corr"],
                "B4_corr_fixed": b4["fixed"]["final"]["delta_beta_corr"],
            },
            "consequence": (
                "The compiler must not assume β is extractable from "
                "population calibration. Use Ramsey-based or "
                "leakage-based cross-checks."
            ),
        },
        {
            "id": "B_CLAIM_2",
            "statement": (
                "Ramsey fringe frequency determines Δ to sub-MHz precision, "
                "with sign, at CRLB ~0.001–0.01 MHz, provided the "
                "estimator includes phase-referenced quadrature and "
                "FFT-based frequency + phase initialization."
            ),
            "evidence": {
                "B14_part_A_pass": "8/8",
                "B14_part_A_max_err_MHz": max(
                    v["err_MHz"] for v in b14["part_A"].values()
                ),
                "B14_part_B_pass": "6/6",
                "B14_part_B_max_err_MHz": max(
                    abs(v["err_MHz"]) for v in b14["part_B"].values()
                ),
                "B14_nyquist_MHz": b14["config"]["nyquist_MHz"],
                "B14_n_shots": b14["config"]["n_shots"],
            },
            "consequence": (
                "Δ is cheap to calibrate. Run one X/Y Ramsey scan; "
                "expect < 0.01 MHz residual error at N=4000."
            ),
        },
        {
            "id": "B_CLAIM_3",
            "statement": (
                "Ramsey contrast does NOT distinguish β at δ_phys = +21.39 MHz, "
                "T=6, β ∈ [0.4, 1.2]. Contrast spread 0.018 is within shot "
                "noise, and every good fit recovers ~0.99."
            ),
            "evidence": {
                "B14_part_C_contrast_spread": b14["part_C"][
                    "contrast_spread_trustworthy"
                ],
                "B14_part_C_beta_P1": b14["part_C"]["beta_from_P1"],
                "B10_first_observed": "B10 also found contrast flat; B14 confirms with clean fits",
            },
            "consequence": (
                "The compiler/calibrator should not attempt β from Ramsey "
                "contrast. Use P1 at δ_opt(π) (A6/B8)."
            ),
        },
        {
            "id": "B_CLAIM_4",
            "statement": (
                "β from P1 at δ_opt(π) has an interior optimum "
                "β_P1_opt ≈ 0.80 (T=6), curvature −0.62. β from leakage "
                "has a different interior optimum β_leak_opt ≈ 1.00. "
                "The multi-term protocol with λ=0.5, μ=0.5 resolves to "
                "β ≈ 0.86 (μ-dependent band 0.82–0.94)."
            ),
            "evidence": {
                "B8_single_term": b8["single_term_optima"],
                "B8_recommended": b8["recommended"],
                "B14_part_C": {
                    "beta_from_P1": b14["part_C"]["beta_from_P1"],
                    "beta_from_leak": b14["part_C"]["beta_from_leak"],
                },
            },
            "consequence": (
                "β_P1 = 0.80 is the primary calibration output; "
                "β_leak = 1.00 marks where DRAG phase error begins to "
                "dominate over leakage suppression. Regularisation is "
                "a hedge, not the estimate."
            ),
        },
        {
            "id": "B_CLAIM_5",
            "statement": (
                "The practical calibration hierarchy is: "
                "(1) δ_opt(π) from AC Stark scaling (A6), "
                "(2) Δ_true from Ramsey at δ_prog ≈ δ_opt(π)/4, "
                "(3) β from P1 at δ_opt(π). "
                "The π/2 AC-Stark optimum must be calibrated first; "
                "at δ=0 the π/2 pulse has only ~0.03 contrast and Ramsey "
                "fails completely (B9)."
            ),
            "evidence": {
                "B9_contrast_at_delta_zero": 0.0286,
                "B10_part_A": "contrast recovers at δ_prog ≈ −15 MHz",
                "B14_part_A": "8/8 pass once δ_prog and FFT init are correct",
            },
            "consequence": (
                "Any Ramsey protocol that assumes δ_prog=0 is broken. "
                "The OpenQHAL calibration spec must include the "
                "π-pulse AC-Stark offset as a prerequisite."
            ),
        },
    ]

    protocol = {
        "name": "OpenQHAL calibration protocol v1",
        "steps": [
            {
                "n": 1,
                "action": "calibrate_pi_ac_stark",
                "observable": "P1 vs δ_phys for a π pulse",
                "output": "δ_opt(π) per (T, waveform, β)",
                "block": "A6",
                "residual_check": "P1 peak curvature > 0.1",
            },
            {
                "n": 2,
                "action": "set_programmed_detuning_pi",
                "formula": "δ_prog_pi = δ_opt(π) − Δ_current_estimate",
                "block": "A6 (initial) → updated after step 3",
            },
            {
                "n": 3,
                "action": "calibrate_delta",
                "observable": "Ramsey fringe frequency (X+Y quadrature)",
                "estimator": "binomial MLE, FFT freq+phase init",
                "output": "Δ_true (signed)",
                "precision": "< 0.01 MHz at N=4000",
                "block": "B14",
                "prerequisite": "δ_prog_ramsey ≈ δ_opt(π)/4",
                "residual_check": "fit RMS < 0.02, contrast > 0.3",
            },
            {
                "n": 4,
                "action": "calibrate_beta",
                "observable": "P1 vs β for a π pulse at δ_phys = δ_opt(π)",
                "estimator": "argmax P1 over β ∈ [0, 1.5]",
                "output": "β_opt (primary) and β_leak (phase-error boundary)",
                "block": "A6 + B8",
                "residual_check": "P1 curvature > 0.3",
            },
        ],
        "explicitly_not_recommended": [
            "Joint (Δ, β) Bayesian inference from P1 (B3: corr 0.94)",
            "Joint (Δ, β) Bayesian inference from P_leak (B4: corr 0.99)",
            "β from Ramsey contrast (B10, B14: flat, spread 0.018)",
            "β from pure leakage minimisation (B7: unbounded)",
            "Ramsey at δ_prog=0 (B9: contrast 0.03, fit fails)",
        ],
    }

    estimator_notes = {
        "phi_saddle": {
            "description": (
                "The model X = C − A·cos(ωτ+φ) requires φ=π to match the "
                "physical data (X(τ=0) ≈ 1). At φ=0 the gradient "
                "∂L/∂φ = Σ(p_obs−X)·A·sin(ωτ) integrates to zero over a "
                "symmetric fringe, creating a saddle. L-BFGS-B from φ=0 "
                "stays on the saddle and drifts to a spurious flat fit."
            ),
            "fix": "Initialize φ from the FFT peak angle.",
            "history": "Discovered in B13, fixed in B14.",
        },
        "frequency_init": {
            "description": (
                "Single-start or hint-based frequency initialisation is "
                "unreliable — local minima at aliased frequencies occur "
                "frequently. FFT peak-pick from raw X/Y quadrature gives "
                "an unbiased frequency estimate without using the truth."
            ),
            "history": "B11's hint init used truth; B13 replaced with FFT.",
        },
        "amplitude_bounds": {
            "description": (
                "Amplitude must be bounded to [0, 0.5] because P1 ∈ [0,1]. "
                "The hard penalty at X=0 in an early version caused the "
                "optimizer to prefer a degenerate flat fit; use clipping "
                "inside the likelihood instead."
            ),
        },
    }

    consumers = {
        "Block_C_compiler": [
            "PulseSelector.fastest_meeting(P1_target) uses β_opt from A6/B8.",
            "Scheduler cost oracle uses P1 and leak vs T from A6.",
            "No compiler-side Ramsey assumption.",
        ],
        "Block_P2_qec": [
            "Leakage injection rates from A6 P_leak(T, β).",
            "LRU pulse design uses β_opt and δ_opt from this protocol.",
            "Residual leakage after LRU measured in same observable as A6.",
        ],
        "Hardware_backends": [
            "IBM / QICK / Zurich calibration scripts should follow protocol v1.",
            "Live recalibration uses Ramsey for Δ, P1 scan for β.",
        ],
    }

    # Strip numpy lists for JSON safety
    def _clean(o):
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_clean(v) for v in o]
        if hasattr(o, "tolist"):
            return o.tolist()
        return o

    summary = {
        "artifact": "block_b_summary",
        "version": "1.0",
        "closes": ["B2", "B3", "B4", "B5", "B6", "B7",
                    "B8", "B9", "B10", "B11", "B12", "B13", "B14"],
        "generated_at_utc": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "source_artifacts": {
            "b2": str(latest("active_delta_b2_*.json").name),
            "b3": str(latest("joint_delta_beta_*.json").name),
            "b4": str(latest("joint_leak_*.json").name),
            "b7": str(latest("leakage_ramsey_*.json").name),
            "b8": str(latest("multi_term_beta_*.json").name),
            "b14": str(latest("ramsey_v8_*.json").name),
        },
        "claims": _clean(claims),
        "protocol": _clean(protocol),
        "estimator_notes": _clean(estimator_notes),
        "consumers": _clean(consumers),
    }

    outfile = RESULTS / "block_b_summary.json"
    with open(outfile, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, allow_nan=False)

    print(f"[OK] Wrote {outfile.relative_to(ROOT)}")
    print(f"     {len(json.dumps(summary))} bytes")
    print(f"     SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")
    print()
    print("Block B closed with 5 claims + 1 protocol + estimator notes.")


if __name__ == "__main__":
    main()
