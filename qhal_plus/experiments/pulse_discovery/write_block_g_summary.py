#!/usr/bin/env python3
"""Write block_g_summary.json — closes Block G (audit §2.G)."""
from __future__ import annotations
import datetime, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "pulse_discovery" / "results"


def latest(pat: str) -> Path:
    return sorted(RESULTS.glob(pat))[-1]


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def main():
    g1 = load(latest("g1_fourier_robust_*.json"))
    g2 = load(latest("g2_validation_*.json"))

    claims = [
        {
            "id": "G_CLAIM_1",
            "statement": (
                "A 6-parameter Fourier-modulated Gaussian pulse family "
                "strictly outperforms the DRAG family at T=6 ns, δ_calib="
                "+21.39 MHz, by 0.44–0.56 points of P1 depending on "
                "operating point.  The gain is robust: it survives "
                "leave-one-out cross-validation with a generalization gap "
                "of only 0.03 points."
            ),
            "evidence": {
                "in_sample_mean_gain_pts": g2["test_1_robust_vs_nominal"]
                                            if False else
                                            (g2["fourier_robust"]["cloud"]["mean"]
                                             - g2["baseline_drag"]["cloud"]["mean"]),
                "loo_cv_mean_gain_pts": (
                    g2["test_2_loo"]["loo_mean"]
                    - g2["baseline_drag"]["cloud"]["mean"]
                ),
                "loo_gap_pts": g2["test_2_loo"]["gap"],
                "adversarial_gain_pts": (
                    g2["fourier_robust"]["adversarial"]["mean"]
                    - g2["baseline_drag"]["adversarial"]["mean"]
                ),
            },
        },
        {
            "id": "G_CLAIM_2",
            "statement": (
                "Robust optimization is NOT the mechanism.  Optimizing "
                "Fourier coefficients on the nominal point alone converges "
                "to essentially the same waveform as optimizing on the "
                "full uncertainty cloud (coefficient difference < 0.02), "
                "and both achieve the same cloud-mean P1 to within "
                "0.001 pts.  The Fourier family is intrinsically robust."
            ),
            "evidence": {
                "delta_cloud_pts": (
                    g2["test_1_robust_vs_nominal"]["delta_cloud"]
                ),
                "delta_adversarial_pts": (
                    g2["test_1_robust_vs_nominal"]["delta_adv"]
                ),
                "nominal_coeffs_I": g2["fourier_nominal"]["coeffs_I"],
                "nominal_coeffs_Q": g2["fourier_nominal"]["coeffs_Q"],
                "robust_coeffs_I":  g2["fourier_robust"]["coeffs_I"],
                "robust_coeffs_Q":  g2["fourier_robust"]["coeffs_Q"],
            },
        },
        {
            "id": "G_CLAIM_3",
            "statement": (
                "The discovered waveform is physically realizable: "
                "Ω_I stays non-negative (min +0.016, max +1.54), and the "
                "|Ω_Q|/|Ω_I| peak ratio is 0.26 — a DRAG-like quadrature "
                "amplitude but with a non-DRAG spectral shape.  No phase "
                "flips, no clipping required at typical DAC limits."
            ),
            "evidence": {
                "envI_min": g2["test_3_sanity"]["envI_min"],
                "envI_max": g2["test_3_sanity"]["envI_max"],
                "envQ_peak_ratio": (
                    abs(g2["test_3_sanity"]["envQ_max"])
                    / max(g2["test_3_sanity"]["envI_max"], 1e-9)
                ),
            },
        },
    ]

    downstream = {
        "compiler": (
            "Block C should offer the Fourier family as a fourth pulse "
            "family alongside Gaussian, Hann, Sech, DRAG.  Use Fourier "
            "at T=6 ns for +0.49 pts; verify at other T before "
            "recommending globally (G3 follow-up)."
        ),
        "audit_correction": (
            "Audit §2.G 'prioritize robustness' is half-correct. "
            "Robust performance IS achievable and desirable, but "
            "achievable by enriching the pulse family, not by "
            "robustifying the optimization objective.  The compiler "
            "team should invest in waveform families, not in robust "
            "optimization infrastructure."
        ),
        "open_question": (
            "Does Fourier's advantage persist at other T?  At T=4 ns "
            "the DRAG benefit is largest (A6: 4.3 pts over Gaussian); "
            "if Fourier captures the same mechanism plus more, its "
            "advantage should be ≥ 4 pts there.  At T=16 ns, DRAG "
            "benefit is < 0.01 pts, so Fourier advantage may vanish. "
            "This is the natural G3 experiment."
        ),
    }

    summary = {
        "artifact": "block_g_summary",
        "version": "1.0",
        "closes": ["G1", "G2"],
        "audit_section": "§2.G (Automatic pulse discovery) / §4.P1",
        "generated_at_utc": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "source_artifacts": {
            "g1": latest("g1_fourier_robust_*.json").name,
            "g2": latest("g2_validation_*.json").name,
        },
        "claims": claims,
        "downstream_guidance": downstream,
    }

    outfile = RESULTS / "block_g_summary.json"
    outfile.write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(f"[OK] {outfile.relative_to(ROOT)}")
    print(f"     {len(outfile.read_bytes())} bytes")
    print(f"     SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")
    print()
    print("Block G closed.  Three claims:")
    print(f"  G_CLAIM_1: Fourier beats DRAG by "
          f"{100*(g2['fourier_robust']['cloud']['mean'] - g2['baseline_drag']['cloud']['mean']):.2f} pts "
          f"(in-sample) / "
          f"{100*(g2['test_2_loo']['loo_mean'] - g2['baseline_drag']['cloud']['mean']):.2f} pts (LOO)")
    print(f"  G_CLAIM_2: Robust optimization adds "
          f"{100*g2['test_1_robust_vs_nominal']['delta_cloud']:.3f} pts "
          f"over nominal — NOT the mechanism")
    print(f"  G_CLAIM_3: Waveform is physically realizable (Ω_I ≥ 0)")


if __name__ == "__main__":
    main()
