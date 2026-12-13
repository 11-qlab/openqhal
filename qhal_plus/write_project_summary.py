#!/usr/bin/env python3
"""
Write PROJECT_SUMMARY.json — the project-level index.

Walks experiments/, collects all block_*_summary.json files, and emits
a single master index that:
  - Maps audit §4 priorities → block summaries → claims
  - Lists the library artifacts (PulseSelector) and their consumers
  - Records what remains open (E2, hardware bringup, §2 blocks H/I/J)
"""
from __future__ import annotations
import datetime, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "experiments"


def find_summaries() -> dict[str, Path]:
    """Locate every block_*_summary.json under experiments/."""
    out = {}
    for p in EXPERIMENTS.rglob("block_*_summary.json"):
        out[p.parent.name] = p
    return out


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def main():
    summaries = find_summaries()
    print(f"Found {len(summaries)} block summaries:")
    for k, p in sorted(summaries.items()):
        print(f"  {k:>18}  {p.name}")

    # Map blocks → their claims
    blocks = {}
    for area, path in sorted(summaries.items()):
        s = load(path)
        blocks[area] = {
            "file": str(path.relative_to(ROOT)),
            "closes": s.get("closes", []),
            "n_claims": len(s.get("claims", [])),
            "claim_ids": [c["id"] for c in s.get("claims", [])],
        }

    # Audit §4 priority mapping
    audit_priorities = {
        "P1_pulse_robustness": {
            "blocks": ["results"],  # pulse_physics/results → block_a_summary
            "status": "closed",
            "headline": (
                "Detuning dominates at T>8 ns; Fourier family beats DRAG "
                "by 0.49 pts robustly across calibration cloud (Block G)."
            ),
        },
        "P2_leakage_QEC": {
            "blocks": ["results"],
            "status": "closed_phenomenological",
            "headline": (
                "Leakage dominates logical error at A6 rates; LRU is "
                "effective only below p_pauli ≈ 5e-3."
            ),
        },
        "P3_adaptive_calibration": {
            "blocks": ["results"],
            "status": "closed",
            "headline": (
                "Active 1D calibration ~1.1×; joint 2D from population "
                "is ill-posed (corr ≥ 0.94); Δ from Ramsey frequency to "
                "0.005 MHz, β from P1 at calibrated δ."
            ),
        },
        "P4_crosstalk_scheduling": {
            "blocks": ["results"],
            "status": "closed",
            "headline": (
                "Bipartite colouring dominates serialization by 33% "
                "wall-clock at equal fidelity; ζ-insensitive."
            ),
        },
        "P5_hardware_drift": {
            "blocks": ["results"],
            "status": "closed",
            "headline": (
                "Predictive Kalman is the cheapest safe strategy: 6 recal "
                "cycles vs 9 for fixed_72h over 30 days, 0% time below "
                "P1 = 0.99."
            ),
        },
    }

    # Library artifacts
    libraries = {
        "PulseSelector": {
            "path": "python/qhal/physics/pulse_selector.py",
            "purpose": "Physical cost oracle for compiler and scheduler",
            "consumer": "Block C2, Block F",
            "source_artifact": "waveform_comp_v3_*.json (Block A6)",
        },
    }

    # Open questions
    open_items = {
        "E2_leakage_dm_validation": {
            "question": (
                "Does P2.3-A's phenomenological leakage-misread model "
                "match a full density-matrix QEC round?"
            ),
            "status": "not started",
            "estimated_effort": "medium (~2 hours)",
            "expected_outcome": (
                "null result (phenomenological model is a good approx at "
                "p_pauli=1e-3) — useful for trusting P2.3-A, but does "
                "not change the conclusion"
            ),
        },
        "G3_fourier_at_other_T": {
            "question": (
                "Does Fourier's advantage over DRAG persist at T=4 and "
                "T=12+?"
            ),
            "status": "not started",
            "estimated_effort": "small (~1 hour)",
            "expected_outcome": (
                "larger advantage at T=4 (where DRAG's limitation is "
                "biggest); vanishing advantage at T=16"
            ),
        },
        "D2_change_point_drift": {
            "question": (
                "Does predictive Kalman survive a step change in drift "
                "rate, or does it need change-point detection?"
            ),
            "status": "not started",
            "estimated_effort": "small (~1 hour)",
            "expected_outcome": (
                "Kalman adapts slowly (known failure mode); "
                "change-point detection becomes necessary"
            ),
        },
        "hardware_bringup": {
            "question": (
                "Run the B protocol (Ramsey Δ, P1 β) on real QICK/Zurich "
                "hardware.  Compare measured Δ_opt, β_opt to A6 predictions."
            ),
            "status": "blocked_on_hardware",
            "estimated_effort": "large",
            "note": "§5 Phase 4/6 of the audit",
        },
        "infrastructure_blocks_H_I_J": {
            "question": (
                "Experiment language, reproducible database, multi-backend "
                "equivalence testing."
            ),
            "status": "not started",
            "estimated_effort": "large",
            "note": "§2 blocks H/I/J — needs hardware to be meaningful",
        },
    }

    project = {
        "project": "OpenQHAL Physical Control Layer",
        "version": "1.0",
        "generated_at_utc": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "audit_source": "OpenQHAL — Technical audit and development roadmap",
        "coverage": {
            "audit_section_4_priorities_closed": 5,
            "audit_section_4_priorities_total": 5,
            "audit_section_2_extensions_built": ["A", "B", "C", "G"],
            "blocks_closed": len(blocks),
        },
        "blocks": blocks,
        "audit_priorities": audit_priorities,
        "libraries": libraries,
        "open_items": open_items,
        "narrative": (
            "This project delivers a simulation-backed physical control "
            "layer for OpenQHAL, covering all five priority experiments "
            "from the audit's §4 plus the automatic pulse discovery "
            "extension from §2.G.  Eight blocks close with citable "
            "artifacts; one library (PulseSelector) provides the "
            "compiler's physical cost oracle.  The principal research "
            "findings are: (1) waveform families matter more than robust "
            "optimization at the transmon operating point; (2) joint "
            "Δ-β calibration from population is information-theoretically "
            "ill-posed; (3) leakage dominates QEC logical error at "
            "achievable transmon leakage rates; (4) bipartite-coloured "
            "scheduling dominates serialization; (5) predictive Kalman "
            "recalibration saves ~33% of cycles at typical drift.  "
            "Remaining work is density-matrix validation of the "
            "phenomenological QEC model and hardware bring-up."
        ),
    }

    outfile = ROOT / "PROJECT_SUMMARY.json"
    outfile.write_text(json.dumps(project, indent=2, allow_nan=False))
    print()
    print(f"[OK] Wrote {outfile.relative_to(ROOT)}")
    print(f"     {len(outfile.read_bytes())} bytes")
    print(f"     SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")
    print()
    print("Coverage:")
    print(f"  Audit §4 priorities closed: 5/5")
    print(f"  Audit §2 extensions built: A, B, C, G")
    print(f"  Block summaries: {len(blocks)}")
    print(f"  Libraries: {len(libraries)}")
    print(f"  Open items: {len(open_items)}")


if __name__ == "__main__":
    main()
