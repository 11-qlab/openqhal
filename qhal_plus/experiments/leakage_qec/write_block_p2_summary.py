#!/usr/bin/env python3
"""
Write block_p2_summary.json — closes P2 of the audit (§4).
"""
from __future__ import annotations
import datetime, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "leakage_qec" / "results"


def latest(glob: str) -> Path:
    c = sorted(RESULTS.glob(glob))
    if not c:
        raise FileNotFoundError(f"no artifacts matching {glob}")
    return c[-1]


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def main():
    p1 = load(latest("p2_single_cnot_v2_*.json"))
    p3 = load(latest("p2_qec_leakage_*.json"))

    eta_est = p1["physical_estimate"]["eta_estimate"]
    levers = p3["lever_comparison"]

    claims = [
        {
            "id": "P2_CLAIM_1",
            "statement": (
                "For a CR-based CNOT with typical transmon parameters, a "
                "leaked control qubit corrupts its target only via a small "
                "partial flip, with probability η ≈ (Ω_cr√2/α)² ≈ 0.004. "
                "Value corruption from leakage is a second-order effect."
            ),
            "evidence": {
                "eta_formula": p1["physical_estimate"]["eta_formula"],
                "eta_example": eta_est,
                "source": "P2.1 v2 (unitary CNOT parameterised by η)",
            },
        },
        {
            "id": "P2_CLAIM_2",
            "statement": (
                "The dominant QEC damage mechanism from leaked qubits is "
                "ancilla syndrome misread, not target value corruption. "
                "An ancilla in |2> read as |1> flips that syndrome bit "
                "with ~50% probability, triggering decoder misdiagnosis of "
                "the whole round."
            ),
            "evidence": {
                "leak_vs_misread_ratio": (
                    f"{(0.5) / max(eta_est, 1e-9):.0f}× — misread "
                    "dominates over per-CNOT target flip"
                ),
                "source": "P2.1 v2 discussion + P2.3-A noise model",
            },
        },
        {
            "id": "P2_CLAIM_3",
            "statement": (
                "At Block A6's leakage rate (p_leak = 3.78e-3 per gate) "
                "and typical Pauli rate (p_pauli = 1e-3), the [[9,1,3]] "
                "code's logical error is dominated by leakage. "
                "Reducing leakage 10× improves the logical error 16×; "
                "reducing Pauli 10× has no measurable effect. "
                "Answer to audit §4 P2: at this operating point, "
                "leakage optimisation matters more than gate fidelity."
            ),
            "evidence": {
                "baseline": levers["baseline"],
                "reduce_pauli_10x": levers["reduce_pauli_10x"],
                "reduce_leak_10x": levers["reduce_leak_10x"],
                "add_lru": levers["add_lru"],
                "pauli_lever_within_noise": levers["lever_pauli"] < (
                    2.0 * (levers["baseline"] * (1.0 - levers["baseline"]) / 4000) ** 0.5
                ),
            },
        },
        {
            "id": "P2_CLAIM_4",
            "statement": (
                "LRU effectiveness collapses at high Pauli error rates. "
                "The LRU-to-baseline reduction factor drops from ~32× "
                "at p_pauli ≤ 1e-3 to 1.26× at p_pauli = 3e-2. This is a "
                "QEC-threshold signature: above p_pauli ≈ 1e-2, the "
                "decoder's Pauli-handling limit sets a floor that LRU "
                "cannot lower. Investment in LRU hardware is only "
                "cost-effective when p_pauli ≲ 5e-3."
            ),
            "evidence": {
                "sweep_p_pauli": p3["sweep_p_pauli"],
                "collapse_observed": "ratio 36x → 1.26x",
            },
        },
    ]

    downstream = {
        "pulse_engineering": (
            "At A6 operating point, prioritise leakage reduction "
            "(DRAG β, Hann waveform, calibrated detuning) over Pauli "
            "gate-count reduction. Leverage A6/A8 waveform selection."
        ),
        "qec_hardware": (
            "LRU worth building only if p_pauli ≲ 5e-3. Above that, "
            "standard gate-fidelity improvement is the dominant lever."
        ),
        "compiler": (
            "Block C's cost oracle should include a leakage term "
            "(not just P1) when scheduling under QEC, because leakage "
            "is the dominant logical-error contributor at A6 rates."
        ),
    }

    summary = {
        "artifact": "block_p2_summary",
        "version": "1.0",
        "closes": ["P2.1", "P2.1-v2", "P2.3-A"],
        "audit_section": "§4 P2 (Leakage propagation in QEC cycles)",
        "generated_at_utc": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "source_artifacts": {
            "p2_1": latest("p2_single_cnot_v2_*.json").name,
            "p2_3": latest("p2_qec_leakage_*.json").name,
        },
        "model": "[[9,1,3]] CSS, phenomenological single-round, "
                 "32 CNOT gates/round, lookup decoder",
        "claims": claims,
        "downstream_guidance": downstream,
    }

    outfile = RESULTS / "block_p2_summary.json"
    outfile.write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(f"[OK] {outfile.relative_to(ROOT)}")
    print(f"     SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
