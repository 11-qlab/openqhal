#!/usr/bin/env python3
"""
Block P2.3 Design A — Leakage-aware QEC, phenomenological model.

Code: [[9,1,3]] CSS on a 3x3 data grid.
  - 9 data qubits (0..8)
  - 4 X stabilizers (weight 4 each)
  - 4 Z stabilizers (weight 4 each)
  - Logical X_L = X on row 0 {0,1,2},  Logical Z_L = Z on col 0 {0,3,6}
  - Any single-qubit Pauli error is correctable (all 9 single-qubit
    syndromes are unique).  Distance 3.

Noise model per round (32 CNOTs):
  - Per gate, Pauli error with prob p_pauli
  - Per gate, ancilla leakage with prob p_leak
  - Ancilla misread: leaked ancilla → 50% syndrome flip
  - LRU: leaked ancilla detected with prob p_detect → no misread

Leakage propagation from P2.1's eta is NOT used in this round-based
model; η's contribution to QEC errors is a second-order effect
(target corruption ~η ≈ 0.004 per CNOT where control was leaked)
which is small compared to ancilla syndrome misread.  Design A
captures the dominant channel (misread); Design B (P2.2) captures η.

Output: logical error vs (p_pauli, p_leak, LRU on/off), plus a
comparison of "reduce p_leak 10x" vs "reduce p_pauli 10x" vs "add LRU".

Answers the audit's P2 question:
    Does optimising pulses for lower leakage improve logical error
    rates more than optimising for ordinary gate infidelity?
"""
from __future__ import annotations
import datetime, hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# [[9,1,3]] CSS layout (valid distance-3 code)
X_STABS = [(0,1,3,4), (1,2,4,5), (3,4,6,7), (4,5,7,8)]
Z_STABS = [(0,1,3,4), (1,2,4,5), (3,4,6,7), (4,5,7,8)]
NUM_DATA = 9
NUM_ANC = 8
NUM_GATES = 32   # 8 stabilizers × 4 data qubits each
N_ROUNDS = 1


def apply_pauli(a, b):
    if a == 'I': return b
    if b == 'I': return a
    if a == b: return 'I'
    return {('X','Y'):'Z', ('Y','Z'):'X', ('Z','X'):'Y',
            ('Y','X'):'Z', ('Z','Y'):'X', ('X','Z'):'Y'}[(a,b)]


def compute_syndrome(errors):
    x_syn = tuple(sum(1 for q in X_STABS[i] if errors[q] in ('Z','Y')) % 2
                  for i in range(4))
    z_syn = tuple(sum(1 for q in Z_STABS[i] if errors[q] in ('X','Y')) % 2
                  for i in range(4))
    return x_syn, z_syn


def _build_decoders():
    x_dec, z_dec = {}, {}
    for q in range(NUM_DATA):
        z_syn = tuple(sum(1 for qq in Z_STABS[i] if qq == q) % 2
                      for i in range(4))
        x_syn = tuple(sum(1 for qq in X_STABS[i] if qq == q) % 2
                      for i in range(4))
        if z_syn not in z_dec: z_dec[z_syn] = q
        if x_syn not in x_dec: x_dec[x_syn] = q
    return x_dec, z_dec


X_DEC, Z_DEC = _build_decoders()


def run_shot(p_pauli, p_leak, use_lru, p_detect, rng):
    errors = {q: 'I' for q in range(NUM_DATA)}
    anc_leaked = np.zeros(NUM_ANC, dtype=bool)

    # Noise injection — 32 gates
    for _ in range(NUM_GATES):
        if rng.random() < p_pauli:
            q = int(rng.integers(0, NUM_DATA))
            errors[q] = apply_pauli(errors[q], str(rng.choice(['X','Y','Z'])))
        if rng.random() < p_leak:
            a = int(rng.integers(0, NUM_ANC))
            anc_leaked[a] = True

    # True syndrome
    x_syn, z_syn = compute_syndrome(errors)
    x_meas, z_meas = list(x_syn), list(z_syn)

    # Misread vs LRU correction
    for a in range(NUM_ANC):
        if not anc_leaked[a]:
            continue
        if use_lru and rng.random() < p_detect:
            # Detected → syndrome bit recovered correctly
            continue
        # Misread: 50% flip
        if rng.random() < 0.5:
            if a < 4: x_meas[a] ^= 1
            else:     z_meas[a-4] ^= 1

    # Decode + correct
    x_t, z_t = tuple(x_meas), tuple(z_meas)
    if any(x_t) and x_t in X_DEC:
        q = X_DEC[x_t]
        errors[q] = apply_pauli(errors[q], 'Z')
    if any(z_t) and z_t in Z_DEC:
        q = Z_DEC[z_t]
        errors[q] = apply_pauli(errors[q], 'X')

    # Logical error: residual anticommutes with a logical?
    x_on_zL = sum(1 for q in (0,3,6) if errors[q] in ('X','Y')) % 2
    z_on_xL = sum(1 for q in (0,1,2) if errors[q] in ('Z','Y')) % 2
    return bool(x_on_zL or z_on_xL)


def rate(p_pauli, p_leak, use_lru, p_detect, n_shots, seed):
    rng = np.random.default_rng(seed)
    return sum(run_shot(p_pauli, p_leak, use_lru, p_detect, rng)
               for _ in range(n_shots)) / n_shots


def main():
    N_SHOTS = 4000
    P_DETECT = 0.95

    print("=" * 84)
    print("Block P2.3-A — Leakage-aware QEC (phenomenological [[9,1,3]])")
    print("=" * 84)
    print(f"  N_shots/point: {N_SHOTS}   p_detect: {P_DETECT}")
    print(f"  Gates/round:   {NUM_GATES}   Rounds: {N_ROUNDS}")
    print()

    # -------- Sweep 1: p_leak, LRU on/off (fixed p_pauli) --------------
    print("Sweep 1 — p_leak × LRU (p_pauli = 1e-3)")
    print(f"  {'p_leak':>10}  {'LRU off':>10}  {'LRU on':>10}  {'ratio':>7}")
    p_pauli_base = 1e-3
    p_leak_grid = [0.0, 1e-3, 3.78e-3, 1e-2, 3e-2]
    sweep1 = {}
    for i, pl in enumerate(p_leak_grid):
        r_off = rate(p_pauli_base, pl, False, P_DETECT, N_SHOTS, 100+i)
        r_on  = rate(p_pauli_base, pl, True,  P_DETECT, N_SHOTS, 200+i)
        ratio = r_off / max(r_on, 1/N_SHOTS)
        sweep1[pl] = {"no_lru": r_off, "with_lru": r_on}
        print(f"  {pl:>10.2e}  {r_off:>10.4f}  {r_on:>10.4f}  {ratio:>7.2f}x")
    print()

    # -------- Sweep 2: p_pauli × LRU (fixed p_leak) --------------------
    print("Sweep 2 — p_pauli × LRU (p_leak = 3.78e-3, from A6)")
    print(f"  {'p_pauli':>10}  {'LRU off':>10}  {'LRU on':>10}  {'ratio':>7}")
    p_leak_base = 3.78e-3
    p_pauli_grid = [0.0, 1e-3, 3e-3, 1e-2, 3e-2]
    sweep2 = {}
    for i, pp in enumerate(p_pauli_grid):
        r_off = rate(pp, p_leak_base, False, P_DETECT, N_SHOTS, 300+i)
        r_on  = rate(pp, p_leak_base, True,  P_DETECT, N_SHOTS, 400+i)
        ratio = r_off / max(r_on, 1/N_SHOTS)
        sweep2[pp] = {"no_lru": r_off, "with_lru": r_on}
        print(f"  {pp:>10.2e}  {r_off:>10.4f}  {r_on:>10.4f}  {ratio:>7.2f}x")
    print()

    # -------- Audit question: which lever matters more ----------------
    print("=" * 84)
    print("Audit P2 — which lever matters more?")
    print("=" * 84)
    rng_seeds = {"base": 500, "pauli_10x": 501, "leak_10x": 502, "lru": 503}
    r_base     = rate(1e-3, 3.78e-3, False, P_DETECT, N_SHOTS, rng_seeds["base"])
    r_pauli10  = rate(1e-4, 3.78e-3, False, P_DETECT, N_SHOTS, rng_seeds["pauli_10x"])
    r_leak10   = rate(1e-3, 3.78e-4, False, P_DETECT, N_SHOTS, rng_seeds["leak_10x"])
    r_with_lru = rate(1e-3, 3.78e-3, True,  P_DETECT, N_SHOTS, rng_seeds["lru"])

    print(f"  Baseline (p_pauli=1e-3, p_leak=3.78e-3, no LRU): {r_base:.4f}")
    print(f"  Reduce p_pauli 10×:                                {r_pauli10:.4f}"
          f"  (Δ = {r_base - r_pauli10:+.4f})")
    print(f"  Reduce p_leak  10×:                                {r_leak10:.4f}"
          f"  (Δ = {r_base - r_leak10:+.4f})")
    print(f"  Enable LRU (p_detect={P_DETECT}):                  {r_with_lru:.4f}"
          f"  (Δ = {r_base - r_with_lru:+.4f})")
    print()
    lever_pauli = r_base - r_pauli10
    lever_leak  = r_base - r_leak10
    lever_lru   = r_base - r_with_lru

    # Shot-noise floor on a rate difference at the baseline
    sigma = float(np.sqrt(r_base * (1.0 - r_base) / N_SHOTS))
    noise_floor = 2.0 * sigma
    pauli_measurable = abs(lever_pauli) > noise_floor
    leak_measurable = abs(lever_leak) > noise_floor
    lru_measurable = abs(lever_lru) > noise_floor

    print(f"  Shot-noise floor (±2σ):                            {noise_floor:.4f}")
    print(f"  Pauli lever measurable:                            {pauli_measurable}")
    print(f"  Leak lever measurable:                             {leak_measurable}")
    print(f"  LRU lever measurable:                              {lru_measurable}")
    print()

    if not pauli_measurable and leak_measurable:
        verdict = "leakage dominates (Pauli lever within shot noise)"
        ratio_str = "not measurable (Pauli lever < 2σ)"
    elif not pauli_measurable and not leak_measurable:
        verdict = "neither lever measurable at this shot count"
        ratio_str = "n/a"
    elif pauli_measurable and not leak_measurable:
        verdict = "Pauli noise dominates (leak lever within shot noise)"
        ratio_str = "not measurable (leak lever < 2σ)"
    else:
        ratio = abs(lever_leak) / abs(lever_pauli)
        verdict = ("leakage dominates" if abs(lever_leak) > abs(lever_pauli)
                    else "Pauli noise dominates")
        ratio_str = f"{ratio:.2f}×"

    print(f"  Verdict: {verdict}")
    print(f"    lever(leak) / lever(pauli) = {ratio_str}")

    # Secondary finding: LRU effectiveness collapses at high Pauli noise
    print()
    print("=" * 84)
    print("Secondary finding — LRU effectiveness collapse at high Pauli noise")
    print("=" * 84)
    print(f"  {'p_pauli':>10}  {'LRU off':>10}  {'LRU on':>10}  "
          f"{'reduction':>10}  {'regime':>14}")
    for pp in sorted(sweep2):
        r_off = sweep2[pp]["no_lru"]
        r_on = sweep2[pp]["with_lru"]
        ratio = r_off / max(r_on, 1/N_SHOTS)
        if ratio > 10:
            regime = "LRU-effective"
        elif ratio > 2:
            regime = "partial"
        else:
            regime = "Pauli-limited"
        print(f"  {pp:>10.2e}  {r_off:>10.4f}  {r_on:>10.4f}  "
              f"{ratio:>10.2f}x  {regime:>14}")
    print()
    print("  Interpretation: LRU fixes ancilla-misread (leakage channel)")
    print("  but cannot correct Pauli errors.  Above p_pauli ≈ 1e-2,")
    print("  Pauli-driven decoder failure sets a floor that LRU cannot")
    print("  lower.  Investment priority should account for this: in")
    print("  regimes where p_pauli is high enough, reducing p_pauli is")
    print("  the only lever that matters.")
    print()

    # -------- Artifact -------------------------------------------------
    out_dir = ROOT / "experiments" / "leakage_qec" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"p2_qec_leakage_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"
    artifact = {
        "experiment": "p2_qec_with_leakage",
        "block": "P2.3-A",
        "code": "[[9,1,3]]_css_phenomenological",
        "config": {"n_shots": N_SHOTS, "n_gates_per_round": NUM_GATES,
                    "n_rounds": N_ROUNDS, "p_detect": P_DETECT,
                    "X_STABS": [list(s) for s in X_STABS],
                    "Z_STABS": [list(s) for s in Z_STABS]},
        "sweep_p_leak": {str(k): v for k, v in sweep1.items()},
        "sweep_p_pauli": {str(k): v for k, v in sweep2.items()},
        "lever_comparison": {
            "baseline": r_base,
            "reduce_pauli_10x": r_pauli10,
            "reduce_leak_10x": r_leak10,
            "add_lru": r_with_lru,
            "lever_leak": lever_leak,
            "lever_pauli": lever_pauli,
            "lever_lru": lever_lru,
            "verdict": verdict,
        },
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print(f"[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
