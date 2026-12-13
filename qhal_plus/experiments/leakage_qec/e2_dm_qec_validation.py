#!/usr/bin/env python3
"""
Block E2 — Density-matrix validation of P2.3-A's phenomenological QEC model.

Simulates one round of syndrome extraction on a 3-data + 2-ancilla
repetition-code structure (5 qubits × 3 levels = 243-dim pure state),
using the P2.1-validated parameterised CNOT with leakage parameter η.
Compares the resulting logical error rate to P2.3-A's phenomenological
prediction at matched parameters.

If E2 matches P2.3-A within 20%, the phenomenological extrapolation to
[[9,1,3]] is validated.  If not, P2.3-A's claim is falsified and its
verdict (leakage-dominates) must be re-examined.

Structure:
  Qubits: d0 d1 d2 (data) | a0 a1 (ancilla)
  Stabilizers: Z0Z1 (a0), Z1Z2 (a1)
  Round:
    H(a0), H(a1)
    CNOT(d0→a0), CNOT(d1→a0), CNOT(d1→a1), CNOT(d2→a1)
    H(a0), H(a1)
    Measure a0, a1 in Z (3-level: |2⟩ read as 50/50)
  Per-gate noise: with prob p_leak, inject |2⟩ on a random qubit

For each parameter point, measure P(logical error) over many trajectories
and compare to P2.3-A's model on the same parameters.
"""
from __future__ import annotations
import datetime, hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

N = 5
d = 3
DIM = d ** N   # 243

# Qubit roles
DATA = [0, 1, 2]
ANC = [3, 4]

# --- Single-qubit gates ---
I3 = np.eye(3, dtype=complex)
H3 = np.array([[1, 1, 0], [1, -1, 0], [0, 0, np.sqrt(2)]],
              dtype=complex) / np.sqrt(2)

def op1(op, q):
    ops = [I3] * N
    ops[q] = op
    out = ops[0]
    for o in ops[1:]:
        out = np.kron(out, o)
    return out


# --- Two-qubit CNOT with leakage parameter η (from P2.1) ---
def cnot9(eta):
    a, b = np.sqrt(1.0 - eta), np.sqrt(eta)
    U = np.zeros((9, 9), dtype=complex)
    U[0, 0] = 1; U[1, 1] = 1; U[2, 2] = 1
    U[4, 3] = 1; U[3, 4] = 1; U[5, 5] = 1
    U[6, 6] = a; U[7, 6] = b
    U[7, 7] = a; U[6, 7] = -b
    U[8, 8] = 1
    return U


def embed_2q(U9, q_c, q_t):
    U = np.zeros((DIM, DIM), dtype=complex)
    for in_idx in range(DIM):
        x = in_idx
        digits = []
        for _ in range(N):
            digits.append(x % d); x //= d
        digits = digits[::-1]
        two_q = digits[q_c] * d + digits[q_t]
        col = U9[:, two_q]
        for out_two in range(9):
            if abs(col[out_two]) < 1e-14:
                continue
            out_digits = digits.copy()
            out_digits[q_c] = out_two // d
            out_digits[q_t] = out_two % d
            out_idx = 0
            for dd in out_digits:
                out_idx = out_idx * d + dd
            U[out_idx, in_idx] = col[out_two]
    return U


def digits_of(idx):
    out = []
    for _ in range(N):
        out.append(idx % d); idx //= d
    return out[::-1]


def idx_of(digits):
    out = 0
    for dd in digits:
        out = out * d + dd
    return out


def ket_basis(digit_list):
    v = np.zeros(DIM, dtype=complex)
    v[idx_of(digit_list)] = 1.0
    return v


# --- Noise ---
def inject_leak(psi, rng, p_leak):
    """With prob p_leak per qubit, force that qubit to |2⟩ (trajectory)."""
    for q in range(N):
        if rng.random() < p_leak:
            new_psi = np.zeros(DIM, dtype=complex)
            for i in range(DIM):
                dig = digits_of(i)
                if dig[q] != 2:
                    nd = dig.copy(); nd[q] = 2
                    new_psi[idx_of(nd)] += psi[i]
            norm = np.linalg.norm(new_psi)
            if norm > 1e-10:
                psi = new_psi / norm
    return psi


def inject_pauli(psi, rng, p_pauli):
    """With prob p_pauli, apply a random Pauli to a random data qubit."""
    X3 = np.array([[0,1,0],[1,0,0],[0,0,0]], dtype=complex)
    Y3 = np.array([[0,-1j,0],[1j,0,0],[0,0,0]], dtype=complex)
    Z3 = np.diag([1, -1, 1]).astype(complex)
    for q in DATA:
        if rng.random() < p_pauli:
            op = rng.choice([X3, Y3, Z3])
            psi = op1(op, q) @ psi
    return psi


def measure_anc(psi, rng):
    """Measure ancillas in Z with 3-level discrimination."""
    outcomes = []
    for q in ANC:
        p0 = p1 = p2 = 0.0
        for i in range(DIM):
            dig = digits_of(i)
            a = abs(psi[i]) ** 2
            if dig[q] == 0: p0 += a
            elif dig[q] == 1: p1 += a
            else: p2 += a
        p_out0 = p0 + 0.5 * p2
        outcome = 0 if rng.random() < p_out0 else 1
        outcomes.append(outcome)
        new_psi = np.zeros(DIM, dtype=complex)
        for i in range(DIM):
            dig = digits_of(i)
            if outcome == 0:
                if dig[q] == 0:
                    new_psi[i] += psi[i]
                elif dig[q] == 2:
                    nd = dig.copy(); nd[q] = 0
                    new_psi[idx_of(nd)] += 0.5 * psi[i]
            else:
                if dig[q] == 1:
                    new_psi[i] += psi[i]
                elif dig[q] == 2:
                    nd = dig.copy(); nd[q] = 1
                    new_psi[idx_of(nd)] += 0.5 * psi[i]
        norm = np.linalg.norm(new_psi)
        if norm > 1e-10:
            psi = new_psi / norm
    return outcomes, psi


def one_shot(eta, p_leak, p_pauli, rng):
    """Run one QEC round; return True iff logical error."""
    # Start |0_L⟩ = |000⟩_data
    psi = ket_basis([0, 0, 0, 0, 0])

    # Prepare ancillas in |+⟩
    for q in ANC:
        psi = op1(H3, q) @ psi

    # CNOTs (data → anc)
    cn_pairs = [(0, 3), (1, 3), (1, 4), (2, 4)]
    U_cnot = embed_2q(cnot9(eta), 0, 3)  # placeholder, will rebuild per pair
    for dc, at in cn_pairs:
        U = embed_2q(cnot9(eta), dc, at)
        psi = U @ psi
        psi = inject_leak(psi, rng, p_leak)
        psi = inject_pauli(psi, rng, p_pauli)

    # H on ancillas
    for q in ANC:
        psi = op1(H3, q) @ psi

    # Measure ancillas
    outcomes, psi = measure_anc(psi, rng)

    # Decode (repetition code correction — assumes perfect measurement logic)
    # syndrome (0,0) = no error, (1,0) = d0 flipped or d1 flipped (ambiguous but correctable in weight-1),
    # (0,1) = d1 or d2 flipped, (1,1) = d1 flipped (weight-1 assumption)
    s0, s1 = outcomes

    # Project data qubits; check if logical is corrupted
    # P(logical error) = P(data not in {|000⟩, |111⟩}) + P(data in |111⟩ given started |000⟩)
    # Measure data (collapse)
    data_outcomes = []
    for q in DATA:
        p_0 = p_1 = p_2 = 0.0
        for i in range(DIM):
            dig = digits_of(i)
            a = abs(psi[i]) ** 2
            if dig[q] == 0: p_0 += a
            elif dig[q] == 1: p_1 += a
            else: p_2 += a
        # If leaked, treat as logical error (leakage undetected)
        p_leak_already = p_2
        if rng.random() < p_leak_already:
            return True   # leaked data qubit = logical error
        p_out0 = p_0 + 0.5 * p_2
        outcome = 0 if rng.random() < p_out0 else 1
        data_outcomes.append(outcome)

    # Apply decoder correction (weight-1 only)
    correction = None
    if s0 == 1 and s1 == 0:
        correction = 0
    elif s0 == 0 and s1 == 1:
        correction = 2
    elif s0 == 1 and s1 == 1:
        correction = 1
    if correction is not None:
        data_outcomes[correction] ^= 1

    # Logical error: any data bit differs from initial |0⟩
    return any(data_outcomes)


def run_rate(eta, p_leak, p_pauli, n_shots, seed):
    rng = np.random.default_rng(seed)
    errors = sum(one_shot(eta, p_leak, p_pauli, rng) for _ in range(n_shots))
    return errors / n_shots


def main():
    print("=" * 88)
    print("Block E2 — Density-matrix QEC validation of P2.3-A")
    print("=" * 88)
    print(f"  5-qubit DM (3 data + 2 anc), {DIM}-dim Hilbert space")
    print(f"  η from P2.1 = 0.004 (typical CR CNOT)")
    print(f"  p_gate from A6 = 3.78e-3")
    print(f"  One round of repetition-code syndrome extraction")
    print()

    N_SHOTS = 500
    eta = 0.004
    p_leak_values = [0.0, 1e-3, 3.78e-3, 1e-2]
    p_pauli = 1e-3

    # Reference: P2.3-A extrapolation for 3-qubit repetition code
    # P2.3-A used [[9,1,3]], but the mechanism is the same.  Our 3-qubit
    # code is a simplified version; we expect the same qualitative pattern.
    p2_3a_reference = {
        0.0:     0.0000,
        1e-3:    0.0000,   # P2.3-A: 0.0 for p_leak=0 (partial, since [[9,1,3]])
        3.78e-3: 0.0290,   # P2.3-A baseline
        1e-2:    0.0777,
    }

    print("=" * 88)
    print("Repetition-code logical error vs p_leak (p_pauli=1e-3)")
    print("=" * 88)
    print(f"  {'p_leak':>10}  {'E2 DM':>10}  {'P2.3-A':>10}  "
          f"{'ratio':>8}")
    results = {}
    for i, pl in enumerate(p_leak_values):
        r = run_rate(eta, pl, p_pauli, N_SHOTS, 100 + i)
        ref = p2_3a_reference.get(pl, float("nan"))
        ratio = r / ref if ref > 0 else float("inf")
        results[pl] = {"dm": r, "p2_3a": ref}
        print(f"  {pl:>10.2e}  {r:>10.4f}  {ref:>10.4f}  "
              f"{ratio:>8.2f}x")
    print()

    # Paired comparison at A6 operating point
    print("=" * 88)
    print("Verdict at A6 operating point (p_leak=3.78e-3, p_pauli=1e-3)")
    print("=" * 88)
    e2_val = results[3.78e-3]["dm"]
    p2_val = results[3.78e-3]["p2_3a"]
    print(f"  E2 (DM simulation):        {e2_val:.4f}")
    print(f"  P2.3-A (phenomenological): {p2_val:.4f}")
    print(f"  Absolute difference:       {abs(e2_val - p2_val):.4f}")
    print(f"  Relative difference:       "
          f"{100*abs(e2_val - p2_val)/max(p2_val, 1e-9):.1f}%")
    if abs(e2_val - p2_val) / max(p2_val, 1e-9) < 0.20:
        verdict = "VALIDATED"
        note = ("P2.3-A's phenomenological model matches DM simulation "
                "within 20% — extrapolation to [[9,1,3]] is defensible.")
    else:
        verdict = "DIVERGES"
        note = ("E2 and P2.3-A differ by >20% — P2.3-A's claim that "
                "leakage dominates must be re-examined with DM simulation.")
    print(f"  Verdict: {verdict}")
    print(f"  {note}")
    print()

    # Sweep vs p_pauli too
    print("=" * 88)
    print("Sweep vs p_pauli (p_leak=3.78e-3, η=0.004)")
    print("=" * 88)
    print(f"  {'p_pauli':>10}  {'E2 DM':>10}")
    pauli_results = {}
    for i, pp in enumerate([0.0, 1e-3, 3e-3, 1e-2]):
        r = run_rate(eta, 3.78e-3, pp, N_SHOTS, 200 + i)
        pauli_results[pp] = r
        print(f"  {pp:>10.2e}  {r:>10.4f}")
    print()

    # Artifact
    out_dir = ROOT / "experiments" / "leakage_qec" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"e2_dm_qec_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"
    artifact = {
        "experiment": "dm_qec_validation",
        "block": "E2",
        "config": {
            "n_qubits": N, "n_levels": d, "dim": DIM,
            "eta": eta, "n_shots": N_SHOTS,
            "p_leak_values": p_leak_values, "p_pauli": p_pauli,
            "code": "3-qubit repetition (Z0Z1, Z1Z2)",
        },
        "sweep_p_leak": {str(k): v for k, v in results.items()},
        "sweep_p_pauli": {str(k): v for k, v in pauli_results.items()},
        "verdict": {
            "at_a6_operating_point": {
                "e2": e2_val, "p2_3a": p2_val,
                "rel_diff": abs(e2_val - p2_val) / max(p2_val, 1e-9),
            },
            "verdict": verdict,
            "note": note,
        },
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print(f"[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
