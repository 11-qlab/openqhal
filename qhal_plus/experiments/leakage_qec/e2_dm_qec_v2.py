#!/usr/bin/env python3
"""
Block E2 rebuild — density-matrix QEC validation with corrected physics.

Fixes three issues from the withdrawn v1:

  1. Measurement Kraus completeness.  v1 used
         M_0 = |0⟩⟨0| + 0.5|0⟩⟨2|,  M_1 = |1⟩⟨1| + 0.5|1⟩⟨2|
     which does not satisfy M_0†M_0 + M_1†M_1 = I_3.
     The corrected Kraus for a Z-basis readout with 50/50 |2⟩ coin-flip:
         M_0 = diag(1, 0, 1/√2)
         M_1 = diag(0, 1, 1/√2)
     Verified complete: M_0†M_0 + M_1†M_1 = I_3 exactly.

  2. Physical leakage channel.  v1 used stochastic |2⟩-projection on all
     non-|2⟩ population.  Corrected: Lindblad evolution during T_gate
     with L = √(p_leak/T_gate) |2⟩⟨1| per qubit.  Only |1⟩ population
     leaks (physical one-quantum process); |0⟩ stays |0⟩.

  3. Exact DM computation.  v1 sampled 250 shots per grid point.  Now:
     full density-matrix evolution, and the measurement outcome
     probabilities are computed exactly from Kraus operators — the
     returned P(logical error) is deterministic, no shot noise.

Model:
  - 5 qubits (3 data + 2 ancilla), 3 levels each, 243-dim Hilbert space
  - 4 CNOTs with η-leakage (from P2.1's cnot9(η), η = 0.004)
  - Lindblad leakage during each gate at rate p_leak / T_gate, all 5 qubits
  - Pauli noise on data qubits (depolarizing channel, rate p_pauli)
  - Hadamard on ancilla before and after CNOTs
  - Ancilla measurement via the corrected Kraus
  - Repetition-code decoder: syndrome → X correction on data
  - Logical error = P(data not in |000⟩ after decoding)

Reported sweeps:
  Sweep 1 (p_leak × logical error)  at fixed p_pauli = 1e-3
  Sweep 2 (p_pauli × logical error) at fixed p_leak = 3.78e-3
  Includes p_leak = 0 baseline (intrinsic η-leakage only).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


# =========================================================================
# Constants — 5 qubits, 3 levels, 243-dim
# =========================================================================

N = 5
LEVELS = 3
DIM = LEVELS ** N

DATA = [0, 1, 2]
ANC = [3, 4]

# =========================================================================
# Single-qubit operators
# =========================================================================

X_2 = np.array([[0, 1], [1, 0]], dtype=complex)
Z_2 = np.array([[1, 0], [0, -1]], dtype=complex)
Y_2 = 1j * X_2 @ Z_2  # [[0, -i], [i, 0]]

# Lift 2-level Pauli to 3-level: top-left 2x2 block = Pauli, (2,2) = 1
def _lift(op_2x2: np.ndarray) -> np.ndarray:
    out = np.zeros((3, 3), dtype=complex)
    out[:2, :2] = op_2x2
    out[2, 2] = 1.0
    return out

X_3 = _lift(X_2)
Z_3 = _lift(Z_2)
Y_3 = _lift(Y_2)

# Hadamard on computational subspace, |2⟩ eigenstate of H_3
H_3 = np.array([[1, 1, 0], [1, -1, 0], [0, 0, np.sqrt(2)]],
               dtype=complex) / np.sqrt(2)

# Leakage jump operator L = |2⟩⟨1| (single-qubit)
L_leak_3 = np.zeros((3, 3), dtype=complex)
L_leak_3[2, 1] = 1.0

# Corrected Kraus operators — satisfy completeness
# M_0 = diag(1, 0, 1/√2),  M_1 = diag(0, 1, 1/√2)
M_0_3 = np.diag([1.0, 0.0, 1.0 / np.sqrt(2.0)]).astype(complex)
M_1_3 = np.diag([0.0, 1.0, 1.0 / np.sqrt(2.0)]).astype(complex)
_KRAUS_CHECK = M_0_3.conj().T @ M_0_3 + M_1_3.conj().T @ M_1_3
assert np.allclose(_KRAUS_CHECK, np.eye(3)), \
    f"Kraus not complete: {np.linalg.norm(_KRAUS_CHECK - np.eye(3))}"


# =========================================================================
# Multi-qubit operator embedding
# =========================================================================

def embed_1q(op: np.ndarray, q: int) -> np.ndarray:
    """Embed a 3x3 operator on qubit q into 243-dim space."""
    ops = [np.eye(3, dtype=complex)] * N
    ops[q] = op
    out = ops[0]
    for o in ops[1:]:
        out = np.kron(out, o)
    return out


def cnot9(eta: float) -> np.ndarray:
    """CNOT with eta-leakage (parameterised from P2.1).

    control 0: identity
    control 1: flip target (|0⟩↔|1⟩)
    control 2: partial flip with amplitude √eta (leaked control partial swap)
    """
    a = np.sqrt(1.0 - eta)
    b = np.sqrt(eta)
    U = np.zeros((9, 9), dtype=complex)
    U[0, 0] = 1; U[1, 1] = 1; U[2, 2] = 1          # control 0 → identity
    U[4, 3] = 1; U[3, 4] = 1; U[5, 5] = 1          # control 1 → flip
    U[6, 6] = a; U[7, 6] = b                       # |20⟩ → a|20⟩ + b|21⟩
    U[7, 7] = a; U[6, 7] = -b                      # |21⟩ → -b|20⟩ + a|21⟩
    U[8, 8] = 1
    return U


def embed_2q(U9: np.ndarray, q_c: int, q_t: int) -> np.ndarray:
    """Embed a 9x9 two-qubit operator on (q_c, q_t) in 243-dim space."""
    U = np.zeros((DIM, DIM), dtype=complex)
    for in_idx in range(DIM):
        x = in_idx
        digits = []
        for _ in range(N):
            digits.append(x % LEVELS)
            x //= LEVELS
        digits = digits[::-1]
        two_q_in = digits[q_c] * LEVELS + digits[q_t]
        col = U9[:, two_q_in]
        for out_two in range(9):
            if abs(col[out_two]) < 1e-14:
                continue
            out_digits = digits.copy()
            out_digits[q_c] = out_two // LEVELS
            out_digits[q_t] = out_two % LEVELS
            out_idx = 0
            for dd in out_digits:
                out_idx = out_idx * LEVELS + dd
            U[out_idx, in_idx] = col[out_two]
    return U


# =========================================================================
# Lindblad evolution (RK4)
# =========================================================================

def lindblad_rhs(rho: np.ndarray, L_ops: list) -> np.ndarray:
    """d rho / dt for Lindblad: Σ (L rho L† − ½ {L†L, rho})."""
    drho = np.zeros_like(rho)
    for L in L_ops:
        LdL = L.conj().T @ L
        drho += L @ rho @ L.conj().T - 0.5 * (LdL @ rho + rho @ LdL)
    return drho


def evolve_leakage_rk4(rho: np.ndarray, p_leak: float, T_gate: float,
                        n_steps: int = 5) -> np.ndarray:
    """Evolve rho under leakage Lindblad for T_gate duration."""
    if p_leak <= 0:
        return rho
    gamma = p_leak / T_gate
    L_ops = [np.sqrt(gamma) * embed_1q(L_leak_3, q) for q in range(N)]
    dt = T_gate / n_steps
    for _ in range(n_steps):
        k1 = lindblad_rhs(rho, L_ops)
        k2 = lindblad_rhs(rho + 0.5 * dt * k1, L_ops)
        k3 = lindblad_rhs(rho + 0.5 * dt * k2, L_ops)
        k4 = lindblad_rhs(rho + dt * k3, L_ops)
        rho = rho + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return rho


# =========================================================================
# Pauli depolarizing channel on one qubit
# =========================================================================

def apply_pauli_channel(rho: np.ndarray, q: int, p: float) -> np.ndarray:
    """rho → (1−p) rho + (p/3) (X ρ X + Y ρ Y + Z ρ Z) on qubit q."""
    if p <= 0:
        return rho
    Xq = embed_1q(X_3, q)
    Yq = embed_1q(Y_3, q)
    Zq = embed_1q(Z_3, q)
    return ((1.0 - p) * rho
            + (p / 3.0) * (Xq @ rho @ Xq + Yq @ rho @ Yq + Zq @ rho @ Zq))


# =========================================================================
# Measurement and decoder
# =========================================================================

def measure_ancillas(rho: np.ndarray) -> list:
    """Apply Kraus M_a to each ancilla.  Return list of
    (outcome_tuple, probability, normalized_post_state)."""
    outcomes = []
    for a0 in (0, 1):
        for a1 in (0, 1):
            M_a0 = embed_1q([M_0_3, M_1_3][a0], ANC[0])
            M_a1 = embed_1q([M_0_3, M_1_3][a1], ANC[1])
            M = M_a0 @ M_a1
            rho_post = M @ rho @ M.conj().T
            p = float(np.real(np.trace(rho_post)))
            if p < 1e-12:
                outcomes.append(((a0, a1), 0.0, None))
            else:
                outcomes.append(((a0, a1), p, rho_post / p))
    return outcomes


def decode(a0: int, a1: int):
    """Repetition-code decoder: syndrome → X correction on data qubit."""
    # Syndrome (a0, a1) is parity of Z-measurements on |data0,data1⟩ and |data1,data2⟩
    if a0 == 1 and a1 == 0:
        return 0    # X on data 0
    if a0 == 0 and a1 == 1:
        return 2    # X on data 2
    if a0 == 1 and a1 == 1:
        return 1    # X on data 1
    return None     # no error


def project_data_000(rho: np.ndarray) -> float:
    """Probability that data qubits are in |000⟩ (any ancilla state).

    Basis ordering: index = q0·3^4 + q1·3^3 + q2·3^2 + q3·3 + q4.
    data = |000⟩ ⟹ q0=q1=q2=0 ⟹ index = q3·3 + q4 ∈ [0, 8].
    """
    diag = np.real(np.diag(rho))
    return float(diag[:9].sum())


# =========================================================================
# One QEC round
# =========================================================================

def round_dm(eta: float, p_leak: float, p_pauli: float,
              T_gate: float = 6.0, n_lindblad_steps: int = 5) -> dict:
    """One syndrome-extraction round.  Returns P(logical error) and
    supporting diagnostics."""

    # --- Initial state: |000⟩_data ⊗ |00⟩_anc ---
    rho = np.zeros((DIM, DIM), dtype=complex)
    rho[0, 0] = 1.0

    # --- Hadamard on ancilla ---
    H_anc = embed_1q(H_3, ANC[0]) @ embed_1q(H_3, ANC[1])
    rho = H_anc @ rho @ H_anc.conj().T

    # --- 4 CNOTs, each preceded by Lindblad leakage ---
    cn_pairs = [(0, 3), (1, 3), (1, 4), (2, 4)]
    for dc, at in cn_pairs:
        rho = evolve_leakage_rk4(rho, p_leak, T_gate, n_lindblad_steps)
        U = embed_2q(cnot9(eta), dc, at)
        rho = U @ rho @ U.conj().T
        for q in DATA:
            rho = apply_pauli_channel(rho, q, p_pauli)

    # --- Hadamard on ancilla ---
    rho = H_anc @ rho @ H_anc.conj().T

    # --- Measure ancilla, decode, project data ---
    outcomes = measure_ancillas(rho)
    total_error = 0.0
    per_syndrome = {}

    for (a0, a1), p_outcome, rho_post in outcomes:
        if p_outcome < 1e-12:
            per_syndrome[(a0, a1)] = {"prob": p_outcome,
                                        "p_no_error": 0.0}
            continue
        # Apply decoder correction
        correction = decode(a0, a1)
        if correction is not None:
            Xq = embed_1q(X_3, correction)
            rho_post = Xq @ rho_post @ Xq.conj().T
        # Probability data is in |000⟩
        p_no_error = project_data_000(rho_post)
        p_error = 1.0 - p_no_error
        total_error += p_outcome * p_error
        per_syndrome[(a0, a1)] = {
            "prob": p_outcome,
            "p_no_error": p_no_error,
            "p_error_given_outcome": p_error,
        }

    # Trace preservation check
    trace = float(np.real(np.trace(rho)))
    return {
        "P_logical_error": total_error,
        "trace_of_rho": trace,
        "per_syndrome": {f"{k[0]}{k[1]}": v for k, v in per_syndrome.items()},
    }


# =========================================================================
# Main — sweep and compare to withdrawn v1
# =========================================================================

def main():
    print("=" * 88)
    print("Block E2 v2 — density-matrix QEC validation (corrected)")
    print("=" * 88)
    print(f"  5 qubits (3 data + 2 ancilla), 3 levels each, {DIM}-dim")
    print(f"  Corrected Kraus: M_0 = diag(1, 0, 1/√2), M_1 = diag(0, 1, 1/√2)")
    print(f"  Corrected leakage: Lindblad L = √(p_leak/T) |2⟩⟨1|")
    print(f"  η = 0.004 (from P2.1)")
    print(f"  DM approach: measurement probabilities exact, no shot noise")
    print()

    # Small pilot sweep first — 4 p_leak points at p_pauli = 1e-3
    P_LEAK_SWEEP = [0.0, 1e-3, 3.78e-3, 1e-2]
    P_PAULI_FIXED = 1e-3
    ETA = 0.004
    T_GATE = 6.0

    print("=" * 88)
    print(f"Sweep 1 — p_leak variation  (p_pauli = {P_PAULI_FIXED}, "
          f"η = {ETA}, T_gate = {T_GATE} ns)")
    print("=" * 88)
    print(f"  {'p_leak':>10}  {'P_logical':>12}  "
          f"{'P_no_err':>10}  {'trace':>10}  {'time(s)':>9}")

    import time
    sweep1 = {}
    for pl in P_LEAK_SWEEP:
        t0 = time.time()
        result = round_dm(ETA, pl, P_PAULI_FIXED, T_GATE)
        elapsed = time.time() - t0
        sweep1[pl] = result
        print(f"  {pl:>10.2e}  {result['P_logical_error']:>12.6f}  "
              f"{1.0 - result['P_logical_error']:>10.6f}  "
              f"{result['trace_of_rho']:>10.6f}  {elapsed:>9.2f}")

    print()
    print("=" * 88)
    print(f"Sweep 2 — p_pauli variation  (p_leak = 3.78e-3, η = 0.004)")
    print("=" * 88)
    print(f"  {'p_pauli':>10}  {'P_logical':>12}  "
          f"{'trace':>10}  {'time(s)':>9}")

    sweep2 = {}
    for pp in [0.0, 1e-3, 3e-3, 1e-2]:
        t0 = time.time()
        result = round_dm(ETA, 3.78e-3, pp, T_GATE)
        elapsed = time.time() - t0
        sweep2[pp] = result
        print(f"  {pp:>10.2e}  {result['P_logical_error']:>12.6f}  "
              f"{result['trace_of_rho']:>10.6f}  {elapsed:>9.2f}")

    print()
    print("=" * 88)
    print("Comparison with withdrawn v1")
    print("=" * 88)
    print(f"  v1 reported P_logical at (p_leak=3.78e-3, p_pauli=1e-3): 0.066")
    print(f"  v2 computed P_logical at (p_leak=3.78e-3, p_pauli=1e-3): "
          f"{sweep1[3.78e-3]['P_logical_error']:.6f}")

    ratio = (sweep1[3.78e-3]['P_logical_error'] / 0.066
             if 0.066 > 0 else float('nan'))
    print(f"  Ratio v2/v1: {ratio:.3f}")
    print()
    print("  Interpretation:")
    if ratio < 0.5:
        print("    v2 is >2× smaller than v1.  The v1 numbers were inflated")
        print("    by the unphysical stochastic |2⟩-projection (which moved")
        print("    |0⟩ → |2⟩) and the incomplete Kraus (which mis-normalized")
        print("    outcomes).  The corrected physics reduces the leakage")
        print("    rate substantially.")
    elif ratio < 1.5:
        print("    v2 and v1 numbers are comparable.  The corrections")
        print("    didn't significantly change the rate — the physics was")
        print("    accidentally close despite the Kraus issues.")
    else:
        print("    v2 is larger than v1 — unexpected.  Something in the")
        print("    corrected physics gives higher error than the old model.")

    # ---------- Artifact ----------
    out_dir = ROOT / "experiments" / "leakage_qec" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"e2_dm_qec_v2_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"

    artifact = {
        "experiment": "dm_qec_validation_v2",
        "block": "E2_v2",
        "supersedes": "e2_dm_qec_validation.py (withdrawn 2026-12-14)",
        "config": {
            "n_qubits": N, "n_levels": LEVELS, "dim": DIM,
            "eta": ETA, "T_gate_ns": T_GATE,
            "p_leak_sweep": P_LEAK_SWEEP,
            "p_pauli_fixed": P_PAULI_FIXED,
            "p_pauli_sweep": [0.0, 1e-3, 3e-3, 1e-2],
            "measurement_method": "exact_dm_probability_no_sampling",
        },
        "corrections_from_v1": {
            "kraus_operators": {
                "v1": "M_0 = |0⟩⟨0| + 0.5|0⟩⟨2|, M_1 = |1⟩⟨1| + 0.5|1⟩⟨2| (incomplete)",
                "v2": "M_0 = diag(1, 0, 1/√2), M_1 = diag(0, 1, 1/√2) (complete)",
            },
            "leakage_channel": {
                "v1": "stochastic |2⟩-projection of all non-|2⟩ population",
                "v2": "Lindblad L = √(p_leak/T_gate) |2⟩⟨1| (only |1⟩→|2⟩)",
            },
            "shot_count": {
                "v1": "250 Monte-Carlo samples per grid point",
                "v2": "exact DM probability (no shot noise)",
            },
        },
        "sweep_p_leak": {str(k): v for k, v in sweep1.items()},
        "sweep_p_pauli": {str(k): v for k, v in sweep2.items()},
        "comparison_to_withdrawn_v1": {
            "v1_value_at_A6_operating_point": 0.066,
            "v2_value_at_A6_operating_point":
                sweep1[3.78e-3]["P_logical_error"],
            "ratio": ratio,
        },
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print()
    print(f"[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
