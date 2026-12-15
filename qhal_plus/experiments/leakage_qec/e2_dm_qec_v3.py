#!/usr/bin/env python3
"""
Block E2 v3 — corrected density-matrix QEC validation.

Supersedes e2_dm_qec_v2.py (which superseded the withdrawn v1).

WHAT WAS WRONG IN v2
--------------------
v2 prepares the ancilla with a Hadamard, then applies CNOT(data -> ancilla).
A CNOT whose TARGET is in |+> does nothing: |+> is invariant under X.
No parity information ever reaches the ancilla, so the extracted syndrome
is (0,0) regardless of data errors.

Consequence: P_logical = P(any data qubit flipped) exactly, i.e. the code
corrects nothing.

THE FIX
-------
Standard Z-parity extraction: prepare the ancilla in |0>, apply
CNOT(data -> ancilla) for each data qubit in the check, then measure the
ancilla in the Z basis.  No Hadamards on the ancilla.

`self_test()` asserts the fixed circuit produces the correct syndrome for
every single-qubit X error and for the no-error case.  v2 had no such
test (it only tested Kraus completeness), which is why the bug survived.

ALSO ADDED
----------
- `readout` switch for the |2> readout model ("half", "one", "zero").
- An explicit check that eta is inert in this circuit (reported, not hidden).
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
Y_2 = 1j * X_2 @ Z_2


def _lift(op_2x2: np.ndarray) -> np.ndarray:
    out = np.zeros((3, 3), dtype=complex)
    out[:2, :2] = op_2x2
    out[2, 2] = 1.0
    return out


X_3 = _lift(X_2)
Z_3 = _lift(Z_2)
Y_3 = _lift(Y_2)

L_leak_3 = np.zeros((3, 3), dtype=complex)
L_leak_3[2, 1] = 1.0

_S2 = 1.0 / np.sqrt(2.0)
READOUT = {
    "half": ([1.0, 0.0, _S2], [0.0, 1.0, _S2]),
    "one":  ([1.0, 0.0, 0.0], [0.0, 1.0, 1.0]),
    "zero": ([1.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
}

M_0_3 = np.diag(READOUT["half"][0]).astype(complex)
M_1_3 = np.diag(READOUT["half"][1]).astype(complex)

for _name, (_m0, _m1) in READOUT.items():
    _K = (np.diag(_m0).conj().T @ np.diag(_m0)
          + np.diag(_m1).conj().T @ np.diag(_m1))
    assert np.allclose(_K, np.eye(3)), f"Kraus not complete for {_name}"


def set_readout(name: str) -> None:
    global M_0_3, M_1_3
    m0, m1 = READOUT[name]
    M_0_3 = np.diag(m0).astype(complex)
    M_1_3 = np.diag(m1).astype(complex)


# =========================================================================
# Multi-qubit operator embedding
# =========================================================================

def embed_1q(op: np.ndarray, q: int) -> np.ndarray:
    ops = [np.eye(3, dtype=complex)] * N
    ops[q] = op
    out = ops[0]
    for o in ops[1:]:
        out = np.kron(out, o)
    return out


def cnot9(eta: float) -> np.ndarray:
    """CNOT with eta-leakage: leaked control -> partial flip of the target."""
    a = np.sqrt(1.0 - eta)
    b = np.sqrt(eta)
    U = np.zeros((9, 9), dtype=complex)
    U[0, 0] = 1; U[1, 1] = 1; U[2, 2] = 1
    U[4, 3] = 1; U[3, 4] = 1; U[5, 5] = 1
    U[6, 6] = a; U[7, 6] = b
    U[7, 7] = a; U[6, 7] = -b
    U[8, 8] = 1
    return U


def embed_2q(U9: np.ndarray, q_c: int, q_t: int) -> np.ndarray:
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
# Lindblad leakage (RK4) and Pauli channel
# =========================================================================

def lindblad_rhs(rho: np.ndarray, L_ops: list) -> np.ndarray:
    drho = np.zeros_like(rho)
    for L in L_ops:
        LdL = L.conj().T @ L
        drho += L @ rho @ L.conj().T - 0.5 * (LdL @ rho + rho @ LdL)
    return drho


def evolve_leakage_rk4(rho: np.ndarray, p_leak: float, T_gate: float,
                       n_steps: int = 5) -> np.ndarray:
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
    return 0.5 * (rho + rho.conj().T)


def apply_pauli_channel(rho: np.ndarray, q: int, p: float) -> np.ndarray:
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
    if a0 == 1 and a1 == 0:
        return 0
    if a0 == 0 and a1 == 1:
        return 2
    if a0 == 1 and a1 == 1:
        return 1
    return None


def project_data_000(rho: np.ndarray) -> float:
    diag = np.real(np.diag(rho))
    return float(diag[:9].sum())


# =========================================================================
# One QEC round — CORRECTED syndrome extraction
# =========================================================================

CN_PAIRS = [(0, 3), (1, 3), (1, 4), (2, 4)]


def round_dm(eta: float, p_leak: float, p_pauli: float,
             T_gate: float = 6.0, n_lindblad_steps: int = 5,
             inject=None) -> dict:
    """One syndrome-extraction round with the FIXED circuit.

    Ancilla prepared in |0>, measured in Z.  No Hadamards on ancilla.
    """
    rho = np.zeros((DIM, DIM), dtype=complex)
    rho[0, 0] = 1.0

    for k, (dc, at) in enumerate(CN_PAIRS):
        if inject is not None and inject[0] == k:
            Xq = embed_1q(X_3, inject[1])
            rho = Xq @ rho @ Xq.conj().T
        rho = evolve_leakage_rk4(rho, p_leak, T_gate, n_lindblad_steps)
        U = embed_2q(cnot9(eta), dc, at)
        rho = U @ rho @ U.conj().T
        for q in DATA:
            rho = apply_pauli_channel(rho, q, p_pauli)

    total_error = 0.0
    per_syndrome = {}
    for (a0, a1), p_outcome, rho_post in measure_ancillas(rho):
        if p_outcome < 1e-12:
            per_syndrome[(a0, a1)] = {"prob": 0.0, "p_no_error": 0.0}
            continue
        correction = decode(a0, a1)
        if correction is not None:
            Xq = embed_1q(X_3, correction)
            rho_post = Xq @ rho_post @ Xq.conj().T
        p_no_error = project_data_000(rho_post)
        total_error += p_outcome * (1.0 - p_no_error)
        per_syndrome[(a0, a1)] = {"prob": p_outcome,
                                  "p_no_error": p_no_error,
                                  "p_error_given_outcome": 1.0 - p_no_error}

    return {
        "P_logical_error": total_error,
        "trace_of_rho": float(np.real(np.trace(rho))),
        "per_syndrome": {f"{k[0]}{k[1]}": v for k, v in per_syndrome.items()},
    }


# =========================================================================
# Self-test — the check v2 was missing
# =========================================================================

EXPECTED = {0: (1, 0), 1: (1, 1), 2: (0, 1)}


def self_test(verbose: bool = True) -> bool:
    """Assert the circuit actually extracts the repetition-code syndrome."""
    ok = True
    r = round_dm(eta=0.0, p_leak=0.0, p_pauli=0.0)
    dom = max(r["per_syndrome"].items(), key=lambda kv: kv[1]["prob"])[0]
    if dom != "00":
        ok = False
        if verbose:
            print(f"  FAIL no-error case: dominant syndrome {dom}, expected 00")
    elif verbose:
        print("  PASS no-error case -> syndrome 00")

    for q in DATA:
        r = round_dm(eta=0.0, p_leak=0.0, p_pauli=0.0, inject=(0, q))
        dom = max(r["per_syndrome"].items(), key=lambda kv: kv[1]["prob"])[0]
        want = f"{EXPECTED[q][0]}{EXPECTED[q][1]}"
        if dom != want:
            ok = False
            if verbose:
                print(f"  FAIL X on q{q}: syndrome {dom}, expected {want}")
        elif verbose:
            print(f"  PASS X on q{q} -> syndrome {want}")

        r = round_dm(eta=0.0, p_leak=0.0, p_pauli=0.0, inject=(0, q))
        if r["P_logical_error"] > 1e-9:
            ok = False
            if verbose:
                print(f"  FAIL X on q{q} not corrected "
                      f"(P_logical={r['P_logical_error']:.3e})")
        elif verbose:
            print(f"  PASS X on q{q} corrected -> P_logical = 0")

    p = 1e-3
    bare = 1.0 - (1.0 - 4.0 * (2.0 / 3.0) * p) ** 3
    coded = round_dm(eta=0.004, p_leak=0.0, p_pauli=p)["P_logical_error"]
    if verbose:
        print(f"  INFO bare-qubit P(err) = {bare:.6f}, coded = {coded:.6f}")
    return ok


# =========================================================================
# Levers
# =========================================================================

def levers(p_leak: float, p_pauli: float, eta: float, T_gate: float) -> dict:
    at = round_dm(eta, p_leak, p_pauli, T_gate)["P_logical_error"]
    red_l = round_dm(eta, p_leak / 10.0, p_pauli, T_gate)["P_logical_error"]
    red_p = round_dm(eta, p_leak, p_pauli / 10.0, T_gate)["P_logical_error"]
    lv_l = at - red_l
    lv_p = at - red_p
    return {
        "P_at_operating_point": at,
        "leakage_lever": lv_l,
        "pauli_lever": lv_p,
        "ratio_leak_over_pauli": (lv_l / lv_p) if lv_p > 0 else float("inf"),
    }


# =========================================================================
# Main
# =========================================================================

def main():
    print("=" * 78)
    print("Block E2 v3 — corrected syndrome extraction")
    print("=" * 78)

    print("\nSelf-test:")
    if not self_test():
        raise SystemExit("self-test failed — refusing to emit artifacts")

    P_LEAK = 3.78e-3
    P_PAULI = 1e-3
    ETA = 0.004
    T_GATE = 6.0

    print("\nSweep 1 — p_leak (p_pauli = 1e-3)")
    sweep_leak = {}
    for pl in [0.0, 1e-3, 3.78e-3, 1e-2]:
        r = round_dm(ETA, pl, P_PAULI, T_GATE)
        sweep_leak[pl] = r["P_logical_error"]
        print(f"  p_leak={pl:>9.2e}  P_logical={r['P_logical_error']:.6f}")

    print("\nSweep 2 — p_pauli (p_leak = 3.78e-3)")
    sweep_pauli = {}
    for pp in [0.0, 1e-3, 3e-3, 1e-2]:
        r = round_dm(ETA, P_LEAK, pp, T_GATE)
        sweep_pauli[pp] = r["P_logical_error"]
        print(f"  p_pauli={pp:>9.2e}  P_logical={r['P_logical_error']:.6f}")

    print("\nLevers at A6 (90%-reduction basis)")
    lv = levers(P_LEAK, P_PAULI, ETA, T_GATE)
    print(f"  P@A6                 = {lv['P_at_operating_point']:.6f}")
    print(f"  leakage lever        = {lv['leakage_lever']:.6f}")
    print(f"  pauli lever          = {lv['pauli_lever']:.6f}")
    print(f"  ratio leak/pauli     = {lv['ratio_leak_over_pauli']:.4f}")

    print("\nReadout-model sensitivity (P@A6, ratio)")
    sens = {}
    for name in ("half", "one", "zero"):
        set_readout(name)
        s = levers(P_LEAK, P_PAULI, ETA, T_GATE)
        sens[name] = s
        print(f"  |2> reads as {name:<5}: P={s['P_at_operating_point']:.6f} "
              f"ratio={s['ratio_leak_over_pauli']:.4f}")
    set_readout("half")

    print("\neta reachability check (is the CNOT leakage term active?)")
    e0 = round_dm(0.0, 1e-2, 1e-2, T_GATE)["P_logical_error"]
    e1 = round_dm(0.5, 1e-2, 1e-2, T_GATE)["P_logical_error"]
    print(f"  eta=0.0 -> {e0:.8f}")
    print(f"  eta=0.5 -> {e1:.8f}   (identical => eta inert)")

    out_dir = ROOT / "experiments" / "leakage_qec" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"e2_dm_qec_v3_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"

    artifact = {
        "experiment": "dm_qec_validation_v3",
        "block": "E2_v3",
        "supersedes": "e2_dm_qec_v2.py (syndrome circuit did not measure "
                      "parity: CNOT target held in |+>, invariant under X)",
        "config": {
            "n_qubits": N, "n_levels": LEVELS, "dim": DIM,
            "eta": ETA, "T_gate_ns": T_GATE,
            "syndrome_circuit": "ancilla |0>, CNOT(data->anc), measure Z",
            "measurement_method": "exact_dm_probability_no_sampling",
            "readout_default": "half",
        },
        "self_test": "passed (single X on q0/q1/q2 -> 10/11/01, all corrected)",
        "sweep_p_leak": {str(k): v for k, v in sweep_leak.items()},
        "sweep_p_pauli": {str(k): v for k, v in sweep_pauli.items()},
        "levers_at_a6": lv,
        "readout_sensitivity": sens,
        "eta_inert": {"eta_0": e0, "eta_0.5": e1,
                      "identical": abs(e0 - e1) < 1e-12},
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w") as fh:
        json.dump(artifact, fh, indent=2)
    print(f"\n[OK] Artifact: {outfile}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
