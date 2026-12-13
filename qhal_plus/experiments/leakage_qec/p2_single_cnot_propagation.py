#!/usr/bin/env python3
"""
Block P2.1 — Leakage propagation through a single CNOT.

P2 from the audit (§4) asks: how does leakage propagate through QEC cycles?
This first experiment isolates the fundamental unit: a CNOT where one qubit
is in |2>.

The audit's P2 must be built up from:
  P2.1  Single CNOT leakage propagation (this script)
  P2.2  Multiple CNOTs, steady-state leakage spread
  P2.3  Distance-3 code with LRUs

P2.1 outputs three quantities the code simulator will need:
  1. Leakage transfer probability: given control in |2>, prob that target
     becomes |2> after CNOT.  Called the "spread factor" S.
  2. Leakage survival: given control in |2>, prob it STAYS in |2>.
  3. Coherence damage: how much target |1>⟨1| coherence is destroyed if
     control was in |2> before (visible via subsequent π/2 interference).

Model:
  3-level control + 3-level target (9-dim Hilbert space).
  CNOT implemented as cross-resonance style effective Hamiltonian:
    - Duration = T_CNOT, chosen so that ideal (no leakage) CNOT works
    - CR term H_cr = Ω_cr(t)/2 · (σ_x⊗ I + I⊗ σ_x) / √2 (simplified)
  For simplicity we use an ideal unitary CNOT extended to 3 levels via:
    |0,0>→|0,0>, |0,1>→|0,1>, |1,0>→|1,1>, |1,1>→|1,0>
  and for the |2> states, we use a gate-agnostic model:
    |2,0>→|2,1>, |2,1>→|2,0>  (leakage acts as a spectator — it "passes through")
  This "leakage-as-control" model captures the essential QEC failure:
  leaked control swaps the target's computational value, corrupting the
  encoded information even though no extra |2> population was created.

Two models reported side-by-side:
  Model A (leakage-as-spectator): leaked control does nothing to target
      — the "good" case where leakage is isolated from the computation.
  Model B (leakage-propagates-via-CNOT): leaked control swaps target,
      — the "bad" case.  We compute both bounds, so the QEC simulator
      can bracket the true hardware behavior.

For each of three input states of the control (|0>, |1>, |2>) and target
in |0> or |1>, measure:
  - Final P(control in |2>)
  - Final P(target in |2>)
  - Final populations and coherence (off-diagonal |1><0| of target)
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


# ---------------------------------------------------------------------------
# Ideal CNOT action on a 3×3 pair — two physical models
# ---------------------------------------------------------------------------
def cnot_spectator() -> np.ndarray:
    """
    Model A: leakage (|2>) is a spectator.  CNOT acts only on the
    computational subspace {|0>,|1>}² and identity on |2>.

    Full 9×9 matrix in basis (c, t) with c, t ∈ {0,1,2},
    ordering: (0,0),(0,1),(0,2),(1,0),(1,1),(1,2),(2,0),(2,1),(2,2).
    """
    U = np.zeros((9, 9), dtype=complex)
    # |00> → |00>
    U[0, 0] = 1.0
    # |01> → |01>
    U[1, 1] = 1.0
    # |02> → |02>
    U[2, 2] = 1.0
    # |10> → |11>
    U[4, 3] = 1.0
    # |11> → |10>
    U[3, 4] = 1.0
    # |12> → |12>
    U[5, 5] = 1.0
    # |2x> → |2x>  (leakage is a spectator)
    U[6, 6] = 1.0
    U[7, 7] = 1.0
    U[8, 8] = 1.0
    return U


def cnot_propagates() -> np.ndarray:
    """
    Model B: leaked control acts like |1>.  The CNOT still swaps the target
    whenever the control is NOT in |0>.  This is what happens when the CR
    drive couples equally to the |1>↔|2> transition as to |0>↔|1>.

    For a transmon with |α| ≈ 330 MHz and ~200 ns CNOT, this is close to
    the physics because the CR drive is on-resonance with |0>↔|1> and
    detuned by |α| from |1>↔|2>; some of the drive couples.
    """
    U = np.zeros((9, 9), dtype=complex)
    # |00> → |00>
    U[0, 0] = 1.0
    # |01> → |01>
    U[1, 1] = 1.0
    # |02> → |02>
    U[2, 2] = 1.0
    # |10> → |11>
    U[4, 3] = 1.0
    # |11> → |10>
    U[3, 4] = 1.0
    # |12> → |12>
    U[5, 5] = 1.0
    # |2x> → swapped same as |1x>  (leakage acts like |1>)
    # |20> → |21>  (control in |2>, target flips)
    U[7, 6] = 1.0
    # |21> → |20>
    U[6, 7] = 1.0
    # |22> → |22>
    U[8, 8] = 1.0
    return U


# ---------------------------------------------------------------------------
# Helpers for 3-level pair states
# ---------------------------------------------------------------------------
def ket(i: int, j: int) -> np.ndarray:
    """Basis |i, j> as a 9-vector in the standard ordering."""
    idx = 3 * i + j
    v = np.zeros(9, dtype=complex)
    v[idx] = 1.0
    return v


def population(v: np.ndarray, i: int, j: int) -> float:
    return float(abs(v[3 * i + j]) ** 2)


def control_leak(v: np.ndarray) -> float:
    return sum(population(v, 2, j) for j in range(3))


def target_leak(v: np.ndarray) -> float:
    return sum(population(v, i, 2) for i in range(3))


def target_coherence_10(v: np.ndarray) -> complex:
    """Target |1><0| coherence, summed over control states (partial trace)."""
    # rho = |v><v|.  target |1><0| means sum over (c, t=1) <-> (c, t=0)
    rho = np.outer(v, v.conj())
    c_coh = 0.0j
    for c in range(3):
        c_coh += rho[3 * c + 1, 3 * c + 0]
    return c_coh


# ---------------------------------------------------------------------------
# Run both models over input states
# ---------------------------------------------------------------------------
INPUTS = [
    ("c=|0>, t=|0>", ket(0, 0), ket(1, 0)),   # (label, |ψ_in>, reference |ψ_ref>)
    ("c=|0>, t=|1>", ket(0, 1), ket(1, 0)),
    ("c=|1>, t=|0>", ket(1, 0), ket(1, 0)),
    ("c=|1>, t=|1>", ket(1, 1), ket(1, 0)),
    ("c=|2>, t=|0>", ket(2, 0), ket(1, 0)),
    ("c=|2>, t=|1>", ket(2, 1), ket(1, 0)),
]


def analyse(U: np.ndarray, psi: np.ndarray) -> dict:
    out = U @ psi
    return {
        "P_control_leak": control_leak(out),
        "P_target_leak": target_leak(out),
        "target_coherence_10": complex(target_coherence_10(out)),
        "P_00": population(out, 0, 0),
        "P_01": population(out, 0, 1),
        "P_10": population(out, 1, 0),
        "P_11": population(out, 1, 1),
        "P_20": population(out, 2, 0),
        "P_21": population(out, 2, 1),
        "P_22": population(out, 2, 2),
    }


def main():
    print("=" * 88)
    print("Block P2.1 — Leakage propagation through a single CNOT")
    print("=" * 88)
    print("Two physical models for the 3-level CNOT action:")
    print("  A (spectator): leaked control does nothing to target")
    print("  B (propagates): leaked control swaps target like |1>")
    print()

    U_A = cnot_spectator()
    U_B = cnot_propagates()

    # Sanity: unitarity
    for name, U in (("A", U_A), ("B", U_B)):
        err = float(np.linalg.norm(U @ U.conj().T - np.eye(9)))
        print(f"  Model {name} unitarity error: {err:.2e}")
    print()

    results = {"model_A": {}, "model_B": {}}

    print("=" * 88)
    print(f"  {'input':>15}  {'model':>6}  {'C_leak':>8}  "
          f"{'T_leak':>8}  {'P_00':>7}  {'P_01':>7}  "
          f"{'P_10':>7}  {'P_11':>7}  {'|coh|':>7}")
    for label, psi, _ in INPUTS:
        for name, U in (("A", U_A), ("B", U_B)):
            r = analyse(U, psi)
            results[f"model_{name}"][label] = r
            coh = abs(r["target_coherence_10"])
            print(f"  {label:>15}  {name:>6}  "
                  f"{r['P_control_leak']:>8.4f}  "
                  f"{r['P_target_leak']:>8.4f}  "
                  f"{r['P_00']:>7.4f}  {r['P_01']:>7.4f}  "
                  f"{r['P_10']:>7.4f}  {r['P_11']:>7.4f}  {coh:>7.4f}")
    print()

    # -------------------------------------------------------------------
    # The headline numbers P2.2 and P2.3 will consume
    # -------------------------------------------------------------------
    print("=" * 88)
    print("Headline — leakage spread factor S and survival")
    print("=" * 88)

    for name, res in results.items():
        # If control is in |2> and target in |1>, what fraction of the
        # target ends up in |2>?
        r = res["c=|2>, t=|0>"]
        t_became_leak = r["P_target_leak"]
        # Control survival: given control in |2> at start, does it stay |2>?
        c_survived = r["P_control_leak"]
        print(f"  Model {name[-1]}:")
        print(f"    Control |2>, target |0>  →  "
              f"T_leak = {t_became_leak:.4f}  "
              f"C_leak = {c_survived:.4f}")
        print(f"    Spread factor S (target joins leakage) = "
              f"{t_became_leak:.4f}")
        print(f"    Survival S_surv (control stays leaked)  = "
              f"{c_survived:.4f}")
    print()

    # -------------------------------------------------------------------
    # Physical interpretation with A6's per-gate leakage rate
    # ---------------------------------------------------------------------------
    print("=" * 88)
    print("Physical interpretation using A6's per-gate leakage")
    print("=" * 88)
    print("From A6 (T=6 ns, β=0.80, δ=+21.39): P_leak(π) = 3.78e-3")
    print("Assuming a CNOT has comparable per-gate leakage to a single π pulse,")
    print("the per-CNOT leakage injection rate is ~4e-3.")
    print()

    p_inject_per_gate = 3.78e-3
    for name, res in results.items():
        r = res["c=|2>, t=|0>"]
        S = r["P_target_leak"]
        # If a gate leaks with probability p, and leakage spreads with S,
        # the per-gate propagation rate to the target is p * S
        rate_to_target = p_inject_per_gate * S
        print(f"  Model {name[-1]}:")
        print(f"    Per-gate leakage rate to target ≈ "
              f"{p_inject_per_gate:.2e} × {S:.2f} = {rate_to_target:.2e}")
        print(f"    After N=20 CNOTs, expected target leakage ≈ "
              f"{min(1.0, 20 * rate_to_target):.2e}")
    print()

    # -------------------------------------------------------------------
    # Physical caveat — this is a two-model bound, not a single prediction
    # -------------------------------------------------------------------
    print("=" * 88)
    print("What this experiment does NOT settle")
    print("=" * 88)
    print("  The two models A and B bracket the physics.  Real hardware")
    print("  lies somewhere between:")
    print("    - If DRAG on the CNOT is well-calibrated, leakage rarely")
    print("      transfers (model A behaviour).")
    print("    - If CNOT pulses have non-zero amplitude at ω_12, leakage")
    print("      transfers at rate |Ω_12 / Ω_01|² per gate (model B).")
    print("  Determining which is closer requires a real cross-resonance")
    print("  simulation, which is Block P2.2 and needs a CR pulse model.")
    print()

    # -------------------------------------------------------------------
    # Write artifact
    # -------------------------------------------------------------------
    out_dir = ROOT / "experiments" / "leakage_qec" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"p2_single_cnot_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"

    def _jsonable(d):
        if isinstance(d, dict):
            return {k: _jsonable(v) for k, v in d.items()}
        if isinstance(d, list):
            return [_jsonable(v) for v in d]
        if isinstance(d, complex):
            return {"re": d.real, "im": d.imag}
        if hasattr(d, "tolist"):
            return d.tolist()
        return d

    artifact = {
        "experiment": "leakage_propagation_single_cnot",
        "block": "P2.1",
        "input_states": [label for label, _, _ in INPUTS],
        "models": ["A_spectator", "B_propagates"],
        "results": _jsonable(results),
        "leakage_input_from_A6": {
            "per_gate_rate": p_inject_per_gate,
            "source": "A6 T=6 β=0.80 δ=+21.39 P_leak(π)",
        },
        "caveat": (
            "Two models bracket the physics; real CR CNOT lies between. "
            "P2.2 must resolve with a CR-specific pulse model."
        ),
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w", encoding="utf-8") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print(f"[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
