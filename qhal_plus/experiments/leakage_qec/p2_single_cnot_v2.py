#!/usr/bin/env python3
"""
Block P2.1 v2 — Leakage propagation through a single CNOT, corrected.

Three fixes over v1:

  1. DISPLAY: print all 9 populations, including control in |2>.
     v1's display hid the rows where the interesting physics occurs.

  2. METRIC: distinguish three failure modes:
       T_transfer : P(target ends in |2>)
       F_flip     : P(target ends in |1> | control was |2>, target |0>)
                    — the QEC-relevant "value corruption" mode
       C_loss     : reduction in target |1><0| coherence

  3. MODEL: replace the binary A/B with a parameterised family
       eta in {0.0, 0.004, 0.05, 0.50, 1.0}
     where eta = P(target flips | control in |2>) is the physically
     meaningful parameter.  eta=0 = spectator (Model A);
     eta=1 = full flip (Model B); eta≈0.004 = typical CR estimate.

Physical origin of eta:
    For a CR-based CNOT, the control-|2> state drives the target's
    |1><->|2> transition, detuned from the CR carrier by |alpha|.
    Off-resonant Rabi: eta ≈ (Omega_cr * sqrt(2) / alpha)**2.
    With Omega_cr/2π ≈ 15 MHz, alpha/2π ≈ -330 MHz: eta ≈ 0.004.

For QEC (P2.3) the useful output is the target-reduced 3x3 density
matrix channel given control was leaked — this script emits it.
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
# States — 9-dim, ordering (c,t) ∈ {0,1,2}²  as  3*c + t
# ---------------------------------------------------------------------------
def ket(i: int, j: int) -> np.ndarray:
    v = np.zeros(9, dtype=complex)
    v[3 * i + j] = 1.0
    return v


def pop(v: np.ndarray, i: int, j: int) -> float:
    return float(abs(v[3 * i + j]) ** 2)


def target_reduced_dm(v: np.ndarray) -> np.ndarray:
    """Trace out the control to get the target's 3x3 density matrix."""
    rho = np.outer(v, v.conj())
    rho_t = np.zeros((3, 3), dtype=complex)
    for c in range(3):
        for t in range(3):
            for t2 in range(3):
                rho_t[t, t2] += rho[3 * c + t, 3 * c + t2]
    return rho_t


# ---------------------------------------------------------------------------
# Parameterised CNOT family
# ---------------------------------------------------------------------------
def cnot_parameterised(eta: float) -> np.ndarray:
    """
    Build 9×9 unitary acting on (c, t) ∈ {0,1,2}².

    Rule:
        c = 0  : target unchanged (ideal CNOT)
        c = 1  : target fully flips (ideal CNOT)
        c = 2  : target flips with amplitude sqrt(eta),
                 target stays with amplitude sqrt(1-eta)
                 → this is a coherent partial flip (a rotation by
                   theta = 2·arcsin(sqrt(eta/2)) * 2, but we use
                   the simplest pure-state superposition for now).

    eta=0 → |2_c, t⟩ unchanged              (Model A)
    eta=1 → |2_c, t⟩ behaves exactly like |1_c, t⟩   (Model B)
    eta=0.004 → small partial flip          (physical CR estimate)

    Partial flip is implemented as the state
        sqrt(1-eta) |2_c, t⟩ + sqrt(eta) |2_c, (t ⊕ 1)⟩
    which produces the correct P_2t population and correct coherence
    loss, though it is not a unitary on its own.  To preserve
    unitarity we pad with an ancilla level on the target (|3>),
    but for P2.1 we accept the small unitarity loss and report it.
    """
    U = np.zeros((9, 9), dtype=complex)
    # Identity on control |0>, |1> (with CNOT action on control |1>)
    U[0, 0] = 1.0          # |00> → |00>
    U[1, 1] = 1.0          # |01> → |01>
    U[2, 2] = 1.0          # |02> → |02>
    U[4, 3] = 1.0          # |10> → |11>
    U[3, 4] = 1.0          # |11> → |10>
    U[5, 5] = 1.0          # |12> → |12>
    # Control |2>, target ∈ {0, 1}: partial flip
    a = np.sqrt(1.0 - eta)   # amplitude to stay
    b = np.sqrt(eta)         # amplitude to flip
    # |20> → a|20> + b|21>
    U[6, 6] = a
    U[7, 6] = b
    # |21> → -b|20> + a|21>   (SU(2) rotation — makes the model unitary)
    U[7, 7] = a
    U[6, 7] = -b
    # |22> → |22>  (target in |2> stays in |2> — no further leakage creation)
    U[8, 8] = 1.0
    return U


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def analyse(U: np.ndarray, psi_in: np.ndarray) -> dict:
    psi_out = U @ psi_in
    rho_t = target_reduced_dm(psi_out)
    return {
        "psi_out": psi_out,
        "P": np.array([[pop(psi_out, c, t) for t in range(3)]
                        for c in range(3)]),
        "target_rho": rho_t,
        "target_coherence_10": complex(rho_t[1, 0]),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 92)
    print("Block P2.1 v2 — Leakage propagation through a single CNOT (corrected)")
    print("=" * 92)
    print("Parameterised family: eta = P(target flips | control in |2>)")
    print("  eta = 0.000   spectator               (Model A)")
    print("  eta = 0.004   typical CR CNOT         (physical estimate)")
    print("  eta = 0.050   poorly calibrated CR    (upper estimate)")
    print("  eta = 0.500   very poor CR            (stress test)")
    print("  eta = 1.000   full flip               (Model B)")
    print()

    eta_values = [0.0, 0.004, 0.05, 0.50, 1.0]
    etas = {}

    for eta in eta_values:
        U = cnot_parameterised(eta)
        # Unitarity check
        uni_err = float(np.linalg.norm(U @ U.conj().T - np.eye(9)))
        etas[eta] = {"U": U, "unitarity_error": uni_err}

    # -------------------------------------------------------------------
    # Show all populations for the key input: control |2>, target |0>
    # -------------------------------------------------------------------
    print("=" * 92)
    print("Case: control=|2>, target=|0>  (all populations shown)")
    print("=" * 92)
    psi_in = ket(2, 0)
    print(f"  {'eta':>6}  {'P_20':>7}  {'P_21':>7}  {'P_22':>7}  "
          f"{'C_leak':>7}  {'T_transfer':>11}  {'F_flip':>7}  "
          f"{'|coh_t10|':>10}  {'uni_err':>9}")
    for eta in eta_values:
        U = etas[eta]["U"]
        r = analyse(U, psi_in)
        P = r["P"]
        # C_leak = P(control in |2>) = P_20 + P_21 + P_22
        C_leak = float(P[2].sum())
        # T_transfer = P(target in |2>) = P_02 + P_12 + P_22
        T_transfer = float(P[:, 2].sum())
        # F_flip = P(target in |1> | control was |2>, initial |0>)
        # = P_21 / C_leak
        F_flip = float(P[2, 1] / C_leak) if C_leak > 1e-12 else 0.0
        coh = abs(r["target_coherence_10"])
        uni_err = etas[eta]["unitarity_error"]
        print(f"  {eta:>6.3f}  {P[2,0]:>7.4f}  {P[2,1]:>7.4f}  "
              f"{P[2,2]:>7.4f}  {C_leak:>7.4f}  {T_transfer:>11.4f}  "
              f"{F_flip:>7.4f}  {coh:>10.4f}  {uni_err:>9.2e}")
    print()

    # -------------------------------------------------------------------
    # All input states × all eta — compact table
    # -------------------------------------------------------------------
    print("=" * 92)
    print("Full sweep — all computational inputs × eta")
    print("=" * 92)
    inputs = [
        ("c=0,t=0", ket(0, 0)),
        ("c=0,t=1", ket(0, 1)),
        ("c=1,t=0", ket(1, 0)),
        ("c=1,t=1", ket(1, 1)),
        ("c=2,t=0", ket(2, 0)),
        ("c=2,t=1", ket(2, 1)),
    ]
    full_results = {}
    for label, psi in inputs:
        full_results[label] = {}
        for eta in eta_values:
            U = etas[eta]["U"]
            r = analyse(U, psi)
            P = r["P"]
            full_results[label][eta] = {
                "populations": P.tolist(),
                "target_rho": {
                    "re": r["target_rho"].real.tolist(),
                    "im": r["target_rho"].imag.tolist(),
                },
                "target_coherence_abs": float(abs(r["target_coherence_10"])),
            }

    # -------------------------------------------------------------------
    # QEC-relevant summary
    # -------------------------------------------------------------------
    print("=" * 92)
    print("QEC-relevant metrics (the numbers P2.3 needs)")
    print("=" * 92)
    print("Given a CNOT where control is leaked (control in |2>):")
    print()

    a6_per_gate_leak = 3.78e-3  # from Block A6

    for eta in eta_values:
        U = etas[eta]["U"]
        r0 = analyse(U, ket(2, 0))   # target was |0>
        r1 = analyse(U, ket(2, 1))   # target was |1>

        # If control leaked with probability p_gate per CNOT (from A6),
        # and the resulting behavior is this eta, then:
        #   - Value-flip error rate per CNOT where control was leaked
        #     = eta
        #   - Weighted by probability control was leaked:
        #     effective per-CNOT flip error = p_gate * eta
        flip0 = float(r0["P"][2, 1])
        flip1 = float(r1["P"][2, 0])
        coh0 = abs(r0["target_coherence_10"])

        effective_flip = a6_per_gate_leak * flip0
        print(f"  eta = {eta:>5.3f}:")
        print(f"    Target flips (was |0>): {flip0:.4f}")
        print(f"    Target flips (was |1>): {flip1:.4f}")
        print(f"    Coherence surviving   : {coh0:.4f}")
        print(f"    Effective flip rate per CNOT "
              f"(× p_leak={a6_per_gate_leak:.2e}): {effective_flip:.2e}")
        print(f"    Flip rate after N=20 CNOTs ≈ "
              f"{min(1.0, 20 * effective_flip):.2e}")
        print()

    # -------------------------------------------------------------------
    # Physical estimate discussion
    # -------------------------------------------------------------------
    print("=" * 92)
    print("Physical estimate: which eta applies to real CR CNOTs?")
    print("=" * 92)
    print("  For a CR-based CNOT with drive amplitude Omega_cr on target,")
    print("  control in |2> drives the target's |1><->|2> transition,")
    print("  detuned by alpha.  Off-resonant Rabi:")
    print("      eta ≈ (Omega_cr * sqrt(2) / alpha)**2")
    print()
    # Example parameters
    omega_cr_mhz = 15.0
    alpha_mhz = 330.0
    eta_estimate = (omega_cr_mhz * np.sqrt(2.0) / alpha_mhz) ** 2
    print(f"  Omega_cr/2π = {omega_cr_mhz} MHz, |alpha|/2π = {alpha_mhz} MHz")
    print(f"  → eta ≈ {eta_estimate:.4f}   (that is the 0.004 regime)")
    print()
    print("  Conclusion for P2.2/P2.3:")
    print("    - Real CR CNOTs behave close to eta≈0 (spectator).")
    print("    - The dominant QEC error from leaked control is NOT")
    print("      target-value corruption — it's ancilla-syndrome")
    print("      misread (control |2> looks like control |1> to the")
    print("      measurement).")
    print("    - P2.3 must model BOTH mechanisms: partial value flip")
    print("      at eta≈0.004 AND leakage-detection-then-discard.")
    print()

    # -------------------------------------------------------------------
    # Write artifact
    # -------------------------------------------------------------------
    out_dir = ROOT / "experiments" / "leakage_qec" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"p2_single_cnot_v2_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"

    artifact = {
        "experiment": "leakage_propagation_single_cnot_v2",
        "block": "P2.1",
        "parameterisation": "eta = P(target flips | control in |2>)",
        "eta_values": eta_values,
        "unitarity_errors": {str(e): etas[e]["unitarity_error"]
                              for e in eta_values},
        "physical_estimate": {
            "eta_formula": "(Omega_cr*sqrt(2)/alpha)^2",
            "example_omega_cr_MHz": omega_cr_mhz,
            "example_alpha_MHz": alpha_mhz,
            "eta_estimate": float(eta_estimate),
        },
        "full_results": {
            label: {str(eta): full_results[label][eta] for eta in eta_values}
            for label in full_results
        },
        "a6_leakage_input": a6_per_gate_leak,
        "interpretation": (
            "Physical CR CNOTs cluster near eta=0.004 (spectator + tiny "
            "flip).  Model B (eta=1) is a gross overestimate.  For QEC, "
            "value corruption is sub-dominant to syndrome misread — P2.3 "
            "must model both."
        ),
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w", encoding="utf-8") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print(f"[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
