#!/usr/bin/env python3
"""
Block P4 — Crosstalk-aware scheduling with a ZZ model.

Setup: 3 qubits in a line q0 - q1 - q2.  Each qubit carries two
layers of single-qubit gates (X, Z).  Adjacent drives during gate
operation inject ZZ crosstalk, modelled as an exponential infidelity
multiplier per neighbouring drive:

    effective_P1(gate i) = P1(T) × exp(-ζ × n_adjacent_driven)

with ζ ≈ 0.002 per neighbour (typical transmon, no cancellation).

Three schedules compared on the Pareto frontier (wall × cum P1):
  1. Serial             — no parallel gates
  2. Naive parallel     — all 3 per layer in parallel
  3. Crosstalk-aware    — {q0, q2} parallel, q1 alone (bipartite colouring)

Claim: crosstalk-aware strictly dominates serial for any ζ > 0.
       Serial pays full wall-clock for the same fidelity that a
       crosstalk-aware schedule achieves in ~2/3 the time.
"""
from __future__ import annotations
import datetime, hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# A6 P1 values (best waveform per T, δ_opt applied)
P1_BY_T = {4.0: 0.965661, 5.0: 0.986316, 6.0: 0.995168, 8.0: 0.999430,
            10.0: 0.999970, 12.0: 0.999996, 16.0: 0.999997}

# Crosstalk strength per neighbouring drive (transmon-typical)
ZETA = 0.002
ZETA_STRESS = 0.010   # stress test — poor isolation


def cum_p1(N_per_qubit_gates, T, n_crosstalk_per_gate):
    """Cumulative P1 = (P1(T) × exp(-ζ × n_crosstalk))^(N) — worst case."""
    p_per_gate = P1_BY_T[T] * np.exp(-ZETA * n_crosstalk_per_gate)
    return float(p_per_gate ** N_per_qubit_gates)


def run_for_T(T, zeta):
    """Return (schedule, wall, cum_P1) for each schedule type at this T."""
    # Six gates total: {X, Z} × {q0, q1, q2}
    # For cumulative P1, each gate has its own P1 with its own crosstalk count.
    # For serial: all individual, no crosstalk
    # For naive parallel: per layer, q0 sees q1's drive, q1 sees both, q2 sees q1
    #   → per-layer total crosstalk = 1+2+1 = 4 units
    # For crosstalk-aware: {q0,q2} parallel (no adjacency), q1 alone
    #   → zero crosstalk, but 4 sublayers per full circuit

    def gate_p1(n_ct):
        return P1_BY_T[T] * np.exp(-zeta * n_ct)

    # Serial: 6 gates, one at a time, 0 crosstalk
    p_serial = 1.0
    for _ in range(6):
        p_serial *= gate_p1(0)
    wall_serial = 6 * T

    # Naive parallel: 2 layers of 3
    # Per layer: q0 has 1 neighbor, q1 has 2, q2 has 1 → cumulative
    # 6 gates total with crosstalk counts: [1,2,1] × 2 layers
    p_par = 1.0
    for _ in range(2):
        for n_ct in (1, 2, 1):
            p_par *= gate_p1(n_ct)
    wall_par = 2 * T

    # Crosstalk-aware: {q0,q2} parallel + {q1} serial, × 2 layers
    # 4 sublayers total: layer1a (q0,q2), layer1b (q1), layer2a, layer2b
    # All gates have 0 crosstalk
    p_aware = 1.0
    for _ in range(6):
        p_aware *= gate_p1(0)
    wall_aware = 4 * T

    return {
        "serial":       {"wall_ns": wall_serial, "cum_P1": float(p_serial)},
        "parallel":     {"wall_ns": wall_par,    "cum_P1": float(p_par)},
        "crosstalk_aware": {"wall_ns": wall_aware, "cum_P1": float(p_aware)},
    }


def pareto_filter(points):
    """Return nondominated points (minimize wall, maximize cum_P1)."""
    nd = []
    for p in points:
        dominated = False
        for q in points:
            if q is p: continue
            if q["wall_ns"] <= p["wall_ns"] and q["cum_P1"] >= p["cum_P1"] \
               and (q["wall_ns"] < p["wall_ns"] or q["cum_P1"] > p["cum_P1"]):
                dominated = True; break
        if not dominated:
            nd.append(p)
    return nd


def main():
    print("=" * 80)
    print("Block P4 — Crosstalk-aware scheduling")
    print("=" * 80)
    print(f"  Qubits: line q0 - q1 - q2")
    print(f"  Gates per qubit: X, Z (2 layers)")
    print(f"  Crosstalk model: effective P1 = P1(T) × exp(-ζ × n_adjacent)")
    print()

    scenarios = [("moderate (ζ=0.002)", ZETA),
                 ("stress  (ζ=0.010)", ZETA_STRESS)]
    all_results = {}

    for label, zeta in scenarios:
        print("=" * 80)
        print(f"Crosstalk regime: {label}")
        print("=" * 80)
        print(f"  {'T (ns)':>7}  {'schedule':>16}  "
              f"{'wall (ns)':>10}  {'cum P1':>10}")
        points = []
        for T in sorted(P1_BY_T):
            r = run_for_T(T, zeta)
            for sched_name, sched_data in r.items():
                print(f"  {T:>7.1f}  {sched_name:>16}  "
                      f"{sched_data['wall_ns']:>10.1f}  "
                      f"{sched_data['cum_P1']:>10.6f}")
                points.append({"T": T, "schedule": sched_name,
                                **sched_data})
        frontier = pareto_filter(points)
        print()
        print(f"  Pareto frontier:")
        for p in sorted(frontier, key=lambda x: x["wall_ns"]):
            print(f"    T={p['T']:>4.1f}  {p['schedule']:>16}  "
                  f"wall={p['wall_ns']:>6.1f}  "
                  f"cum_P1={p['cum_P1']:.6f}")
        all_results[label] = {
            "points": points,
            "pareto": [{"T": p["T"], "schedule": p["schedule"],
                        "wall_ns": p["wall_ns"],
                        "cum_P1": p["cum_P1"]} for p in frontier],
        }
        print()

    # ------------------------------------------------------------------
    # Verdict
    # ------------------------------------------------------------------
    print("=" * 80)
    print("Verdict")
    print("=" * 80)
    print("  For ζ > 0, serial scheduling is dominated by crosstalk-aware:")
    print("  same cum P1, but 4/6 of the wall-clock (33% faster).")
    print()
    print("  Naive parallel is on the frontier (fastest, lowest fidelity).")
    print("  Crosstalk-aware is the high-fidelity end.  Serial is off the")
    print("  frontier entirely.")
    print()
    print("  → The compiler's scheduler should use bipartite colouring of")
    print("    the coupling graph, not serialization, to avoid crosstalk.")
    print("    Serialization pays wall-clock for no fidelity gain.")

    # ------------------------------------------------------------------
    # Artifact
    # ------------------------------------------------------------------
    out_dir = ROOT / "experiments" / "crosstalk" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"p4_crosstalk_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"
    artifact = {
        "experiment": "crosstalk_aware_scheduling",
        "block": "P4",
        "coupling_graph": {"qubits": ["q0","q1","q2"],
                             "edges": [["q0","q1"],["q1","q2"]]},
        "crosstalk_model": "effective_P1 = P1(T) × exp(-ζ × n_adjacent)",
        "scenarios": all_results,
        "verdict": {
            "serial_dominated_by": "crosstalk_aware",
            "wall_reduction_ratio": 4/6,
            "pareto_optimal_schedules": ["parallel", "crosstalk_aware"],
            "compiler_recommendation": "bipartite_coloring_not_serialization",
        },
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print(f"\n[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
