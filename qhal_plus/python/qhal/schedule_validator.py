#!/usr/bin/env python3
"""Schedule validation — resource conflicts and timing constraints.

Addresses §6: "Scheduler: Resource-conflict and timing validation."
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Gate:
    qubit: str
    t_start_ns: float
    t_duration_ns: float
    name: str = ""


@dataclass
class ScheduleViolation:
    code: str
    severity: str
    message: str
    gates_involved: list[str]


def _overlaps(a: Gate, b: Gate) -> bool:
    return (a.t_start_ns < b.t_start_ns + b.t_duration_ns
            and b.t_start_ns < a.t_start_ns + a.t_duration_ns)


def _adjacent(q1: str, q2: str, coupling_graph: set) -> bool:
    pair = tuple(sorted([q1, q2]))
    return pair in coupling_graph


def validate_schedule(
    gates: list[Gate],
    coupling_graph: set,
    min_separation_ns: float = 0.0,
) -> dict:
    violations: list[ScheduleViolation] = []
    n = len(gates)
    n_parallel = 0

    for i in range(n):
        gi = gates[i]
        overlapping = False
        for j in range(i + 1, n):
            gj = gates[j]
            if not _overlaps(gi, gj):
                continue
            overlapping = True

            if gi.qubit == gj.qubit:
                violations.append(ScheduleViolation(
                    "E-SQ-1", "error",
                    f"Overlapping gates on qubit {gi.qubit}: "
                    f"[{gi.t_start_ns:.1f}, {gi.t_start_ns+gi.t_duration_ns:.1f}] vs "
                    f"[{gj.t_start_ns:.1f}, {gj.t_start_ns+gj.t_duration_ns:.1f}]",
                    [f"g{i}({gi.name})", f"g{j}({gj.name})"]))
            elif _adjacent(gi.qubit, gj.qubit, coupling_graph):
                violations.append(ScheduleViolation(
                    "W-ADJ-1", "warning",
                    f"Adjacent qubits {gi.qubit}/{gj.qubit} overlap at "
                    f"t={gi.t_start_ns:.1f} ns (crosstalk risk)",
                    [f"g{i}({gi.name})", f"g{j}({gj.name})"]))

        if overlapping:
            n_parallel += 1

    if min_separation_ns > 0:
        by_qubit: dict[str, list[Gate]] = {}
        for g in gates:
            by_qubit.setdefault(g.qubit, []).append(g)
        for q, gs in by_qubit.items():
            gs_sorted = sorted(gs, key=lambda g: g.t_start_ns)
            for i in range(len(gs_sorted) - 1):
                gap = (gs_sorted[i + 1].t_start_ns
                       - (gs_sorted[i].t_start_ns + gs_sorted[i].t_duration_ns))
                if gap < min_separation_ns - 1e-6:
                    violations.append(ScheduleViolation(
                        "E-SEP-1", "error",
                        f"Qubit {q}: gap {gap:.2f} ns < min_sep "
                        f"{min_separation_ns:.2f} ns",
                        [gs_sorted[i].name, gs_sorted[i + 1].name]))

    total_wall = max((g.t_start_ns + g.t_duration_ns for g in gates),
                     default=0.0)
    errors = [v for v in violations if v.severity == "error"]

    return {
        "valid": len(errors) == 0,
        "violations": [
            {"code": v.code, "severity": v.severity,
             "message": v.message, "gates": v.gates_involved}
            for v in violations
        ],
        "total_wall_ns": float(total_wall),
        "n_gates": n,
        "n_parallel": n_parallel,
    }


def validate_c2_artifact(artifact: dict) -> dict:
    """Validate a reconstructed schedule implied by a C2 v2 artifact."""
    scenarios = artifact.get("scenarios", [])
    all_valid = True
    per_scenario = []
    for sc in scenarios:
        N = sc["N"]
        W = sc["W"]
        n_layers = sc["n_layers"]
        gates = []
        t_star = 8.0
        for layer in range(n_layers):
            for w in range(W):
                gates.append(Gate(
                    qubit=f"q{w}",
                    t_start_ns=layer * t_star,
                    t_duration_ns=t_star,
                    name=f"L{layer}_{w}",
                ))
        coupling = {(f"q{i}", f"q{i+1}") for i in range(W - 1)}
        result = validate_schedule(gates, coupling)
        per_scenario.append({
            "N": N, "W": W, "valid": result["valid"],
            "n_parallel": result["n_parallel"],
            "n_violations": len(result["violations"]),
        })
        all_valid = all_valid and result["valid"]
    return {"valid": all_valid, "per_scenario": per_scenario}
