"""Calibration-driven noise models.

Every noise parameter must originate from the existing OpenQHAL calibration
JSON. There is deliberately no way to configure a toy noise model without
going through `NoiseModel.from_calibration`.

Supported calibration layouts (tolerant):
  {"qubits": [{"id": 0, "t1_ns": ..., "t2_ns": ...}, ...]}
  {"qubits": {"0": {...}, "1": {...}}}
  {"0": {"t1_ns": ...}, ...}
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np


@dataclass
class QubitNoise:
    """Per-qubit decoherence parameters. Zero means 'no noise on this axis'."""
    t1_ns: float = 0.0
    t2_ns: float = 0.0
    leakage: float = 0.0  # reserved for Phase 1B

    def pure_dephasing_rate(self) -> float:
        """gamma_phi = 1/T2 - 1/(2 T1). Returns 0 if undefined."""
        if self.t2_ns <= 0:
            return 0.0
        if self.t1_ns > 0:
            return max(1.0 / self.t2_ns - 0.5 / self.t1_ns, 0.0)
        return 1.0 / self.t2_ns


@dataclass
class NoiseModel:
    qubits: Dict[int, QubitNoise] = field(default_factory=dict)
    n_qubits: int = 0
    source: str = "unknown"

    @classmethod
    def from_calibration(cls, cal: dict, source: str = "calibration") -> "NoiseModel":
        raw = cal.get("qubits", cal)
        if isinstance(raw, dict):
            items = [(int(k), v) for k, v in raw.items()]
        elif isinstance(raw, list):
            items = [(int(q.get("id", i)), q) for i, q in enumerate(raw)]
        else:
            raise ValueError(f"Unsupported calibration layout: {type(raw).__name__}")

        model = cls(source=source)
        for qid, spec in items:
            if not isinstance(spec, dict):
                raise ValueError(f"Qubit {qid} spec is not a dict: {spec!r}")
            model.qubits[qid] = QubitNoise(
                t1_ns=float(spec.get("t1_ns", spec.get("T1_ns", 0.0)) or 0.0),
                t2_ns=float(spec.get("t2_ns", spec.get("T2_ns", 0.0)) or 0.0),
                leakage=float(spec.get("leakage", 0.0) or 0.0),
            )
        model.n_qubits = (max(model.qubits) + 1) if model.qubits else 0
        return model

    def for_qubit(self, qid: int) -> QubitNoise:
        return self.qubits.get(qid, QubitNoise())


# ---- Kraus operators ---------------------------------------------------------

def amplitude_damping_kraus(gamma: float) -> List[np.ndarray]:
    """T1 relaxation. gamma is the probability of |1> -> |0> in this step."""
    if gamma <= 0.0:
        return [np.eye(2, dtype=complex)]
    gamma = min(gamma, 1.0)
    k0 = np.array([[1.0, 0.0],
                   [0.0, math.sqrt(1.0 - gamma)]], dtype=complex)
    k1 = np.array([[0.0, math.sqrt(gamma)],
                   [0.0, 0.0]], dtype=complex)
    return [k0, k1]


def phase_damping_kraus(lam: float) -> List[np.ndarray]:
    """Pure dephasing. lam = 1 - exp(-t/T_phi)."""
    if lam <= 0.0:
        return [np.eye(2, dtype=complex)]
    lam = min(lam, 1.0)
    k0 = np.array([[1.0, 0.0],
                   [0.0, math.sqrt(1.0 - lam)]], dtype=complex)
    k1 = np.array([[0.0, 0.0],
                   [0.0, math.sqrt(lam)]], dtype=complex)
    return [k0, k1]
