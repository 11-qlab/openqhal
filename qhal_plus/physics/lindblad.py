"""Lindblad collapse operators for a transmon under T1/T2 decoherence.

Conventions (verified by tests/test_ground_truth.py):
- Dissipator: dρ/dt = Σ_k (L_k ρ L_k† − ½{L_k† L_k, ρ}).
- T1: L1 = sqrt(1/T1) a, a = Σ sqrt(i+1)|i><i+1|.
- Pure dephasing rate: γφ = 1/T2 − 1/(2 T1)  (standard).
- Dephasing op: σ_z → 2n − I with n = diag(0, 1, ..., n−1).
  For 2-level this reduces to diag(−1, 1) = σ_z.
- Rate: Lφ = sqrt(γφ/2) (2n − I), giving ρ_01 decay rate γφ.

Combined coherence rate = 1/(2 T1) + γφ = 1/T2 exactly.
"""
from __future__ import annotations

import math
from typing import List

import numpy as np


def transmon_lowering(n_levels: int = 3) -> np.ndarray:
    a = np.zeros((n_levels, n_levels), dtype=complex)
    for i in range(n_levels - 1):
        a[i, i + 1] = math.sqrt(i + 1.0)
    return a


def transmon_collapse_operators(
    n_levels: int, t1_ns: float, t2_ns: float,
) -> List[np.ndarray]:
    """Return [L1, Lφ] (whichever apply). T1/T2 <= 0 disables that axis."""
    ops: List[np.ndarray] = []
    a = transmon_lowering(n_levels)
    if t1_ns > 0:
        ops.append(math.sqrt(1.0 / t1_ns) * a)
    if t2_ns > 0:
        gamma_phi = max(1.0 / t2_ns - 0.5 / t1_ns, 0.0) if t1_ns > 0 \
                    else 1.0 / t2_ns
        if gamma_phi > 0:
            n_op = np.diag(np.arange(n_levels, dtype=float)).astype(complex)
            sigma_z_ext = 2.0 * n_op - np.eye(n_levels, dtype=complex)
            ops.append(math.sqrt(0.5 * gamma_phi) * sigma_z_ext)
    return ops
