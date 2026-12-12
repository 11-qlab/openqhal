"""DRAG optimization under T1/T2 drift.

Uses the Phase 1A realistic single-qubit X-gate pulse model
(simulate_x_gate_lindblad) as the objective. Parameters:
  (amplitude_scale, drag_beta) — 2D; duration fixed at `T_ns`.

Under T1/T2 drift, decoherence during the pulse changes. DRAG is
designed to suppress coherent leakage, not decoherence, so for short
pulses (T << T2) it is expected to be drift-robust. This environment
measures that honestly.

For longer pulses where decoherence matters, the same framework can
optimize over (amplitude_scale, drag_beta, duration).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from qhal_plus.simulation.pulse_sim import (
    simulate_x_gate_lindblad, x_gate_state_fidelity,
)


class DriftEnv:
    """CMA-ES objective: -E_drift[P1_fidelity] for single-qubit X gate."""

    def __init__(
        self,
        t1_nom_ns: float = 60_000.0,
        t2_nom_ns: float = 90_000.0,
        alpha_rad_ns: float = -1.885,
        T_ns: float = 15.0,
        drift_sigma: float = 0.10,
        n_drift: int = 4,
        seed: int = 0,
        dt_ns: float = 0.005,
    ):
        self.t1_nom = float(t1_nom_ns)
        self.t2_nom = float(t2_nom_ns)
        self.alpha_rad_ns = float(alpha_rad_ns)
        self.T_ns = float(T_ns)
        self.drift_sigma = float(drift_sigma)
        self.n_drift = int(n_drift)
        self.rng = np.random.default_rng(seed)
        self.dt_ns = float(dt_ns)

    def expected_fidelity(
        self, amplitude_scale: float, drag_beta: float,
    ) -> float:
        fids = []
        for _ in range(self.n_drift):
            d1 = 1.0 + self.rng.normal(0.0, self.drift_sigma)
            d2 = 1.0 + self.rng.normal(0.0, self.drift_sigma)
            rho = simulate_x_gate_lindblad(
                amplitude_scale=amplitude_scale,
                beta=drag_beta,
                T_ns=self.T_ns,
                alpha_rad_ns=self.alpha_rad_ns,
                dt_ns=self.dt_ns,
                n_levels=3,
                t1_ns=max(1.0, self.t1_nom * d1),
                t2_ns=max(1.0, self.t2_nom * d2),
            )
            fids.append(x_gate_state_fidelity(rho, target=1))
        return float(np.mean(fids))

    def objective(self, x: np.ndarray) -> float:
        amp = float(x[0])
        beta = float(x[1])
        if not (0.85 <= amp <= 1.15):
            return 1.0
        if not (-0.5 <= beta <= 1.5):
            return 1.0
        return -self.expected_fidelity(amp, beta)

    def nominal(self) -> Tuple[float, float]:
        return (1.00, 0.50)
