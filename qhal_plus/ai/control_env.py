"""Closed-loop environment: (amplitude_scale, beta) -> X-gate fidelity.

The reward now comes from a real RK4 integration of a driven 3-level
transmon under a Gaussian + DRAG pulse. It is no longer a toy.

What is real:
- 3-level transmon Hamiltonian with anharmonicity alpha.
- Gaussian envelope + DRAG quadrature correction.
- RK4 propagator over the pulse window.
- Leakage to |2> penalizes the reward.

What is NOT yet wired:
- The envelope is generated analytically here, not by the OpenQHAL
  compiler/scheduler. To close that gap, replace `simulate_x_gate`
  with a function that consumes per-channel I/Q samples produced by
  the existing backend pipeline and feeds them into the same integrator.
"""
from __future__ import annotations

from qhal_plus.simulation.pulse_sim import simulate_x_gate, x_gate_fidelity
from qhal_plus.simulation.noise_models import NoiseModel


class GateFidelityEnv:
    """Action = (amplitude_scale, beta). Reward = DRAG X-gate fidelity."""

    def __init__(
        self,
        noise_model: NoiseModel | None = None,
        T_ns: float = 15.0,
        alpha_rad_ns: float = -1.8849556,
        dt_ns: float = 0.1,
    ):
        # noise_model is currently unused by the pulse sim (leakage is
        # coherent). It is kept in the signature so the interface does not
        # change when T1/T2 are folded into the pulse propagator next.
        self.noise = noise_model
        self.T_ns = float(T_ns)
        self.alpha_rad_ns = float(alpha_rad_ns)
        self.dt_ns = float(dt_ns)

    def step(self, action) -> float:
        amp, beta = action
        U = simulate_x_gate(
            amplitude_scale=float(amp),
            beta=float(beta),
            T_ns=self.T_ns,
            alpha_rad_ns=self.alpha_rad_ns,
            dt_ns=self.dt_ns,
        )
        F_total, _F_coh, _P_leak = x_gate_fidelity(U)
        return F_total

    def breakdown(self, action) -> dict:
        amp, beta = action
        U = simulate_x_gate(
            amplitude_scale=float(amp),
            beta=float(beta),
            T_ns=self.T_ns,
            alpha_rad_ns=self.alpha_rad_ns,
            dt_ns=self.dt_ns,
        )
        F_total, F_coh, P_leak = x_gate_fidelity(U)
        return {"F_total": F_total, "F_coherent": F_coh, "P_leak": P_leak}

    def reset(self) -> None:
        return None
