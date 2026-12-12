"""Pulse-level QEC: per-CNOT error from compiled DRAG pulses.

Two models compared:

  COMPILED (n_levels=3): real transmon Lindblad during the pulse.
    Captures DRAG leakage to |2> + T1/T2 during pulse.

  IDEAL (n_levels=2): 2-level qubit Lindblad during the pulse.
    Captures T1/T2 during pulse, ZERO leakage.

The difference is EXACTLY the DRAG-leakage contribution to gate error,
which the standard "ideal gate + post-pulse Kraus" model misses.
"""
from __future__ import annotations

import math

import numpy as np


def x_gate_error(T_ns: float, t1_ns: float, t2_ns: float,
                 alpha_rad_ns: float, n_levels: int,
                 beta: float = 0.5, dt_ns: float = 0.005) -> float:
    """Per-X-gate error from Lindblad pulse simulation."""
    from qhal_plus.simulation.pulse_sim import (
        simulate_x_gate_lindblad, x_gate_breakdown,
    )
    rho = simulate_x_gate_lindblad(
        amplitude_scale=1.0, beta=beta, T_ns=T_ns,
        alpha_rad_ns=alpha_rad_ns, dt_ns=dt_ns,
        n_levels=n_levels, t1_ns=t1_ns, t2_ns=t2_ns,
    )
    return 1.0 - x_gate_breakdown(rho)["P1"]


def cz_gate_error_ideal(T_ns: float, t1_ns: float, t2_ns: float) -> float:
    """Post-pulse Kraus over T_ns on 2 qubits. No leakage."""
    p_q = 1.0 - math.exp(-T_ns / t1_ns) * math.exp(-T_ns / t2_ns)
    return 1.0 - (1.0 - p_q) ** 2


def cnot_error_from_gates(p_h: float, p_cz: float) -> float:
    """CNOT = H·CZ·H. Combine per-gate errors multiplicatively."""
    return 1.0 - (1.0 - p_h) ** 2 * (1.0 - p_cz)


def p_cnot_compiled(T_h_ns: float, T_cz_ns: float,
                    t1_ns: float, t2_ns: float,
                    alpha_rad_ns: float) -> dict:
    """Pulse-level CNOT error: X gates use 3-level (leakage)."""
    p_h = x_gate_error(T_h_ns, t1_ns, t2_ns, alpha_rad_ns, n_levels=3)
    p_cz = cz_gate_error_ideal(T_cz_ns, t1_ns, t2_ns)
    return {
        "p_h": p_h,
        "p_cz": p_cz,
        "p_cnot": cnot_error_from_gates(p_h, p_cz),
    }


def p_cnot_ideal(T_h_ns: float, T_cz_ns: float,
                 t1_ns: float, t2_ns: float,
                 alpha_rad_ns: float) -> dict:
    """Ideal-CNOT model: X gates use 2-level (no leakage)."""
    p_h = x_gate_error(T_h_ns, t1_ns, t2_ns, alpha_rad_ns, n_levels=2)
    p_cz = cz_gate_error_ideal(T_cz_ns, t1_ns, t2_ns)
    return {
        "p_h": p_h,
        "p_cz": p_cz,
        "p_cnot": cnot_error_from_gates(p_h, p_cz),
    }
