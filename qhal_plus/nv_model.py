"""NV-center (nitrogen-vacancy) effective 2-level model.

THE CALIBRATION SCHEMA IS A TRANSMON TEMPLATE REPURPOSED FOR NV.

Observed in calibration/nv_template.json:
    drive_freq_hz = 2.87e9   # zero-field splitting D (ms=0 <-> ms=-1)
    anharm_hz     = 2.87e9   # SAME AS drive_freq_hz. This is NOT an
                             # anharmonicity. Do NOT pass as alpha_rad_ns.
    rabi_hz       = 10e6     # drive strength
    t1_ns         = 1e6      # 1 ms longitudinal relaxation
    t2_ns         = 1e5      # 100 us coherence
    drag_beta     = 0.5      # meaningless for NV; ignore

Implication:
- Correct pulse model: n_levels=2, alpha_rad_ns=0.
- The `drag_beta` in calibration will cause the compiler to emit a nonzero
  Q channel. That Q channel is a real physical drive in a 2-level system
  (it rotates around a different axis), NOT a leakage correction. Whether
  it helps or hurts fidelity is a real experimental question — and is
  exactly what the closed-loop reward should measure.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Union

import numpy as np


def nv_from_calibration(cal_path: Union[str, Path], qubit: int = 0) -> dict:
    """Parse calibration/nv_template.json into an NV parameter dict."""
    with Path(cal_path).open() as f:
        cal = json.load(f)
    qs = cal.get("qubits", {})
    spec = qs.get(str(qubit)) or qs.get(qubit)
    if spec is None:
        raise KeyError(f"qubit {qubit} not found in {cal_path}")
    return {
        "qubit": qubit,
        "drive_freq_hz": float(spec.get("drive_freq_hz", 0.0)),
        "rabi_hz": float(spec.get("rabi_hz", 0.0)),
        "t1_ns": float(spec.get("t1_ns", 0.0)),
        "t2_ns": float(spec.get("t2_ns", 0.0)),
        "sigma_frac": float(spec.get("sigma_frac", 0.25)),
        # Drag beta preserved for reference but NOT used by the NV physics.
        "drag_beta_in_calibration": float(spec.get("drag_beta", 0.0)),
    }


def nv_x_pulse_amplitude(T_ns: float, sigma_frac: float, rabi_hz: float) -> float:
    """Peak Omega_I (rad/ns) so a truncated Gaussian has pulse area pi.

    Gives Omega_peak = rabi_rad_ns * (pi / rabi_rad_ns * T_eff)^{-1}
                     = pi / (sigma sqrt(2 pi) erf(T / (2 sigma sqrt 2)))

    where rabi_hz sets the *reference* Rabi rate; the returned amplitude
    scales proportionally so that `amplitude_scale=1.0` is a pi pulse.
    """
    sigma = sigma_frac * T_ns
    erf_arg = T_ns / (2.0 * sigma * math.sqrt(2.0))
    return math.pi / (sigma * math.sqrt(2.0 * math.pi) * math.erf(erf_arg))


def nv_synthetic_x_pulse(
    T_ns: float,
    n_samples: int,
    rabi_hz: float,
    sigma_frac: float = 0.25,
    drag_beta: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Analytic Gaussian (optionally DRAG) NV pulse for reference/tests.

    Returns (i_samples, q_samples, dt_ns) with dt = T / (n_samples - 1).

    For NV, drag_beta > 0 injects a quadrature that would be a DRAG
    correction for a transmon. In NV it acts as an extra sigma_y rotation
    and generally *degrades* fidelity. Keep drag_beta=0 for the reference.
    """
    A = nv_x_pulse_amplitude(T_ns, sigma_frac, rabi_hz)
    sigma = sigma_frac * T_ns
    times = np.linspace(0.0, T_ns, n_samples)
    i_s = A * np.exp(-((times - 0.5 * T_ns) ** 2) / (2.0 * sigma * sigma))
    if drag_beta == 0.0:
        q_s = np.zeros_like(i_s)
    else:
        # Same convention as transmon drag_envelope, but no alpha dependence:
        # treat drag_beta as an absolute Q scale for NV reference only.
        doi = -A * (times - 0.5 * T_ns) / (sigma * sigma) * \
              np.exp(-((times - 0.5 * T_ns) ** 2) / (2.0 * sigma * sigma))
        q_s = drag_beta * doi
    dt = T_ns / (n_samples - 1)
    return i_s, q_s, dt
