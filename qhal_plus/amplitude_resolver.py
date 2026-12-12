"""Resolve the amplitude scale that turns a rendered qhal envelope into a
true pi pulse for the Python bridge.

Context (from reading src/core/compiler.cpp and src/core/waveform.cpp):
  - compiler.cpp emits p.amplitude = 1.0 (peak-normalized)
  - compiler computes duration from rabi_hz assuming a SQUARE pulse
  - normalize_for_angle() exists but is never called
  - all backends upload() the samples verbatim (no scaling)

Therefore the file itself has NO physical amplitude. The bridge (which
treats sample values as rad/ns when simulating) must apply:
    amplitude_scale = pi / integral(|I + iQ|)
to make the pulse a genuine pi rotation.

The function reports what hardware would physically do under the two
plausible conventions, so hardware mismatch can be diagnosed later.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np


def _trapz(y, dx: float) -> float:
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)
    if fn is None:
        raise AttributeError("neither np.trapezoid nor np.trapz available")
    return float(fn(y, dx=dx))


def area_of(i: np.ndarray, q: np.ndarray, dt_ns: float) -> float:
    """Match envelope.cpp::pulse_area EXACTLY: sum(sqrt(i²+q²)) * dt.

    The compiler sums |complex sample| = sqrt(i²+q²) per sample, then
    multiplies by dt. That is not the same as sqrt(sum|i|² + sum|q|²)
    when |q| != 0 and varies (DRAG). Using the exact compiler formula
    guarantees pi_scale == 1.0 when normalize_for_angle already made
    the area pi.
    """
    i = np.asarray(i, dtype=float)
    q = np.asarray(q, dtype=float)
    return float(np.sum(np.sqrt(i * i + q * q)) * dt_ns)


def resolve_pi_scale(
    cal: Optional[dict],
    i: np.ndarray,
    q: np.ndarray,
    dt_ns: float,
    qubit: int = 0,
) -> tuple[float, dict]:
    """Return (amplitude_scale, metadata).

    amplitude_scale makes integral(|I+iQ|) equal pi under the bridge's
    convention (sample value == rad/ns drive). metadata explains the
    physical interpretations of what the raw file means.
    """
    area_raw = area_of(i, q, dt_ns)
    if area_raw < 1e-15:
        raise ValueError("waveform area is zero; nothing to normalize")
    scale = math.pi / area_raw

    meta: dict = {
        "area_raw": area_raw,
        "area_after": math.pi,
        "scale": scale,
    }

    if cal is not None:
        qs = cal.get("qubits", cal)
        spec = qs.get(str(qubit)) or qs.get(qubit) or {}
        rabi_hz = float(spec.get("rabi_hz", 0.0) or 0.0)
        meta["rabi_hz"] = rabi_hz
        if rabi_hz > 0:
            # If hardware treats peak=1.0 as "one Rabi rate"
            peak_rabi_rad_ns = 2.0 * math.pi * rabi_hz * 1e-9
            meta["peak_if_rabi_units_rad_ns"] = peak_rabi_rad_ns
            meta["physical_area_if_rabi_units"] = area_raw * peak_rabi_rad_ns
            # If hardware treats samples as already rad/ns
            meta["physical_area_if_rad_per_ns"] = area_raw

    return scale, meta
