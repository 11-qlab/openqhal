#!/usr/bin/env python3
"""DAC/clipping/quantization constraints for OpenQHAL waveforms.

Addresses §6: "Waveforms: Explicit clipping, quantization and DAC constraints."
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class DACSpec:
    bits: int = 14
    amplitude_min: float = -1.0
    amplitude_max: float = 1.0
    sample_rate_GHz: float = 2.0
    max_slew_per_sample: float = 0.5


def apply_dac(waveform: np.ndarray, dac: DACSpec) -> dict:
    """Quantize + clip. Returns dict with quantized array and diagnostics."""
    wf = np.asarray(waveform, dtype=float)
    lo, hi = dac.amplitude_min, dac.amplitude_max
    n_levels = 2 ** dac.bits
    lsb = (hi - lo) / (n_levels - 1)

    clipped = np.clip(wf, lo, hi)
    n_clipped = int(np.sum(wf != clipped))
    idx = np.round((clipped - lo) / lsb).astype(int)
    quantized = lo + idx * lsb

    err = float(np.max(np.abs(quantized - clipped))) if len(wf) else 0.0
    return {
        "quantized": quantized,
        "n_clipped": n_clipped,
        "clip_fraction": float(n_clipped / max(len(wf), 1)),
        "max_abs_error": err,
        "lsb": lsb,
    }


def check_antialias(waveform: np.ndarray, dt_ns: float, dac: DACSpec) -> dict:
    """Check spectral energy above Nyquist."""
    wf = np.asarray(waveform, dtype=float)
    n = len(wf)
    if n < 4:
        return {"ok": True, "nyquist_fraction": 0.0, "peak_freq_MHz": 0.0}
    spec = np.abs(np.fft.rfft(wf))
    freqs = np.fft.rfftfreq(n, d=dt_ns) * 1000.0
    nyquist_MHz = 1000.0 / (2.0 * dt_ns)
    above = freqs > 0.9 * nyquist_MHz
    total = float(np.sum(spec**2))
    above_p = float(np.sum(spec[above]**2)) if np.any(above) else 0.0
    frac = above_p / max(total, 1e-30)
    return {
        "ok": frac < 0.01,
        "nyquist_fraction": frac,
        "peak_freq_MHz": float(freqs[np.argmax(spec)]),
        "nyquist_MHz": nyquist_MHz,
    }


def check_discontinuities(waveform: np.ndarray, dac: DACSpec) -> dict:
    wf = np.asarray(waveform, dtype=float)
    if len(wf) < 2:
        return {"ok": True, "max_jump": 0.0, "n_violations": 0}
    jumps = np.abs(np.diff(wf))
    violations = np.where(jumps > dac.max_slew_per_sample)[0]
    return {
        "ok": len(violations) == 0,
        "max_jump": float(jumps.max()) if len(jumps) else 0.0,
        "n_violations": int(len(violations)),
    }


def diagnose(waveform: np.ndarray, dt_ns: float, dac: DACSpec) -> dict:
    applied = apply_dac(waveform, dac)
    aa = check_antialias(waveform, dt_ns, dac)
    disc = check_discontinuities(waveform, dac)
    return {
        "dac_applied": applied,
        "antialias": aa,
        "discontinuities": disc,
        "overall_ok": bool(aa["ok"] and disc["ok"]),
    }
