"""Amplitude resolver tests. No stubs, real assertions."""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.amplitude_resolver import area_of, resolve_pi_scale, _trapz  # noqa: E402


def test_area_of_square_pulse_rectangle_rule():
    """Rectangle rule on 101 ones at dt=1 is 101 (every sample counts
    with full weight). This matches envelope.cpp::pulse_area."""
    i = np.ones(101)
    q = np.zeros(101)
    area = area_of(i, q, dt_ns=1.0)
    assert abs(area - 101.0) < 1e-9


def test_area_of_matches_compiler_rectangle_convention():
    """For a symmetric Gaussian truncated at the tails, the rectangle
    and trapezoid rules differ by the endpoint half-weight correction.
    Both are legitimate; we use rectangle to match the C++ compiler."""
    n = 50
    sigma = 10.0
    t = np.arange(n, dtype=float)
    env = np.exp(-((t - (n - 1) / 2.0) ** 2) / (2 * sigma ** 2))
    q = np.zeros(n)
    rect = area_of(env, q, dt_ns=1.0)
    trap = float(np.sqrt(
        _trapz(env, dx=1.0) ** 2 + _trapz(q, dx=1.0) ** 2
    ))
    # Rectangle includes endpoints at full weight, so rect >= trap
    assert rect > trap
    # Difference is exactly 0.5 * (env[0] + env[-1]) * dt
    expected_diff = 0.5 * (env[0] + env[-1]) * 1.0
    assert abs((rect - trap) - expected_diff) < 1e-9


def test_resolve_makes_area_pi():
    i = np.ones(101)
    q = np.zeros(101)
    scale, meta = resolve_pi_scale(None, i, q, dt_ns=1.0)
    assert abs(meta["area_raw"] * scale - math.pi) < 1e-12
    assert abs(meta["area_after"] - math.pi) < 1e-12


def test_resolve_rejects_zero_waveform():
    i = np.zeros(10)
    q = np.zeros(10)
    try:
        resolve_pi_scale(None, i, q, dt_ns=1.0)
    except ValueError as e:
        assert "zero" in str(e)
    else:
        raise AssertionError("expected ValueError for zero waveform")


def test_resolve_rabi_metadata():
    cal = {"qubits": {"0": {"rabi_hz": 10e6}}}
    i = np.ones(11)
    q = np.zeros(11)
    scale, meta = resolve_pi_scale(cal, i, q, dt_ns=1.0)
    assert meta["rabi_hz"] == 10e6
    assert "peak_if_rabi_units_rad_ns" in meta
    expected_peak = 2 * math.pi * 10e6 * 1e-9
    assert abs(meta["peak_if_rabi_units_rad_ns"] - expected_peak) < 1e-12
    # Rectangle rule on 11 ones at dt=1 -> area_raw = 11 exactly
    assert abs(meta["area_raw"] - 11.0) < 1e-9
    assert abs(meta["physical_area_if_rabi_units"] - 11 * expected_peak) < 1e-12


def test_resolve_no_cal_still_works():
    i = np.ones(11)
    q = np.zeros(11)
    scale, meta = resolve_pi_scale(None, i, q, dt_ns=1.0)
    assert "rabi_hz" not in meta
    assert abs(meta["area_raw"] * scale - math.pi) < 1e-12


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"\n{len(tests)} amplitude tests passed.")


if __name__ == "__main__":
    _run_all()
