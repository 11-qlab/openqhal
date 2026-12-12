"""NV model and compiler-bridge tests. No real qhal module required."""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.nv_model import (  # noqa: E402
    nv_from_calibration, nv_synthetic_x_pulse,
)
from qhal_plus.simulation import NoiseModel  # noqa: E402


def _trapz(y, dx: float) -> float:
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)
    if fn is None:
        raise AttributeError("neither np.trapezoid nor np.trapz available")
    return float(fn(y, dx=dx))
from qhal_plus.compiler_bridge import (  # noqa: E402
    load_waveform_npy, run_x_gate_from_compiler,
)


CAL_PATH = os.path.join(os.path.dirname(__file__), "..", "calibration",
                        "nv_template.json")


def test_calibration_parses_nv_schema():
    nv = nv_from_calibration(CAL_PATH, qubit=0)
    assert nv["rabi_hz"] == 10_000_000.0
    assert nv["t1_ns"] == 1_000_000.0
    assert nv["t2_ns"] == 100_000.0
    assert nv["drive_freq_hz"] == 2_870_000_000.0


def test_noise_model_parses_nv_calibration():
    import json
    with open(CAL_PATH) as f:
        cal = json.load(f)
    nm = NoiseModel.from_calibration(cal)
    assert nm.n_qubits == 2
    assert nm.for_qubit(0).t1_ns == 1_000_000.0
    assert nm.for_qubit(0).t2_ns == 100_000.0
    # pure dephasing should dominate over T1
    assert nm.for_qubit(0).pure_dephasing_rate() > 0


def test_synthetic_pi_pulse_gives_high_p1():
    nv = nv_from_calibration(CAL_PATH)
    i_s, q_s, dt = nv_synthetic_x_pulse(
        T_ns=200.0, n_samples=401, rabi_hz=nv["rabi_hz"],
        sigma_frac=nv["sigma_frac"],
    )
    result = run_x_gate_from_compiler(
        (i_s, q_s, dt),
        n_levels=2, alpha_rad_ns=0.0,
        t1_ns=nv["t1_ns"], t2_ns=nv["t2_ns"], dt_rk4=0.001,
    )
    assert result["P1_fidelity"] > 0.99, result["P1_fidelity"]
    assert result["P_leak"] == 0.0


def test_weak_pulse_gives_low_p1():
    """Explicit amplitude_scale=1.0 disables auto-pi-normalization, so the
    0.1x under-rotation is preserved and P1 stays low."""
    nv = nv_from_calibration(CAL_PATH)
    i_s, q_s, dt = nv_synthetic_x_pulse(
        T_ns=200.0, n_samples=401, rabi_hz=nv["rabi_hz"],
        sigma_frac=nv["sigma_frac"],
    )
    i_s = 0.1 * i_s  # under-rotated
    result = run_x_gate_from_compiler(
        (i_s, q_s, dt),
        n_levels=2, alpha_rad_ns=0.0,
        t1_ns=nv["t1_ns"], t2_ns=nv["t2_ns"], dt_rk4=0.001,
        amplitude_scale=1.0,  # explicit: no auto-pi-normalization
    )
    assert result["P1_fidelity"] < 0.1, result["P1_fidelity"]


def test_npy_roundtrip_two_columns():
    """(N, 2) npy: columns are [I, Q]. Exercises the loader end-to-end."""
    nv = nv_from_calibration(CAL_PATH)
    i_s, q_s, dt = nv_synthetic_x_pulse(
        T_ns=200.0, n_samples=401, rabi_hz=nv["rabi_hz"],
        sigma_frac=nv["sigma_frac"],
    )
    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as f:
        path = f.name
    try:
        np.save(path, np.stack([i_s, q_s], axis=1))
        wf = load_waveform_npy(path)
        assert wf["i"].shape == i_s.shape
        assert np.allclose(wf["i"], i_s)
        assert np.allclose(wf["q"], q_s)
        result = run_x_gate_from_compiler(
            path, dt_ns=dt, n_levels=2, alpha_rad_ns=0.0,
            t1_ns=nv["t1_ns"], t2_ns=nv["t2_ns"], dt_rk4=0.001,
        )
        assert result["P1_fidelity"] > 0.99, result["P1_fidelity"]
    finally:
        os.unlink(path)


def test_npy_multichannel_auto_picks_nonzero():
    """(N, 8) npy with I in col 0, Q in col 1, zeros elsewhere."""
    nv = nv_from_calibration(CAL_PATH)
    i_s, q_s, dt = nv_synthetic_x_pulse(
        T_ns=200.0, n_samples=401, rabi_hz=nv["rabi_hz"],
        sigma_frac=nv["sigma_frac"],
    )
    arr = np.zeros((len(i_s), 8))
    arr[:, 0] = i_s
    arr[:, 1] = q_s
    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as f:
        path = f.name
    try:
        np.save(path, arr)
        result = run_x_gate_from_compiler(
            path, dt_ns=dt, n_levels=2, alpha_rad_ns=0.0,
            t1_ns=nv["t1_ns"], t2_ns=nv["t2_ns"], dt_rk4=0.001,
        )
        assert result["P1_fidelity"] > 0.99, result["P1_fidelity"]
    finally:
        os.unlink(path)


def test_bridge_rejects_all_zero_channels():
    arr = np.zeros((100, 4))
    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as f:
        path = f.name
    try:
        np.save(path, arr)
        try:
            run_x_gate_from_compiler(path, dt_ns=1.0)
        except ValueError as e:
            assert "all channels are zero" in str(e)
        else:
            raise AssertionError("expected ValueError for all-zero channels")
    finally:
        os.unlink(path)



def test_complex_qhal_save_npy_layout():
    """qhal.save_npy emits (n_channels, n_samples) complex128.
    Verify the loader extracts the correct channel and I/Q parts."""
    n_samples = 50
    n_channels = 8
    t = np.arange(n_samples, dtype=float)
    sigma = 10.0
    env = np.exp(-((t - 25.0) ** 2) / (2 * sigma ** 2))
    arr = np.zeros((n_channels, n_samples), dtype=complex)
    arr[0, :] = env.astype(complex)  # channel 0 = I envelope, Q=0 (baseband)

    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as f:
        path = f.name
    try:
        np.save(path, arr)
        wf = load_waveform_npy(path)
        assert wf["i"].shape == (n_samples,), wf["i"].shape
        assert np.allclose(wf["i"], env), "extracted I should equal envelope"
        assert np.allclose(wf["q"], 0.0), "Q should be zero (baseband)"
    finally:
        os.unlink(path)


def test_complex_qhal_save_npy_pipeline():
    """Full pipeline on a compiler-shaped .npy: normalized Gaussian ->
    pi-normalize -> P1 near 1."""
    nv = nv_from_calibration(CAL_PATH)
    n_samples = 50
    n_channels = 8
    t = np.arange(n_samples, dtype=float)
    sigma = 10.0
    env = np.exp(-((t - 25.0) ** 2) / (2 * sigma ** 2))
    arr = np.zeros((n_channels, n_samples), dtype=complex)
    arr[0, :] = env.astype(complex)

    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as f:
        path = f.name
    try:
        np.save(path, arr)
        # Pi-normalization MUST use rectangle rule (matches the compiler).
        # Using _trapz here would produce pi_scale that is off by the
        # endpoint half-weight, which then fails the area_rad == pi check.
        from qhal_plus.amplitude_resolver import area_of
        dt_ns = 1.0
        area = area_of(env, np.zeros(len(env)), dt_ns=dt_ns)
        pi_scale = np.pi / area
        result = run_x_gate_from_compiler(
            path, dt_ns=dt_ns, n_levels=2, alpha_rad_ns=0.0,
            t1_ns=nv["t1_ns"], t2_ns=nv["t2_ns"],
            dt_rk4=0.001, amplitude_scale=pi_scale,
        )
        assert result["P1_fidelity"] > 0.99, result["P1_fidelity"]
        # area_rad = pi_scale * area_of(...) = pi by construction
        assert abs(result["area_rad"] - np.pi) < 1e-6, result["area_rad"]
    finally:
        os.unlink(path)

def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"\n{len(tests)} NV tests passed.")


if __name__ == "__main__":
    _run_all()
