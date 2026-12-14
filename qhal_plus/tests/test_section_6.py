#!/usr/bin/env python3
"""Tests for §6 infrastructure modules."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from qhal.calibration_schema import validate_data
from qhal.waveform_constraints import DACSpec, apply_dac, check_antialias
from qhal.schedule_validator import Gate, validate_schedule
from qhal.raw_shots import save_raw_shots, load_raw_shots
from qhal.benchmarks import benchmark


def test_calibration_schema_valid():
    data = {
        "schema_version": "1.0",
        "device_type": "transmon",
        "units": {"frequency": "GHz", "time": "ns"},
        "parameters": {
            "qubit_frequency_GHz": 5.0,
            "anharmonicity_GHz": -0.33,
            "T1_ns": 100000.0, "T2_ns": 80000.0,
            "drag_beta": 0.5,
        },
    }
    r = validate_data(data)
    assert r.valid, f"expected valid, got errors: {r.errors}"


def test_calibration_schema_missing_field():
    data = {"schema_version": "1.0", "device_type": "transmon",
            "units": {"frequency": "GHz", "time": "ns"},
            "parameters": {"qubit_frequency_GHz": 5.0}}
    r = validate_data(data)
    assert not r.valid


def test_calibration_schema_physics_violation():
    data = {
        "schema_version": "1.0", "device_type": "transmon",
        "units": {"frequency": "GHz", "time": "ns"},
        "parameters": {
            "qubit_frequency_GHz": 5.0, "anharmonicity_GHz": -0.33,
            "T1_ns": 100.0, "T2_ns": 500.0,
        },
    }
    r = validate_data(data)
    assert r.valid
    assert any(w.code == "W003" for w in r.warnings)


def test_dac_clipping():
    wf = np.array([0.5, -0.5, 2.0, -3.0, 0.0])
    dac = DACSpec(bits=14, amplitude_min=-1.0, amplitude_max=1.0,
                  sample_rate_GHz=2.0)
    r = apply_dac(wf, dac)
    assert r["n_clipped"] == 2
    assert np.max(np.abs(r["quantized"])) <= 1.0 + 1e-9


def test_dac_quantization():
    wf = np.array([0.0, 0.3, 0.6, 0.9])
    dac = DACSpec(bits=8)
    r = apply_dac(wf, dac)
    assert r["max_abs_error"] <= r["lsb"] * 0.5 + 1e-9


def test_antialias_clean_signal():
    t = np.linspace(0, 6, 1200)
    wf = np.exp(-0.5 * ((t - 3) / 1.0)**2) * 0.5
    dac = DACSpec(sample_rate_GHz=2.0)
    r = check_antialias(wf, dt_ns=0.005, dac=dac)
    assert r["ok"], f"clean signal flagged: {r}"


def test_antialias_undersampled():
    t = np.linspace(0, 1, 20)
    wf = np.sin(2 * np.pi * 50 * t)
    dac = DACSpec(sample_rate_GHz=2.0)
    r = check_antialias(wf, dt_ns=0.0526, dac=dac)
    assert not r["ok"], f"undersampled signal not flagged: {r}"


def test_schedule_valid():
    gates = [
        Gate("q0", 0.0, 8.0, "g1"), Gate("q1", 0.0, 8.0, "g2"),
        Gate("q0", 8.0, 8.0, "g3"), Gate("q1", 8.0, 8.0, "g4"),
    ]
    coupling = {("q0", "q1")}
    r = validate_schedule(gates, coupling)
    assert r["valid"]
    assert any(v["severity"] == "warning" for v in r["violations"])


def test_schedule_same_qubit_overlap_error():
    gates = [Gate("q0", 0.0, 8.0, "g1"), Gate("q0", 4.0, 8.0, "g2")]
    r = validate_schedule(gates, set())
    assert not r["valid"]
    assert any(v["code"] == "E-SQ-1" for v in r["violations"])


def test_raw_shots_roundtrip():
    import tempfile
    tmp_dir = Path(tempfile.mkdtemp())
    try:
        shots = np.array([0, 1, 1, 0, 1, 1, 1, 0, 1, 1], dtype=bool)
        p = tmp_dir / "shots.npz"
        save_raw_shots(p, shots, metadata={"seed": 42})
        loaded, meta = load_raw_shots(p)
        assert np.array_equal(loaded, shots)
        assert meta["seed"] == 42
        assert abs(meta["P1"] - 0.7) < 1e-9
    finally:
        import shutil
        shutil.rmtree(tmp_dir)


def test_benchmark_ci():
    def fn(seed):
        return 1.0 + 0.01 * (seed % 5)
    r = benchmark(fn, n_seeds=10, base_seed=0)
    assert r.n_seeds == 10
    assert 1.0 <= r.mean <= 1.04
    assert r.ci_95_low < r.mean < r.ci_95_high


if __name__ == "__main__":
    import inspect
    tests = [(n, f) for n, f in inspect.getmembers(sys.modules[__name__])
             if n.startswith("test_") and callable(f)]
    passed = failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {name}: {e}")
            failed += 1
        except Exception as e:
            print(f"  ERR   {name}: {type(e).__name__}: {e}")
            failed += 1
    print(f"\n{passed}/{passed + failed} passed")
    sys.exit(0 if failed == 0 else 1)
