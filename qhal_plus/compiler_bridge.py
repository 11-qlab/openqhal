"""Bridge: OpenQHAL scheduler Waveform -> density matrix.

Handles the real qhal.save_npy output: shape=(n_channels, n_samples),
dtype=complex128, entries are I + 1j*Q. This layout is what
`qhal.save_npy(qhal.render(prog))` actually emits, verified by the
inspect_npy diagnostic in /tmp/full_api_log.txt.

Also handles the synthetic test layouts (N,2) real, dict, npz, raw.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np

from qhal_plus.simulation.pulse_sim import (
    simulate_x_gate_from_samples, x_gate_breakdown, x_gate_state_fidelity,
)


WaveformDict = Dict[str, Union[np.ndarray, float, str]]

def _trapz(y, dx: float) -> float:
    """NumPy 2.x dropped np.trapz; use np.trapezoid when available."""
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)
    if fn is None:
        raise AttributeError("neither np.trapezoid nor np.trapz is available")
    return float(fn(y, dx=dx))




# ---- diagnostic ------------------------------------------------------------

def inspect_npy(path: Union[str, Path]) -> None:
    path = Path(path)
    print(f"== {path} ==")
    if not path.exists():
        print("  FILE NOT FOUND"); return
    print(f"  size: {path.stat().st_size} bytes")
    try:
        data = np.load(path, allow_pickle=True)
    except Exception as e:
        print(f"  np.load failed: {type(e).__name__}: {e}"); return

    if isinstance(data, np.lib.npyio.NpzFile):
        print(f"  NPZ. Keys: {list(data.keys())}")
        for k in data.keys():
            print(f"    {k}: shape={data[k].shape} dtype={data[k].dtype}")
        return
    if isinstance(data, dict):
        print(f"  dict keys: {list(data.keys())}")
        for k, v in data.items():
            if isinstance(v, np.ndarray):
                print(f"    {k}: shape={v.shape} dtype={v.dtype}")
            else:
                print(f"    {k}: {type(v).__name__} = {v!r}")
        return
    if isinstance(data, np.ndarray):
        print(f"  ndarray shape={data.shape} dtype={data.dtype}")
        if data.dtype.names:
            print(f"  structured fields: {data.dtype.names}")
            return
        if data.ndim == 2:
            if np.iscomplexobj(data):
                # Treat as (n_channels, n_samples) or (n_samples, n_channels)
                if data.shape[0] <= data.shape[1]:
                    print(f"  interpretation: (n_channels={data.shape[0]}, "
                          f"n_samples={data.shape[1]}) COMPLEX")
                    for ch in range(data.shape[0]):
                        row = data[ch]
                        nz = int(np.count_nonzero(np.abs(row) > 1e-12))
                        print(f"    ch {ch}: n_nonzero={nz}/{row.size}, "
                              f"max|.|={np.max(np.abs(row)):.3e}, "
                              f"mean|imag|={np.mean(np.abs(row.imag)):.3e}")
                else:
                    print(f"  interpretation: (n_samples={data.shape[0]}, "
                          f"n_channels={data.shape[1]}) COMPLEX")
            else:
                print(f"  (real array) n_rows={data.shape[0]} n_cols={data.shape[1]}")
                for c in range(data.shape[1]):
                    nz = int(np.count_nonzero(np.abs(data[:, c]) > 1e-12))
                    print(f"    col {c}: nonzero={nz}, "
                          f"max|.|={np.max(np.abs(data[:, c])):.3e}")
        elif data.ndim == 1:
            print(f"  first 5: {data[:5]}")
            print(f"  nonzero count: {int(np.count_nonzero(data))}")
        return
    print(f"  type: {type(data).__name__} = {data!r}")


# ---- real-array channel picker (legacy path) -------------------------------

def _pick_channels(arr: np.ndarray, channel_i, channel_q) -> Tuple[np.ndarray, np.ndarray]:
    if arr.ndim == 1:
        return arr, np.zeros_like(arr)
    if arr.ndim != 2:
        raise ValueError(f"expected 1-D or 2-D array, got shape {arr.shape}")
    n = arr.shape[1]
    if n == 2 and channel_i is None and channel_q is None:
        return arr[:, 0], arr[:, 1]
    if channel_i is not None and channel_q is not None:
        return arr[:, channel_i], arr[:, channel_q]
    mag = np.max(np.abs(arr), axis=0)
    nonzero = np.where(mag > 1e-12)[0]
    if len(nonzero) == 0:
        raise ValueError("all channels are zero")
    if len(nonzero) == 1:
        return arr[:, nonzero[0]], np.zeros(arr.shape[0])
    return arr[:, nonzero[0]], arr[:, nonzero[1]]


# ---- complex-array handler (qhal.save_npy layout) --------------------------

def _coerce_complex(data: np.ndarray, source: str,
                    channel_i, channel_q) -> WaveformDict:
    """data: I + 1j*Q per (channel, sample). Extract I and Q traces."""
    if data.ndim == 1:
        return {"i": data.real.astype(float), "q": data.imag.astype(float),
                "dt_ns": None, "source": source}
    if data.ndim != 2:
        raise ValueError(f"complex array ndim={data.ndim} unsupported")

    # qhal.save_npy emits (n_channels, n_samples). Transpose if so.
    arr = data.T if data.shape[0] <= data.shape[1] else data
    # arr is now (n_samples, n_channels) complex

    mag = np.max(np.abs(arr), axis=0)
    if channel_i is None:
        ch_i = int(np.argmax(mag))
    else:
        ch_i = int(channel_i)

    i_trace = arr[:, ch_i].real
    if channel_q is not None:
        q_trace = (arr[:, int(channel_q)].real if int(channel_q) != ch_i
                   else arr[:, ch_i].imag)
    else:
        q_trace = arr[:, ch_i].imag
        # Baseband: Q is identically zero. Look for a distinct second channel.
        if np.allclose(q_trace, 0.0) and arr.shape[1] >= 2:
            order = np.argsort(mag)[::-1]
            for c in order:
                if c != ch_i and mag[c] > 1e-12:
                    q_trace = arr[:, c].real
                    break

    return {"i": i_trace.astype(float), "q": q_trace.astype(float),
            "dt_ns": None, "source": source}


# ---- unified _coerce_npy ---------------------------------------------------

def _coerce_npy(data, source, channel_i, channel_q) -> WaveformDict:
    if isinstance(data, np.lib.npyio.NpzFile):
        return _coerce_npy(dict(data), source, channel_i, channel_q)

    if isinstance(data, dict):
        for ik, qk in (("i", "q"), ("I", "Q")):
            if ik in data and qk in data:
                i = np.asarray(data[ik])
                q = np.asarray(data[qk])
                if np.iscomplexobj(i) and not np.iscomplexobj(q):
                    q = i.imag; i = i.real
                dt = data.get("dt_ns") or data.get("dt") or data.get("sample_dt_ns")
                return {"i": np.asarray(i, dtype=float),
                        "q": np.asarray(q, dtype=float),
                        "dt_ns": float(dt) if dt is not None else None,
                        "source": source}
        raise ValueError(f"dict has no i/q: {list(data.keys())}")

    if isinstance(data, np.ndarray):
        if data.dtype.names:
            for ik, qk in (("i", "q"), ("I", "Q")):
                if ik in data.dtype.names and qk in data.dtype.names:
                    return {"i": data[ik].astype(float),
                            "q": data[qk].astype(float),
                            "dt_ns": None, "source": source}
            raise ValueError(f"fields {data.dtype.names} lack i/q")
        if np.iscomplexobj(data):
            return _coerce_complex(data, source, channel_i, channel_q)
        i, q = _pick_channels(np.asarray(data, dtype=float), channel_i, channel_q)
        return {"i": i, "q": q, "dt_ns": None, "source": source}

    raise ValueError(f"cannot interpret {type(data).__name__} from {source}")


# ---- loaders ---------------------------------------------------------------

def load_waveform_npy(path, channel_i=None, channel_q=None) -> WaveformDict:
    return _coerce_npy(np.load(Path(path), allow_pickle=True),
                       str(path), channel_i, channel_q)


def load_waveform_csv(path, channel_i=None, channel_q=None) -> WaveformDict:
    rows = []
    with Path(path).open() as f:
        for row in csv.reader(f):
            if not row or row[0].lstrip().startswith("#"):
                continue
            rows.append(row)
    try:
        float(rows[0][0])
    except (ValueError, IndexError):
        rows = rows[1:]
    arr = np.array([[float(x) for x in r] for r in rows])
    i, q = _pick_channels(arr, channel_i, channel_q)
    return {"i": i, "q": q, "dt_ns": None, "source": str(path)}


def load_waveform_raw(path, dtype=np.float32) -> WaveformDict:
    flat = np.fromfile(Path(path), dtype=dtype)
    if flat.size % 2 != 0:
        raise ValueError(f"odd sample count: {flat.size}")
    arr = flat.reshape(-1, 2)
    return {"i": arr[:, 0].astype(float), "q": arr[:, 1].astype(float),
            "dt_ns": None, "source": str(path)}


def load_waveform_from_object(wf) -> WaveformDict:
    def _get(names):
        for n in names:
            if isinstance(wf, dict) and n in wf:
                return wf[n]
            if hasattr(wf, n):
                return getattr(wf, n)
        raise KeyError(names)
    i = np.asarray(_get(["i", "I", "i_samples", "real"]))
    q = np.asarray(_get(["q", "Q", "q_samples", "imag"]))
    if np.iscomplexobj(i) and not np.iscomplexobj(q):
        q = i.imag; i = i.real
    try:
        dt = float(_get(["dt_ns", "dt", "sample_dt_ns"]))
    except KeyError:
        dt = None
    return {"i": i.astype(float), "q": q.astype(float),
            "dt_ns": dt, "source": "object"}


def load_any(source, channel_i=None, channel_q=None) -> WaveformDict:
    if isinstance(source, (str, Path)):
        p = Path(source); ext = p.suffix.lower()
        if ext == ".npy":
            return load_waveform_npy(p, channel_i, channel_q)
        if ext == ".csv":
            return load_waveform_csv(p, channel_i, channel_q)
        if ext == ".raw":
            return load_waveform_raw(p)
        raise ValueError(f"unsupported extension {ext}")
    if isinstance(source, tuple) and len(source) == 3:
        i, q, dt = source
        return {"i": np.asarray(i, dtype=float),
                "q": np.asarray(q, dtype=float),
                "dt_ns": float(dt), "source": "tuple"}
    return load_waveform_from_object(source)


# ---- end-to-end ------------------------------------------------------------

def run_x_gate_from_compiler(
    source,
    dt_ns: Optional[float] = None,
    channel_i: Optional[int] = None,
    channel_q: Optional[int] = None,
    n_levels: int = 2,
    alpha_rad_ns: float = 0.0,
    t1_ns: Optional[float] = 1_000_000.0,
    t2_ns: Optional[float] = 100_000.0,
    dt_rk4: float = 0.001,
    amplitude_scale: Optional[float] = None,
    calibration: Optional[dict] = None,
    qubit: int = 0,
) -> dict:
    """Waveform source -> rho -> fidelity breakdown.

    If amplitude_scale is None, the pulse is normalized to a pi rotation
    using (pi / integrated_area). This is what the qhal compiler's raw
    output (peak=1.0, unitless) requires to become a real pi pulse.
    If calibration is also given, the metadata records what hardware would
    physically do under different amplitude conventions.
    """
    from qhal_plus.amplitude_resolver import resolve_pi_scale

    wf = load_any(source, channel_i=channel_i, channel_q=channel_q)
    if wf["dt_ns"] is None:
        if dt_ns is None:
            raise ValueError("dt_ns not in waveform and not given")
        wf["dt_ns"] = float(dt_ns)

    if amplitude_scale is None:
        scale, meta = resolve_pi_scale(
            calibration, wf["i"], wf["q"], wf["dt_ns"], qubit=qubit,
        )
        auto_scaled = True
    else:
        scale = float(amplitude_scale)
        meta = {"scale": scale, "source": "explicit"}
        auto_scaled = False

    i_s = wf["i"] * scale
    q_s = wf["q"] * scale
    rho = simulate_x_gate_from_samples(
        i_s, q_s, wf["dt_ns"],
        alpha_rad_ns=alpha_rad_ns, n_levels=n_levels,
        dt_rk4=dt_rk4, t1_ns=t1_ns, t2_ns=t2_ns,
    )
    bd = x_gate_breakdown(rho)
    bd["P1_fidelity"] = x_gate_state_fidelity(rho, target=1)
    bd["n_samples"] = int(len(wf["i"]))
    bd["dt_ns"] = wf["dt_ns"]
    bd["T_ns"] = wf["dt_ns"] * (len(wf["i"]) - 1)
    bd["amplitude_scale"] = scale
    bd["amplitude_auto"] = auto_scaled
    # Rectangle rule to match envelope.cpp::pulse_area (the compiler's
    # convention for defining rotation angle). This correctly reports
    # pi when amplitude_scale was auto-resolved to a pi-pulse, and the
    # actual (non-pi) area when amplitude_scale was set explicitly.
    # Match envelope.cpp::pulse_area exactly: sum(sqrt(i²+q²)) * dt
    # Match envelope.cpp::pulse_area exactly: sum(sqrt(i**2+q**2)) * dt
    bd["area_rad"] = float(np.sum(np.sqrt(i_s * i_s + q_s * q_s)) * wf["dt_ns"])
    bd["source"] = wf.get("source", "unknown")
    bd["channel_i"] = channel_i if channel_i is not None else "auto"
    bd["channel_q"] = channel_q if channel_q is not None else "auto"
    bd["scale_meta"] = meta
    return bd
