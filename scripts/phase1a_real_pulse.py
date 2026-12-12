"""Real pulse end-to-end: introspect, build, render, save, bridge.

Answers in one run:
  1. What is the exact `Program` / `Gate` / `render` API?
  2. What does a real `Waveform` look like when saved as `.npy`?
  3. Does the bridge loader handle the real layout?
  4. What P1 fidelity does the compiled pulse give?
"""
from __future__ import annotations

import inspect
import os
import sys

import numpy as np

sys.path.insert(0, "python")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import qhal  # noqa: E402

from qhal_plus.compiler_bridge import inspect_npy, run_x_gate_from_compiler  # noqa: E402
from qhal_plus.nv_model import nv_from_calibration  # noqa: E402


# ---- 1. introspect ---------------------------------------------------------

def introspect() -> None:
    print("== 1. qhal API ==")
    print(f"  qhal.__file__         = {qhal.__file__}")
    print(f"  QHAL_CPP_AVAILABLE    = {getattr(qhal, 'QHAL_CPP_AVAILABLE', '?')}")
    print()

    for name in ["render", "save_npy", "bell_pair", "ghz",
                 "emit_pulses", "schedule_greedy", "schedule_local_search"]:
        fn = getattr(qhal, name, None)
        if fn is None:
            print(f"  {name}: MISSING")
            continue
        try:
            print(f"  {name}{inspect.signature(fn)}")
        except (ValueError, TypeError):
            print(f"  {name}: callable (no signature)")

    print()
    for cls_name in ["Program", "Gate", "Pulse", "Envelope", "Channel",
                     "Waveform", "Schedule", "Compiler", "Scheduler",
                     "Calibration", "QubitCalibration"]:
        cls = getattr(qhal, cls_name, None)
        if cls is None:
            print(f"  {cls_name}: MISSING")
            continue
        try:
            init_sig = str(inspect.signature(cls.__init__))
        except (ValueError, TypeError):
            init_sig = "(?)"
        methods = [m for m in dir(cls)
                   if not m.startswith('_')
                   and callable(getattr(cls, m, None))]
        print(f"  {cls_name}{init_sig}")
        if methods:
            print(f"    methods: {methods}")


# ---- 2. construct ----------------------------------------------------------

def try_build_x():
    print("\n== 2. Try to build a 1-qubit X program ==")
    candidates = []

    # A: Program(n_qubits) + add_gate
    for prog_args, prog_kwargs in [((1,), {}), ((), {"n_qubits": 1})]:
        try:
            p = qhal.Program(*prog_args, **prog_kwargs)
        except Exception as e:
            print(f"  A. Program{prog_args or prog_kwargs}: FAILED ({e})")
            continue
        for gate_args, gate_kwargs, label in [
            (("x",), {"target": 0}, "Gate('x', target=0)"),
            (("x", 0), {}, "Gate('x', 0)"),
            (("x",), {"qubits": [0]}, "Gate('x', qubits=[0])"),
            (("x",), {"qubits": (0,)}, "Gate('x', qubits=(0,))"),
        ]:
            try:
                g = qhal.Gate(*gate_args, **gate_kwargs)
            except Exception:
                continue
            for add_name in ["add_gate", "append_gate", "append"]:
                if hasattr(p, add_name):
                    try:
                        fresh = qhal.Program(*prog_args, **prog_kwargs)
                        getattr(fresh, add_name)(g)
                        candidates.append((f"Program{prog_args or prog_kwargs}.{add_name}({label})", fresh))
                        break
                    except Exception as e:
                        print(f"  A. {add_name}({label}): FAILED ({e})")

    # B: Program(gates=[...])
    for gate_args, gate_kwargs, label in [
        (("x",), {"target": 0}, "Gate('x', target=0)"),
        (("x", 0), {}, "Gate('x', 0)"),
    ]:
        try:
            g = qhal.Gate(*gate_args, **gate_kwargs)
            p = qhal.Program(gates=[g])
            candidates.append((f"Program(gates=[{label}])", p))
        except Exception as e:
            print(f"  B. Program(gates=[{label}]): FAILED ({e})")

    # C: fallback bell_pair (definitely exists)
    try:
        p = qhal.bell_pair()
        candidates.append(("bell_pair() [fallback]", p))
    except Exception as e:
        print(f"  C. bell_pair(): FAILED ({e})")

    for label, prog in candidates:
        print(f"  OK: {label}  ->  {type(prog).__name__}")
    return candidates


# ---- 3. render -------------------------------------------------------------

def render_program(prog, label):
    print(f"\n== 3. Render: {label} ==")
    wf = None
    for render_kwargs in [
        {"sample_rate_hz": 1e9, "num_channels": 8, "baseband": True},
        {"sample_rate_hz": 1e9, "num_channels": 8},
        {"sample_rate_hz": 1e9},
        {},
    ]:
        try:
            wf = qhal.render(prog, **render_kwargs)
            print(f"  render(prog, {render_kwargs}) -> {type(wf).__name__}")
            break
        except Exception as e:
            print(f"  render(prog, {render_kwargs}): FAILED ({type(e).__name__}: {e})")
    if wf is None:
        return None

    print(f"  Waveform attributes:")
    for attr in ["channels", "sample_rate_hz", "sample_count", "duration_ns",
                 "baseband", "num_channels"]:
        if hasattr(wf, attr):
            v = getattr(wf, attr)
            try:
                if callable(v):
                    v = v()
                print(f"    {attr}: {v}")
            except Exception as e:
                print(f"    {attr}: <call error: {e}>")
    if hasattr(wf, "__dict__"):
        print(f"  __dict__ keys: {list(wf.__dict__.keys())}")

    path = "/tmp/qhal_real_pulse.npy"
    try:
        qhal.save_npy(wf, path)
        print(f"  saved: {path} ({os.path.getsize(path)} bytes)")
    except Exception as e:
        print(f"  save_npy FAILED: {e}")
        return None
    return path


# ---- 4. bridge -------------------------------------------------------------

def run_bridge(path: str, nv: dict, n_levels: int, is_x_pulse: bool) -> None:
    print(f"\n== 4. Bridge: {path}  (n_levels={n_levels}) ==")
    if not is_x_pulse:
        print("  NOTE: program is NOT a single-qubit X gate.")
        print("        Running bridge anyway to exercise the loader — the")
        print("        P1 fidelity is meaningless for a multi-qubit program.")

    try:
        result = run_x_gate_from_compiler(
            path,
            t1_ns=nv["t1_ns"], t2_ns=nv["t2_ns"],
            n_levels=n_levels, alpha_rad_ns=0.0, dt_rk4=0.001,
        )
    except Exception as e:
        print(f"  bridge FAILED: {type(e).__name__}: {e}")
        print(f"  -> Paste the inspect_npy output above; I'll add the exact loader.")
        return

    for k, v in result.items():
        if isinstance(v, float):
            print(f"  {k:14s}: {v:.6e}" if abs(v) < 1e-3 else f"  {k:14s}: {v:.6f}")
        else:
            print(f"  {k:14s}: {v}")


# ---- main ------------------------------------------------------------------

def main() -> None:
    introspect()
    candidates = try_build_x()
    if not candidates:
        print("\nNo Program could be constructed. Need the exact API.")
        return

    label, prog = candidates[0]
    is_x_pulse = "x" in label.lower()
    path = render_program(prog, label)
    if path is None:
        return

    print(f"\n== 3b. inspect_npy({path}) ==")
    inspect_npy(path)

    nv = nv_from_calibration("calibration/nv_template.json")
    run_bridge(path, nv, n_levels=2, is_x_pulse=is_x_pulse)

    print("\n== Done ==")
    print("Next: paste the inspect_npy output and the 'bridge FAILED' line")
    print("      (if any). I will write the exact loader in one line.")


if __name__ == "__main__":
    main()
