"""Find the exact Circuit -> Program -> Waveform lowering path.

Introspects the actual objects returned by the API (not just their classes),
then chains constructions until one produces a Waveform.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, "python")

import qhal  # noqa: E402


def show_methods(obj, label):
    print(f"\n== {label}: {type(obj).__name__} ==")
    methods = [m for m in dir(obj) if not m.startswith("_")]
    for m in methods:
        try:
            fn = getattr(obj, m)
            if callable(fn):
                print(f"  {m}(...)")
            else:
                print(f"  {m} = {fn!r}"[:100])
        except Exception as e:
            print(f"  {m}: <error: {e}>")


def try_call(label, fn, *args, **kwargs):
    try:
        out = fn(*args, **kwargs)
        print(f"  OK   {label} -> {type(out).__name__}")
        return out
    except Exception as e:
        msg = str(e).split("\n")[0][:150]
        print(f"  FAIL {label} ({type(e).__name__}: {msg})")
        return None


def main() -> None:
    print("== Introspect on returned objects ==")
    circ = qhal.bell_pair()
    show_methods(circ, "Circuit from bell_pair()")

    p_empty = qhal.Program()
    show_methods(p_empty, "Empty Program()")

    # ---- try Compiler ------------------------------------------------------
    print("\n== Compiler ==")
    comp = None
    for ctor_args in [(), (qhal.Calibration(),)]:
        comp = try_call(f"Compiler({len(ctor_args)} args)", qhal.Compiler, *ctor_args)
        if comp is not None:
            break
    if comp is not None:
        show_methods(comp, "Compiler instance")
        for method_name in ["compile", "lower", "to_program"]:
            if hasattr(comp, method_name):
                out = try_call(f"Compiler.{method_name}(circ)", getattr(comp, method_name), circ)
                if out is not None:
                    _try_render(out, f"Compiler.{method_name}(circ)")

    # ---- try Scheduler + emit_pulses ---------------------------------------
    print("\n== Scheduler ==")
    sched = None
    for ctor_args in [(), (qhal.Calibration(),)]:
        sched = try_call(f"Scheduler({len(ctor_args)} args)", qhal.Scheduler, *ctor_args)
        if sched is not None:
            break
    if sched is not None:
        show_methods(sched, "Scheduler instance")
        schedule = try_call("Scheduler.schedule_program(circ)",
                            sched.schedule_program, circ)
        if schedule is not None:
            show_methods(schedule, "Schedule")
            prog = try_call("emit_pulses(schedule)",
                            qhal.emit_pulses, schedule)
            if prog is not None:
                _try_render(prog, "emit_pulses(schedule)")

    # ---- try Circuit methods that might lower -------------------------------
    print("\n== Circuit lowering methods ==")
    for method_name in ["to_program", "lower", "compile", "to_schedule",
                        "schedule", "program", "pulses", "to_pulses"]:
        if hasattr(circ, method_name):
            out = try_call(f"Circuit.{method_name}()",
                           getattr(circ, method_name))
            if out is not None and not isinstance(out, (int, float, str)):
                if type(out).__name__ == "Program":
                    _try_render(out, f"Circuit.{method_name}()")
                elif type(out).__name__ == "Schedule":
                    prog = try_call(f"emit_pulses(Circuit.{method_name}())",
                                    qhal.emit_pulses, out)
                    if prog is not None:
                        _try_render(prog, f"emit_pulses(Circuit.{method_name}())")

    print("\n== Done. Paste full output. ==")


def _try_render(prog, label):
    print(f"\n== Render attempt: {label} ==")
    if type(prog).__name__ != "Program":
        print(f"  SKIP: got {type(prog).__name__}, not Program")
        return
    wf = try_call(f"render({label})", qhal.render, prog,
                  sample_rate_hz=1e9, num_channels=8, baseband=True)
    if wf is None:
        return
    try:
        qhal.save_npy(wf, "/tmp/qhal_real_pulse.npy")
        size = os.path.getsize("/tmp/qhal_real_pulse.npy")
        print(f"  SAVED /tmp/qhal_real_pulse.npy ({size} bytes)")
        print(f"\n  NEXT: python scripts/phase1a_real_pulse.py --bridge-only")
    except Exception as e:
        print(f"  save_npy FAILED: {e}")


if __name__ == "__main__":
    main()
