"""Full API extraction via pybind __doc__ + try the full Circuit→Program path."""
from __future__ import annotations

import sys

sys.path.insert(0, "python")

import qhal  # noqa: E402


def sig(name, obj):
    print(f"\n=== {name} ===")
    doc = getattr(obj, "__doc__", None)
    print(doc if doc else "<no doc>")


def main() -> None:
    # ---- 1. Full signatures via pybind __doc__ ----------------------------
    print("=" * 70)
    print("STEP 1: Full signatures from pybind __doc__")
    print("=" * 70)

    for name in ["render", "save_npy", "save_csv", "save_raw", "save_seqc",
                 "emit_pulses", "bell_pair", "ghz", "total_energy"]:
        fn = getattr(qhal, name, None)
        if fn is not None:
            sig(f"qhal.{name}", fn)

    for cls_name in ["Program", "Pulse", "Envelope", "Channel", "Gate",
                     "Circuit", "IRCircuit", "IRGate", "Waveform",
                     "Calibration", "QubitCalibration", "Transpiler",
                     "Compiler", "Scheduler", "Schedule", "ScheduleLayer",
                     "ScheduleResult", "TranspileResult", "AnnotatedProgram",
                     "ScheduleComparison"]:
        cls = getattr(qhal, cls_name, None)
        if cls is None:
            continue
        sig(cls_name, cls)

    # ---- 2. Load calibration ----------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 2: Load NV calibration")
    print("=" * 70)
    cal = None
    for loader_name, loader in [
        ("Calibration.from_json", lambda: qhal.Calibration.from_json("calibration/nv_template.json")),
        ("Calibration.from_string", lambda: qhal.Calibration.from_string(open("calibration/nv_template.json").read())),
    ]:
        try:
            cal = loader()
            print(f"  OK   {loader_name} -> Calibration")
            break
        except Exception as e:
            print(f"  FAIL {loader_name} ({type(e).__name__}: {str(e).splitlines()[0][:120]})")
    if cal is None:
        print("  Calibration could not be loaded; Compiler tests below will use None.")

    # ---- 3. Compiler.compile full signature -------------------------------
    print("\n" + "=" * 70)
    print("STEP 3: Compiler.compile exact signature")
    print("=" * 70)
    if cal is not None:
        comp = qhal.Compiler(cal)
        sig("Compiler.compile", comp.compile)
        sig("Compiler.calibration", comp.calibration)

        # ---- 4. Try Compiler.compile with multiple inputs -----------------
        print("\n--- Try Compiler.compile(x) with different input types ---")
        circ = qhal.bell_pair()
        ircircuit = None
        for irc_name, irc_fn in [
            ("Transpiler().transpile(circ)", lambda: qhal.Transpiler().transpile(circ)),
        ]:
            try:
                ircircuit = irc_fn()
                print(f"  OK   {irc_name} -> {type(ircircuit).__name__}")
                sig("IRCircuit", type(ircircuit))
                break
            except Exception as e:
                print(f"  FAIL {irc_name} ({type(e).__name__}: {str(e).splitlines()[0][:120]})")

        for label, arg in [("Circuit", circ), ("IRCircuit", ircircuit)]:
            if arg is None:
                continue
            try:
                out = comp.compile(arg)
                print(f"  OK   Compiler.compile({label}) -> {type(out).__name__}")
                _try_render_and_save(out, f"Compiler.compile({label})")
            except Exception as e:
                msg = str(e).splitlines()
                print(f"  FAIL Compiler.compile({label}): {msg[0][:120]}")
                if len(msg) > 1:
                    print(f"       {msg[1][:150]}")
                    if len(msg) > 2:
                        print(f"       {msg[2][:150]}")

    # ---- 5. Scheduler.schedule_program full signature --------------------
    print("\n" + "=" * 70)
    print("STEP 5: Scheduler.schedule_program exact signature")
    print("=" * 70)
    sched = qhal.Scheduler()
    sig("Scheduler.schedule_program", sched.schedule_program)
    circ = qhal.bell_pair()
    for label, arg in [("Circuit", circ)]:
        try:
            out = sched.schedule_program(arg)
            print(f"  OK   Scheduler.schedule_program({label}) -> {type(out).__name__}")
        except Exception as e:
            msg = str(e).splitlines()
            print(f"  FAIL Scheduler.schedule_program({label}): {msg[0][:120]}")
            if len(msg) > 1:
                for ln in msg[1:5]:
                    print(f"       {ln[:150]}")

    # ---- 6. Inspect Transpiler -------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 6: Transpiler")
    print("=" * 70)
    if hasattr(qhal, "Transpiler"):
        try:
            tp = qhal.Transpiler()
            print(f"  Transpiler instance OK")
            for m in dir(tp):
                if not m.startswith("_"):
                    print(f"    {m}")
        except Exception as e:
            print(f"  Transpiler() FAILED: {e}")

    # ---- 7. Program.pulses inspection ------------------------------------
    print("\n" + "=" * 70)
    print("STEP 7: Program structure")
    print("=" * 70)
    p = qhal.Program()
    print(f"  pulses = {p.pulses}")
    print(f"  shot_count = {p.shot_count}")
    print(f"  total_duration_ns = {p.total_duration_ns}")

    print("\nDone. Paste full output.")


def _try_render_and_save(prog, label):
    print(f"\n--- render attempt: {label} ---")
    if type(prog).__name__ != "Program":
        print(f"  SKIP: {type(prog).__name__}, not Program")
        return
    try:
        wf = qhal.render(prog, sample_rate_hz=1e9, num_channels=8, baseband=True)
        print(f"  OK   render -> {type(wf).__name__}")
        try:
            qhal.save_npy(wf, "/tmp/qhal_real_pulse.npy")
            import os
            sz = os.path.getsize("/tmp/qhal_real_pulse.npy")
            print(f"  SAVED /tmp/qhal_real_pulse.npy ({sz} bytes)")
        except Exception as e:
            print(f"  save_npy FAILED: {e}")
    except Exception as e:
        print(f"  FAIL render: {str(e).splitlines()[0][:150]}")


if __name__ == "__main__":
    main()
