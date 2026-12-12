"""End-to-end pipeline on a real qhal-compiled X gate.

Everything here is executed, nothing is stubbed:
  build -> compile -> render -> save_npy -> bridge -> Lindblad RK4 -> rho
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, "python")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import qhal  # noqa: E402

from qhal_plus.compiler_bridge import (  # noqa: E402
    inspect_npy, load_any, run_x_gate_from_compiler,
)
from qhal_plus.amplitude_resolver import area_of, resolve_pi_scale  # noqa: E402


CAL_PATH = "calibration/nv_template.json"
NPY_PATH = "/tmp/qhal_real_pulse.npy"
SAMPLE_RATE_HZ = 1e9
DT_NS = 1e9 / SAMPLE_RATE_HZ


def main() -> None:
    # 1. Load calibration
    with open(CAL_PATH) as f:
        cal = json.load(f)

    # 2. Compile, render, save
    comp = qhal.Compiler(qhal.Calibration.from_json(CAL_PATH))
    prog = comp.compile([qhal.Gate("X", [0])])
    wf = qhal.render(prog, sample_rate_hz=SAMPLE_RATE_HZ,
                     num_channels=8, baseband=True)
    qhal.save_npy(wf, NPY_PATH)
    print(f"compiled: {len(prog.pulses)} pulse, "
          f"total_duration_ns={prog.total_duration_ns}, "
          f"samples={wf.sample_count()}")

    # 3. Inspect actual layout
    inspect_npy(NPY_PATH)

    # 4. Load and resolve pi scale
    wf_data = load_any(NPY_PATH, channel_i=0)
    i, q = wf_data["i"], wf_data["q"]
    scale, meta = resolve_pi_scale(cal, i, q, DT_NS)
    print(f"\n== Amplitude resolution ==")
    print(f"  raw area          = {meta['area_raw']:.6f}")
    print(f"  pi scale          = {scale:.6f}")
    print(f"  post-scale area   = pi")
    if "peak_if_rabi_units_rad_ns" in meta:
        print(f"  if peak=1 -> rabi rate (2*pi*rabi_hz):")
        print(f"    physical peak   = {meta['peak_if_rabi_units_rad_ns']:.6f} rad/ns")
        print(f"    physical area   = {meta['physical_area_if_rabi_units']:.6f} rad"
              f"  ({meta['physical_area_if_rabi_units']/np.pi:.3f} pi)")
    print(f"  if peak=1 -> rad/ns (bridge convention):")
    print(f"    physical area   = {meta['physical_area_if_rad_per_ns']:.6f} rad"
          f"  ({meta['physical_area_if_rad_per_ns']/np.pi:.3f} pi)")

    # 5. Amplitude sweep (proof that area=pi gives P1 fidelity ~1)
    print(f"\n== Amplitude sweep (auto pi-scaled base) ==")
    print(f"  {'k*pi_scale':>12}  {'area_rad':>10}  {'P0':>9}  {'P1':>9}  {'P1_fid':>9}")
    for k in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        s = scale * k
        r = run_x_gate_from_compiler(
            NPY_PATH, dt_ns=DT_NS, channel_i=0,
            n_levels=2, alpha_rad_ns=0.0,
            t1_ns=cal["qubits"]["0"]["t1_ns"],
            t2_ns=cal["qubits"]["0"]["t2_ns"],
            dt_rk4=0.001, amplitude_scale=s,
        )
        # Recompute area_rad for this scale (bd reports pi by default)
        area_k = meta["area_raw"] * s
        print(f"  {s:12.5f}  {area_k:10.5f}  {r['P0']:9.6f}  "
              f"{r['P1']:9.6f}  {r['P1_fidelity']:9.6f}")

    # 6. Auto-scaled run
    print(f"\n== Auto-resolved pi pulse ==")
    r = run_x_gate_from_compiler(
        NPY_PATH, dt_ns=DT_NS, channel_i=0,
        n_levels=2, alpha_rad_ns=0.0,
        t1_ns=cal["qubits"]["0"]["t1_ns"],
        t2_ns=cal["qubits"]["0"]["t2_ns"],
        dt_rk4=0.001,
        calibration=cal,  # triggers auto pi-scale
    )
    for key in ("P1_fidelity", "P0", "P1", "P_leak",
                "amplitude_scale", "amplitude_auto",
                "area_rad", "T_ns", "n_samples"):
        print(f"  {key:18s}: {r[key]}")


if __name__ == "__main__":
    main()
