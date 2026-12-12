"""NV end-to-end: calibration -> pulse -> density matrix -> fidelity.

Two modes:
  --synthetic   build a Gaussian pi-pulse from the NV calibration (works
                out of the box, no qhal module needed)
  --npy PATH    load a .npy saved by qhal.save_npy (real compiler output)

To use --npy, you must first render a Program and save it:

    import qhal
    prog = <build X gate program>            # fill in your Program API
    wf   = qhal.render(prog, sample_rate_hz=1e9, num_channels=8)
    qhal.save_npy(wf, "/tmp/x.npy")

Then:
    python scripts/phase1a_nv_endtoend.py --npy /tmp/x.npy
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.nv_model import nv_from_calibration, nv_synthetic_x_pulse  # noqa: E402
from qhal_plus.compiler_bridge import (  # noqa: E402
    inspect_npy, run_x_gate_from_compiler,
)


CAL_PATH = "calibration/nv_template.json"


def print_nv_header(nv: dict) -> None:
    print(f"== NV calibration: {CAL_PATH} ==")
    print(f"  qubit          : {nv['qubit']}")
    print(f"  drive_freq_hz  : {nv['drive_freq_hz']:.3e}  (zero-field D)")
    print(f"  rabi_hz        : {nv['rabi_hz']:.3e}")
    print(f"  T1_ns          : {nv['t1_ns']:.3e}  ({nv['t1_ns']/1000:.1f} us)")
    print(f"  T2_ns          : {nv['t2_ns']:.3e}  ({nv['t2_ns']/1000:.1f} us)")
    print(f"  sigma_frac     : {nv['sigma_frac']}")
    print(f"  drag_beta (ignored by NV physics): "
          f"{nv['drag_beta_in_calibration']}")
    print()
    print("  Note: 'anharm_hz' in calibration is D, not anharmonicity.")
    print("        NV is 2-level; n_levels=2, alpha_rad_ns=0.")
    print()


def run_synthetic(nv: dict) -> None:
    T_ns = 200.0
    n_samples = 401
    i_s, q_s, dt = nv_synthetic_x_pulse(
        T_ns=T_ns, n_samples=n_samples,
        rabi_hz=nv["rabi_hz"], sigma_frac=nv["sigma_frac"],
    )
    print(f"== Synthetic NV X pulse: T={T_ns} ns, {n_samples} samples, "
          f"dt={dt:.4f} ns ==")
    print(f"  |I| peak = {max(abs(i_s)):.4f} rad/ns")
    print(f"  |Q| peak = {max(abs(q_s)):.4f} rad/ns")
    print()
    result = run_x_gate_from_compiler(
        (i_s, q_s, dt),
        n_levels=2, alpha_rad_ns=0.0,
        t1_ns=nv["t1_ns"], t2_ns=nv["t2_ns"],
        dt_rk4=0.001,
    )
    _print_result(result)


def run_from_npy(path: str, nv: dict) -> None:
    print("== Inspect .npy ==")
    inspect_npy(path)
    print()
    print("== Run pipeline ==")
    result = run_x_gate_from_compiler(
        path, t1_ns=nv["t1_ns"], t2_ns=nv["t2_ns"],
        n_levels=2, alpha_rad_ns=0.0, dt_rk4=0.001,
    )
    _print_result(result)


def _print_result(r: dict) -> None:
    print(f"  source        : {r['source']}")
    print(f"  n_samples     : {r['n_samples']}")
    print(f"  dt_ns         : {r['dt_ns']:.6f}")
    print(f"  T_ns          : {r['T_ns']:.3f}")
    print(f"  channel_i     : {r['channel_i']}")
    print(f"  channel_q     : {r['channel_q']}")
    print(f"  P0            : {r['P0']:.6f}")
    print(f"  P1            : {r['P1']:.6f}")
    print(f"  P_leak        : {r['P_leak']:.3e}  "
          f"(should be 0 for n_levels=2)")
    print(f"  P1_fidelity   : {r['P1_fidelity']:.6f}")
    if r["P1_fidelity"] < 0.5:
        print("  WARNING: P1 fidelity < 0.5. The pulse may not be a pi pulse,")
        print("           or the channel selection is wrong. Check inspect_npy.")


def main() -> None:
    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--synthetic", action="store_true",
                   help="use analytic Gaussian NV pulse")
    g.add_argument("--npy", metavar="PATH",
                   help="use .npy saved by qhal.save_npy")
    args = parser.parse_args()

    if not os.path.exists(CAL_PATH):
        raise SystemExit(f"Calibration not found: {CAL_PATH}")
    nv = nv_from_calibration(CAL_PATH)
    print_nv_header(nv)

    if args.synthetic:
        run_synthetic(nv)
    else:
        run_from_npy(args.npy, nv)


if __name__ == "__main__":
    main()
