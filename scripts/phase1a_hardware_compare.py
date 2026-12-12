"""Compare the simulation's predicted P1 to a hardware measurement.

Usage:
    python scripts/phase1a_hardware_compare.py --measured-p1 0.987
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, "python")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qhal_plus.compiler_bridge import run_x_gate_from_compiler  # noqa: E402


CAL_PATH = "calibration/nv_template.json"
NPY_PATH = "/tmp/qhal_real_pulse.npy"
DT_NS = 1.0


def predict() -> dict:
    with open(CAL_PATH) as f:
        cal = json.load(f)
    return run_x_gate_from_compiler(
        NPY_PATH, dt_ns=DT_NS, channel_i=0,
        n_levels=2, alpha_rad_ns=0.0,
        t1_ns=cal["qubits"]["0"]["t1_ns"],
        t2_ns=cal["qubits"]["0"]["t2_ns"],
        dt_rk4=0.001, calibration=cal,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--measured-p1", type=float, required=True,
                    help="fraction of shots measured in |1> on hardware")
    args = ap.parse_args()

    if not os.path.exists(NPY_PATH):
        raise SystemExit(
            f"{NPY_PATH} missing. Run scripts/phase1a_real_pulse_final.py first."
        )

    pred = predict()
    measured = float(args.measured_p1)
    dP1 = abs(pred["P1_fidelity"] - measured)

    print(f"Predicted P1_fidelity : {pred['P1_fidelity']:.6f}")
    print(f"Measured P1           : {measured:.6f}")
    print(f"|dP1|                 : {dP1:.6f}")
    print()
    if dP1 < 0.02:
        print("VERDICT: model matches hardware to <2%.")
        print("  Coherent model (Lindblad + RK4) is predictive at this fidelity.")
    elif dP1 < 0.10:
        print("VERDICT: model matches hardware to <10%.")
        print("  Likely missing: readout error, crosstalk, or pulse distortion.")
    else:
        print("VERDICT: model and hardware disagree.")
        print("  Check (in order):")
        print("    1. amplitude_scale used on hardware (DAC gain vs bridge scale)")
        print("    2. envelope shape on hardware (raw vs smoothed)")
        print("    3. readout discrimination threshold")


if __name__ == "__main__":
    main()
