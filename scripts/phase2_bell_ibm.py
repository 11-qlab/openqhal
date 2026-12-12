"""Two-qubit Bell prep on IBM Kingston parameters.

Compares the simulated target probability to the reported 98.24% and
decomposes the loss into decoherence, coherent error, and readout.
"""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from qhal_plus.simulation.bell import (
    bell_fidelity, prepare_bell, prepare_bell_noiseless,
)
from qhal_plus.simulation.readout import bell_target_probability


# IBM Kingston published-ish medians (adjust to your specific device via
# https://quantum.ibm.com/services/resources?tab=systems)
KINGSTON = {
    "T1_q0_ns":  250_000.0,
    "T2_q0_ns":  150_000.0,
    "T1_q1_ns":  250_000.0,
    "T2_q1_ns":  150_000.0,
    "T_h_ns":     35.0,
    "T_cz_ns":   350.0,
    "readout_q0": 0.007,
    "readout_q1": 0.007,
    "reported":   0.9824,
}


def run_one(label: str, params: dict, dt_ns: float = 0.001) -> dict:
    rho = prepare_bell(
        T_h_ns=params["T_h_ns"],
        T_cz_ns=params["T_cz_ns"],
        t1_q0_ns=params["T1_q0_ns"], t2_q0_ns=params["T2_q0_ns"],
        t1_q1_ns=params["T1_q1_ns"], t2_q1_ns=params["T2_q1_ns"],
        dt_ns=dt_ns,
    )
    f_bare = bell_fidelity(rho)
    p_target = bell_target_probability(
        rho, params["readout_q0"], params["readout_q1"],
    )
    return {
        "label": label,
        "bell_fidelity_no_readout": f_bare,
        "target_probability": p_target,
    }


def main() -> None:
    print("== Two-qubit Bell prep: IBM Kingston parameters ==\n")
    print(f"  T1 = {KINGSTON['T1_q0_ns']/1000:.0f} us")
    print(f"  T2 = {KINGSTON['T2_q0_ns']/1000:.0f} us")
    print(f"  H gate = {KINGSTON['T_h_ns']:.0f} ns, "
          f"CZ = {KINGSTON['T_cz_ns']:.0f} ns")
    print(f"  readout = {KINGSTON['readout_q0']*100:.1f}% per qubit")
    print(f"  Reported target = {KINGSTON['reported']*100:.2f}%\n")

    # Ideal
    rho_ideal = prepare_bell_noiseless(
        T_h_ns=KINGSTON["T_h_ns"], T_cz_ns=KINGSTON["T_cz_ns"],
    )
    p_ideal = bell_target_probability(rho_ideal, 0.0, 0.0)
    print(f"  Ideal (no noise, no readout)     : {p_ideal*100:.2f}%")

    # Add only readout
    p_readout_only = bell_target_probability(
        rho_ideal, KINGSTON["readout_q0"], KINGSTON["readout_q1"],
    )
    print(f"  + Readout only                   : {p_readout_only*100:.2f}%")

    # Add decoherence over gate times
    r = run_one("full", KINGSTON)
    print(f"  + Decoherence over T_h + T_cz    : "
          f"{r['target_probability']*100:.2f}%")
    print()
    print(f"  Model target                     : "
          f"{r['target_probability']*100:.2f}%")
    print(f"  IBM reported                     : "
          f"{KINGSTON['reported']*100:.2f}%")
    print(f"  |difference|                     : "
          f"{abs(r['target_probability'] - KINGSTON['reported'])*100:.2f} pp")

    # Scan T_cz to show the trade-off
    print(f"\n== Sensitivity to CZ duration ==")
    print(f"  {'T_cz (ns)':>10}  {'Bell F':>10}  {'Target':>10}")
    for T_cz in (200.0, 300.0, 350.0, 500.0, 800.0):
        p = dict(KINGSTON)
        p["T_cz_ns"] = T_cz
        r = run_one("scan", p)
        print(f"  {T_cz:10.0f}  "
              f"{r['bell_fidelity_no_readout']:10.5f}  "
              f"{r['target_probability']:10.5f}")

    # Scan readout error to show where 98.24% lands
    print(f"\n== Readout error needed to match 98.24% ==")
    target = KINGSTON["reported"]
    # base loss from decoherence
    p_deco = r["target_probability"]  # from last scan entry; recompute cleanly
    r_clean = run_one("clean", KINGSTON)
    f_bare = r_clean["bell_fidelity_no_readout"]

    # Solve (1-e)^2 * F_bare + e^2 * F_bare = target for small e:
    # Actually target = F_bare * ((1-e)^2 + e^2). Solve:
    # (1-e)^2 + e^2 = target / F_bare = r
    # 2e^2 - 2e + 1 = r  =>  2e^2 - 2e + (1-r) = 0
    # e = [2 - sqrt(4 - 8(1-r))] / 4
    r_req = target / f_bare
    disc = 4.0 - 8.0 * (1.0 - r_req)
    if disc >= 0:
        e = (2.0 - math.sqrt(disc)) / 4.0
        print(f"  Required per-qubit readout error : {e*100:.2f}%")
    else:
        print(f"  No solution — decoherence alone exceeds target loss")


if __name__ == "__main__":
    main()
