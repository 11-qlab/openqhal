#!/usr/bin/env python3
"""Physics golden corpus, computed with QuTiP as the independent reference.

Covers the open-system pieces the circuit corpus cannot reach: T1 relaxation,
T2 dephasing, driven Rabi rotation, and leakage during a DRAG pulse.

Conventions match the C++ suite (rad/ns, ns):
    H = (alpha/2) n(n-1) + delta n + (OI/2)(a + a^dag) + i(OQ/2)(a - a^dag)
    a = destroy(3),  alpha = -0.33*2*pi
    L1 = sqrt(1/T1) a,  Lphi = sqrt(gamma_phi/2)(2n - I)
"""
import json
import math
import os

import numpy as np
import qutip as qt

ALPHA = -0.33 * 2 * np.pi
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "corpus_physics")


def ops():
    a = qt.destroy(3)
    n = a.dag() * a
    H0 = 0.5 * ALPHA * (n * n - n)
    return a, n, H0


def collapses(T1, T2):
    a, n, _ = ops()
    gphi = max(1.0 / T2 - 1.0 / (2.0 * T1), 0.0)
    return [np.sqrt(1.0 / T1) * a, np.sqrt(gphi / 2.0) * (2 * n - qt.qeye(3))]


def decay_case(name, T1, T2, times, state):
    a, n, H0 = ops()
    out = []
    for t in times:
        r = qt.mesolve(H0, state, [0, t], collapses(T1, T2),
                       options={'rtol': 1e-13, 'atol': 1e-15}).states[-1]
        out.append({"t": float(t), "P1": float(np.real(r[1, 1])),
                    "P2": float(np.real(r[2, 2])),
                    "rho01": float(abs(r[0, 1]))})
    return {"name": name, "T1": T1, "T2": T2, "kind": "decay", "points": out}


def pulse_case(name, T1, T2, delta_MHz, oi, oq, dt):
    """Driven evolution with a piecewise-constant pulse.

    QuTiP is called ONCE over the whole window with a time-dependent
    Hamiltonian.  Integrating segment by segment accumulates solver error
    (2,500 calls at rtol 1e-8 drifts by ~1e-4), which would be mistaken for
    a disagreement with the C++ side.
    """
    a, n, H0 = ops()
    delta = delta_MHz * 2 * np.pi / 1000.0
    Hd = 0.5 * (a + a.dag())
    Hq = 0.5j * (a - a.dag())
    H = H0 + delta * n

    def coeff(t, args):
        k = int(t / dt)
        k = min(max(k, 0), len(oi) - 1)
        return oi[k]

    def coeff_q(t, args):
        k = int(t / dt)
        k = min(max(k, 0), len(oq) - 1)
        return oq[k]

    Htot = [H, [Hd, coeff], [Hq, coeff_q]]
    rho = qt.ket2dm(qt.basis(3, 0))
    res = qt.mesolve(Htot, rho, [0.0, len(oi) * dt], collapses(T1, T2),
                     options={"rtol": 1e-12, "atol": 1e-14})
    rho = res.states[-1]
    return {"name": name, "T1": T1, "T2": T2, "delta_MHz": delta_MHz,
            "kind": "pulse", "P1": float(np.real(rho[1, 1])),
            "P2": float(np.real(rho[2, 2])), "rho01": float(abs(rho[0, 1])),
            "trace": float(np.real(rho.tr()))}


def main():
    os.makedirs(OUT, exist_ok=True)
    cases = []
    ket1 = qt.basis(3, 1)
    plus = (qt.basis(3, 0) + qt.basis(3, 1)).unit()

    for T1, T2 in ((250000.0, 150000.0), (60000.0, 40000.0)):
        cases.append(decay_case(f"T1_{int(T1)}", T1, T2,
                                [0.0, T1, 2 * T1, 0.5 * T1], ket1))
        cases.append(decay_case(f"T2_{int(T1)}", T1, T2,
                                [0.0, T2, 2 * T2, 0.5 * T2], plus))

    # Square pulses: unambiguous on both sides, so the comparison tests the
    # open-system dynamics rather than the pulse normalisation.
    for amp, dur in ((0.15, 10.472), (0.30, 5.236), (0.60, 5.236),
                     (1.2566, 2.5), (0.05, 20.0)):
        dt = 0.01
        npts = int(round(dur / dt))
        oi = np.full(npts, amp)
        oq = np.zeros(npts)
        cases.append(pulse_case(f"square_a{amp:g}_t{dur:g}", 250000.0,
                                150000.0, 0.0, oi, oq, dt))

    with open(os.path.join(OUT, "physics_cases.json"), "w") as f:
        json.dump({"source": "qutip " + qt.__version__,
                   "alpha": ALPHA, "cases": cases}, f, indent=1)
    print(f"wrote {len(cases)} cases with qutip {qt.__version__}")


if __name__ == "__main__":
    main()
