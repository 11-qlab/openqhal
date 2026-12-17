#!/usr/bin/env python3
"""Two-qubit gate corpus: CZ and cross-resonance, recomputed in QuTiP.

Second implementation of the same model as two_qubit.hpp:
    H = (alpha/2) n(n-1) (x) I + I (x) (alpha/2) n(n-1) + (pi/4T) Z(x)Z
        [+ delta*n (x) I + J(a^dag (x) a + a (x) a^dag) + (Omega/2)(a+a^dag)(x) I]
    Z_eff = diag(1, -1, 0)
Qubit order: q0 is the first tensor factor.
"""
import json
import os

import numpy as np
import qutip as qt

ALPHA = -0.33 * 2 * np.pi
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "corpus_twoq")

a = qt.destroy(3)
n = a.dag() * a
I3 = qt.qeye(3)
N0 = qt.tensor(n, I3)
N1 = qt.tensor(I3, n)
A0 = qt.tensor(a, I3)
A1 = qt.tensor(I3, a)
Z = qt.Qobj(np.diag([1.0, -1.0, 0.0]).astype(complex))
ZZ = qt.tensor(Z, Z)


def collapses(T1, T2):
    gphi = max(1.0 / T2 - 1.0 / (2.0 * T1), 0.0)
    out = []
    for Nq, Aq in ((N0, A0), (N1, A1)):
        out.append(np.sqrt(1.0 / T1) * Aq)
        out.append(np.sqrt(gphi / 2.0) * (2 * Nq - qt.tensor(I3, I3)))
    return out


def static():
    return 0.5 * ALPHA * (N0 * N0 - N0) + 0.5 * ALPHA * (N1 * N1 - N1)


def metrics(H, T, T1, T2, decoherence):
    """H is time independent, so use the exact exponential rather than an ODE
    solver: the dissipative part is stiff at 350 ns and scipy's integrator
    gives up."""
    coll = collapses(T1, T2) if decoherence else []
    prop = (qt.liouvillian(H, coll) * T).expm() if decoherence else None
    U = (-1j * H * T).expm() if not decoherence else None
    fid = leak = 0.0
    for a0 in (0, 1):
        for b0 in (0, 1):
            k = a0 * 3 + b0
            rho = qt.ket2dm(qt.tensor(qt.basis(3, a0), qt.basis(3, b0)))
            if decoherence:
                rho = qt.vector_to_operator(
                    prop * qt.operator_to_vector(rho))
            else:
                rho = U * rho * U.dag()
            inside = stay = 0.0
            for i in range(9):
                p = float(np.real(rho[i, i]))
                if i // 3 < 2 and i % 3 < 2:
                    inside += p
                if i == k:
                    stay += p
            fid += stay
            leak += 1.0 - inside
    return fid / 4.0, leak / 4.0


def main():
    os.makedirs(OUT, exist_ok=True)
    cases = []

    # CZ: closed and open, several gate windows
    for T in (20.0, 50.0, 350.0):
        H = static() + ZZ * (np.pi / (4.0 * T))
        f, l = metrics(H, T, 250000.0, 150000.0, False)
        cases.append({"kind": "cz", "name": f"cz_closed_T{T:g}", "T": T,
                      "T1": 250000.0, "T2": 150000.0, "decoherence": 0,
                      "fidelity": f, "leakage": l})
        f, l = metrics(H, T, 250000.0, 150000.0, True)
        cases.append({"kind": "cz", "name": f"cz_open_T{T:g}", "T": T,
                      "T1": 250000.0, "T2": 150000.0, "decoherence": 1,
                      "fidelity": f, "leakage": l})

    # cross-resonance: leakage grows with drive amplitude
    for Om in (0.02, 0.05, 0.10, 0.20, 0.40):
        T = 350.0
        H = (static() + ZZ * (np.pi / (4.0 * T))
             + 0.0 * N0
             + 0.01 * (A0.dag() * A1 + A0 * A1.dag())
             + (0.5 * Om) * (A0 + A0.dag()))
        f, l = metrics(H, T, 250000.0, 150000.0, True)
        cases.append({"kind": "cr", "name": f"cr_omega{Om:g}", "T": T,
                      "omega": Om, "T1": 250000.0, "T2": 150000.0,
                      "decoherence": 1, "fidelity": f, "leakage": l})

    with open(os.path.join(OUT, "twoq_cases.json"), "w") as f:
        json.dump({"source": "qutip " + qt.__version__, "cases": cases},
                  f, indent=1)
    for c in cases:
        print(f"  {c['name']:16s} fidelity={c['fidelity']:.9f} "
              f"leakage={c['leakage']:.6e}")
    print(f"wrote {len(cases)} cases")


if __name__ == "__main__":
    main()
