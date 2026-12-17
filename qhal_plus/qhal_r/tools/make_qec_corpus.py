#!/usr/bin/env python3
"""QEC golden corpus: the 5-qutrit repetition round, recomputed in QuTiP.

This is a second, independent implementation of the same model the C++ suite
implements in qec.hpp: same circuit, same Lindblad leakage, same CNOT, same
Kraus readout, same decoder. Agreement checks the implementation, not the
model.

Qubit order matches the C++ side: q0 is the most significant tensor factor.
"""
import json
import os

import numpy as np
import qutip as qt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "corpus_qec")
N, L, DIM = 5, 3, 243
DATA, ANC = [0, 1, 2], [3, 4]
PAIRS = [(0, 3), (1, 3), (1, 4), (2, 4)]
ETA = 0.004
T_GATE = 6.0


def idx(*d):
    v = 0
    for x in d:
        v = v * 3 + x
    return v


def embed1(op, q):
    ops = [qt.qeye(3)] * N
    ops[q] = qt.Qobj(op)
    return qt.tensor(ops)


def embed2(u9, qc, qt_):
    full = np.zeros((DIM, DIM), dtype=complex)
    for i in range(DIM):
        digs = []
        x = i
        for _ in range(N):
            digs.append(x % 3)
            x //= 3
        digs = digs[::-1]
        for j in range(DIM):
            dj = []
            x = j
            for _ in range(N):
                dj.append(x % 3)
                x //= 3
            dj = dj[::-1]
            if any(digs[k] != dj[k] for k in range(N) if k not in (qc, qt_)):
                continue
            full[i, j] = u9[digs[qc] * 3 + digs[qt_], dj[qc] * 3 + dj[qt_]]
    return qt.Qobj(full, dims=[[3] * N, [3] * N])


def cnot9(eta):
    u = np.eye(9, dtype=complex)
    u[3, 3] = u[4, 4] = 0.0
    u[3, 4] = u[4, 3] = 1.0
    a, b = np.sqrt(1 - eta), np.sqrt(eta)
    u[6, 6] = a; u[7, 6] = b
    u[7, 7] = a; u[6, 7] = -b
    return u


def lift2(op):
    out = np.eye(3, dtype=complex)
    out[:2, :2] = op
    return out


X2 = np.array([[0, 1], [1, 0]], dtype=complex)
Z2 = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = [lift2(X2), lift2(1j * X2 @ Z2), lift2(Z2)]


def leakage_ops():
    op = np.zeros((3, 3), dtype=complex)
    op[2, 1] = 1.0
    return [embed1(op, q) for q in range(N)]


def round_dm(p_leak, p_pauli, logical_one):
    base = idx(1, 1, 1, 0, 0) if logical_one else idx(0, 0, 0, 0, 0)
    digs = [(base // (3 ** (N - 1 - k))) % 3 for k in range(N)]
    rho = qt.ket2dm(qt.tensor([qt.basis(3, d) for d in digs]))
    cn = {p: embed2(cnot9(ETA), p[0], p[1]) for p in PAIRS}
    g = p_leak / T_GATE
    coll = [np.sqrt(g) * o for o in leakage_ops()]
    for pair in PAIRS:
        if p_leak > 0:
            rho = qt.mesolve(qt.qzero([3] * N), rho, [0, T_GATE], coll,
                             options={"rtol": 1e-12, "atol": 1e-14}).states[-1]
        rho = cn[pair] * rho * cn[pair].dag()
        if p_pauli > 0:
            for q in DATA:
                acc = (1 - p_pauli) * rho
                for P in PAULI:
                    op = embed1(P, q)
                    acc = acc + (p_pauli / 3) * op * rho * op.dag()
                rho = acc

    m0 = np.diag([1.0, 0.0, 1 / np.sqrt(2)]).astype(complex)
    m1 = np.diag([0.0, 1.0, 1 / np.sqrt(2)]).astype(complex)
    total = 0.0
    for a0 in (0, 1):
        for a1 in (0, 1):
            M = embed1(m0 if a0 == 0 else m1, ANC[0]) * \
                embed1(m0 if a1 == 0 else m1, ANC[1])
            rp = M * rho * M.dag()
            p = float(np.real(rp.tr()))
            if p < 1e-12:
                continue
            rp = rp / p
            c = {(1, 0): 0, (0, 1): 2, (1, 1): 1}.get((a0, a1), -1)
            if c >= 0:
                op = embed1(X2_3, c)
                rp = op * rp * op.dag()
            ok = float(np.real(sum(rp[base + k, base + k] for k in range(9))))
            total += p * (1.0 - ok)
    return total


X2_3 = lift2(X2)

def main():
    os.makedirs(OUT, exist_ok=True)
    cases = []
    for p_leak in (0.0, 1e-3, 4e-3, 8e-3):
        for p_pauli in (0.0, 2e-3):
            for one in (0, 1):
                cases.append({"p_leak": p_leak, "p_pauli": p_pauli,
                              "logical_one": one,
                              "P_L": round_dm(p_leak, p_pauli, bool(one))})
                print(f"  p_leak={p_leak:g} p_pauli={p_pauli:g} 1L={one} "
                      f"-> {cases[-1]['P_L']:.9f}")
    with open(os.path.join(OUT, "qec_cases.json"), "w") as f:
        json.dump({"source": "qutip " + qt.__version__, "eta": ETA,
                   "T_gate": T_GATE, "cases": cases}, f, indent=1)
    print(f"wrote {len(cases)} cases")


if __name__ == "__main__":
    main()
