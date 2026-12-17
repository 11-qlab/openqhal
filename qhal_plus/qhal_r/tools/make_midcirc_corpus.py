#!/usr/bin/env python3
"""Mid-circuit measurement corpus.

Every circuit here measures partway through and then keeps applying gates,
which exercises the per-shot path in the statevector backend.  The reference
distribution is computed exactly by branching on each measurement outcome
with Qiskit's Statevector, so no sampling error enters the reference.
"""
import json
import os

import numpy as np
import qiskit
from qiskit import QuantumCircuit
from qiskit.qasm2 import dumps
from qiskit.quantum_info import Statevector

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "corpus_mid")
rng = np.random.default_rng(20261216)


def branch(qc):
    """Exact distribution over classical bits, branching on measurements."""
    n = qc.num_qubits
    nc = qc.num_clbits
    out = {}

    # accumulate probabilities rather than branch-count
    def walk2(index, clbits, sv, prob):
        # clbits is indexed BY CLBIT NUMBER: a qubit measured twice overwrites
        # its clbit, which is what QASM semantics require.
        if index == len(qc.data):
            # clbit 0 is the RIGHTMOST character, matching Circuit::format_bits
            key = "".join(str(clbits[k]) for k in range(nc - 1, -1, -1))
            out[key] = out.get(key, 0.0) + prob
            return
        inst = qc.data[index]
        name = inst.operation.name
        if name == "measure":
            q = qc.find_bit(inst.qubits[0]).index
            cbit = qc.find_bit(inst.clbits[0]).index
            probs = sv.probabilities([q])
            amps = np.array(sv.data, dtype=complex).reshape([2] * n)
            for outcome in (0, 1):
                pr = float(probs[outcome])
                if pr < 1e-12:
                    continue
                # statevector index has qubit 0 as the LEAST significant bit,
                # so axis n-1-q is qubit q after the reshape
                sl = [slice(None)] * n
                sl[n - 1 - q] = outcome
                amps2 = np.zeros_like(amps)
                amps2[tuple(sl)] = amps[tuple(sl)]
                nrm = np.linalg.norm(amps2)
                if nrm < 1e-12:
                    continue
                newc = list(clbits)
                newc[cbit] = outcome
                walk2(index + 1, newc,
                      Statevector(amps2.reshape(-1) / nrm), prob * pr)
            return
        # Qiskit 2.x dropped QuantumCircuit.set_statevector; evolve the
        # statevector by the instruction directly instead
        qargs = [qc.find_bit(q).index for q in inst.qubits]
        walk2(index + 1, clbits, sv.evolve(inst.operation, qargs=qargs), prob)

    walk2(0, [0] * nc, Statevector.from_int(0, 2 ** n), 1.0)
    return out


def emit(family, name, qc):
    d = os.path.join(OUT, family)
    os.makedirs(d, exist_ok=True)
    probs = branch(qc)
    total = sum(probs.values())
    if abs(total - 1.0) > 1e-9:
        raise SystemExit(f"{name}: branch probabilities sum to {total}")
    with open(os.path.join(d, name + ".qasm"), "w") as f:
        f.write(dumps(qc))
    with open(os.path.join(d, name + ".json"), "w") as f:
        json.dump({"n_qubits": qc.num_qubits, "n_clbits": qc.num_clbits,
                   "source": "qiskit " + qiskit.__version__,
                   "probs": probs}, f, indent=1, sort_keys=True)
    return len(probs)


def main():
    os.makedirs(OUT, exist_ok=True)
    n_made = 0
    # mid-circuit measure, then continue: entanglement survives on other qubits
    for n in (2, 3, 4):
        qc = QuantumCircuit(n, n)
        qc.h(0)
        for i in range(n - 1):
            qc.cx(i, i + 1)
        qc.measure(0, 0)
        qc.h(1)
        qc.cx(1, n - 1 if n > 2 else 0)
        for i in range(1, n):
            qc.measure(i, i)
        emit("midcirc", f"mid_n{n}", qc)
        n_made += 1

    # measure in the middle of a GHZ, then re-entangle
    for n in (3, 4):
        qc = QuantumCircuit(n, n)
        qc.h(0)
        for i in range(n - 1):
            qc.cx(i, i + 1)
        qc.measure(0, 0)
        qc.ry(0.7, 1)
        qc.cz(1, 2)
        qc.measure(1, 1)
        qc.cx(2, 0)
        for i in range(2, n):
            qc.measure(i, i)
        emit("midcirc", f"ghz_mid_n{n}", qc)
        n_made += 1

    # random mid-circuit measurement circuits
    for trial in range(12):
        n = 3
        qc = QuantumCircuit(n, n)
        for step in range(6):
            g = rng.integers(0, 4)
            if g == 0:
                qc.h(int(rng.integers(0, n)))
            elif g == 1:
                a_, b_ = rng.choice(n, 2, replace=False)
                qc.cx(int(a_), int(b_))
            elif g == 2:
                qc.rz(float(rng.uniform(-3, 3)), int(rng.integers(0, n)))
            else:
                q = int(rng.integers(0, n))
                qc.measure(q, q)
        for q in range(n):
            qc.measure(q, q)
        emit("midcirc", f"rand_mid_{trial}", qc)
        n_made += 1

    print(f"wrote {n_made} mid-circuit circuits")


if __name__ == "__main__":
    main()
