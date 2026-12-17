#!/usr/bin/env python3
"""Conditional / feed-forward corpus.

Circuits that measure into a 1-bit classical register and then apply gates
only when that bit is set, so the QASM carries `if(c==1) ...`.  The reference
distribution is exact: branch on every measurement outcome with Qiskit's
Statevector, applying the condition at each step.
"""
import json
import os

import numpy as np
import qiskit
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.qasm2 import dumps
from qiskit.quantum_info import Statevector

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "corpus_cond")
rng = np.random.default_rng(77)


def branch(qc):
    """Exact distribution over all classical bits, honouring conditions."""
    n = qc.num_qubits
    nc = qc.num_clbits
    out = {}

    def walk(index, cbits, sv, prob):
        if index == len(qc.data):
            key = "".join(str(cbits[k]) for k in range(nc - 1, -1, -1))
            out[key] = out.get(key, 0.0) + prob
            return
        inst = qc.data[index]
        op = inst.operation
        name = op.name

        # if_else: apply the true body when the condition holds
        if name == "if_else":
            true_body = op.blocks[0]
            cond = op.condition
            reg, val = cond[0], cond[1]
            # condition on the whole register: compare its integer value
            if hasattr(reg, "size"):
                base = qc.find_bit(reg[0]).index
                width = reg.size
            else:
                base = qc.find_bit(reg).index
                width = 1
            got = 0
            for k in range(width):
                got |= cbits[base + k] << k
            if got == (1 if val else 0) if width == 1 else got == val:
                outer = [qc.find_bit(q).index for q in inst.qubits]
                sv2 = sv
                for binst in true_body.data:
                    bq = [outer[true_body.find_bit(q).index]
                          for q in binst.qubits]
                    sv2 = sv2.evolve(binst.operation, qargs=bq)
                walk(index + 1, cbits, sv2, prob)
            else:
                walk(index + 1, cbits, sv, prob)
            return

        if name == "measure":
            q = qc.find_bit(inst.qubits[0]).index
            cbit = qc.find_bit(inst.clbits[0]).index
            probs = sv.probabilities([q])
            amps = np.array(sv.data, dtype=complex).reshape([2] * n)
            for outcome in (0, 1):
                pr = float(probs[outcome])
                if pr < 1e-12:
                    continue
                sl = [slice(None)] * n
                sl[n - 1 - q] = outcome
                a2 = np.zeros_like(amps)
                a2[tuple(sl)] = amps[tuple(sl)]
                nrm = np.linalg.norm(a2)
                if nrm < 1e-12:
                    continue
                nb = list(cbits)
                nb[cbit] = outcome
                walk(index + 1, nb, Statevector(a2.reshape(-1) / nrm), prob * pr)
            return

        qargs = [qc.find_bit(q).index for q in inst.qubits]
        walk(index + 1, cbits, sv.evolve(op, qargs=qargs), prob)

    walk(0, [0] * nc, Statevector.from_int(0, 2 ** n), 1.0)
    return out


def emit(name, qc):
    d = os.path.join(OUT, "cond")
    os.makedirs(d, exist_ok=True)
    probs = branch(qc)
    total = sum(probs.values())
    if abs(total - 1.0) > 1e-9:
        raise SystemExit(f"{name}: probabilities sum to {total}")
    with open(os.path.join(d, name + ".qasm"), "w") as f:
        f.write(dumps(qc))
    with open(os.path.join(d, name + ".json"), "w") as f:
        json.dump({"n_qubits": qc.num_qubits, "n_clbits": qc.num_clbits,
                   "source": "qiskit " + qiskit.__version__,
                   "probs": probs}, f, indent=1, sort_keys=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    made = 0

    # 1. measure, then flip conditionally: the two bits must always agree
    for n in (2, 3):
        qc = QuantumCircuit(n, n)
        qc.h(0)
        qc.measure(0, 0)
        with qc.if_test((qc.cregs[0], 1)):
            qc.x(1)
        qc.measure(1, 1)
        for q in range(2, n):
            qc.h(q)
            qc.measure(q, q)
        emit(f"ff_flip_n{n}", qc)
        made += 1

    # 2. conditional on a superposition outcome, then more gates
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.cregs[0], 1)):
        qc.x(1)
    qc.h(1)
    qc.measure(1, 1)
    emit("ff_then_h", qc)
    made += 1

    # 3. conditional rotation: outcome-dependent angle
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.cregs[0], 1)):
        qc.ry(1.0, 1)
    qc.measure(1, 1)
    emit("ff_ry", qc)
    made += 1

    # 4. two conditions in sequence
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.cregs[0], 1)):
        qc.x(1)
    qc.measure(1, 1)
    with qc.if_test((qc.cregs[0], 1)):
        qc.x(2)
    qc.measure(2, 2)
    emit("ff_chain", qc)
    made += 1

    # 5. conditional that never fires (value 0 on a register that is always 0)
    qc = QuantumCircuit(2, 2)
    qc.measure(0, 0)
    with qc.if_test((qc.cregs[0], 1)):
        qc.x(1)
    qc.measure(1, 1)
    emit("ff_never", qc)
    made += 1

    # 6. random conditionals
    for trial in range(6):
        n = 3
        qc = QuantumCircuit(n, n)
        for step in range(5):
            g = int(rng.integers(0, 3))
            if g == 0:
                qc.h(int(rng.integers(0, n)))
            elif g == 1:
                a, b = rng.choice(n, 2, replace=False)
                qc.cx(int(a), int(b))
            else:
                q = int(rng.integers(0, n))
                qc.measure(q, q)
                with qc.if_test((qc.cregs[0], 1)):
                    qc.z(int(rng.integers(0, n)))
        for q in range(n):
            qc.measure(q, q)
        emit(f"ff_rand_{trial}", qc)
        made += 1

    print(f"wrote {made} conditional circuits")


if __name__ == "__main__":
    main()
