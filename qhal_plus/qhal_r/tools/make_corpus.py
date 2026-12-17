#!/usr/bin/env python3
"""Generate a golden QASM corpus with Qiskit as the independent reference.

Each circuit becomes two files under corpus/:
    <family>/<name>.qasm   OpenQASM 2.0 text
    <family>/<name>.json   {"n_qubits", "probs"} where probs maps the
                           measurement bitstring (qubit 0 leftmost, matching
                           the C++ convention) to its exact probability.

The reference is Qiskit's Statevector, so the corpus is anchored to an
implementation that shares no code with this project.
"""
import json
import os
import random

from qiskit import QuantumCircuit, transpile
from qiskit.qasm2 import dumps
from qiskit.quantum_info import Statevector

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "corpus")
rng = random.Random(20261216)


def big_endian_probs(qc):
    """Exact measurement distribution, qubit 0 as the most significant bit."""
    qc = qc.remove_final_measurements(inplace=False)   # Statevector has no classical bits
    sv = Statevector(qc)
    p = sv.probabilities()
    n = qc.num_qubits
    out = {}
    for i, prob in enumerate(p):
        if prob < 1e-12:
            continue
        # qiskit index: qubit 0 is the least significant bit
        bits = format(i, f"0{n}b")[::-1]
        out[bits] = out.get(bits, 0.0) + float(prob)
    return out


def emit(family, name, qc):
    d = os.path.join(OUT, family)
    os.makedirs(d, exist_ok=True)
    qasm = dumps(qc)
    probs = big_endian_probs(qc)
    with open(os.path.join(d, name + ".qasm"), "w") as f:
        f.write(qasm)
    with open(os.path.join(d, name + ".json"), "w") as f:
        json.dump({"n_qubits": qc.num_qubits,
                   "source": "qiskit " + __import__("qiskit").__version__,
                   "probs": probs}, f, indent=1, sort_keys=True)


def measured(qc):
    qc = qc.copy()
    qc.measure_all()
    return qc


def families():
    # 1. Bell and GHZ
    for n in range(2, 7):
        qc = QuantumCircuit(n)
        qc.h(0)
        for i in range(n - 1):
            qc.cx(i, i + 1)
        yield "ghz", f"ghz_{n}", measured(qc)

    # 2. QFT
    for n in range(2, 6):
        for phase in (0, 1):
            qc = QuantumCircuit(n)
            if phase:
                qc.x(0)
            for q in range(n):
                qc.h(q)
                for k in range(q + 1, n):
                    qc.cp(3.141592653589793 / (1 << (k - q)), k, q)
            for i in range(n // 2):
                qc.swap(i, n - 1 - i)
            yield "qft", f"qft_{n}_{'x' if phase else 'z'}", measured(qc)

    # 3. Grover
    for n in range(2, 5):
        qc = QuantumCircuit(n)
        qc.h(range(n))
        for _ in range(1):
            qc.cz(0, n - 1)
            qc.h(range(n))
            qc.x(range(n))
            qc.h(n - 1)
            qc.mcx(list(range(n - 1)), n - 1)
            qc.h(n - 1)
            qc.x(range(n))
            qc.h(range(n))
        yield "grover", f"grover_{n}", measured(qc)

    # 4. Random Clifford-ish circuits, several depths
    for n in (2, 3, 4, 5):
        for depth in (2, 4, 8, 16, 32):
            for trial in range(6):
                qc = QuantumCircuit(n)
                for _ in range(depth):
                    g = rng.choice(["h", "s", "x", "y", "z", "t",
                                    "cx", "cz", "swap", "rx", "ry", "rz"])
                    if g in ("cx", "cz", "swap") and n > 1:
                        a, b = rng.sample(range(n), 2)
                        getattr(qc, g)(a, b)
                    elif g in ("rx", "ry", "rz"):
                        getattr(qc, g)(rng.uniform(-3.1, 3.1),
                                       rng.randrange(n))
                    else:
                        getattr(qc, g)(rng.randrange(n))
                yield ("random", f"random_n{n}_d{depth}_t{trial}", measured(qc))

    # 5. Transpiled to a hardware basis: exercises sx, rz(pi/2) expressions
    for n in (2, 3, 4, 5):
        for trial in range(8):
            qc = QuantumCircuit(n)
            for _ in range(6):
                qc.h(rng.randrange(n))
                if n > 1:
                    a, b = rng.sample(range(n), 2)
                    qc.cx(a, b)
                qc.rz(rng.uniform(-3.1, 3.1), rng.randrange(n))
            t = transpile(qc, basis_gates=["rz", "sx", "cx"],
                          optimization_level=1, seed_transpiler=trial)
            yield "transpiled", f"transpiled_n{n}_t{trial}", measured(t)

    # 6. Structured states
    for n in (2, 3, 4, 5, 6):
        qc = QuantumCircuit(n)
        qc.h(range(n))
        qc.ry(0.7, 0)
        for i in range(n - 1):
            qc.cx(i, i + 1)
        yield "structured", f"w_state_{n}", measured(qc)

    # 7. Deep circuits with every rotation family, to stress the parser
    for n in (2, 3, 4):
        for trial in range(6):
            qc = QuantumCircuit(n)
            for k in range(20):
                qc.ry(0.31 * k + 0.07 * trial, k % n)
                qc.rz(-0.17 * k, (k + 1) % n)
                if n > 1:
                    qc.cx(k % n, (k + 1) % n)
                if k % 3 == 0:
                    qc.cp(0.11 * k, k % n, (k + 1) % n)
            yield "deep", f"deep_n{n}_t{trial}", measured(qc)


def main():
    n = 0
    for family, name, qc in families():
        emit(family, name, qc)
        n += 1
    print(f"wrote {n} circuits ({2*n} files) under {os.path.normpath(OUT)}")


if __name__ == "__main__":
    main()
