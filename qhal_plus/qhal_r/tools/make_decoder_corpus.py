#!/usr/bin/env python3
"""Decoder reference by exhaustive minimum-weight decoding (d=3 only).

For d=3 the code has 9 data qubits, so every one of the 2^9 error patterns can
be enumerated and the true minimum-weight correction found exactly.  That is a
stronger reference than a heuristic matcher: it is optimal by construction.

d=5 has 25 data qubits and cannot be enumerated, so it is not covered here.
Its numbers are a regression baseline only, not an external reference.

Note: two attempts at a PyMatching reference failed to reproduce this graph's
semantics (fault-id and observable indexing), and the results disagreed with
this exact solver by 3x.  The exact solver was kept.
"""
import json
import os

import numpy as np
import stim

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "corpus_decoder")


def extract(d):
    c = stim.Circuit.generated("surface_code:rotated_memory_z",
                               distance=d, rounds=1)
    coords = c.get_final_qubit_coordinates()
    insts = list(c.flattened())
    MEAS = ("M", "MX", "MR", "MRX")
    anc, in_meas = [], False
    for inst in insts:
        if inst.name in MEAS:
            in_meas = True
            for t in inst.targets_copy():
                if t.is_qubit_target and t.value not in anc:
                    anc.append(t.value)
        elif in_meas:
            break
    data = sorted(set(coords) - set(anc))
    didx = {q: i for i, q in enumerate(data)}
    support = {a: set() for a in anc}
    kind = {}
    for inst in insts:
        if inst.name in MEAS:
            break
        if inst.name in ("CX", "CNOT"):
            ts = inst.targets_copy()
            for k in range(0, len(ts), 2):
                a, b = ts[k].value, ts[k + 1].value
                if b in support and a in didx:
                    support[b].add(didx[a]); kind[b] = 0
                elif a in support and b in didx:
                    support[a].add(didx[b]); kind[a] = 1
    z = [sorted(support[a]) for a in anc if support[a] and kind.get(a) == 0]
    x = [sorted(support[a]) for a in anc if support[a] and kind.get(a) == 1]
    return len(data), z, x


def _rref(rows, n):
    rows = list(rows); piv = []; r = 0
    for c in range(n):
        p = next((i for i in range(r, len(rows)) if (rows[i] >> c) & 1), None)
        if p is None:
            continue
        rows[r], rows[p] = rows[p], rows[r]
        for i in range(len(rows)):
            if i != r and ((rows[i] >> c) & 1):
                rows[i] ^= rows[r]
        piv.append(c); r += 1
        if r == len(rows):
            break
    return rows, piv


def _in_span(v, rows, n):
    red, _ = _rref(rows, n)
    x = v
    for row in red:
        if row == 0:
            continue
        lead = row.bit_length() - 1
        if (x >> lead) & 1:
            x ^= row
    return x == 0


def logical_z(xchecks, zchecks, n):
    """Commutes with every stabiliser and is not itself a stabiliser."""
    allc = [sum(1 << q for q in row) for row in xchecks + zchecks]
    red, piv = _rref(allc, n)
    free = [c for c in range(n) if c not in piv]
    zrows = [sum(1 << q for q in row) for row in zchecks]
    for f in free:
        v = 1 << f
        for i, pc in enumerate(piv):
            if bin(red[i] & v).count("1") % 2:
                v |= 1 << pc
        if not _in_span(v, zrows, n):
            return [(v >> q) & 1 for q in range(n)]
    raise SystemExit("no logical found")


def main():
    os.makedirs(OUT, exist_ok=True)
    shots, seed = 20000, 7
    d = 3
    n, zchecks, xchecks = extract(d)
    logical = logical_z(xchecks, zchecks, n)
    L = [q for q in range(n) if logical[q]]
    print(f"d={d}: {n} data qubits, {len(zchecks)} Z checks, logical support {L}")

    # syndrome of every error pattern, plus its weight
    table = {}
    for mask in range(1 << n):
        syn = tuple(int(sum((mask >> q) & 1 for q in s) % 2) for s in zchecks)
        w = bin(mask).count("1")
        if syn not in table or w < table[syn][1]:
            table[syn] = (mask, w)

    rng = np.random.default_rng(seed)
    cases = []
    for p in (0.02, 0.05, 0.08, 0.10):
        fails = 0
        for _ in range(shots):
            err = rng.random(n) < p
            mask = sum(1 << q for q in range(n) if err[q])
            syn = tuple(int(sum((mask >> q) & 1 for q in s) % 2) for s in zchecks)
            corr = table[syn][0]
            if sum(((mask ^ corr) >> q) & 1 for q in L) % 2:
                fails += 1
        cases.append({"d": d, "p": p, "p_logical": fails / shots,
                      "failures": fails})
        print(f"  p={p:.2f} -> {fails/shots:.6f} ({fails}/{shots})")

    with open(os.path.join(OUT, "decoder_cases.json"), "w") as fh:
        json.dump({"source": "exhaustive minimum-weight decoding (exact)",
                   "stim": stim.__version__, "shots": shots, "seed": seed,
                   "model": "code capacity, independent X errors, perfect syndrome",
                   "note": "d=5 cannot be enumerated and is not covered",
                   "cases": cases}, fh, indent=1)
    print(f"wrote {len(cases)} cases")


if __name__ == "__main__":
    main()
