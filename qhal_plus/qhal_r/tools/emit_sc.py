"""Emit the rotated surface code checks and logicals as a C++ header."""
import stim

def extract(d):
    c = stim.Circuit.generated("surface_code:rotated_memory_z",
                               distance=d, rounds=1)
    coords = c.get_final_qubit_coordinates()
    insts = list(c.flattened())

    # the check basis is encoded by M (Z-type) vs MX (X-type) in round one
    MEAS = ("M", "MX", "MR", "MRX")
    anc, kind, in_meas = [], {}, False
    for inst in insts:
        if inst.name in MEAS:
            in_meas = True
            for t in inst.targets_copy():
                if t.is_qubit_target:
                    if t.value not in kind:
                        anc.append(t.value)
                    kind[t.value] = "X" if inst.name in ("MX", "MRX") else "Z"
        elif in_meas:
            break
    data = sorted(set(coords) - set(anc))
    didx = {q: i for i, q in enumerate(data)}
    n = len(data)

    support = {a: set() for a in anc}
    for inst in insts:
        if inst.name in MEAS:
            break
        if inst.name in ("CX", "CNOT"):
            ts = inst.targets_copy()
            for k in range(0, len(ts), 2):
                a, b = ts[k].value, ts[k + 1].value
                # Z-checks drive the ancilla as target, X-checks as control
                if b in support and a in didx:
                    support[b].add(didx[a]); kind[b] = "Z"
                elif a in support and b in didx:
                    support[a].add(didx[b]); kind[a] = "X"

    checks = [(kind[a], sorted(support[a])) for a in anc if support[a]]

    # logical Z from the final observable
    final_m = [inst for inst in insts if inst.name in ("M", "MX")][-1]
    meas_order = [t.value for t in final_m.targets_copy() if t.is_qubit_target]
    lz = set()
    for inst in insts:
        if inst.name == "OBSERVABLE_INCLUDE":
            for t in inst.targets_copy():
                if t.is_measurement_record_target:
                    q = meas_order[len(meas_order) + t.value]
                    lz.add(didx[q])
    return n, checks, sorted(lz)

def pauli_vec(n, typ, sup):
    v = [0] * (2 * n)
    for i in sup:
        if typ == "X": v[i] = 1
        else: v[n + i] = 1
    return v

def symp(u, v, n):
    s = 0
    for i in range(n):
        s ^= u[i] & v[n + i]
        s ^= u[n + i] & v[i]
    return s

def min_logical_weight(n, checks, lz):
    """Brute force over all X-type Paulis (d=3 only)."""
    cv = [pauli_vec(n, t, s) for t, s in checks]
    lzv = pauli_vec(n, "Z", lz)
    best = None
    for mask in range(1, 1 << n):
        sup = [i for i in range(n) if mask >> i & 1]
        v = pauli_vec(n, "X", sup)
        if any(symp(v, c, n) for c in cv):
            continue                      # not a logical operator
        if symp(v, lzv, n) == 0:
            continue                      # commutes with Zbar: trivial
        best = len(sup) if best is None else min(best, len(sup))
    return best

lines = ['// Generated from stim 1.15 surface_code:rotated_memory_z (rounds=1).',
         '// Do not edit by hand; see tools/emit_sc.py.',
         '#pragma once', '', '#include <array>', '#include <vector>', '',
         'namespace qhal {', '',
         'struct SurfaceCheck { int type; std::vector<int> support; };  // 0=Z 1=X',
         'struct SurfaceDef {',
         '    int d; int n;',
         '    std::vector<SurfaceCheck> checks;',
         '    std::vector<int> logical_z;',
         '};', '']

for d in (3, 5):
    n, checks, lz = extract(d)
    lines.append(f'inline SurfaceDef surface_d{d}() {{')
    lines.append(f'    SurfaceDef s{{ {d}, {n}, {{')
    for t, sup in checks:
        sup_s = ", ".join(str(i) for i in sup)
        lines.append(f'        {{ {1 if t=="X" else 0}, {{{sup_s}}} }},')
    lines.append('    }, {')
    lines.append('        ' + ", ".join(str(i) for i in lz))
    lines.append('    } };')
    lines.append('    return s;')
    lines.append('}')
    lines.append('')
    print(f"d={d}: n={n} checks={len(checks)} |Zbar|={len(lz)}")
    if d == 3:
        print(f"   brute-force distance = {min_logical_weight(n, checks, lz)} (expect 3)")

lines.append('}  // namespace qhal')
open('../include/qhal/surface_data.hpp', 'w').write("\n".join(lines) + "\n")
print("wrote include/qhal/surface_data.hpp")
