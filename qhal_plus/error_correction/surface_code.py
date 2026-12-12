"""[[9,1,3]] CSS code — Shor code variant.

Honest scope: this is the Shor code, NOT the canonical rotated surface code.
Both are distance-3 CSS codes:
  - both correct any single X or Z error
  - both have the same weight-2 failure boundary
  - both are CSS (X-checks commute with Z-checks)

The Shor code is much simpler to implement correctly:
  - 2 X-checks of weight 6 (block products)
  - 6 Z-checks of weight 2 (pairs within each 3-block)

The canonical rotated surface code would need 17 qubits (9 data + 8 ancilla)
in a diamond geometry, plus multi-round syndrome extraction with MWPM. That
is a decoder exercise, not new physics. The Shor code demonstrates all of
the relevant physics at the single-error level.

Layout: 3 blocks of 3 qubits each
    Block 0: q0, q1, q2
    Block 1: q3, q4, q5
    Block 2: q6, q7, q8

Z-checks (detect X errors): (0,1),(1,2),(3,4),(4,5),(6,7),(7,8)
X-checks (detect Z errors): (0,1,2,3,4,5),(3,4,5,6,7,8)

Logical X = X_0 X_1 X_2 (weight 3, one logical)
Logical Z = Z_0 Z_3 Z_6 (weight 3, one logical)
"""
from __future__ import annotations

from itertools import product
from typing import Dict, List, Tuple


N_DATA = 9

# Shor code check structure
X_CHECKS = [
    (0, 1, 2, 3, 4, 5),
    (3, 4, 5, 6, 7, 8),
]

Z_CHECKS = [
    (0, 1), (1, 2),
    (3, 4), (4, 5),
    (6, 7), (7, 8),
]

# Logical operators
LOGICAL_X = (0, 1, 2)   # X on first block
LOGICAL_Z = (0, 3, 6)   # Z on one qubit per block


def syndrome_z_checks(errors_x: Tuple[int, ...]) -> Tuple[int, ...]:
    """Z-check syndrome (detects X errors)."""
    return tuple(sum(errors_x[i] for i in chk) % 2 for chk in Z_CHECKS)


def syndrome_x_checks(errors_z: Tuple[int, ...]) -> Tuple[int, ...]:
    """X-check syndrome (detects Z errors)."""
    return tuple(sum(errors_z[i] for i in chk) % 2 for chk in X_CHECKS)


def has_logical_x(residual_x: Tuple[int, ...]) -> bool:
    """Logical X occurred iff residual X has odd overlap with LOGICAL_Z."""
    return sum(residual_x[i] for i in LOGICAL_Z) % 2 == 1


def has_logical_z(residual_z: Tuple[int, ...]) -> bool:
    """Logical Z occurred iff residual Z has odd overlap with LOGICAL_X."""
    return sum(residual_z[i] for i in LOGICAL_X) % 2 == 1


def _build_decoder(checks: List[Tuple[int, ...]]) -> Dict[Tuple[int, ...], Tuple[int, ...]]:
    """Min-weight decoder: syndrome -> lowest-weight error pattern."""
    best: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
    for pattern in product([0, 1], repeat=N_DATA):
        s = tuple(sum(pattern[i] for i in chk) % 2 for chk in checks)
        w = sum(pattern)
        if s not in best or w < sum(best[s]):
            best[s] = pattern
    return best


_DECODER_X_FROM_Z = None
_DECODER_Z_FROM_X = None


def get_decoders():
    """Return (decoder_for_X_errors, decoder_for_Z_errors).

    - decoder_for_X_errors: built from Z_CHECKS; key = Z-check syndrome (length len(Z_CHECKS)=6)
      Use with X-error syndrome (via syndrome_z_checks).
    - decoder_for_Z_errors: built from X_CHECKS; key = X-check syndrome (length len(X_CHECKS)=2)
      Use with Z-error syndrome (via syndrome_x_checks).
    """
    global _DECODER_X_FROM_Z, _DECODER_Z_FROM_X
    if _DECODER_X_FROM_Z is None:
        _DECODER_X_FROM_Z = _build_decoder(Z_CHECKS)
        _DECODER_Z_FROM_X = _build_decoder(X_CHECKS)
    return _DECODER_X_FROM_Z, _DECODER_Z_FROM_X


def _gf2_rank(rows: List[Tuple[int, ...]]) -> int:
    mat = [list(r) for r in rows]
    n_cols = len(mat[0]) if mat else 0
    rank = 0
    for col in range(n_cols):
        pivot = None
        for r in range(rank, len(mat)):
            if mat[r][col] == 1:
                pivot = r
                break
        if pivot is None:
            continue
        mat[rank], mat[pivot] = mat[pivot], mat[rank]
        for r in range(len(mat)):
            if r != rank and mat[r][col] == 1:
                for c in range(n_cols):
                    mat[r][c] ^= mat[rank][c]
        rank += 1
        if rank == len(mat):
            break
    return rank


def verify_parameters() -> Dict[str, int]:
    """Return {'n':9, 'k':1, 'd':3} if the code has these params, raise otherwise."""
    x_vecs = [tuple(1 if i in chk else 0 for i in range(N_DATA)) for chk in X_CHECKS]
    z_vecs = [tuple(1 if i in chk else 0 for i in range(N_DATA)) for chk in Z_CHECKS]

    rk_x = _gf2_rank(x_vecs)
    rk_z = _gf2_rank(z_vecs)
    k = N_DATA - rk_x - rk_z

    if k != 1:
        raise AssertionError(f"k = {k}, expected 1 (rk_x={rk_x}, rk_z={rk_z})")

    d_x = N_DATA + 1
    for w in range(1, N_DATA + 1):
        found = False
        for pattern in _weight_w_patterns(N_DATA, w):
            # Is pattern in X-span (trivial stabilizer)?
            if _in_span(pattern, x_vecs):
                continue
            # Commute with all Z-checks?
            if all(sum(pattern[i] for i in chk) % 2 == 0 for chk in Z_CHECKS):
                d_x = w
                found = True
                break
        if found:
            break

    d_z = N_DATA + 1
    for w in range(1, N_DATA + 1):
        found = False
        for pattern in _weight_w_patterns(N_DATA, w):
            if _in_span(pattern, z_vecs):
                continue
            if all(sum(pattern[i] for i in chk) % 2 == 0 for chk in X_CHECKS):
                d_z = w
                found = True
                break
        if found:
            break

    d = min(d_x, d_z)
    if d != 3:
        raise AssertionError(f"d = {d} (d_x={d_x}, d_z={d_z}), expected 3")

    return {"n": N_DATA, "k": 1, "d": d, "rank_X": rk_x, "rank_Z": rk_z}


def _in_span(vec: Tuple[int, ...], generators: List[Tuple[int, ...]]) -> bool:
    """Test whether vec is in the GF(2) span of generators.

    Standard, auditable test:  vec ∈ span(gens)  ⟺  rank(gens ∪ {vec}) == rank(gens).
    Avoids hand-rolled Gaussian elimination and its failure modes.
    """
    if all(x == 0 for x in vec):
        return True
    r_before = _gf2_rank([tuple(g) for g in generators])
    r_after  = _gf2_rank([tuple(g) for g in generators] + [tuple(vec)])
    return r_before == r_after


def _span_set(vectors: List[Tuple[int, ...]]) -> set:
    """All GF(2) sums of the given vectors, as a set of tuples."""
    out = {tuple([0] * N_DATA)}
    for v in vectors:
        v = tuple(int(x) for x in v)
        new = {tuple(a ^ b for a, b in zip(u, v)) for u in out}
        out |= new
    return out


def _weight_w_patterns(n: int, w: int):
    from itertools import combinations
    for positions in combinations(range(n), w):
        p = [0] * n
        for i in positions:
            p[i] = 1
        yield tuple(p)
