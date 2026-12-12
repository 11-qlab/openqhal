"""One round of syndrome extraction + correction for the 3-qubit
repetition code.

Qubit layout (5-qubit system):
    q0, q1, q2 = data qubits
    q3 = ancilla for Z_0 Z_1 check
    q4 = ancilla for Z_1 Z_2 check

Circuit:
    init ancillas to |0>
    CNOT(q0 -> q3), CNOT(q1 -> q3)
    CNOT(q1 -> q4), CNOT(q2 -> q4)
    measure q3 -> s0
    measure q4 -> s1
    correction = lookup(s0, s1)
    if correction is not None: apply X on that data qubit

Lookup table (syndrome -> inferred errored qubit):
    (0,0) -> no error
    (1,0) -> X on q0
    (1,1) -> X on q1
    (0,1) -> X on q2

Distance: 3. Corrects any single X error. Two X errors map to a
pattern indistinguishable from a single error on the "opposite"
qubit, so the correction produces a logical X. This is the failure
mode: 3 p^2 (1-p) + p^3 = p^2 (3 - 2p), matching the Phase 4A
analytic result.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from qhal_plus.simulation.density_matrix import DensityMatrixSimulator


_DATA_BITS = ["000", "001", "010", "011", "100", "101", "110", "111"]


def _basis_index(bitstring: str) -> int:
    """5-qubit index for a 3-char data bitstring, ancillas = 0."""
    if len(bitstring) != 3 or any(c not in "01" for c in bitstring):
        raise ValueError(f"bad data bitstring: {bitstring!r}")
    idx = 0
    for char in bitstring:
        idx = (idx << 1) | int(char)
    return idx << 2  # ancillas in |00>


def _data_probabilities(rho: np.ndarray) -> Dict[str, float]:
    """Sum diagonal over ancilla states to get P(data = b) for each b."""
    probs = {b: 0.0 for b in _DATA_BITS}
    for idx in range(32):
        q0 = (idx >> 4) & 1
        q1 = (idx >> 3) & 1
        q2 = (idx >> 2) & 1
        key = f"{q0}{q1}{q2}"
        probs[key] += float(np.real(rho[idx, idx]))
    return probs


def _lookup(s0: int, s1: int) -> Optional[int]:
    return {
        (0, 0): None,
        (1, 0): 0,
        (1, 1): 1,
        (0, 1): 2,
    }[(s0, s1)]


def run_one_round(
    initial_data: str = "000",
    errors: Tuple[int, ...] = (),
    rng=None,
) -> Dict[str, object]:
    """Run one syndrome-extraction + correction round.

    initial_data: 3-char bitstring (data qubits)
    errors: tuple of data-qubit indices to apply X to before syndrome
    Returns dict with syndrome, correction, data probabilities.
    """
    sim = DensityMatrixSimulator(5)
    psi = np.zeros(32, dtype=complex)
    psi[_basis_index(initial_data)] = 1.0
    sim.set_state_vector(psi)

    X = np.array([[0, 1], [1, 0]], dtype=complex)
    for q in errors:
        sim.apply_single_qubit_gate(X, q)

    sim.apply_cnot(0, 3)
    sim.apply_cnot(1, 3)
    sim.apply_cnot(1, 4)
    sim.apply_cnot(2, 4)

    s0 = sim.measure_qubit_z(3, rng=rng)
    s1 = sim.measure_qubit_z(4, rng=rng)
    correction = _lookup(s0, s1)

    if correction is not None:
        sim.apply_single_qubit_gate(X, correction)

    return {
        "syndrome": (s0, s1),
        "correction": correction,
        "data_probabilities": _data_probabilities(sim.rho),
        "final_state": sim.rho,
    }


def analytic_logical_error_rate(p: float) -> float:
    """P(logical error) for one round under independent X(p) on data."""
    return p * p * (3.0 - 2.0 * p)


# ---- Phase 4B.2: noisy syndrome extraction --------------------------------

def run_one_round_noisy(
    initial_data: str = "000",
    p_data: float = 0.01,
    p_cnot: float = 0.01,
    p_readout: float = 0.01,
) -> dict:
    """One syndrome round with noise, ensemble-averaged over syndromes.

    Noise model:
      - p_data:    bit-flip on each data qubit before syndrome
      - p_cnot:    single-qubit depolarizing on BOTH control and target of
                   each of the 4 syndrome CNOTs. This approximates a 2-qubit
                   depolarizing channel and is deliberately conservative
                   (slightly worse than true 2-qubit depolarizing).
      - p_readout: classical bit-flip on each ancilla measurement outcome

    The result is the exact density matrix after ensemble averaging over
    all syndrome branches and all readout outcomes, with the appropriate
    correction applied per readout outcome.

    Returns:
      p_logical:         P(logical error) — majority vote fails
      data_probabilities: P(final data bits = b) for b in {000,...,111}
      trace:             Tr(rho_final), should be 1.0
    """
    from qhal_plus.simulation.channels import bit_flip_kraus, depolarizing_kraus

    sim = DensityMatrixSimulator(5)
    psi = np.zeros(32, dtype=complex)
    psi[_basis_index(initial_data)] = 1.0
    sim.set_state_vector(psi)

    for q in range(3):
        sim.apply_kraus_single(bit_flip_kraus(p_data), q)

    for (c, t) in [(0, 3), (1, 3), (1, 4), (2, 4)]:
        sim.apply_cnot(c, t)
        sim.apply_kraus_single(depolarizing_kraus(p_cnot), c)
        sim.apply_kraus_single(depolarizing_kraus(p_cnot), t)

    rho_5q = sim.rho.copy()
    P0 = np.array([[1, 0], [0, 0]], dtype=complex)
    P1 = np.array([[0, 0], [0, 1]], dtype=complex)
    X_op = np.array([[0, 1], [1, 0]], dtype=complex)

    rho_final = np.zeros_like(rho_5q)
    for s0_true in (0, 1):
        for s1_true in (0, 1):
            P3 = sim._embed_single(P0 if s0_true == 0 else P1, 3)
            P4 = sim._embed_single(P0 if s1_true == 0 else P1, 4)
            proj = P3 @ P4
            rho_branch = proj @ rho_5q @ proj.conj().T

            for s0_meas in (0, 1):
                for s1_meas in (0, 1):
                    prob = (
                        ((1 - p_readout) if s0_meas == s0_true else p_readout)
                        * ((1 - p_readout) if s1_meas == s1_true else p_readout)
                    )
                    corr = _lookup(s0_meas, s1_meas)
                    if corr is not None:
                        U = sim._embed_single(X_op, corr)
                        rho_final += prob * U @ rho_branch @ U.conj().T
                    else:
                        rho_final += prob * rho_branch

    probs = _data_probabilities(rho_final)
    if initial_data == "000":
        p_logical = sum(p for b, p in probs.items() if b.count("1") >= 2)
    else:
        p_logical = sum(p for b, p in probs.items() if b.count("1") <= 1)

    return {
        "p_logical": p_logical,
        "data_probabilities": probs,
        "trace": float(np.real(np.trace(rho_final))),
    }


# ---- Phase 4B.3: general-distance noisy round ----------------------------

_DECODER_CACHE = {}


def _get_decoder(d: int):
    """Precompute min-weight decoder for distance-d repetition code.

    Syndrome s has d-1 bits. Errors e have d bits. Relation: s_i = e_i ^ e_{i+1}.
    For each syndrome, find minimum-weight error pattern e.
    Ties broken by first-in-enumeration order (deterministic).
    """
    if d in _DECODER_CACHE:
        return _DECODER_CACHE[d]
    from itertools import product
    groups = {}
    for e in product([0, 1], repeat=d):
        s = tuple(e[i] ^ e[i + 1] for i in range(d - 1))
        groups.setdefault(s, []).append(e)
    decoder = {}
    for s, pats in groups.items():
        min_w = min(sum(p) for p in pats)
        for p in pats:
            if sum(p) == min_w:
                decoder[s] = p
                break
    _DECODER_CACHE[d] = decoder
    return decoder


def _extract_data_subblock(rho: np.ndarray, s_anc: tuple, d: int) -> np.ndarray:
    """Extract 2^d x 2^d sub-block of rho for a given ancilla state.

    Qubit ordering: q0..q_{d-1} = data (MSB), q_d..q_{2d-2} = ancillas (LSB).
    """
    n_ancilla = d - 1
    anc_idx = 0
    for bit in s_anc:
        anc_idx = (anc_idx << 1) | bit
    dim = 1 << (d + n_ancilla)
    data_dim = 1 << d
    indices = [(di << n_ancilla) | anc_idx for di in range(data_dim)]
    return rho[np.ix_(indices, indices)]


def _permute_correction(sub: np.ndarray, correction: tuple, d: int) -> np.ndarray:
    """Apply X on each qubit where correction[q]==1. Permutation on data bits."""
    corr_bits = 0
    for q, bit in enumerate(correction):
        if bit:
            corr_bits |= (1 << (d - 1 - q))
    data_dim = 1 << d
    perm = np.arange(data_dim) ^ corr_bits
    return sub[np.ix_(perm, perm)]


def run_one_round_noisy(
    initial_data: str = "000",
    p_data: float = 0.01,
    p_cnot: float = 0.01,
    p_readout: float = 0.01,
    p_cnot_ancilla: float = None,
) -> dict:
    """Generalized noisy syndrome round for any odd distance.

    initial_data: d-char bitstring; d = len(initial_data) must be odd.

    p_cnot_ancilla: depolarizing on the ancilla (target) of each CNOT.
        Defaults to p_cnot (the "naive CNOT" model — non-FT, larger
        distance does NOT help because 2x the syndrome CNOTs adds 2x
        the ancilla error).
        Set to 0 to model fault-tolerant syndrome extraction with a
        verified ancilla. In that regime the distance scaling theorem
        holds: d=5 beats d=3 below threshold.

    Returns p_logical and data probabilities.
    """
    if p_cnot_ancilla is None:
        p_cnot_ancilla = p_cnot
    from itertools import product
    from qhal_plus.simulation.channels import bit_flip_kraus, depolarizing_kraus

    d = len(initial_data)
    if d % 2 != 1:
        raise ValueError(f"initial_data length must be odd, got {d}")
    n_ancilla = d - 1
    n_qubits = d + n_ancilla
    decoder = _get_decoder(d)

    sim = DensityMatrixSimulator(n_qubits)
    psi = np.zeros(1 << n_qubits, dtype=complex)
    data_idx = int(initial_data, 2) << n_ancilla
    psi[data_idx] = 1.0
    sim.set_state_vector(psi)

    for q in range(d):
        sim.apply_kraus_single(bit_flip_kraus(p_data), q)

    for j in range(d - 1):
        anc = d + j
        for ctrl in (j, j + 1):
            sim.apply_cnot(ctrl, anc)
            sim.apply_kraus_single(depolarizing_kraus(p_cnot), ctrl)
            sim.apply_kraus_single(depolarizing_kraus(p_cnot_ancilla), anc)

    rho_after = sim.rho
    data_dim = 1 << d
    rho_final_data = np.zeros((data_dim, data_dim), dtype=complex)

    for s_true in product([0, 1], repeat=n_ancilla):
        sub = _extract_data_subblock(rho_after, s_true, d)
        if float(np.real(np.trace(sub))) < 1e-15:
            continue
        for s_meas in product([0, 1], repeat=n_ancilla):
            readout_p = 1.0
            for a, b in zip(s_true, s_meas):
                readout_p *= (1 - p_readout) if a == b else p_readout
            if readout_p < 1e-15:
                continue
            corrected = _permute_correction(sub, decoder[s_meas], d)
            rho_final_data += readout_p * corrected

    diag = np.real(np.diag(rho_final_data))
    probs = {format(i, f'0{d}b'): float(diag[i]) for i in range(data_dim)}
    target = initial_data
    # Logical error = more than t = (d-1)/2 bits differ from target.
    # A "single residual error" is a correctable physical error, NOT a
    # logical error. Only weight > t deviations count.
    t = (d - 1) // 2
    p_logical = sum(
        p for b, p in probs.items()
        if sum(int(bi) ^ int(ti) for bi, ti in zip(b, target)) > t
    )

    return {
        "p_logical": p_logical,
        "data_probabilities": probs,
        "trace": float(np.real(np.trace(rho_final_data))),
    }
