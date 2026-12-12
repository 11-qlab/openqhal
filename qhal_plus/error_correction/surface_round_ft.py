"""Phase 4C.2a: FT-realistic syndrome extraction for the Shor [[9,1,3]] code.

Phenomenological model of syndrome-extraction noise. For each shot:

  1. Data qubit gets depolarizing p_data (before syndrome)
  2. For each of 24 CNOTs in the extraction circuit:
       - Data qubit gets depolarizing p_cnot (hook error proxy)
       - Ancilla gets X (Z-check) or Z (X-check) with prob p_cnot
         (flips the syndrome bit read from that ancilla)
  3. Each of 8 ancilla measurements has readout error p_readout
  4. Decode with naive min-weight decoder (single-round, no history)
  5. Check logical-X and logical-Z residual

CNOT layout for the Shor code (9 data + 8 ancilla):
    - 6 Z-checks, each with 2 CNOTs -> 12 CNOTs
    - 2 X-checks, each with 6 CNOTs -> 12 CNOTs
    - Total: 24 CNOTs, 8 measurements

HONEST SCOPE:
  - This is a CONSERVATIVE noise model: each CNOT applies p_cnot to data
    AND to ancilla independently. Standard 2-qubit depolarizing noise
    would apply p_cnot to the pair (one error, not two), so this model
    is approximately 2x more pessimistic than standard.
  - The 24 CNOTs per round each contribute error (see the per-CNOT noise
    injection in run_one_shot_ft), so in the parameter sweep tested here
    single-round decoding performed poorly when p_synd was comparable to
    or even 10x smaller than p_data. At p_data=0.001, p_synd=1e-5, one
    measured point showed coded < uncoded. That is one observation, not a
    requirement: the required ratio is circuit- and decoder-dependent and
    is not established as universal.
  - This captures the SCALING of syndrome-extraction noise (more CNOTs ->
    more ancilla errors -> more wrong corrections).
  - Single-round min-weight decoding with this much noise gives a
    finite-size crossing point at very small p in the parameter sweep
    (see scripts/phase4c2a_ft_threshold.py). This is a single-distance
    measurement, not an asymptotic threshold. It shows that single-round
    naive decoding is insufficient for fault tolerance in this parameter
    range; it does NOT establish what multi-round decoding would achieve.
  - It does NOT model Shor cat-state extraction, flag qubits, or multi-round
    decoding. Whether any of those recover the crossing to the literature
    FT numbers (~1% for surface-code MWPM under specific noise) is an open
    empirical question for this implementation, not a predicted result.
"""
from __future__ import annotations

import numpy as np

from .surface_code import (
    X_CHECKS, Z_CHECKS, get_decoders, has_logical_x, has_logical_z,
    syndrome_x_checks, syndrome_z_checks,
)


N_DATA = 9
N_Z_ANCILLA = 6   # one per Z-check
N_X_ANCILLA = 2   # one per X-check


def run_one_shot_ft(
    p_data: float = 0.001,
    p_cnot: float = 0.001,
    p_readout: float = 0.001,
    rng=None,
) -> dict:
    """One trajectory of FT-realistic Shor syndrome extraction."""
    if rng is None:
        rng = np.random.default_rng()

    x_errors = [0] * N_DATA
    z_errors = [0] * N_DATA

    # 1. Initial data depolarizing
    for i in range(N_DATA):
        u = rng.random()
        if u < p_data / 3:
            x_errors[i] ^= 1
        elif u < 2 * p_data / 3:
            x_errors[i] ^= 1
            z_errors[i] ^= 1
        elif u < p_data:
            z_errors[i] ^= 1

    # 2. CNOT errors — per-check
    z_ancilla_flips = [0] * N_Z_ANCILLA
    x_ancilla_flips = [0] * N_X_ANCILLA

    # Z-checks: 6 checks, 2 CNOTs each
    for check_idx in range(N_Z_ANCILLA):
        for q in Z_CHECKS[check_idx]:
            u = rng.random()
            if u < p_cnot / 3:
                x_errors[q] ^= 1
            elif u < 2 * p_cnot / 3:
                x_errors[q] ^= 1
                z_errors[q] ^= 1
            elif u < p_cnot:
                z_errors[q] ^= 1
            if rng.random() < p_cnot:
                z_ancilla_flips[check_idx] ^= 1

    # X-checks: 2 checks, 6 CNOTs each
    for check_idx in range(N_X_ANCILLA):
        for q in X_CHECKS[check_idx]:
            u = rng.random()
            if u < p_cnot / 3:
                x_errors[q] ^= 1
            elif u < 2 * p_cnot / 3:
                x_errors[q] ^= 1
                z_errors[q] ^= 1
            elif u < p_cnot:
                z_errors[q] ^= 1
            if rng.random() < p_cnot:
                x_ancilla_flips[check_idx] ^= 1

    # 3. True syndromes from data errors
    s_z = syndrome_z_checks(tuple(x_errors))   # length 6
    s_x = syndrome_x_checks(tuple(z_errors))   # length 2

    # 4. Readout errors
    readout_z = [int(rng.random() < p_readout) for _ in range(N_Z_ANCILLA)]
    readout_x = [int(rng.random() < p_readout) for _ in range(N_X_ANCILLA)]

    # 5. Noisy syndromes
    s_z_noisy = tuple(
        (s_z[i] ^ z_ancilla_flips[i] ^ readout_z[i]) for i in range(N_Z_ANCILLA)
    )
    s_x_noisy = tuple(
        (s_x[i] ^ x_ancilla_flips[i] ^ readout_x[i]) for i in range(N_X_ANCILLA)
    )

    # 6. Decode
    decoder_X, decoder_Z = get_decoders()
    x_corr = decoder_X[s_z_noisy]
    z_corr = decoder_Z[s_x_noisy]

    # 7. Residuals
    x_res = tuple(a ^ b for a, b in zip(x_errors, x_corr))
    z_res = tuple(a ^ b for a, b in zip(z_errors, z_corr))

    return {
        "logical_x": has_logical_x(x_res),
        "logical_z": has_logical_z(z_res),
        "x_residual": x_res,
        "z_residual": z_res,
    }


def logical_error_rate_ft(
    p: float,
    n_shots: int = 5000,
    seed: int = 0,
) -> float:
    """P(logical error) with p_data = p_cnot = p_readout = p."""
    rng = np.random.default_rng(seed)
    fails = 0
    for _ in range(n_shots):
        r = run_one_shot_ft(p, p, p, rng)
        if r["logical_x"] or r["logical_z"]:
            fails += 1
    return fails / n_shots
