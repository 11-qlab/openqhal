"""Phase 4C.2b: multi-round syndrome extraction on Shor [[9,1,3]].

Decoder: difference-based (not MWPM in space-time).

  For n_rounds of extraction, syndromes S_0, S_1, ..., S_{n-1} are
  cumulative (S_r reflects errors accumulated through round r).

  Differences:
    D_0 = S_0
    D_r = S_{r-1} XOR S_r       for r >= 1

  Each D_r reflects errors introduced in round r. Decode each D_r
  independently with single-round min-weight decoder -> c_r.
  Total correction: c_0 XOR c_1 XOR ... XOR c_{n-1}.

HONEST SCOPE:
  - This is NOT MWPM in space-time. MWPM's advantage over difference-
    decoding appears when (a) errors are correlated across rounds, or
    (b) the code has spatial structure allowing local matching (surface
    codes). The Shor code has neither: its 6 Z-checks and 2 X-checks are
    global structures with no natural spatial metric, and Pauli noise
    is independent per round.
  - Difference decoding captures the primary multi-round benefit here:
    syndrome errors that appear in only one round are absorbed by the
    XOR structure.
  - MWPM in space-time becomes essential for 4C.2c (canonical rotated
    surface code). It is deferred to that phase.
"""
from __future__ import annotations

import numpy as np

from .surface_code import (
    X_CHECKS, Z_CHECKS, get_decoders, has_logical_x, has_logical_z,
    syndrome_x_checks, syndrome_z_checks,
)


N_DATA = 9
N_Z_ANCILLA = 6
N_X_ANCILLA = 2


def _apply_data_depolarizing(x_errors, z_errors, p, rng):
    for i in range(N_DATA):
        u = rng.random()
        if u < p / 3:
            x_errors[i] ^= 1
        elif u < 2 * p / 3:
            x_errors[i] ^= 1
            z_errors[i] ^= 1
        elif u < p:
            z_errors[i] ^= 1


def _apply_cnot_round(x_errors, z_errors, z_ancilla_flips, x_ancilla_flips,
                     p_cnot, rng):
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


def run_one_shot_multi_round(
    p_data: float = 0.001,
    p_cnot: float = 0.001,
    p_readout: float = 0.001,
    n_rounds: int = 3,
    rng=None,
) -> dict:
    """One trajectory of n_rounds of Shor syndrome extraction + difference decoder."""
    if rng is None:
        rng = np.random.default_rng()

    x_errors = [0] * N_DATA
    z_errors = [0] * N_DATA
    all_sz = []   # Z-check syndromes per round (detect X errors)
    all_sx = []   # X-check syndromes per round (detect Z errors)

    for _ in range(n_rounds):
        _apply_data_depolarizing(x_errors, z_errors, p_data, rng)

        z_anc = [0] * N_Z_ANCILLA
        x_anc = [0] * N_X_ANCILLA
        _apply_cnot_round(x_errors, z_errors, z_anc, x_anc, p_cnot, rng)

        s_z = syndrome_z_checks(tuple(x_errors))
        s_x = syndrome_x_checks(tuple(z_errors))

        ro_z = [int(rng.random() < p_readout) for _ in range(N_Z_ANCILLA)]
        ro_x = [int(rng.random() < p_readout) for _ in range(N_X_ANCILLA)]

        all_sz.append(tuple(
            (s_z[i] ^ z_anc[i] ^ ro_z[i]) for i in range(N_Z_ANCILLA)
        ))
        all_sx.append(tuple(
            (s_x[i] ^ x_anc[i] ^ ro_x[i]) for i in range(N_X_ANCILLA)
        ))

    decoder_X, decoder_Z = get_decoders()

    def _decode_history(histories, decoder, n):
        correction = [0] * n
        prev = None
        for syn in histories:
            diff = syn if prev is None else tuple(a ^ b for a, b in zip(prev, syn))
            corr = decoder[diff]
            correction = [a ^ b for a, b in zip(correction, corr)]
            prev = syn
        return tuple(correction)

    x_corr = _decode_history(all_sz, decoder_X, N_DATA)
    z_corr = _decode_history(all_sx, decoder_Z, N_DATA)

    x_res = tuple(a ^ b for a, b in zip(x_errors, x_corr))
    z_res = tuple(a ^ b for a, b in zip(z_errors, z_corr))

    return {
        "logical_x": has_logical_x(x_res),
        "logical_z": has_logical_z(z_res),
        "n_rounds": n_rounds,
    }


def logical_error_rate_multi_round(
    p: float,
    n_rounds: int = 3,
    n_shots: int = 5000,
    seed: int = 0,
) -> float:
    """P(logical error) with p_data = p_cnot = p_readout = p, n_rounds rounds."""
    rng = np.random.default_rng(seed)
    fails = 0
    for _ in range(n_shots):
        r = run_one_shot_multi_round(p, p, p, n_rounds, rng)
        if r["logical_x"] or r["logical_z"]:
            fails += 1
    return fails / n_shots
