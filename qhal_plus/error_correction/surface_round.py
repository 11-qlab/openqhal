"""Single-round surface code simulation under Pauli noise.

Bitstring simulation: no need for statevector. Each trajectory:

  1. Sample Pauli per data qubit (I, X, Y, Z with probs {1-p, p/3, p/3, p/3})
  2. Extract X-errors and Z-errors
  3. Compute syndromes (X-errors -> Z-check syndrome; Z-errors -> X-check syndrome)
  4. Decode (min-weight)
  5. Compute residual (noise XOR correction)
  6. Check logical errors via overlap with logical operators

This is exact for Pauli noise with single-round syndrome extraction.
It does NOT include ancilla errors, hook errors, or measurement errors.
Those need multi-round extraction + MWPM (Phase 4C.2).
"""
from __future__ import annotations

import numpy as np

from .surface_code import (
    N_DATA, get_decoders, has_logical_x, has_logical_z,
    syndrome_x_checks, syndrome_z_checks,
)


def sample_pauli_noise(p: float, n: int, rng) -> tuple:
    """Return (x_errors, z_errors) as bitstrings of length n."""
    x = [0] * n
    z = [0] * n
    for i in range(n):
        u = rng.random()
        if u < p / 3:      # X
            x[i] = 1
        elif u < 2 * p / 3:  # Y (X and Z)
            x[i] = 1
            z[i] = 1
        elif u < p:        # Z
            z[i] = 1
        # else: identity
    return tuple(x), tuple(z)


def run_one_shot(p: float, rng) -> dict:
    """One trajectory of single-round surface code under depolarizing noise."""
    decoder_X, decoder_Z = get_decoders()

    x_noise, z_noise = sample_pauli_noise(p, N_DATA, rng)

    s_Z = syndrome_z_checks(x_noise)  # Z-check syndrome detects X errors
    s_X = syndrome_x_checks(z_noise)  # X-check syndrome detects Z errors

    x_corr = decoder_X[s_Z]
    z_corr = decoder_Z[s_X]

    x_res = tuple(a ^ b for a, b in zip(x_noise, x_corr))
    z_res = tuple(a ^ b for a, b in zip(z_noise, z_corr))

    return {
        "x_noise": x_noise,
        "z_noise": z_noise,
        "x_corr": x_corr,
        "z_corr": z_corr,
        "x_residual": x_res,
        "z_residual": z_res,
        "logical_x": has_logical_x(x_res),
        "logical_z": has_logical_z(z_res),
    }


def logical_error_rate(p: float, n_shots: int = 10000, seed: int = 0) -> float:
    """P(logical error) = P(logical_X OR logical_Z occurred)."""
    rng = np.random.default_rng(seed)
    fails = 0
    for _ in range(n_shots):
        r = run_one_shot(p, rng)
        if r["logical_x"] or r["logical_z"]:
            fails += 1
    return fails / n_shots


def uncoded_error_rate(p: float) -> float:
    """P(logical error) with no code: any X or Z = fail."""
    return 1.0 - (1.0 - 2.0 * p / 3.0) ** 2
