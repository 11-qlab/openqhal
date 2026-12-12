"""Kraus operators for common quantum channels.

All return a list of Kraus operators; sum(K† K) = I checked by tests.
"""
from __future__ import annotations

import math
from typing import List

import numpy as np


_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)


def bit_flip_kraus(p: float) -> List[np.ndarray]:
    """X with probability p. Sum K† K = I."""
    if p <= 0.0:
        return [np.eye(2, dtype=complex)]
    if p >= 1.0:
        return [_X.astype(complex)]
    return [math.sqrt(1.0 - p) * np.eye(2, dtype=complex),
            math.sqrt(p) * _X.astype(complex)]


def phase_flip_kraus(p: float) -> List[np.ndarray]:
    """Z with probability p."""
    if p <= 0.0:
        return [np.eye(2, dtype=complex)]
    if p >= 1.0:
        return [_Z.astype(complex)]
    return [math.sqrt(1.0 - p) * np.eye(2, dtype=complex),
            math.sqrt(p) * _Z.astype(complex)]


def depolarizing_kraus(p: float) -> List[np.ndarray]:
    """Apply X, Y, or Z each with probability p/3. Total error prob = p."""
    if p <= 0.0:
        return [np.eye(2, dtype=complex)]
    if p >= 1.0:
        return [math.sqrt(1.0/3) * _X.astype(complex),
                math.sqrt(1.0/3) * _Y.astype(complex),
                math.sqrt(1.0/3) * _Z.astype(complex)]
    return [math.sqrt(1.0 - p) * np.eye(2, dtype=complex),
            math.sqrt(p / 3.0) * _X.astype(complex),
            math.sqrt(p / 3.0) * _Y.astype(complex),
            math.sqrt(p / 3.0) * _Z.astype(complex)]
