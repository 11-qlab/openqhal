#!/usr/bin/env python3
"""Raw shot data preservation for OpenQHAL experiments.

Addresses §6: "Measurements: Preserve raw data."

Bit-packs shots to 1 bit per outcome and stores in .npz with JSON
metadata.  ~10x compression vs unpacked bool.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path
import numpy as np


def _pack_bits(arr: np.ndarray) -> np.ndarray:
    return np.packbits(np.asarray(arr, dtype=bool))


def _unpack_bits(packed: np.ndarray, n_bits: int) -> np.ndarray:
    return np.unpackbits(packed)[:n_bits].astype(bool)


def save_raw_shots(path: str | Path, shots: np.ndarray,
                    metadata: dict | None = None) -> dict:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    shots = np.asarray(shots)
    if shots.dtype != bool:
        shots = shots.astype(bool)

    packed = _pack_bits(shots)
    meta = dict(metadata) if metadata else {}
    meta.setdefault("saved_at_utc",
                    datetime.datetime.now(
                        datetime.timezone.utc).isoformat())
    meta.setdefault("n_shots", int(shots.size))
    meta.setdefault("P1", float(shots.mean()))

    np.savez_compressed(p, bits=packed,
                        metadata=json.dumps(meta).encode("utf-8"))

    return {
        "path": str(p),
        "n_shots": int(shots.size),
        "bytes": int(p.stat().st_size),
        "compression_ratio": float(p.stat().st_size
                                     / max(shots.nbytes, 1)),
        "P1": float(shots.mean()),
    }


def load_raw_shots(path: str | Path) -> tuple[np.ndarray, dict]:
    data = np.load(Path(path), allow_pickle=False)
    meta = json.loads(data["metadata"].tobytes().decode("utf-8"))
    shots = _unpack_bits(data["bits"], meta["n_shots"])
    return shots, meta


def diagnose(path: str | Path) -> dict:
    shots, meta = load_raw_shots(path)
    n = meta.get("n_shots")
    return {
        "path": str(path),
        "readable": True,
        "n_shots_match": n == len(shots),
        "P1_match": abs(shots.mean() - meta.get("P1", 0.0)) < 1e-9,
        "n_shots": len(shots),
        "P1": float(shots.mean()),
    }
