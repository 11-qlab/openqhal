"""Random-search baseline. No RL library, no policy network, no checkpoint."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from .control_env import GateFidelityEnv


def random_search(
    env: GateFidelityEnv,
    n_iter: int = 300,
    amp_range: Tuple[float, float] = (0.5, 1.5),
    beta_range: Tuple[float, float] = (-1.0, 1.0),
    seed: int = 0,
    verbose: bool = True,
) -> Tuple[Tuple[float, float], float]:
    rng = np.random.default_rng(seed)
    best_action: Optional[Tuple[float, float]] = None
    best_fid = -1.0
    for i in range(n_iter):
        action = (
            float(rng.uniform(*amp_range)),
            float(rng.uniform(*beta_range)),
        )
        fid = env.step(action)
        if fid > best_fid:
            best_fid = fid
            best_action = action
            if verbose:
                print(f"[{i:4d}] new best amp={action[0]:.4f} "
                      f"beta={action[1]:+.4f} fid={fid:.5f}")
    assert best_action is not None
    return best_action, best_fid
