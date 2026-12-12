"""
20x20 inference demo.

Three examples:
  1. Hand-crafted puzzle (corner to corner)
  2. Random low-density instance
  3. Random high-density instance (40% occupancy)
"""
import sys, os
sys.path.insert(0, "python")
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from qhal.rl.infer_planner import (
    RearrangementInference, moves_to_pulses)


def demo_puzzle():
    print("=" * 70)
    print("  Example 1: 20x20 puzzle (corner to diagonal)")
    print("=" * 70)
    print()

    infer = RearrangementInference(H=20, W=20)

    # 20 atoms on the top row → 20 atoms on the diagonal
    initial = np.zeros((20, 20), dtype=np.int8)
    initial[0, :] = 1

    target = np.zeros((20, 20), dtype=np.int8)
    for i in range(20):
        target[i, i] = 1

    result = infer.solve(initial, target)
    print(result.render())
    print()

    pulses = moves_to_pulses(result.moves)
    total_us = sum(p["duration_us"] for p in pulses)
    print(f"AOD pulses: {len(pulses)}")
    print(f"Total duration: {total_us:.1f} µs")
    print()


def demo_random_low_density():
    print("=" * 70)
    print("  Example 2: 20x20 random, 20 atoms (5% density)")
    print("=" * 70)
    print()

    infer = RearrangementInference(H=20, W=20)
    result = infer.solve_random(n_atoms=20, n_moves=30, seed=7)
    print(result.render())
    print()


def demo_random_mid_density():
    print("=" * 70)
    print("  Example 3: 20x20 random, 80 atoms (20% density)")
    print("=" * 70)
    print()

    infer = RearrangementInference(H=20, W=20)
    result = infer.solve_random(n_atoms=80, n_moves=60, seed=13)
    print(f"Solver: {result.solver}")
    print(f"Moves:  {result.n_moves}")
    print(f"Plan:   {result.plan_ms:.1f} ms")
    print(f"Verify: {result.verify_ms:.1f} ms")
    print(f"Result: {'SUCCESS' if result.success else 'FAILED'}")
    print()

    pulses = moves_to_pulses(result.moves)
    total_us = sum(p["duration_us"] for p in pulses)
    print(f"AOD pulses: {len(pulses)}")
    print(f"Total duration: {total_us:.1f} µs")


if __name__ == "__main__":
    demo_puzzle()
    print()
    demo_random_low_density()
    print()
    demo_random_mid_density()
