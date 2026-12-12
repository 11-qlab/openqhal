"""
Individual atom move planner with two-phase search.

Phase 1: fast, restricted candidate set (top_k=40). Solves most cases.
Phase 2: unrestricted full search. Only runs if phase 1 fails.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List
import numpy as np
from scipy.optimize import linear_sum_assignment


DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


@dataclass
class AtomMove:
    row: int
    col: int
    direction: int

    def __repr__(self):
        names = ["up", "down", "left", "right"]
        return f"AtomMove(({self.row},{self.col}) {names[self.direction]})"

    def to_dict(self):
        return {"row": self.row, "col": self.col,
                "direction": self.direction}


class AtomPlanner:

    def __init__(self, H, W, max_moves=500, n_restarts=5):
        self.H, self.W = H, W
        self.max_moves = max_moves
        self.n_restarts = n_restarts
        self.n_actions = H * W * 4

    def decode(self, action):
        a = int(action)
        d = a % 4
        cell = a // 4
        r, c = divmod(cell, self.W)
        return AtomMove(r, c, d)

    def is_valid(self, grid, mv):
        H, W = grid.shape
        r, c = mv.row, mv.col
        if not (0 <= r < H and 0 <= c < W):
            return False
        if grid[r, c] == 0:
            return False
        dr, dc = DIRS[mv.direction]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < H and 0 <= nc < W):
            return False
        return grid[nr, nc] == 0

    @staticmethod
    def apply_move(grid, mv):
        g = grid.copy()
        dr, dc = DIRS[mv.direction]
        g[mv.row + dr, mv.col + dc] = 1
        g[mv.row, mv.col] = 0
        return g

    def simulate(self, initial, moves):
        g = initial.copy()
        for m in moves:
            g = self.apply_move(g, m)
        return g

    @staticmethod
    def distance(grid, target):
        a = np.argwhere(grid > 0)
        t = np.argwhere(target > 0)
        if len(a) == 0:
            return float("inf")
        if len(a) == len(t):
            D = np.abs(a[:, None, :] - t[None, :, :]).sum(axis=-1)
            r, c = linear_sum_assignment(D)
            return float(D[r, c].sum())
        M, N = len(a), len(t)
        cost = np.zeros((M, N + M))
        cost[:, :N] = np.abs(a[:, None, :] - t[None, :, :]).sum(axis=-1)
        r, c = linear_sum_assignment(cost)
        return float(cost[r, c].sum())

    def _attempt(self, initial, target, rng, top_k):
        grid = initial.copy()
        moves = []
        for _ in range(self.max_moves):
            if np.array_equal(grid, target):
                return moves
            cur = self.distance(grid, target)

            # Collect all legal moves (or a random subset)
            legal_actions = []
            if top_k is None:
                candidates_range = range(self.n_actions)
            else:
                candidates_range = rng.permutation(self.n_actions)

            for a in candidates_range:
                mv = self.decode(a)
                if self.is_valid(grid, mv):
                    legal_actions.append(mv)
                    if top_k is not None and len(legal_actions) >= top_k * 4:
                        break

            best_mv = None
            best_d = cur
            for mv in legal_actions:
                ng = self.apply_move(grid, mv)
                d = self.distance(ng, target)
                if d < best_d:
                    best_d = d
                    best_mv = mv

            if best_mv is not None:
                grid = self.apply_move(grid, best_mv)
                moves.append(best_mv)
                continue

            # Escape
            esc = []
            for mv in legal_actions:
                ng = self.apply_move(grid, mv)
                if self.distance(ng, target) <= cur + 2:
                    esc.append((mv, ng))
            if not esc:
                return moves
            mv, ng = esc[rng.integers(len(esc))]
            grid = ng
            moves.append(mv)
        return moves

    def plan(self, initial, target):
        # Phase 1: fast restricted search
        for r in range(self.n_restarts):
            rng = np.random.default_rng(r)
            moves = self._attempt(initial, target, rng, top_k=10)
            if np.array_equal(self.simulate(initial, moves), target):
                return moves, True

        # Phase 2: full unrestricted search
        for r in range(self.n_restarts):
            rng = np.random.default_rng(100 + r)
            moves = self._attempt(initial, target, rng, top_k=None)
            if np.array_equal(self.simulate(initial, moves), target):
                return moves, True

        return [], False
