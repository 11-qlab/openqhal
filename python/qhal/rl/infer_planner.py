"""
20x20 inference pipeline for atom rearrangement.

Loads an initial and target configuration, runs the hybrid planner,
verifies the result, and (optionally) converts the move sequence
to AOD pulses for hardware.

No RL model required. This is the production path.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Dict
import time
import numpy as np

from .hybrid import HybridPlanner
from .planner import ClassicalPlanner, Move
from .atom_planner import AtomPlanner, AtomMove


@dataclass
class PlanResult:
    success: bool
    solver: str
    moves: List = field(default_factory=list)
    n_moves: int = 0
    initial: Optional[np.ndarray] = None
    target: Optional[np.ndarray] = None
    final: Optional[np.ndarray] = None
    plan_ms: float = 0.0
    verify_ms: float = 0.0

    def render(self) -> str:
        out = []
        out.append(f"Solver: {self.solver}")
        out.append(f"Moves:  {self.n_moves}")
        out.append(f"Plan:   {self.plan_ms:.1f} ms")
        out.append(f"Verify: {self.verify_ms:.1f} ms")
        out.append(f"Result: {'SUCCESS' if self.success else 'FAILED'}")
        out.append("")
        out.append("Initial:")
        for row in self.initial:
            out.append("  " + "".join("O" if v else "." for v in row))
        out.append("")
        out.append("Target:")
        for row in self.target:
            out.append("  " + "".join("O" if v else "." for v in row))
        out.append("")
        out.append("Final:")
        for row in self.final:
            out.append("  " + "".join("O" if v else "." for v in row))
        return "\n".join(out)


class RearrangementInference:
    """
    Inference wrapper for the hybrid planner on any grid.

    Usage:
        infer = RearrangementInference(H=20, W=20)
        result = infer.solve(initial, target)
        print(result.render())
    """

    def __init__(self, H: int, W: int,
                 rowcol_budget: int = 50,
                 atom_budget: int = 500):
        self.H = H
        self.W = W
        self.planner = HybridPlanner(
            H, W,
            rowcol_budget=rowcol_budget,
            atom_budget=atom_budget)

    def solve(self, initial: np.ndarray,
              target: np.ndarray) -> PlanResult:
        """Plan + verify. Returns a fully populated PlanResult."""
        # Sanity checks
        if initial.shape != (self.H, self.W):
            raise ValueError(f"initial shape {initial.shape} "
                             f"!= ({self.H}, {self.W})")
        if target.shape != (self.H, self.W):
            raise ValueError(f"target shape {target.shape} "
                             f"!= ({self.H}, {self.W})")
        if initial.sum() != target.sum():
            raise ValueError(f"atom count mismatch: "
                             f"{int(initial.sum())} vs {int(target.sum())}")

        t0 = time.perf_counter()
        moves, success, solver = self.planner.plan(initial, target)
        plan_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        final = self.planner.simulate(initial, moves)
        verify_ms = (time.perf_counter() - t0) * 1000

        # If the planner says success but verify disagrees, trust verify
        verified = bool(np.array_equal(final, target))

        return PlanResult(
            success=verified,
            solver=solver,
            moves=moves,
            n_moves=len(moves),
            initial=initial.copy(),
            target=target.copy(),
            final=final,
            plan_ms=plan_ms,
            verify_ms=verify_ms)

    def solve_random(self, n_atoms: int, n_moves: int,
                     seed: int = 42) -> PlanResult:
        """Generate a solvable random instance and solve it."""
        rng = np.random.default_rng(seed)

        initial = np.zeros((self.H, self.W), dtype=np.int8)
        idx = rng.choice(self.H * self.W, n_atoms, replace=False)
        initial.flat[idx] = 1

        # Scramble with atom moves (works at any density)
        planner = AtomPlanner(self.H, self.W)
        grid = initial.copy()
        for _ in range(n_moves):
            legal = [planner.decode(a)
                     for a in range(planner.n_actions)
                     if planner.is_valid(grid, planner.decode(a))]
            if not legal:
                break
            idx = int(rng.integers(len(legal)))
            grid = planner.apply_move(grid, legal[idx])
        target = grid

        return self.solve(initial, target)


# ─────────────────────────────────────────────────────────────
#  AOD pulse conversion (for hardware execution)
# ─────────────────────────────────────────────────────────────

def moves_to_pulses(moves: List,
                    config: Optional[Dict] = None) -> List[Dict]:
    """
    Convert a mixed move list (ClassicalPlanner.Move or AtomMove) to
    a physical pulse schedule.

    Row/column moves: shift an entire row/column.
    Atom moves: shift one atom.

    Returns a list of pulse dicts. Each entry describes one physical
    operation the AOD controller must execute.
    """
    if config is None:
        config = {
            "lattice_spacing_um": 4.0,
            "slew_rate_um_per_us": 1.0,
            "rf_ramp_us": 0.1,
            "settling_time_us": 0.5,
        }

    pulses = []
    t_us = 0.0

    for mv in moves:
        if isinstance(mv, AtomMove):
            # Individual atom move: displace one atom by one lattice
            distance_um = config["lattice_spacing_um"]
            move_time = distance_um / config["slew_rate_um_per_us"]
            duration = (move_time + config["rf_ramp_us"]
                        + config["settling_time_us"])
            pulses.append({
                "type": "atom_move",
                "row": mv.row, "col": mv.col,
                "direction": mv.direction,
                "start_us": t_us,
                "duration_us": duration,
                "amplitude": 1.0,
            })
            t_us += duration
        else:
            # Row/column shift
            distance_um = mv.magnitude * config["lattice_spacing_um"]
            move_time = distance_um / config["slew_rate_um_per_us"]
            duration = (move_time + config["rf_ramp_us"]
                        + config["settling_time_us"])
            pulses.append({
                "type": "rowcol_move",
                "axis": mv.axis, "index": mv.index,
                "direction": mv.direction,
                "magnitude": mv.magnitude,
                "start_us": t_us,
                "duration_us": duration,
                "amplitude": 1.0,
            })
            t_us += duration

    return pulses
