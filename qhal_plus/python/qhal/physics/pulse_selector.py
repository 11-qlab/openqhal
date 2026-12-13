"""
OpenQHAL — Physical pulse cost oracle (audit Block C).

Loads a Block A waveform-comparison artifact and exposes pulse-selection
queries for the scheduler and compiler:

    selector = PulseSelector.from_latest()
    selector.best_pulse(T=8.0)                       # → PulseChoice
    selector.fastest_meeting(P1_target=0.995)        # → (T, PulseChoice)
    selector.ac_stark_rule()                         # → dict, validates δ ∝ A²

The compiler (Block C) calls this in place of simulating each candidate:
it becomes the "physical cost" term in the scheduler's objective

    J = w1·(1 − P1) + w2·T + w3·leak

The oracle closes the loop from audit §3:
    Block A (simulate) → Block C (compile) → Block B (calibrate) → hardware
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


# --- data classes ------------------------------------------------------------

@dataclass(frozen=True)
class PulseChoice:
    """A single physical pulse realization at a fixed duration."""
    T_ns: float
    waveform: str
    beta: float
    delta_MHz: float
    P1: float
    leakage: float

    @property
    def infidelity(self) -> float:
        return 1.0 - self.P1

    def __str__(self) -> str:
        b = f"β={self.beta:.2f}" if self.waveform == "drag" else "β=—  "
        return (f"T={self.T_ns:>4.1f}ns  {self.waveform:>8}  {b}  "
                f"δ={self.delta_MHz:+7.2f}MHz  "
                f"P1={self.P1:.6f}  leak={self.leakage:.2e}")


# --- defaults ---------------------------------------------------------------

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[3] / \
    "experiments" / "pulse_physics" / "results"

ALL_WAVEFORMS = ("gaussian", "hann", "sech", "drag")


# --- the oracle -------------------------------------------------------------

class PulseSelector:
    """Read-only view over a Block A artifact, answering compiler queries."""

    def __init__(self, artifact: dict, source_path: Optional[Path] = None):
        self._artifact = artifact
        self._source = source_path
        self._table = self._build_table(artifact)

    # ---- constructors ------------------------------------------------------

    @classmethod
    def from_artifact(cls, path: Path) -> "PulseSelector":
        with open(path, "r", encoding="utf-8") as fh:
            return cls(json.load(fh), source_path=path)

    @classmethod
    def from_latest(cls, results_dir: Optional[Path] = None) -> "PulseSelector":
        """Find the most recent waveform_comp_v3_*.json artifact."""
        d = Path(results_dir) if results_dir else DEFAULT_RESULTS_DIR
        candidates = sorted(d.glob("waveform_comp_v3_*.json"))
        if not candidates:
            raise FileNotFoundError(
                f"No waveform_comp_v3_*.json artifacts under {d}. "
                "Run experiments/pulse_physics/waveform_comparison_v3.py first."
            )
        return cls.from_artifact(candidates[-1])

    # ---- internals ---------------------------------------------------------

    @staticmethod
    def _build_table(artifact: dict) -> dict:
        """
        Flatten the artifact into {T_ns: {waveform: PulseChoice}}.

        The A6 artifact stores per-T dicts with a 'waveforms' sub-dict
        (each containing beta, delta_opt_MHz, P1, leak, etc.)
        and a 'drag_beta_scan' list.
        """
        table: dict[float, dict[str, PulseChoice]] = {}
        results = artifact.get("results", {})
        for T_str, per_T in results.items():
            T = float(T_str)
            per_wf: dict[str, PulseChoice] = {}
            for wf_name, wf_data in per_T.get("waveforms", {}).items():
                per_wf[wf_name] = PulseChoice(
                    T_ns=T,
                    waveform=wf_name,
                    beta=float(wf_data.get("beta", 0.0)),
                    delta_MHz=float(wf_data["delta_opt_MHz"]),
                    P1=float(wf_data["P1"]),
                    leakage=float(wf_data["leak"]),
                )
            table[T] = per_wf
        if not table:
            raise ValueError(
                "Artifact contains no per-T results. "
                "Is this a Block A6 waveform_comp_v3 artifact?"
            )
        return table

    # ---- public API --------------------------------------------------------

    @property
    def durations(self) -> list[float]:
        return sorted(self._table.keys())

    def available_waveforms(self, T: float) -> list[str]:
        return sorted(self._table[float(T)].keys())

    def best_pulse(self, T: float,
                   waveforms: Optional[tuple[str, ...]] = None) -> PulseChoice:
        """
        Highest-P1 pulse at fixed duration T.

        Parameters
        ----------
        T : float — pulse duration in ns. Must be one of `self.durations`.
        waveforms : tuple, optional — restrict to a subset (e.g. only 'gaussian'
                    to simulate the compiler not having DRAG available).
        """
        T = float(T)
        if T not in self._table:
            raise ValueError(
                f"No data at T={T} ns. Available: {self.durations}"
            )
        candidates = self._table[T]
        if waveforms is not None:
            candidates = {k: v for k, v in candidates.items()
                          if k in waveforms}
            if not candidates:
                raise ValueError(
                    f"No matching waveforms at T={T}. "
                    f"Requested {waveforms}, available "
                    f"{sorted(self._table[T].keys())}"
                )
        return max(candidates.values(), key=lambda c: c.P1)

    def fastest_meeting(self, P1_target: float,
                        waveforms: Optional[tuple[str, ...]] = None,
                        ) -> Optional[tuple[float, PulseChoice]]:
        """
        Shortest pulse meeting P1 >= P1_target. Returns (T, choice) or None.

        This is the query the scheduler (Block F) actually wants:
        "I need a 99.5% fidelity gate — how fast can I run it?"
        """
        for T in self.durations:                 # already sorted ascending
            try:
                choice = self.best_pulse(T, waveforms)
            except ValueError:
                continue
            if choice.P1 >= P1_target:
                return T, choice
        return None

    def lever_comparison(self, T: float) -> dict[str, dict]:
        """
        Cost of the four compiler levers at fixed T:
            baseline    : Gaussian at its own δ_opt (the compiler has δ control)
            waveform    : best non-DRAG family (Hann / Sech / Gaussian)
            drag        : DRAG at β*, δ*
            no_detuning : Gaussian at δ=0 (no AC Stark correction — oldest path)

        Returns dict with lever → {choice, gain_over_baseline, gain_over_naive}.
        """
        T = float(T)
        best = self.best_pulse(T)
        non_drag = self.best_pulse(
            T, waveforms=("gaussian", "hann", "sech")
        )
        gauss = self._table[T]["gaussian"]
        naive = PulseChoice(
            T_ns=T, waveform="gaussian", beta=0.0, delta_MHz=0.0,
            P1=float(self._artifact["results"][str(T)]["waveforms"]
                     ["gaussian"]["P1"]) * 0.0,  # placeholder, filled below
            leakage=0.0,
        )
        # We don't have the naive (δ=0) number in A6 — it's a separate run.
        # Instead report the "δ-aware" gains only, which is what we can
        # honestly claim from this artifact.
        return {
            "baseline": {
                "choice": non_drag,
                "gain_vs_nondrag": 0.0,
            },
            "with_drag": {
                "choice": best,
                "gain_vs_nondrag": best.P1 - non_drag.P1,
            },
            "with_detuning_only": {
                "choice": gauss,
                "gain_vs_nondrag": gauss.P1 - non_drag.P1,
            },
        }

    def ac_stark_rule(self) -> dict:
        """
        Validate the scaling law δ_opt ≈ −A_peak² / (4·|α|) over all T.

        The law comes from the AC Stark shift of |1⟩ due to the off-resonant
        |1⟩↔|2⟩ coupling:  δ_AC = ⟨Ω²⟩ / (4·|α|), and the Gaussian
        ⟨Ω²⟩ ≈ A_peak²/2.  A compiler can therefore *predict* δ_opt
        without simulation, from the pulse peak alone.

        Returns a dict with residuals per T and a summary R².
        """
        alpha = float(self._artifact["model"]["alpha_rad_per_ns"])
        rows = []
        for T in self.durations:
            g = self._table[T]["gaussian"]
            # Infer A_peak from the Gaussian π-pulse formula:
            # ∫A·G dt = π  ⇒  A = π / (σ√(2π) · erf(T/(2σ√2)))  with σ=T/6
            sigma = T / 6.0
            from math import sqrt, pi, erf
            A_peak = pi / (sigma * sqrt(2 * pi)
                           * erf(T / (2 * sigma * sqrt(2))))
            delta_pred = - (A_peak ** 2) / (4.0 * abs(alpha)) \
                         * 1000.0 / (2 * pi)      # rad/ns → MHz
            rows.append({
                "T_ns": T,
                "A_peak_rad_per_ns": A_peak,
                "delta_measured_MHz": g.delta_MHz,
                "delta_predicted_MHz": delta_pred,
                "residual_MHz": g.delta_MHz - delta_pred,
                "rel_error": abs(g.delta_MHz - delta_pred)
                             / max(abs(delta_pred), 1e-9),
            })
        # R² on a y = x line
        meas = np.array([r["delta_measured_MHz"] for r in rows])
        pred = np.array([r["delta_predicted_MHz"] for r in rows])
        ss_res = float(np.sum((meas - pred) ** 2))
        ss_tot = float(np.sum((meas - meas.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        return {
            "law": "delta_opt ≈ -A_peak^2 / (4·|alpha|)",
            "alpha_rad_per_ns": alpha,
            "rows": rows,
            "r_squared": r2,
            "max_rel_error": float(max(r["rel_error"] for r in rows)),
        }

    # ---- presentation ------------------------------------------------------

    def summary_table(self) -> str:
        """Human-readable table of best pulse per duration."""
        lines = [
            f"{'T (ns)':>8}  {'winner':>8}  {'β':>5}  "
            f"{'δ (MHz)':>10}  {'P1':>10}  {'leak':>10}",
            "-" * 66,
        ]
        for T in self.durations:
            c = self.best_pulse(T)
            b = f"{c.beta:.2f}" if c.waveform == "drag" else "—"
            lines.append(
                f"{T:>8.1f}  {c.waveform:>8}  {b:>5}  "
                f"{c.delta_MHz:>+10.2f}  {c.P1:>10.6f}  "
                f"{c.leakage:>10.3e}"
            )
        return "\n".join(lines)


__all__ = ["PulseSelector", "PulseChoice", "ALL_WAVEFORMS"]
