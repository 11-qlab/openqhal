# Withdrawn and Provisional Claims

**Date:** 2026-12-14
**Reason:** Physics engine issues (measurement Kraus set, two-qubit embedding
dimension), overly optimistic fidelity metric, and insufficient hardware
validation, identified in external review.

## Withdrawn — E2/E3 leakage validation

The following are **withdrawn pending rebuild**:

- `experiments/leakage_qec/e2_dm_qec_*.json` — all numeric claims
- `experiments/leakage_qec/e3_unified_*.json` — all numeric claims
- `block_p2_summary.json` v2, specifically:
  - "4.08× leakage-dominance lever ratio"
  - "2.28× CSS/repetition divergence is a code difference, not an error"
  - "code-parameterised noise model"
- Paper §3.3b and abstract paragraph referencing these results.

**Issues found:**

1. **Measurement Kraus operators are not a valid complete set.** E2 uses
   `M_0 = |0⟩⟨0| + 0.5|0⟩⟨2|` and `M_1 = |1⟩⟨1| + 0.5|1⟩⟨2|` in
   `measure_anc`. Direct calculation shows `M_0†M_0 + M_1†M_1 ≠ I_3`
   (off-diagonal ⟨0|2⟩, ⟨1|2⟩ terms and wrong |2⟩ weight). This is a
   non-probability-preserving measurement. The correct diagonal Kraus
   for a Z-basis readout with |2⟩-coin-flip behaviour is
   `M_0 = |0⟩⟨0| + (1/√2)|2⟩⟨2|`, `M_1 = |1⟩⟨1| + (1/√2)|2⟩⟨2|`, and
   that yields a **mixed** post-measurement state — not the |0⟩/|1⟩
   collapse the current code produces.

2. **Leakage injection is not a physical channel.** `inject_leak`
   stochastically projects each qubit to |2⟩ with probability `p_leak`
   per shot. Real transmon leakage comes from coherent drive during a
   gate (Lindblad: `L = √(p_leak/T) |2⟩⟨1|`), not from random
   |2⟩-projection events. The two are not equivalent in either
   short-time or long-time limits.

3. **Shot count insufficient for quoted precision.** `N_shots = 250` per
   grid point on an observable with mean ≈ 0.06 gives shot noise of
   ≈ 0.015 per point. E3's bilinear fit silently treats those as exact;
   the 4.08× ratio has roughly ±15% uncertainty per unit.

4. **E3 inherits all of the above** because it reads E2's grid.

## Withdrawn — C2 circuit-fidelity interpretation

C2's "T* = largest T fitting the budget" result treats per-gate
`P1 = ⟨1|ρ|1⟩` (state-transfer fidelity from |0⟩) as a circuit-level
fidelity proxy, and multiplies per-gate P1 values to obtain cumulative
circuit fidelity.

**Why this overclaims:** a state-transfer fidelity is a lower bound on
average gate fidelity, and the product of per-gate state-transfer
fidelities is *not* the cumulative fidelity of a circuit — it ignores
error correlations between gates and assumes each gate is applied to a
freshly prepared |ψ⟩. The compiler's scheduler objective should be
written in terms of average gate fidelity (or process fidelity) and a
circuit-level error model that accounts for cross-gate coherence.

The qualitative observation that "ASAP scheduling produces operationally
dead circuits at N≥1000" is preserved because it does not depend on the
fidelity proxy — it follows from the fact that any per-gate fidelity
below 0.99 dies under 1000-fold multiplication regardless of the exact
metric used. But the **specific P1 values and T* thresholds in C2 are
provisional**.

## Withdrawn — P4/P5 hardware-level implications

P4 (bipartite scheduling dominates serialization by 33% wall-clock) and
P5 (predictive Kalman uses 6 recalibration cycles vs 9) are
simulation-only results. The "33%" and "6 vs 9" numbers assume:

- Fixed crosstalk model ζ = 0.002 (not measured on any device)
- Fixed drift rate 0.02 MHz/h (not measured on any device)
- A simple noise model that omits: cross-gate correlations,
  readout-induced crosstalk, and per-qubit variation in either parameter

These are *plausibility bounds*, not hardware predictions. They should
not be cited as guidance for actual device scheduling until validated on
QICK or Zurich with measured ζ and drift rates.

## Not withdrawn

- **Block A** pulse-physics calculations (A1–A6, waveform comparison) —
  independent of the E2/E3/C2/P4/P5 issues. The three-level transmon
  numerical work is reproducible and stands.
- **Block B** Ramsey Δ and P1-β protocols — the calibration protocol is
  derived from Block A; it does not depend on the withdrawn results.
- **Block G** Fourier pulse discovery — the +0.49-pt gain over DRAG is
  computed from Block A's simulator and does not depend on E2/E3.
- **Shor [[9,1,3]] code algebra** — the stabilizer definitions are correct
  and are not affected by the withdrawn tests.

## Status

| Block | Status |
|---|---|
| A (pulse physics) | ✅ Stands |
| B (calibration) | ✅ Stands |
| G (pulse discovery) | ✅ Stands |
| C (C2 scheduler) | ⚠️ Qualitative claim stands; numerical P1/T* provisional |
| P2 (E2/E3) | ❌ **Withdrawn** — rebuild in progress |
| P4 (crosstalk) | ⚠️ Simulation-only; hardware implications withdrawn |
| P5 (drift) | ⚠️ Simulation-only; hardware implications withdrawn |

Corrections planned (see next commit): fix physics/two_qubit.py qutrit
embedding, add tests/test_physics.py, rebuild E2 with proper Kraus
measurement and Lindblad leakage, recompute E3 from the rebuilt E2, and
re-run C2 with process-fidelity objective.


## Addendum — 2026-12-15

**E2 v2's leakage validation is also withdrawn.** E2 v2's syndrome circuit
was broken: it prepared the ancilla with a Hadamard (|+⟩) then applied
CNOT(data → ancilla) — a CNOT whose TARGET is in |+⟩ does nothing because
X|+⟩ = |+⟩.  No parity was ever extracted.  All four single-qubit X errors
produced syndrome (0,0) with probability 1.0.

Verified arithmetically: at p_pauli=1e-3, p_leak=0, v2 reported 0.007963 =
1−((1−4·(2/3)·p)³), which is exactly P(any of 3 data qubits flipped) — the
"code" was just reporting the bare physical rate.

**Corrected by E2 v3** (`e2_dm_qec_v3.py`): standard Z-parity extraction
(ancilla |0⟩, CNOT(data → ancilla), measure Z, no Hadamards) plus a
self-test asserting the correct syndrome for each single-qubit X error.
Corrected result: **Pauli error dominates QEC at A6 rates — lever ratio
0.0049× (~200× in favor of Pauli)**, P_logical = 0.005345.

Also withdrawn / corrected:
- block_p2_summary.json v3 ("0.94× comparable") — withdrawn
- e3_v3_recompute.py — reads E2 v2's grid
- Paper §3.3, §3.3b, abstract (iii), conclusion #3 — corrected
- block_p2_summary.json v4 — new, reads E2 v3

Additional structural limitations documented by E2 v3:
- η is inert in this circuit (data starts in |0⟩, L = |2⟩⟨1| gives L|0⟩=0)
- Leakage barely reachable (data |2⟩ pop ~4e-4); leakage lever is a corner
- Single round, no reset: 1.5× over bare qubit, not the ~500× a d=3 code
  should give at p=1e-3

Any future leakage-vs-Pauli comparison needs the leakage-reachability fix
(seed data in |1⟩, inject leakage AFTER the CNOT) before it can be tested.
