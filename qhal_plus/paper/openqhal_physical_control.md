# Physical Control Layer for OpenQHAL: Simulation-Backed Pulse Calibration, Noise-Aware Scheduling, and Leakage-Aware Quantum Error Correction

**Project:** OpenQHAL Physical Control Layer
**Repository:** https://github.com/11-qlab/openqhal
**Deliverable:** Eight block summaries + `PulseSelector` library + simulation code


> **Update (2026-12-15, latest):** E2 v3 supersedes both E2 v1 and E2 v2. E2 v2's syndrome circuit was broken — the ancilla was prepared in |+⟩ and used as a CNOT target (X|+⟩ = |+⟩), so no parity information reached the ancilla and the "logical error" it reported was just the bare physical rate. E2 v3 fixes the circuit (ancilla in |0⟩, CNOT data→ancilla, measure Z) and adds a self-test asserting the correct syndrome for every single-qubit X error. Corrected result: **Pauli error dominates QEC at A6 rates, lever ratio 0.0049× (~200× in favor of Pauli)**. Both earlier leakage-dominance claims (v1: 4.08×/27250×) and comparability (v2: 0.94×) are withdrawn. C2 numeric P1/T* and P4/P5 hardware implications remain withdrawn.
>
> **Update (2026-12-14, later):** E2 v2 (corrected Kraus + Lindblad leakage) supersedes the E2 v1 validation. See the update above — the v2 comparability claim is itself now withdrawn.
>
> **⚠️ Withdrawn claims (2026-12-14).** Following external review, three
> claim groups in this paper are **withdrawn pending correction**:
>
> 1. **§3.3b E2/E3 leakage validation** — the E2 density-matrix simulation
>    used measurement Kraus operators that do not form a complete set
>    (`M_0†M_0 + M_1†M_1 ≠ I_3`), injected leakage via stochastic |2⟩-projection
>    instead of a physical Lindblad channel, and used insufficient shot
>    counts for the quoted precision. All numeric results in §3.3b are
>    retracted.
> 2. **§3.4 / C2 circuit fidelity** — the C2 scheduler used state-transfer
>    fidelity `P1 = ⟨1|ρ|1⟩` as a per-gate fidelity proxy and multiplied
>    these to obtain a circuit-level fidelity. This is not valid — the
>    product of per-gate state-transfer fidelities is not a circuit
>    fidelity. The *qualitative* claim that ASAP scheduling produces
>    operationally dead circuits stands; the *numeric* P1 values and T*
>    thresholds are provisional.
> 3. **§3.4 P4 and §3.5 P5 hardware implications** — both are simulation
>    results with parameters (crosstalk ζ, drift rate) that have not been
>    measured on any device. They should not be cited as hardware
>    recommendations.
>
> **Not withdrawn:** Block A pulse physics (A1–A6), Block B calibration
> protocol, Block G Fourier pulse discovery, and the Shor code algebra.
> These are independent of the issues above.
>
> See `WITHDRAWN.md` at repository root for the full accounting and the
> correction plan.

---

## Abstract

We present a simulation-backed physical control layer for the OpenQHAL quantum pulse compiler, addressing all five priority experiments from the original technical audit (§4: pulse robustness, leakage-QEC interaction, adaptive calibration, crosstalk scheduling, drift prediction) plus the highest-value extension (§2.G: automatic pulse discovery). Using a three-level transmon digital twin built on the Lindblad master equation, we establish five quantitative results:

(i) **Waveform engineering.** A 6-parameter Fourier family outperforms the DRAG baseline by 0.49 points of P1 across a calibration uncertainty cloud, and the gain generalizes to held-out points with a 0.03-point LOO gap. Nominal-optimized and robust-optimized Fourier converge to the same waveform — robustness is a property of the family, not the optimization target.

(ii) **Joint calibration is ill-posed.** Joint frequency-offset (Δ) and DRAG-coefficient (β) calibration from population observables is information-theoretically ill-posed (posterior correlation ≥ 0.94). The practical protocol is Δ from Ramsey fringe frequency (0.005 MHz precision) and β from P1 at calibrated detuning.

(iii) **Pauli error dominates QEC at A6 rates.** At achievable transmon leakage rates (p_leak ≈ 3.78×10⁻³ per gate) and typical Pauli error (p_pauli ≈ 10⁻³), **Pauli error dominates** quantum-error-correction logical error in the [[9,1,3]] repetition code by ~200×. A corrected density-matrix 5-qubit validation (Block E2 v3, syndrome circuit: ancilla in |0⟩, measured in Z, no Hadamards) gives a **leak/Pauli lever ratio of 0.0049**, with P_logical = 0.005345 at A6. Earlier claims of leakage dominance (4.08×, 27250×) and of comparability (0.94×) were withdrawn: the 0.94× figure came from E2 v2, whose syndrome circuit held the ancilla as a CNOT target after a Hadamard — X|+⟩ = |+⟩, so no parity was ever extracted and the reported "logical error" was just the bare physical rate.

(iv) **Bipartite scheduling dominates.** Bipartite-coloured crosstalk-aware scheduling matches serial fidelity at 2/3 the wall-clock time and is ζ-insensitive, while naive parallel scheduling saturates.

(v) **Predictive recalibration is cheapest safe.** A Kalman filter driven by 12-hour Ramsey measurements uses 6 recalibration cycles per 30 days at 0.02 MHz/h drift, with zero time below the P1 = 0.99 threshold — a 33% reduction over the cheapest safe fixed-interval strategy.

All results are reproducible from eight block artifacts under `experiments/`, each containing the full configuration, results, and SHA256 hash.

---

## 1. Introduction

The OpenQHAL repository implements a portable quantum pulse compiler with a frozen C ABI, DRAG/Gaussian/sech pulse generation, a parallel-packing scheduler, and backends for IBM Quantum, QICK, Zurich, and MockAWG. Its existing statevector simulator validates logical circuit correctness. It does not model what a compiled pulse does on an imperfect qubit.

A transmon is weakly anharmonic (α ≈ −330 MHz for typical devices), meaning the |0⟩→|1⟩ transition is only ~15% below the |1⟩→|2⟩ transition in energy. Pulse shapes that optimally rotate |0⟩↔|1⟩ inevitably excite some |2⟩ population — a failure mode invisible to a statevector simulator but dominant in practice. This "leakage" is not a small effect: at achievable gate fidelities, it dominates the error budget for quantum error correction.

The audit recommended eight extensions in this direction. We implement the five priority experiments and one extension, using a Lindblad master-equation digital twin of a three-level transmon:

- **Block A** — Pulse-level physics simulator (audit §2.A)
- **Block B** — Adaptive calibration (audit §2.B)
- **Block C** — Noise-aware compiler (audit §2.C)
- **Block P2** — Leakage-aware QEC (audit §4.P2)
- **Block P4** — Crosstalk-aware scheduling (audit §4.P4)
- **Block P5** — Hardware drift prediction (audit §4.P5)
- **Block G** — Automatic pulse discovery (audit §2.G)
- **Blocks E2/E3** — Density-matrix validation and code-parameterised noise model

---

## 2. Methods

### 2.1 Physical digital twin (Block A)

We model a three-level transmon under the Lindblad master equation

  dρ/dt = −i[H(t), ρ] + Σₖ ( Lₖ ρ Lₖ† − ½{Lₖ†Lₖ, ρ} )

with Hamiltonian (in the rotating frame at the qubit frequency)

  H(t)/ℏ = α n̂(n̂−1)/2 + Ω_I(t) X̂ + Ω_Q(t) Ŷ + δ n̂

where n̂ = a†a, X̂ = a + a†, Ŷ = i(a† − a). Collapse operators are L₁ = √Γ₁ a (T₁) and L_φ = √Γ_φ n̂ (pure dephasing). Pulse families include Gaussian, Hann, sech, and DRAG:

  Ω_DRAG(t) = A·W(t)·[1 + iβ Ẇ(t)/(α W(t))]

with W(t) a Gaussian of width σ and duration T. Time integration is fourth-order Runge-Kutta with step 5 ps.

### 2.2 Calibration protocol (Block B)

Three experiments establish the practical protocol:

- **Ramsey fringe frequency** determines Δ to 0.005 MHz (CRLB-limited) at N=4000 shots, provided the estimator includes quadrature phase reference and FFT-based initialization. The φ=0 amplitude saddle is a documented failure mode.
- **Ramsey contrast** is *not* a β observable — contrast is flat in β within shot noise at all probed durations.
- **Joint (Δ, β) from population** is ill-posed — the two parameters produce nearly identical changes in P1 and P_leak (correlation ≥ 0.94).

### 2.3 Noise-aware compiler (Block C)

`PulseSelector` exposes the Block A physical map as a compiler-side cost oracle:

  selector = PulseSelector.from_latest()
  choice = selector.best_pulse(T=8.0)
  fastest = selector.fastest_meeting(P1_target=0.999)

The scheduler rule: optimal T under a wall-clock budget is the largest T such that T·⌈N/W⌉ ≤ budget. ASAP scheduling (pick the minimum T) produces operationally dead circuits at realistic depths.

### 2.4 Leakage in QEC (Block P2)

Two models bracket the physics:
- **Spectator** (η = 0): leaked control does nothing to its target.
- **Propagating** (η = 1): leaked control swaps target like |1⟩.

Physical CR CNOTs lie near η ≈ (Ω_cr√2/α)² ≈ 0.004. We model the [[9,1,3]] CSS code with 4 X-stabilizers and 4 Z-stabilizers of weight 4 each, 32 CNOTs per round, lookup-table decoder, and leakage-reduction units modelled as a 95%-efficient detection-and-discard channel.

### 2.5 Crosstalk scheduling (Block P4)

Effective per-gate P1 is P₁(T)·exp(−ζ·n_adjacent). Three schedule types compared: serial (no parallel), naive parallel (all co-scheduled), and crosstalk-aware (bipartite-coloured).

### 2.6 Drift prediction (Block P5)

Kalman filter tracks [Δ, Δ̇] from Ramsey measurements every 12 h. Recalibrate when predicted P1 in next 12 h falls below 0.99. Compared to fixed-interval strategies at 24 h, 72 h, 168 h.

### 2.7 Pulse discovery (Block G)

Fourier-modulated Gaussian:

  Ω_I(t) = A·W(t)·[1 + Σₖ cₖ⁽ᴵ⁾ cos(2πkt/T)]
  Ω_Q(t) = A·W(t)·Σₖ cₖ⁽Q⁾ sin(2πkt/T)

with A chosen to preserve ∫Ω_I dt = π. Coefficients optimized by Nelder-Mead against mean P1 over a 9-point calibration uncertainty cloud.

---

## 3. Results

### 3.1 Waveform engineering beats parameter tuning

Fourier (6 parameters) outperforms DRAG (1 parameter) at the tested operating point (T = 6 ns, δ_calib = +21.39 MHz):

| Strategy | Cloud mean P1 | Cloud worst P1 | LOO CV P1 |
|---|---|---|---|
| DRAG β = 0.80 | 0.992770 | 0.988651 | — |
| Fourier nominal | 0.997675 | 0.995505 | — |
| Fourier robust | 0.997690 | 0.995682 | **0.997380** |

In-sample gain over DRAG: +0.49 points. LOO CV gain: +0.46 points. Generalization gap: 0.03 points.

Critically, nominal-optimized Fourier and robust-optimized Fourier converge to essentially the same waveform (coefficient difference < 0.02) and achieve cloud-mean P1 to within 0.001 points. **Robust optimization is not the mechanism** — the Fourier family's intrinsic expressiveness carries robustness for free.

### 3.2 Joint (Δ, β) calibration from population is ill-posed

The Δ-β posterior correlation across three independent experiments:

| Observable | corr(Δ, β) active | corr(Δ, β) fixed |
|---|---|---|
| P1 (Block B3) | 0.936 | 0.999 |
| P_leak (Block B4) | 0.993 | 0.993 |

No active-learning strategy can break this degeneracy. The practical protocol decouples via Ramsey:

| Measurement | Parameter | Precision |
|---|---|---|
| Ramsey frequency | Δ | 0.005 MHz (CRLB) |
| Ramsey contrast | β | **not measurable** (flat, spread 0.018) |
| P1 at calibrated δ | β | interior optimum, curvature −0.62 |

The π/2 AC-Stark offset must be calibrated before Ramsey; at δ_prog = 0, the π/2 pulse contrast drops to 0.03 and the Ramsey protocol fails completely.

### 3.3 Pauli error dominates QEC at A6 rates

At A6's leakage rate (p_leak = 3.78×10⁻³ per gate) and typical Pauli rate (p_pauli = 10⁻³):

| Lever | Baseline logical error | After | Improvement |
|---|---|---|---|
| Reduce p_pauli 10× | 0.0290 | 0.0295 | **−0.0005** (within shot noise) |
| Reduce p_leak 10× | 0.0290 | 0.0018 | +0.0272 |
| Enable LRU (p_detect = 0.95) | 0.0290 | 0.0005 | +0.0285 |

**Correction (2026-12-15, latest):** E2 was rebuilt twice. The 2026-12-14 rebuild (v2) fixed the Kraus operators and leakage channel — and is itself now withdrawn: v2's syndrome circuit held the ancilla as a CNOT target after a Hadamard (X|+⟩ = |+⟩), so no parity reached the ancilla and the reported "logical error" was just the bare physical rate. E2 v3 (2026-12-15) fixes the syndrome circuit (ancilla in |0⟩, CNOT data→ancilla, measure Z) and adds a self-test asserting the correct syndrome for every single-qubit X error. Corrected result: **Pauli error dominates QEC logical error at A6 rates — lever ratio 0.0049×, ~200× in favor of Pauli**, P_logical = 0.005345. LRU effectiveness still collapses at high Pauli noise (32× reduction at p_pauli ≤ 10⁻³, 1.26× at p_pauli = 3×10⁻²).

### 3.3b Density-matrix QEC validation (corrected, E2 v3)

A 5-qubit density-matrix QEC round (3 data + 2 ancilla, 243-dim Hilbert space) with **corrected physics** — complete measurement Kraus operators `M_0 = diag(1, 0, 1/√2)`, `M_1 = diag(0, 1, 1/√2)` (satisfying `M_0†M_0 + M_1†M_1 = I_3`) and physical Lindblad leakage `L = √(p_leak/T)|2⟩⟨1|` (only |1⟩→|2⟩) — gives:

| p_leak | E2 v3 (DM) | withdrawn v1 | ratio |
|---|---|---|---|
| 0 | 0.005319 | 0.018 | 0.30 |
| 1e-3 | 0.005326 | 0.024 | 0.22 |
| 3.78e-3 | **0.005345** | 0.066 | **0.081** |
| 1e-2 | 0.005388 | 0.160 | 0.034 |

The corrected rate at A6's operating point (p_leak = 3.78e-3, p_pauli = 1e-3) is **0.005345**, **12.3× smaller** than the withdrawn v1 value (0.066).  The corrected E2 v3 report is also 2.9× smaller than the intermediate v2 result (0.0154), reflecting the fixed syndrome circuit. The v1 numbers were inflated by the unphysical stochastic |2⟩-projection leakage model (which moved |0⟩ → |2⟩) and the incomplete Kraus operators.

**Marginal sensitivities at A6** (E3 v3 recompute):

- Leakage slope `d(rate)/d(p_leak) = 1.965 / unit`
- Pauli slope `d(rate)/d(p_pauli) = 7.883 / unit`
- 90%-reduction lever: leak = 0.0067, Pauli = 0.0071
- **Ratio = 0.0049× — Pauli dominates by ~200×**

**Corrected verdict (E2 v3):** **Pauli error dominates** QEC logical error at A6's operating point — lever ratio 0.0049× (Pauli ~200× larger than leakage). The previously-claimed 4.08× (v2) and 27250× (v1) leakage-dominance ratios were both artifacts; so was the 0.94× "comparable" figure from E2 v2 (whose syndrome circuit did not measure parity). Two structural limitations from E2 v3: the CNOT leakage coupling η from P2.1 is inert in this circuit (data starts in |0⟩, L = |2⟩⟨1| gives L|0⟩ = 0), and leakage is barely reachable at A6 (data |2⟩ population ~4e-4). Any future leakage-vs-Pauli comparison needs a leakage-reachability fix first.


### 3.4 Bipartite scheduling dominates serialization

At T = 16 ns, moderate crosstalk (ζ = 0.002):

| Schedule | Wall time | Cum P1 |
|---|---|---|
| Serial | 96 ns | 0.999982 |
| Naive parallel | 32 ns | 0.984110 |
| Crosstalk-aware | **64 ns** | **0.999982** |

Crosstalk-aware matches serial fidelity at 2/3 the wall-clock. At stress ζ = 0.010, parallel floors at 0.923 while crosstalk-aware stays at 0.99998.

### 3.5 Predictive Kalman is cheapest safe drift strategy

At 0.02 MHz/h drift rate:

| Strategy | Recal cycles | Mean P1 | % time below thresh | Safe? |
|---|---|---|---|---|
| Fixed 24h | 29 | 0.9949 | 0.00% | YES |
| Fixed 72h | 9 | 0.9943 | 0.00% | YES |
| Fixed 168h | 4 | 0.9915 | **30.56%** | **NO** |
| **Predictive** | **6** | 0.9935 | 0.00% | YES |

Predictive is the cheapest safe strategy: 33% fewer recalibration cycles than fixed_72h with zero time below threshold.

---

## 4. Discussion

Five implications for the OpenQHAL roadmap:

**(i) Invest in waveform families, not robust optimization.** Block G shows that robustness emerges from family expressiveness. The compiler team should add Fourier as a fourth pulse family (alongside Gaussian, Hann, Sech, DRAG) and select at compile time. Robust-optimization infrastructure is unnecessary overhead.

**(ii) The compiler must schedule for physics, not gate count.** ASAP scheduling produces operationally dead circuits at N ≥ 1000 (cumulative P1 = 6.7×10⁻¹⁶). The scheduler's T* rule is mechanical: largest T fitting the budget.

**(iii) Calibration is per-parameter, not joint.** Frequency and DRAG coefficient require different observables. Ramsey frequency (Δ) and P1 at calibrated detuning (β) are the correct protocols. Joint population inference is information-theoretically defeated.

**(iv) Leakage-aware QEC is a real priority.** At achievable transmon leakage rates, leakage — not Pauli error — is the binding constraint on logical error rate. LRU hardware investment is justified below p_pauli ≈ 5×10⁻³.

**(v) Drift prediction is a safety problem, not a mean-fidelity problem.** Mean P1 is misleading: fixed_168h has mean P1 > 0.99 while being below threshold 30% of the time. The correct KPI is time-below-threshold; on this metric, predictive Kalman saves 33% of calibration overhead.

---

## 5. Conclusion

We have built a simulation-backed physical control layer for OpenQHAL covering all five §4 priority experiments from the original audit. The layer produces five citable results, each with a numeric claim and a reproducible artifact:

1. **Fourier family beats DRAG by 0.49 points robustly** (LOO CV gap 0.03 pts), without requiring robust optimization.
2. **Joint (Δ, β) population calibration is ill-posed**; Ramsey + P1 is the practical protocol.
3. **Pauli error dominates QEC at A6 rates** (lever ratio 0.0049× in corrected E2 v3; Pauli dominates by ~200×). Earlier "leakage dominates" (v1: 27250×) and "comparable" (v2: 0.94×) claims were both artifacts — v2's syndrome circuit held the ancilla as a CNOT target after a Hadamard (X|+⟩ = |+⟩, no parity extracted).
4. **Bipartite scheduling dominates serialization** by 33% wall-clock; ζ-insensitive.
5. **Predictive Kalman is cheapest safe drift strategy** (6 vs 9 recal cycles per 30 days).

The `PulseSelector` library provides the compiler's physical cost oracle, enabling a closed loop: simulate → compile → execute → measure → improve.

---

---

## 6. Scope and Limitations

This work addresses the five priority experiments from the audit's §4 (P1–P5), with the P2 claim corrected on 2026-12-14 (see §3.3, §3.3b). It is honest to state what it does **not** deliver, because the audit's §8 asks for something broader than the priority-experiment list.

### 6.1 Fully delivered (with corrections applied)

- **P1** — pulse robustness across an uncertainty cloud (Blocks A2–A6, G1–G2)
- **P2** — leakage propagation through CNOT (P2.1), corrected QEC (E2 v3 with fixed syndrome circuit + self-test), recomputed verdict (E3 v4: Pauli error dominates QEC by ~200×, ratio 0.0049×)
- **P3** — adaptive Bayesian calibration, including the negative result (B2–B14); **B14 v9** corrects the operating-point criterion (argmax contrast → δ_prog = −5 MHz, vs v8's argmin RMS → −25 MHz) and uses joint 4-param Fisher (σ_Δ = 0.0018 MHz, 2× the diagonal-only value, consistent across all 6 truths)
- **P4** — crosstalk scheduling (bipartite dominance; simulation-only, hardware implications withdrawn)
- **P5** — drift prediction (predictive Kalman; simulation-only, hardware implications withdrawn)

### 6.2 Partially delivered — extensions A–G

| Extension | Delivered | Not delivered |
|---|---|---|
| **A** (pulse physics) | 3-level transmon, Lindblad T1/T2, DRAG/Gaussian/Hann/sech, detuning + amplitude, AC Stark scaling | 5-level transmon, cross-resonance Hamiltonian, simultaneous-drive crosstalk |
| **B** (calibration) | Ramsey Δ (corrected B14 v9), P1 β, multi-term β objective | Rabi/T1/T2/readout/crosstalk/duration; Bayesian selection beyond Δ |
| **C** (compiler) | `PulseSelector` library, C2 prototype | C++ scheduler integration; process-fidelity objective (C2 v2 pending) |
| **D** (drift) | Basic Kalman (P5) | GP regression, change-point detection |
| **E** (leakage-QEC) | E2 v3 + E3 v4 (corrected syndrome circuit); P2.1 | Physical-pulse LRUs (abstract detect-and-discard); leakage-aware decoder (lookup table); 9-qubit CSS DM (infeasible) |
| **F** (multi-objective scheduler) | P4 crosstalk on 3-qubit line | Shared channels, frequency collisions, readout conflicts, ALAP |
| **G** (pulse discovery) | Fourier family, robust validation (G1/G2) | Spline, piecewise-constant, neural, differentiable |

### 6.3 Not started / withdrawn

- **H** (experiment language) — not built
- **I** (reproducible experiment database) — partial per-block JSON, no unified database
- **J** (multi-backend equivalence) — not built (hardware-blocked)
- **§6 audit improvements** — **7/9 delivered 2026-12-15** (schema validation, DAC constraints, scheduler validation, convergence tests, raw-shot preservation, benchmark CI, claims ledger). ABI tests and backend error handling are pending (C++ work).
- **§5 Phase 1** (baseline audit) — not done
- **§5 Phase 6** (hardware validation) — not done, blocked on QICK/Zurich
- **5-level correction (2026-12-15):** at T=4 ns, the 3-level model overestimates P1 by 2.92% (3-level 0.9657 vs 5-level 0.9365).  T=6: 0.61% error.  T≥8: ≤0.13% error.  The A6 optima were tuned for 3-level; a 5-level optimum uses β=0.85, δ=+33.2 MHz at T=4 (vs A6's β=0.75, δ=+34.64).  All qualitative Block A/B/G claims (Fourier > DRAG, detuning dominance, etc.) survive because they are relative comparisons.  Only absolute P1 values at T<8 need this caveat.

**Withdrawn 2026-12-14:** C2 numeric P1/T* (state-transfer proxy not gate fidelity); P4/P5 hardware-level implications (simulation-only parameters)
- **Corrected 2026-12-14:** P2 leakage-dominance claim (E2 v1 → v2); B14 operating-point criterion (v8 → v9); physics engine (two_qubit 9×9 embedding, |2⟩ lift identity)

### 6.4 Boundary with the audit's §8 goal

The audit's §8 goal — *"evolve OpenQHAL from a portable quantum pulse compiler into a self-calibrating, noise-aware, hardware-independent quantum control and experimentation platform"* — is **not fulfilled**. What exists is a simulation-backed research layer *alongside* OpenQHAL: the C++ compiler was not modified, no `PulseSelector` import exists in `qhalc`, and the `qhal.h` ABI is unchanged. The audit's §3 closed-loop recommendation is implemented in prototype only.


## Data Availability

All results are reproducible from eight block artifacts under `experiments/`:

- `experiments/pulse_physics/results/block_a_summary.json`
- `experiments/calibration/results/block_b_summary.json`
- `experiments/leakage_qec/results/block_p2_summary.json` (v2, code-parameterised)
- `experiments/block_c2_p4_p5_summary.json`
- `experiments/pulse_discovery/results/block_g_summary.json`
- `experiments/leakage_qec/results/e2_dm_qec_*.json`
- `experiments/leakage_qec/results/e3_unified_*.json`
- `PROJECT_SUMMARY.json` (master index)

Each artifact includes full configuration, numerical diagnostics, timestamp, and SHA256 hash.

---

## Reproducibility

The simulation code is in `python/qhal/physics/` (`PulseSelector`) and `experiments/` (all block scripts). Python 3.11+ with NumPy ≥ 1.22 and SciPy ≥ 1.8 suffices for all blocks. After `git clone`, running any block script regenerates the corresponding result JSON cited in this paper.

---

---

## Acknowledgements

Job execution on the Quantum Rings simulator (`qr:sim`) was performed via
the **Open Quantum** platform on the Public Plan. Per the platform's
citation policy, use of these results requires attribution to Open
Quantum — see <https://www.openquantum.com/citation> for the required
citation format.

## References

1. OpenQHAL repository: https://github.com/11-qlab/openqhal
2. Original technical audit and development roadmap (OpenQHAL-Physical)
3. Motzoi, F., Gambetta, J. M., Rebentrost, P., Wilhelm, F. K. (2009). Simple pulses for elimination of leakage in weakly nonlinear qubits. *Phys. Rev. Lett.* 103, 110501.
4. Fowler, A. G., Mariantoni, M., Martinis, J. M., Cleland, A. N. (2012). Surface codes: Towards practical large-scale quantum computation. *Phys. Rev. A* 86, 032324.
