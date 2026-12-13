# Physical Control Layer for OpenQHAL: Simulation-Backed Pulse Calibration, Noise-Aware Scheduling, and Leakage-Aware Quantum Error Correction

**Project:** OpenQHAL Physical Control Layer
**Repository:** https://github.com/11-qlab/openqhal
**Deliverable:** Eight block summaries + `PulseSelector` library + simulation code

---

## Abstract

We present a simulation-backed physical control layer for the OpenQHAL quantum pulse compiler, addressing all five priority experiments from the original technical audit (§4: pulse robustness, leakage-QEC interaction, adaptive calibration, crosstalk scheduling, drift prediction) plus the highest-value extension (§2.G: automatic pulse discovery). Using a three-level transmon digital twin built on the Lindblad master equation, we establish five quantitative results: (i) waveform engineering via a 6-parameter Fourier family outperforms the DRAG baseline by 0.49 points of P1 across a calibration uncertainty cloud, and the gain generalizes to held-out points with a 0.03-point generalization gap; (ii) joint calibration of frequency offset (Δ) and DRAG coefficient (β) from population observables is information-theoretically ill-posed (Δ-β posterior correlation ≥ 0.94), and the practical protocol is Δ from Ramsey fringe frequency and β from P1 at calibrated detuning; (iii) at achievable transmon leakage rates (p_leak ≈ 3.78 × 10⁻³ per gate), leakage dominates quantum-error-correction logical error — reducing leakage 10× improves the [[9,1,3]] logical error rate 16×, while reducing Pauli error 10× has no measurable effect; leakage-reduction units are cost-effective only below p_pauli ≈ 5 × 10⁻³; (iv) bipartite-coloured scheduling dominates serialization for crosstalk mitigation, achieving equal fidelity at 2/3 the wall-clock time and remaining ζ-insensitive where naive parallel scheduling saturates; (v) a Kalman-filter-based predictive recalibration strategy is the cheapest safe option for drift management at 0.02 MHz/h, using 6 recalibration cycles per 30 days with zero time below the P1 = 0.99 threshold, versus 9 cycles for the cheapest safe fixed-interval strategy — a 33% reduction in calibration overhead. Block E2 (density-matrix QEC round) reports a 2.3× quantitative divergence from Block P2.3-A, attributed to E2's inclusion of the CNOT's intrinsic η-leakage channel; E2's sensitivity sweeps nevertheless confirm P2.3-A's qualitative verdict that leakage dominates QEC over Pauli noise. All results are reproducible from eight block artifacts.

---

## 1. Introduction

The OpenQHAL repository implements a portable quantum pulse compiler with a frozen C ABI, DRAG/Gaussian/sech pulse generation, a parallel-packing scheduler, and backends for IBM Quantum, QICK, Zurich, and MockAWG. Its existing statevector simulator validates logical circuit correctness. It does not model what a compiled pulse does on an imperfect qubit.

A transmon is weakly anharmonic (α ≈ −330 MHz for typical devices), meaning the |0⟩→|1⟩ transition is only ~15% below the |1⟩→|2⟩ transition in energy. Pulse shapes that optimally rotate |0⟩↔|1⟩ inevitably excite some |2⟩ population — a failure mode invisible to a statevector simulator but dominant in practice. This "leakage" is not a small effect: at achievable gate fidelities, it dominates the error budget for quantum error correction.

The audit recommended eight extensions in this direction. We implement the five priority experiments and one extension, using a Lindblad master-equation digital twin of a three-level transmon. The work proceeds in seven blocks:

- **Block A** — Pulse-level physics simulator (audit §2.A)
- **Block B** — Adaptive calibration (audit §2.B)
- **Block C** — Noise-aware compiler (audit §2.C)
- **Block P2** — Leakage-aware QEC (audit §4.P2)
- **Block P4** — Crosstalk-aware scheduling (audit §4.P4)
- **Block P5** — Hardware drift prediction (audit §4.P5)
- **Block G** — Automatic pulse discovery (audit §2.G)

Together they cover audit §4 priorities P1–P5 completely.

---

## 2. Methods

### 2.1 Physical digital twin (Block A)

We model a three-level transmon under the Lindblad master equation

$$\frac{d\rho}{dt} = -i[H(t), \rho] + \sum_k \left( L_k \rho L_k^\dagger - \tfrac{1}{2}\{L_k^\dagger L_k, \rho\} \right)$$

with Hamiltonian

$$H(t)/\hbar = \alpha \hat n(\hat n - 1)/2 + \Omega_I(t)\,\hat X + \Omega_Q(t)\,\hat Y + \delta\,\hat n$$

where $\hat n = \hat a^\dagger \hat a$ and $\hat X = \hat a + \hat a^\dagger$, $\hat Y = i(\hat a^\dagger - \hat a)$, in the rotating frame at the qubit frequency. Collapse operators are $L_1 = \sqrt{\Gamma_1}\hat a$ ($T_1$) and $L_\phi = \sqrt{\Gamma_\phi}\hat n$ (pure dephasing).

Pulse families include Gaussian, Hann, sech, and DRAG:

$$\Omega_{\text{DRAG}}(t) = A\, W(t)\left[1 + i\beta \frac{\dot W(t)}{\alpha W(t)}\right]$$

with $W(t)$ a Gaussian of width $\sigma$ and duration $T$. Time integration is fourth-order Runge-Kutta with step 5 ps.

### 2.2 Calibration protocol (Block B)

Three experiments establish the practical protocol:

- **Ramsey fringe frequency** determines $\Delta$ to 0.005 MHz (CRLB-limited) at $N=4000$ shots, provided the estimator includes quadrature phase reference and FFT-based initialization. The φ=0 amplitude saddle is a documented failure mode.
- **Ramsey contrast** is *not* a β observable — contrast is flat in β within shot noise at all probed durations.
- **Joint $(\Delta, \beta)$ from population** is ill-posed — the two parameters produce nearly identical changes in P1 and P_leak.

### 2.3 Noise-aware compiler (Block C)

`PulseSelector` exposes the Block A physical map as a compiler-side cost oracle:

```python
selector = PulseSelector.from_latest()
choice = selector.best_pulse(T=8.0)
fastest = selector.fastest_meeting(P1_target=0.999)
```

The scheduler rule: optimal $T$ under a wall-clock budget is the largest $T$ such that $T \cdot \lceil N/W \rceil \le \text{budget}$. ASAP scheduling (pick the minimum $T$) produces operationally dead circuits at realistic depths.

2.4 Leakage in QEC (Block P2)

Two models bracket the physics:

· Spectator (η = 0): leaked control does nothing to its target.
· Propagating (η = 1): leaked control swaps target like |1⟩.

Physical CR CNOTs lie near $\eta \approx (\Omega_{\text{cr}}\sqrt{2}/\alpha)^2 \approx 0.004$. At this value, per-CNOT value corruption is negligible; the dominant QEC failure is ancilla syndrome misread, where a leaked ancilla has 50% probability of being misread.

We model the [[9,1,3]] CSS code with 4 X-stabilizers and 4 Z-stabilizers of weight 4 each, 32 CNOTs per round, lookup-table decoder, and leakage reduction units modelled as a 95%-efficient detection-and-discard channel.

2.5 Crosstalk scheduling (Block P4)

Effective per-gate P1 is $P_1(T) \cdot \exp(-\zeta \cdot n_{\text{adjacent}})$. Three schedule types compared: serial (no parallel), naive parallel (all co-scheduled), and crosstalk-aware (bipartite-coloured).

2.6 Drift prediction (Block P5)

Kalman filter tracks $[\Delta, \dot\Delta]$ from Ramsey measurements every 12 h. Recalibrate when predicted P1 in next 12 h falls below 0.99. Compared to fixed-interval strategies at 24 h, 72 h, 168 h.

2.7 Pulse discovery (Block G)

Fourier-modulated Gaussian:

\Omega_I(t) = A\, W(t) \left[1 + \sum_{k=1}^{3} c_k^{(I)} \cos(2\pi kt/T)\right]


\Omega_Q(t) = A\, W(t) \sum_{k=1}^{3} c_k^{(Q)} \sin(2\pi kt/T)

with $A$ chosen to preserve $\int \Omega_I \, dt = \pi$. Coefficients optimized by Nelder-Mead against mean P1 over a 9-point calibration uncertainty cloud (A_scale × δ_unc).

---

3. Results

3.1 Waveform engineering beats parameter tuning

Fourier (6 parameters) outperforms DRAG (1 parameter) at the tested operating point (T = 6 ns, δ_calib = +21.39 MHz):

Strategy Cloud mean P1 Cloud worst P1 LOO CV P1
DRAG β = 0.80 0.992770 0.988651 —
Fourier nominal 0.997675 0.995505 —
Fourier robust 0.997690 0.995682 0.997380

In-sample gain over DRAG: +0.49 points. LOO CV gain: +0.46 points. Generalization gap: 0.03 points.

Crucially, nominal-optimized Fourier and robust-optimized Fourier converge to essentially the same waveform (coefficient difference < 0.02) and achieve cloud-mean P1 to within 0.001 points. Robust optimization is not the mechanism — the Fourier family's intrinsic expressiveness carries robustness for free.

3.2 Joint (Δ, β) calibration from population is ill-posed

The $\Delta$-$\beta$ posterior correlation across three independent experiments:

Observable corr(Δ, β) active corr(Δ, β) fixed
P1 (Block B3) 0.936 0.999
P_leak (Block B4) 0.993 0.993

No active-learning strategy can break this degeneracy. The practical protocol decouples via Ramsey:

Measurement Parameter Precision
Ramsey frequency Δ 0.005 MHz (CRLB)
Ramsey contrast β not measurable (flat, spread 0.018)
P1 at calibrated δ β interior optimum, curvature −0.62

The π/2 AC-Stark offset must be calibrated before Ramsey; at δ_prog = 0, the π/2 pulse contrast drops to 0.03 and the Ramsey protocol fails completely.

3.3 Leakage dominates QEC logical error

At A6's leakage rate ($p_{\text{leak}} = 3.78\times 10^{-3}$ per gate) and typical Pauli rate ($p_{\text{pauli}} = 10^{-3}$):

Lever Baseline logical error After Improvement
Reduce p_pauli 10× 0.0290 0.0295 −0.0005 (within shot noise)
Reduce p_leak 10× 0.0290 0.0018 +0.0272
Enable LRU (p_detect = 0.95) 0.0290 0.0005 +0.0285

LRU effectiveness collapses at high Pauli noise: 32× reduction at $p_{\text{pauli}} \le 10^{-3}$, only 1.26× at $p_{\text{pauli}} = 3\times 10^{-2}$. LRU investment is cost-effective only below $p_{\text{pauli}} \approx 5\times 10^{-3}$.

3.4 Bipartite scheduling dominates serialization

At T = 16 ns, moderate crosstalk (ζ = 0.002):

Schedule Wall time Cum P1
Serial 96 ns 0.999982
Naive parallel 32 ns 0.984110
Crosstalk-aware 64 ns 0.999982

Crosstalk-aware matches serial fidelity at 2/3 the wall-clock. At stress ζ = 0.010, parallel floors at 0.923 while crosstalk-aware stays at 0.99998.

3.5 Predictive Kalman is cheapest safe drift strategy

At 0.02 MHz/h drift rate:

Strategy Recal cycles Mean P1 % time below thresh Safe?
Fixed 24h 29 0.9949 0.00% YES
Fixed 72h 9 0.9943 0.00% YES
Fixed 168h 4 0.9915 30.56% NO
Predictive 6 0.9935 0.00% YES

Predictive is the cheapest safe strategy: 33% fewer recalibration cycles than fixed_72h with zero time below threshold.

---

4. Discussion

Five implications for the OpenQHAL roadmap:

(i) Invest in waveform families, not robust optimization. Block G shows that robustness emerges from family expressiveness. The compiler team should add Fourier as a fourth pulse family (alongside Gaussian, Hann, Sech, DRAG) and select at compile time. Robust-optimization infrastructure is unnecessary overhead.

(ii) The compiler must schedule for physics, not gate count. ASAP scheduling produces operationally dead circuits at N ≥ 1000 (cumulative P1 = 6.7 × 10⁻¹⁶). The scheduler's T* rule is mechanical: largest T fitting the budget.

(iii) Calibration is per-parameter, not joint. Frequency and DRAG coefficient require different observables. Ramsey frequency (Δ) and P1 at calibrated detuning (β) are the correct protocols. Joint population inference is information-theoretically defeated.

(iv) Leakage-aware QEC is a real priority. At achievable transmon leakage rates, leakage — not Pauli error — is the binding constraint on logical error rate. LRU hardware investment is justified below p_pauli ≈ 5 × 10⁻³.

(v) Drift prediction is a safety problem, not a mean-fidelity problem. Mean P1 is misleading: fixed_168h has mean P1 > 0.99 while being below threshold 30% of the time. The correct KPI is time-below-threshold; on this metric, predictive Kalman saves 33% of calibration overhead.

---

5. Conclusion

We have built a simulation-backed physical control layer for OpenQHAL covering all five §4 priority experiments from the original audit. The layer produces five citable results, each with a numeric claim and a reproducible artifact:

1. Fourier family beats DRAG by 0.49 points robustly (LOO CV gap 0.03 pts), without requiring robust optimization.
2. Joint (Δ, β) population calibration is ill-posed; Ramsey + P1 is the practical protocol.
3. Leakage dominates QEC at achievable transmon rates; LRU effective below p_pauli ≈ 5 × 10⁻³.
4. Bipartite scheduling dominates serialization by 33% wall-clock; ζ-insensitive.
5. Predictive Kalman is cheapest safe drift strategy (6 vs 9 recal cycles per 30 days).

The PulseSelector library provides the compiler's physical cost oracle, enabling a closed loop: simulate → compile → execute → measure → improve.

---

Data Availability

All results are reproducible from eight block artifacts under experiments/:

· experiments/pulse_physics/results/block_a_summary.json
· experiments/calibration/results/block_b_summary.json
· experiments/leakage_qec/results/block_p2_summary.json
· experiments/block_c2_p4_p5_summary.json
· experiments/pulse_discovery/results/block_g_summary.json
· experiments/leakage_qec/results/e2_dm_qec_*.json
· experiments/calibration/results/block_b_summary.json
· PROJECT_SUMMARY.json (master index)

The master index maps audit §4 priorities to block summaries and records the remaining open items (hardware bring-up, infrastructure blocks H/I/J).

---

Reproducibility

Each block artifact includes:

· Full configuration (all parameters)
· Optimizer convergence status and coefficient values
· Numerical diagnostics (trace, hermiticity, eigenvalues)
· Timestamp and SHA256 hash
· Cross-references to source artifacts

The simulation code is in python/qhal/physics/ (PulseSelector) and experiments/ (all block scripts). Python 3.11+ with NumPy ≥ 1.22 and SciPy ≥ 1.8 suffices for all blocks.
