# Status: what is established, what was corrected, what is open

This is the document to read first. The other files record how each result was
reached; this one states where things stand now. Every number here is tied to
the kind of evidence behind it, because this project has repeatedly found that
the *kind* of evidence is what decides whether a claim survives.

## How to verify

```
./verify.sh              fast: 41 checks, about 2 minutes
./verify.sh --physics    adds the physics sweeps, about 4.5 minutes
```

Both build from source and run every suite. The `--physics` group is the
expensive one; nothing is skipped in the fast group except the sweeps.

## Established, with the evidence type

**The exchange interaction cannot produce a CX.** Makhlin invariants are
unchanged by local operations, so a gate whose `G2` differs from CX's `0` cannot
be turned into CX by any sequence of local gates. The ideal iSWAP has `G2 = -1`;
the simulated exchange gate has `|G2| = 0.98` at J = 0.02 and `0.70` at
J = 0.126, both far from CX's zero.
*Evidence: an invariant, checked against known values for iSWAP and CX.*

**Cross-resonance is in the CX class and can be compiled to it.** Raw process
fidelity 0.21 at the current operating point, 0.985 after local rotations.
*Evidence: a measured compilation, with the raw figure kept to show the rotations
are doing the work.*

**The gate's error budget at alpha = 330 MHz, J = 20 MHz.** At the current
operating point the coherent gate has operational infidelity 1.45e-02 of which
leakage is 1.31e-02. The rotation error is dominated by the ZZ phase (about half,
removable by a local rotation) and the third-level distortion, which scales as
`(J/|alpha|)^2` with a prefactor near 2.4.
*Evidence: a scaling law verified across a 3x range in J and 2x in alpha.*

**Timing behaviour.** The optimum gate time is earlier than the swap time;
decoherence moves it further, and the shift grows from 0.2 ns at T1 = 5 us to
4.5 ns at T1 = 250 ns. *Evidence: a continuous vertex, converged in the
integration step, with the two derivative contributions shown to cancel.*

**The compiled CX is viable with per-device calibration.** A single fixed
operating point does not transfer: across alpha 200-350 MHz and J 5-20 MHz the
worst case is 53%. Calibrating per device - deriving drive strength, duration
and pulse amplitude from the measured parameters - changes that completely:

| strategy | mean over 20 devices | worst case |
|---|---|---|
| one fixed point | 1.92e-01 | 5.33e-01 |
| per-device calibration | **3.35e-02** | **8.30e-02** |

*Evidence: 20-device ensemble, `cx_calibrate` per device, local frames
recompiled per device.*

## The calibration chain

Everything below is measured, not asserted. Each item names the
evidence behind it.

**Decoherence does not move the optimum.** `cx_calibrate` optimises the coherent
error and that is still the best point at T1 = 2000, 500 and 200 ns: the
coherent structure is so sharp in T (a 2 ns shift takes the error from 3e-2 to
0.1-0.2) that decoherence cannot compete. No decohered objective is needed.

**The blind calibration benchmark.** One shot budget (sigma_A = 1e-3 = 9.8e5
shots), every pipeline blind to the true parameters. The numbers below are
**means over five 30-device ensembles**, with the standard error of the mean:

| pipeline | median gate error | se |
|---|---|---|
| nominal (no calibration) | 1.94e-01 | 1.84e-02 |
| this pipeline | 4.62e-02 | 3.37e-03 |
| true-parameter baseline | 3.57e-02 | 3.27e-03 |

**The true-parameter baseline** (called the "oracle" in earlier releases) is
`cx_calibrate` run with the true parameters - a coarse grid search plus local
refinement. It is not a global optimum and not a ceiling: at 65 evaluations the
hybrid beats it (below). The name says what it is.

A single ensemble gives 2.41e-01 / 5.43e-02 / 4.15e-02 - the spread between
ensembles is 16-21% on the median, so one draw is not the number to quote.
nominal - mine is 7.9 sigma; mine - true-parameter baseline is 3.8 sigma when
paired per ensemble (2.2 sigma unpaired).

Two baselines were measured on one ensemble only: a gate-time sweep gives
2.24e-01 and measuring J alone 3.03e-01. Measuring J alone is worse than not
calibrating: half a calibration is worse than none.

**Adaptive stopping is a trade.** With a target, the hybrid stops after the
first evaluation when the prediction meets it: at target 0.05 the mean cost is
5.8 evaluations instead of 13, but the median rises 3.40e-02 to 4.54e-02 and the
worst 1.30e-01 to 1.45e-01. Worth it only when an evaluation is expensive.

**Reproducibility is structural.** `generate_device_ensemble(seed, count)` keys
each parameter by (seed, device, parameter), so draw order cannot change the
population; `ensemble_fingerprint()` records which devices a result used.

**Confidence intervals.** Across five ensembles the calibration gain is
7.9 sigma (nominal 1.94e-01 against mine 4.62e-02); the gap to the true-parameter baseline is
3.8 sigma when paired per ensemble (2.2 sigma unpaired). A single ensemble has a
16% spread on the median, so one draw resolves nothing smaller.

**The model is worth ~300 evaluations.** Equal-budget sweep, held-out devices:
the hybrid wins at every budget (7.9x at budget 1, 2.5x at 50). The prediction
alone (budget 1, median 4.54e-02) is matched by direct search only at about 300
evaluations (5.45e-02). The correction adds a factor of 1.6 at the median; the
prediction is worth a factor of 8.

**The hybrid's advantage is the initialization, not the extra evaluations.**
Same 13 evaluations and the same candidate set on both arms, only the starting
point differs: the hybrid is better by 7.50e-03 at the median (-3.4 sigma,
5/5 ensembles). So the gain is the operating point derived from the measured
parameters, not the evaluation count.

**The crossover is reproducible and the baseline is not converged.** Six
budgets, paired: the gap falls monotonically from +2.9 sigma at 13 evaluations
to -2.1 sigma at 65, crossing zero near 30. And 200 random starts beat
`cx_calibrate` with the true parameters by 5.24e-03 (2.7 sigma) - the baseline
is a grid-search local point, not an optimum.

**The gap to the true-parameter baseline is measurement-limited.** Budget scaling, five ensembles
paired: the gap is +2.9 sigma at 13 evaluations, +1.0 sigma at 26 and -2.1 sigma
at 65 - the hybrid becomes *better* than the true-parameter baseline. The true-parameter baseline is `cx_calibrate`
with true parameters (a grid search), not a ceiling; a direct search can beat it.

**The candidate-set width does not matter.** The prediction error of the
operating point has sd 14.95 ns in T and 0.109 in Omega across 150 devices, while
the candidate set is +-4 ns and +-0.03 - an order of magnitude narrower. Widening
it looked like a 29% worst-case gain on one ensemble, then 2.8 sigma at 20 paired
ensembles - but the wide set was 18 offsets against 12, so it had six extra
evaluations. At equal budget (18 offsets each, five ensembles paired) there is no
effect: median -1.2 sigma, worst +0.7 sigma. The current candidate set stays.

**The device ensembles are exported.** `corpus_calib/device_ensembles.json`: 25
ensembles of 30 devices with fingerprints, checked against the generator by
`test_device_ensemble_file_matches_generator`.

**The hybrid effect certifies at 20 ensembles.** Model-based prediction plus a
12-point local measurement-based set (13 evaluations). Paired per ensemble:
median difference 6.25e-03 (6.2 sigma, positive in 19/20), worst-case difference
8.52e-02 (6.6 sigma, 19/20). At five ensembles it was 1.0-1.4 sigma - a power
problem, not a refutation. Verification alone changes nothing; the gain is in the
candidate set. Direct search needs 300 evaluations for a worse median.

**Report the fresh measurement.** After the hybrid selects its point, one
independent evaluation of it tracks the true error (6.65e-02 against 6.64e-02 at
1% noise), while the best-of-13 number is optimistic by the selection bias.

**Selection bias is small.** With a noisy gate measurement the reported
best-of-13 is optimistic by 0.2% at 1% noise and 3.3% at 10%; the point actually
chosen still has the clean error up to 5% noise. A real report should quote a
fresh measurement, and the difference is that bias.

**The tail has three causes.** Of nine tail devices: 5 intrinsic (the true-parameter baseline is
also bad), 3 measurement (alpha error 2-6%), 1 conditioning (alpha error 0.25%
but the calibration flips to a worse local minimum).

**The direct-search baseline.** Random search on the gate error itself reaches
the same median (5.72e-02) at about 300 evaluations and beats this pipeline in
the tail (p90 1.02e-01 against 2.12e-01). The pipeline is ahead at the median
(5.43e-02) and the threshold (0.50 against 0.43) for 2 measurements instead of
~300. The tail is the pipeline's weak point, because the noise tolerance is
device-dependent.

**The calibrated CX with decoherence.** At the reference device the calibrated
operating point gives 2.94e-02 at T1 = 2000 ns (conditional 0.9841), matching
the hand-tuned 2.98e-02. Across all 20 devices the median is 7.48e-02, p90
1.16e-01, worst 1.73e-01 - the device spread dominates, as it did coherently.
(These are 2.6% better than the 3.02e-02 of v3.95.0 because the v3.98.0 grid
refinement moved the calibrated point slightly, from pulse amplitude 0.182 to
0.185.)

**The CX needs calibration, not a fixed recipe.** `cx_calibrate` takes the
measured `alpha` and `J` and derives the operating point; across a realistic
device spread that gives a worst case of 8.3e-02 rather than 53%. The
calibration is a coarse grid plus local refinement - a derivative-free optimiser
does **not** help (Nelder-Mead alone gives 5.4e-02 against the grid's 3.4e-02),
because on a rough surface it converges to the nearest local minimum.

**Both device parameters are measured to machine precision.**
`estimate_coupling` recovers `J` from the swap oscillation, and
`estimate_anharmonicity_exact` recovers `alpha` by matching the complex `|11>`
amplitude to the exact exchange model. The earlier perturbative inversion
(alpha = 4 J^2 T / phase) is kept for comparison but is superseded: its error is
oscillatory, 0.5% to 14% depending on where you sit.

**The blind calibration reaches the true-parameter baseline.** Estimating both parameters,
calibrating from the estimates, and running on the true device gives a median
gate error of 2.24e-02 against 2.31e-02 with perfect knowledge. An earlier
factor-of-three loss was a property of the perturbative estimator, not of
calibration.

**The noise tolerance is device-dependent.** At J = 0.1257, alpha = -2.0735 a
sigma_A of 1e-3 leaves the gate at the true-parameter baseline; across 20 devices the median
paired difference (calibrated minus true-parameter baseline) is 1.2e-3 at 1e-3 but p90 is
5.2e-2. The reason is that |dA/dalpha| spans 117x across the ensemble
(5.0e-3 to 5.8e-1), so no single tolerance number is a measurement
specification - the right form is `exact_alpha_uncertainty` evaluated per
device.

**Noise shape, anisotropy, bias, repeatability.** Gaussian and bounded noise of
equal variance are indistinguishable; the sensitivity is isotropic (amplitude-
only and phase-only equal, complex sqrt(2) larger); a 1e-2 amplitude offset
shifts alpha by 0.6%; per-seed medians vary by 1.4x across eight seeds.

**Shot count.** With a binomial model (population variance p(1-p)/N, phase
variance 1/N), sigma_A^2 = [(1-p)/4 + p]/N, checked to 1% against Monte Carlo.
The phase term dominates by ~12x at p = 0.973, so the shot count is set by the
phase. For sigma_A = 1e-3: **N = 9.8e5 shots**. The 1/sqrt(N) law covers
independent noise only - a systematic offset does not shrink with N.

**Measurement noise is bounded, not modelled.**
`exact_alpha_uncertainty` gives sigma_alpha/|alpha| = sigma_A/(|dA/dalpha||alpha|),
verified to 0.984 against Monte Carlo at N = 5000. (The perturbative estimator's
formula, sigma_alpha/|alpha| = sqrt((sigma_J/J)^2 + (sigma_phase/phase)^2), is a
different quantity and is not interchangeable.) A systematic offset is the more
dangerous failure: 0.02 rad shifts alpha as much as the model error does, with
no visible noise. All of this is a simulated measurement with imposed Gaussian
noise, not a real one.

**Timing tolerance is sub-percent, and it is the only sharp control.** At the
calibrated point a 1% timing error costs 3.3x the base error and 2% costs 14x,
while 5% on either the drive amplitude or the pulse amplitude still leaves the
gate at 2.5e-02 and 1.9e-02. The timing error is not monotone (2% gives
1.98e-01, 5% gives 1.57e-01).

## Corrected, and why each correction mattered

Each of these was a claim that looked right and was not. They are kept because
the pattern is the useful part.

| claim | what was wrong | how it was caught |
|---|---|---|
| leakage dominates the timing trade-off | it is rotation error | derivative split |
| the two terms trade off | rotation dominates outright, 10-100x | error decomposition |
| the ZZ phase drives the optimum | it is half the error but survives its correction | correction test |
| CR gate `G1 = 0.2412` | used `kAlpha` not `kAnharmonicity`, a 2*pi error | two code paths disagreed |
| the legacy model is leakier | same J/alpha ratio, so identical leakage; it is *slower* | device comparison |
| 1 ns timing shift | only true for T1 >= 1 us; 4.5 ns at 250 ns | wider T1 sweep |
| "a noisier gate is more forgiving" | an artefact of a relative window definition | fixed absolute target |
| the pulse-level composition was broken | a `kron` double-wrap made 27x27 matrices | isolation ladder |

## Open

**No measurement on real hardware.** `docs/23_hardware_protocol.md` says what a
lab would have to measure and to what precision, what would falsify the model,
how to schedule the acquisition, how to calibrate the measurement system
independently, and the stop/go criteria. The 9.8e5-shot figure is a
model-dependent estimate, not an acquisition specification.

**The hardware pilot is preregistered.** `docs/24_pilot_preregistration.md` fixes
the configuration, the predictions and the decision rules before any data:
what discrepancy means recalibrate, what means model revision, what means the
model survives. `corpus_calib/pilot_record_template.json` is the run record.

**The simulation baseline is frozen.** `corpus_calib/frozen_baseline.json`: the
version, the 25 ensemble fingerprints and the headline numbers. Any physics
change should be evaluated against it; `test_frozen_baseline_matches_code`
checks the fingerprints still match the generator. Every device parameter is
nominal and every measurement above is simulated with imposed noise.
The analysis now says what a real measurement must achieve - sigma_A
about 1e-3, systematic bias below 1e-2, phase accurate to 0.02 rad,
about 1e6 shots - but not whether a lab achieves it.

**The status document is now guarded.** `test_status_doc_matches_code`
re-measures the headline numbers and requires them to appear in this file as
written. It would have caught all three past cases of a stale STATUS.md.

**The library units are rad/ns, labelled GHz.** Documented in
`docs/22_units.md`; the labels were corrected, the physics was
deliberately left unchanged.

## The rule this project keeps relearning

A number measured at one point is a data point. A relationship tested across a
range is a result.

Every claim that survived was tested across a range of a parameter. Every claim
that failed was measured at a single operating point - including four separate
attempts to explain the same timing optimum.

A corollary, learned the same way: a failure should name itself. Three defects
here produced messages consistent with a more alarming cause than the truth, and
each cost a debugging session. `NotConverged`, a negative window width, and a
`NaN` sentinel all exist because of that.
