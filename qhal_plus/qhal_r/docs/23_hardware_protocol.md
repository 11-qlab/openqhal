# Hardware validation protocol

What the simulation predicts, what a laboratory measurement would have to
achieve to test it, and what would falsify it.

This is a specification, not a result. Nothing in this project has been measured
on hardware; every number below is simulated. The purpose of this document is to
say exactly what to measure if a device is available, and how to tell whether
the model is right.

## What is being tested

Three claims, in increasing order of strength:

1. **The exchange interaction cannot produce a CX** (Makhlin invariant). Not a
   hardware test - it is a statement about a gate class, and a hardware run
   cannot change it.
2. **Cross-resonance compiles to a CX with local rotations**, at a predicted
   error. This is a prediction about a real device.
3. **The calibration chain recovers the operating point** from measurements of
   J and alpha, without knowing them in advance.

## The measurements and their required precision

The simulation says what precision each measurement must have. These are the
acceptance criteria for the measurement apparatus, not for the device.

| quantity | method | requirement | where it comes from |
|---|---|---|---|
| J | swap oscillation: `|01>` -> `|10>`, half-transfer at `J T = pi/4` | `sigma_J/J` below 1e-3 | the estimator is exact in simulation |
| alpha | complex `|11>` amplitude after a swap, inverted through the exact model | `sigma_A` about 1e-3 | v3.87.0 |
| alpha, systematic | the same, with a fixed offset on the complex amplitude | bias below 1e-2 | v3.93.0: a 1e-2 amplitude offset shifts alpha by 0.6% |
| shots | binomial: `sigma_A^2 = [(1-p)/4 + p]/N` | about 9.8e5 per device for sigma_A = 1e-3 - **a model-dependent estimate, not a hardware requirement** | v3.92.0 |
| phase accuracy | the complex amplitude's argument | 0.02 rad | v3.83.0, measured against the phase-based estimator |

The bias row is the one that matters: a systematic offset does not shrink with
shots, so it cannot be averaged away.

The shot count is dominated by the phase term (about 12x the population term at
p = 0.973). Improving population statistics buys almost nothing.

**The shot number is a model-dependent estimate.** It assumes the binomial
statistics of a single readout with contrast p = 0.973 and no other error. A
real apparatus adds: readout contrast and assignment error, SPAM errors,
correlated noise, drift during acquisition, and the calibration of the
measurement system itself. It also assumes the complex-amplitude estimator stays
unbiased under the physical measurement process. Treat 9.8e5 as the order of
magnitude a pilot should confirm, not an acquisition specification.

## What the calibration predicts

At the reference device (alpha = 330 MHz, J = 20 MHz), at the operating point
`cx_calibrate` derives:

| quantity | value |
|---|---|
| coherent operational infidelity | 1.45e-02 (leakage 1.31e-02) |
| at T1 = 2000 ns | 2.94e-02, conditional 0.9841 |
| timing tolerance | 1% error costs 3.3x, 2% costs 14x |
| amplitude tolerance | 5% on drive or pulse amplitude still leaves 2.5e-02 |

Across a device spread of alpha 200-350 MHz and J 5-20 MHz (five ensembles of
30 devices, paired):

| pipeline | median gate error | se |
|---|---|---|
| no calibration | 1.94e-01 | 1.84e-02 |
| calibration from measured parameters | 4.62e-02 | 3.37e-03 |
| true-parameter baseline (true parameters) | 3.57e-02 | 3.27e-03 |

## The measurement sequence

1. **Swap oscillation.** Prepare `|01>`, evolve under the exchange for a range
   of T, measure `P(|10>)`. The first half-transfer is at `J T = pi/4`. Fit J.
2. **Complex `|11>` amplitude.** Prepare `|11>`, evolve for the swap time, do
   state tomography of the `|11>` amplitude (amplitude and phase). Invert the
   exact model `A(T) = exp(-i alpha T/2)[cos(Omega T/2) + i (alpha/Omega)
   sin(Omega T/2)]`, `Omega = sqrt(alpha^2 + 16 J^2)`, for alpha.
3. **Calibrate.** Feed the measured (J, alpha) into `cx_calibrate`. It returns
   the drive strength, duration and pulse amplitude.
4. **Evaluate.** Run the gate and measure the operational infidelity. Report the
   fresh measurement, not the best of any selection set (v4.3.0: the difference
   is the selection bias, 0.2% at 1% noise).

Step 2 is the hard one: it needs a complex amplitude, not just a population.

## Acquisition schedule

The four steps must be interleaved so that drift shows up as a disagreement
rather than as a calibration.

1. **Bracket the run.** Measure the swap oscillation (step 1) and the complex
   `|11>` amplitude (step 2) before and after the calibration and the gate
   evaluation. If the two estimates of J or alpha disagree by more than their
   stated sigma, the device drifted during the run - stop and recalibrate.
2. **Interleave the repeats.** Do not take all the shots of step 2 in one block.
   Alternate short blocks of step 2 with step 1 and with the gate evaluation, so
   a drift in one shows up as a trend in the other.
3. **Randomise the order** of the candidate evaluations in step 4 - a fixed order
   confounds the candidate index with drift.
4. **Log the time of every block.** Without a timestamp the drift cannot be
   separated from the noise.

## Independent measurement calibration

The measurement system must be characterised separately from J and alpha, or an
error in the readout is indistinguishable from a physical error:

- **Assignment matrix.** Prepare `|0>` and `|1>`, measure, and record the
  confusion matrix. Report the assignment error separately.
- **Amplitude and phase reference.** The complex-amplitude estimator needs a
  phase reference. Measure it with a pulse of known area (a pi/2 pulse on a
  known-detuned transition) and check it is stable across the run.
- **A null test.** Run the whole sequence with the drive off and check the
  estimator returns J = 0 and alpha = 0 to within its sigma. This is the
  calibration's own control.

## Stop/go criteria

The protocol reports a calibration only if:

| criterion | threshold |
|---|---|
| the J estimate is within the swap-oscillation fit error | `sigma_J/J < 1e-3` |
| the alpha estimate's scatter over repeats is within the predicted sigma | `sigma_A` consistent with `exact_alpha_uncertainty` at the achieved sigma_A |
| the systematic offset is small | amplitude bias `< 1e-2` (0.6% alpha shift) |
| the pre/post brackets agree | no drift larger than the stated sigma |
| the null test passes | drive off gives J and alpha consistent with zero |
| the calibration point is not a local minimum | the local candidate search does not improve the predicted point by more than the noise |

If any criterion fails, the run must be reported as a failed calibration, not
as a calibration with a large error bar. A number that fails its own control is
not a measurement.

## After a recalibration or a control-system restart

Re-measure, in this order: the assignment matrix, the phase reference, J, then
alpha. A control-system restart can change the pulse amplitude calibration and
the phase reference without changing the device; a device recalibration can
change J and alpha without changing the readout. The two are separable by
repeating the readout calibration first.

## What the simulation assumes that a device would break

These are the places the model is known to be optimistic, each with the
observation that would show it:

| assumption | what breaks it | the signature you would see |
|---|---|---|
| no Hamiltonian mismatch | the real Hamiltonian differs from the two-level + anharmonicity model | measured evolution differs systematically from the predicted dynamics (the swap curve or the Rabi rate) |
| the measurement model is unbiased | amplitude or phase readout has an offset | independently calibrated amplitude and phase disagree with the assumed measurement model |
| decoherence is the modelled T1/T2 | the noise is not Markovian, or T1/T2 are not the whole story | the measured gate error differs from the predicted T1/T2-dependent error |
| leakage stays in the three-level model | the transmon has more levels, or the drive couples them | measured population outside the computational subspace disagrees with simulation |
| the pulse is what was asked for | the delivered pulse differs from the envelope | the Rabi rate or the pulse area is off |
| the parameters do not drift | the device drifts between estimation and execution | the calibration parameters change between step 2 and step 4 |

Also assumed, without a single clean signature: no crosstalk (the qubits couple
only through the exchange term), no spectator excitation (other qubits are not
modelled), and Gaussian amplitude noise (real noise has drift and systematics).

## What would falsify the model

- A measured J from the swap oscillation that disagrees with spectroscopy.
- An alpha estimate whose scatter across repeated measurements exceeds the
  predicted `sigma_alpha` from `exact_alpha_uncertainty` at the achieved sigma_A.
- A calibrated gate whose error is far above the prediction at the measured T1.
- A timing tolerance much wider or narrower than the predicted 3.3x at 1%.

## What this protocol cannot do

It cannot be run from this repository. There is no hardware measurement here,
and the framework's hardware adapter (`docs/15_hardware.md`) submits circuits to
a QPU but has never been exercised against one. The numbers above are the
targets a run would be compared against, not results.
