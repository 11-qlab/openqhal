# Hardware pilot: preregistration

What is fixed before the pilot runs, what the model predicts, and what
discrepancy means what. Written before any data exists, so that a result cannot
be reinterpreted after the fact.

Companion to `docs/23_hardware_protocol.md` (what to measure and to what
precision). This document is the decision rules.

## The frozen configuration

Everything below is fixed before the first shot. A change is a new pilot.

- **Device.** One transmon pair. Record the chip name, the qubit indices, and
  the date.
- **Parameters to measure first:** J and alpha by the protocol's steps 1 and 2.
- **Pulse.** The compiled cross-resonance pulse from `cx_calibrate` at the
  measured (J, alpha): drive strength, duration, pulse amplitude.
- **Calibration.** The assignment matrix, the phase reference, and the null
  test (drive off gives J = 0, alpha = 0).
- **Readout.** The assignment error, the readout contrast, and the state
  preparation fidelity.
- **The comparison baseline.** The numbers in
  `corpus_calib/frozen_baseline.json` (v4.23.0). They are not re-derived after
  the pilot.

## Preregistered predictions

Each is a number the model commits to before the data:

| prediction | value | source |
|---|---|---|
| coherent operational infidelity at the reference device | 1.45e-02 | STATUS.md |
| leakage component | 1.31e-02 | STATUS.md |
| operational infidelity at T1 = 2000 ns | 2.94e-02 | STATUS.md |
| conditional fidelity at T1 = 2000 ns | 0.9841 | STATUS.md |
| the swap half-transfer | `J T = pi/4` | the model |
| a 1% error in T costs | 3.3x | v3.94.0 |
| a 2% error in T costs | 14x | v3.94.0 |
| a 5% error in the drive amplitude costs | 2.5e-02 | v3.94.0 |
| shots for sigma_A = 1e-3 | about 9.8e5 (a model-dependent estimate) | v3.92.0 |

The last row is an estimate, not a specification - see the protocol.

## Decision rules

Fixed in advance. A discrepancy is classified by its size relative to the
stated sigma, not by its direction.

| observation | conclusion |
|---|---|
| the measured J from the swap oscillation disagrees with spectroscopy beyond its error | the Hamiltonian model is wrong - **model revision** |
| the alpha estimate's scatter over repeats exceeds `exact_alpha_uncertainty` at the achieved sigma_A | the measurement model is wrong - **model revision** |
| the pre/post brackets disagree beyond the stated sigma | the device drifted - **recalibrate, do not report the run** |
| the null test fails | the measurement chain is not calibrated - **recalibrate** |
| the calibrated gate error is far above the prediction at the measured T1 | the model is optimistic - **model revision** |
| the measured gate error is consistent with the prediction within its interval | the model survives this test |
| the timing tolerance is much wider or narrower than 3.3x at 1% | the model's sensitivity is wrong - **model revision** |

The thresholds are the protocol's: sigma_J/J < 1e-3, sigma_A about 1e-3,
amplitude bias < 1e-2, phase to 0.02 rad.

## Reporting requirements

- Report **confidence intervals**, not point estimates.
- Report **all runs**, including the failed and the excluded ones, with the
  reason for exclusion.
- Report the **frozen configuration** with the result.
- Report the **readout calibration** separately from the device parameters.
- Do not report a run whose stop/go criterion failed as a calibration with a
  large error bar - report it as a failed calibration.

## What the pilot cannot settle

It cannot validate the simulation in general. It can only test whether one
device, at one time, under the frozen configuration, follows the predicted
Hamiltonian, calibration and noise assumptions. A pass is one data point; a
fail is a falsification of the model as stated.
