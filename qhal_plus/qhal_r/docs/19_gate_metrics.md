# Gate quality on the two-qutrit space

One number is not enough to describe a two-qubit gate. A gate can perform the
computational operation perfectly and still leak population out of the
subspace, and a fidelity computed *after* projecting the leakage away will
report that success without ever showing what it was conditioned on.

## The three outputs

| output | meaning |
|---|---|
| `conditional_process_fidelity` | fidelity given that no leakage occurred |
| `leakage` | mean `1 - Tr[P E(rho)]` over a declared ensemble |
| `operational_error` | mean `1 - <psi_CX| E(|psi><psi|) |psi_CX>`, ideal embedded in the full space, so leaked population counts against it |

They are not interchangeable, and the conditional fidelity must never be
presented as the total gate fidelity: projecting a leaky channel produces a
trace-decreasing map, and renormalising it hides the loss.

## These are ensemble averages, not process fidelities

The four outputs are named `conditional_ensemble_fidelity`, `ensemble_survival`,
`ensemble_leakage` and `ensemble_operational_infidelity`. The word *ensemble* is
in every name on purpose: a finite state set estimates an average, and it is
not the Haar-averaged process fidelity unless the set is a unitary 2-design.
`process_fidelity` is deliberately unused until there is an actual restricted
process to compute it from.

## The first ensemble was wrong, and a known-answer test showed it

The original version used a fixed 16-state set: four basis states plus twelve
superpositions over computational pairs. Against the exact Haar average for a
rotation by `theta` in the subspace, `(d + |Tr U|^2)/(d(d+1))`:

| theta | exact | 16-state set | error |
|---|---|---|---|
| 0.05 | 0.999500 | 0.998907 | -5.9e-4 |
| 0.20 | 0.992044 | 0.982682 | -9.4e-3 |
| 0.50 | 0.951699 | 0.897568 | -5.4e-2 |
| 1.00 | 0.825513 | 0.663803 | **-1.6e-1** |

It under-reported fidelity at every angle and was badly wrong for large errors.
Calling it a 2-design would have been a claim with no proof behind it.

`haar_ensemble` now draws a seeded Haar sample and the sampler is checked
against the same closed-form average, which is the test the previous version
lacked.

### Then it was wrong a second time: full-space instead of subspace

The first replacement drew Haar-random states over the whole 9-dimensional
space. That is also wrong, and the tests caught it: a random 9-dimensional
state puts only about 4/9 of its norm in the 4-dimensional computational
subspace, so a channel that does not leak at all reported **0.559 leakage**.

| sampler | leakage at p = 0 |
|---|---|
| full-space Haar | 0.5587 |
| computational-subspace Haar | 0.0000 |

The metric is about inputs that start inside the subspace, so the sample has to
be drawn there. `haar_ensemble` now samples the 4-dimensional subspace and
embeds it in the 9-dimensional space, and a test asserts that a clean gate
reports exactly zero leakage.

Sampling converges as `1/sqrt(N)`: at N = 4096 the worst error against the
closed-form average is about 4e-3.

## Conventions

Two qutrits, index `= 3*q0 + q1`, levels 0,1,2. The computational subspace is
`{|00>, |01>, |10>, |11>} = {0, 1, 3, 4}`. The ideal CX swaps `|10>` and `|11>`
and leaves every state involving level 2 alone.

The ensemble is a seeded Haar sample, default 1024 states, seed `20261222`, so
runs are reproducible and the standard error of the mean is reported alongside
the fidelity.

## The regression that matters

Two channels with identical conditional computational fidelity but different
leakage. If the decomposition is doing anything, the operational error must
tell them apart.

```
channel                cond_fid   survival    leakage     op_error
ideal CX               1.000000     1.0000     0.0000       0.0000
leaky p=0.010000       1.000000     0.9900     0.0100       0.0100
leaky p=0.050000       1.000000     0.9500     0.0500       0.0500
leaky p=0.200000       1.000000     0.8000     0.2000       0.2000
```

Conditional fidelity is identical across all four. Leakage and operational
error separate them. Without the third output, all four would have been
reported as a perfect gate.

## A mistake caught by the first validation step

The projector was initially built as `diag([1,1,1,1,0,...])`, which puts ones at
indices `{0,1,2,3}` — including `|02>` and excluding `|11>`. An *ideal* gate
then reported 0.25 leakage, because `|11>` was counted as outside the subspace.

That is step 1 of the implementation sequence for a reason: check the
projector's dimension and trace before trusting anything computed from it. The
test asserts `trace(P) == 4`.

## What is not done

- **The drive is not implemented.** This header is the measurement layer only;
  there is no three-level drive, so no leakage is produced by the physics yet.
  The leaky channels used in the tests are constructed directly.
- **The ensemble is Monte Carlo, not an exact design.** It converges to the
  subspace Haar average, but the result carries a standard error rather than
  being exact.
- **No numerical convergence study.** One-step versus two-half-step integration
  is not compared, so reported leakage is not yet shown to be
  integration-independent. This needs a build and a run.
- **No convergence study.** One-step versus two-half-step integration is not
  compared, so the reported leakage has not been shown to be integration-
  independent.
