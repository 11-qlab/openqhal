# Three-level drive on two transmons

> **This is a chronological log, not the current state.** Sections are appended
> in release order and later ones supersede earlier ones - a claim made in one
> section may be corrected, narrowed or withdrawn in a later section. For the
> current position read `STATUS.md`. Numbers here are also one-ensemble unless a
> section says otherwise; the five-ensemble means are in the v4.10.0 section and
> in STATUS.md.

Leakage here is *produced by the physics*, not added afterwards as a
probability. Each transmon keeps `|0>`, `|1>` and `|2>`; the drive couples both
the 0-1 and the 1-2 transition with the amplitudes the ladder implies (`1` and
`sqrt(2)`); and the third level is carried through the whole evolution rather
than projected away before the error is computed.

## The model

Rotating frame at `w01` for both qubits, so the only energy left in `H0` is the
anharmonicity:

```
H0       = diag(0, 0, alpha) per qubit, tensored      alpha = -0.330 GHz
H_drive  = 0.5 * Omega * (a (x) I + a^dagger (x) I)   on qubit 0
H_coupling = J * (a (x) a^dagger + a^dagger (x) a)
```

Energies in GHz and times in ns, so `H t` is dimensionless and `exp(-i H t)`
needs no conversion. Evolution is RK4 with a substep count.

> **Units, corrected later (see `docs/22_units.md`).** Every Hamiltonian
> coefficient here is an angular frequency in **rad/ns**, not GHz: `exp(-i H t)`
> with `t` in ns and no factor of 2*pi requires it. So `alpha = -0.330` in this
> block is -0.330 rad/ns = 52.5 MHz, not 330 MHz. The physics was internally
> consistent; the label was wrong by 2*pi. The typed conversion lives in
> `include/qhal/units.hpp`.

## What the numbers say

Leakage out of the computational subspace, ensemble-averaged over 1024
subspace-Haar states, `T = 20` ns:

| condition | leakage |
|---|---|
| no drive | 0 |
| drive 0.02 | 6.5e-5 |
| drive 0.05 | 2.3e-3 |
| drive 0.10 | 2.3e-2 |

Leakage grows monotonically with drive amplitude, which is the falsifiable
prediction: a drive that couples the 1-2 transition at `sqrt(2)` times the 0-1
matrix element must leak more as it is driven harder.

Convergence in the substep count: `d(200 -> 400) = 4.5e-11` for drive 0.05, so
the leakage is a property of the model, not of the step size.

The model was written and checked in Python first — same Hamiltonian, same RK4
— and the C++ is a transcription of numbers already known.

## What this is not

- **No pulse calibration.** The fidelities printed by `./qhal_research drive`
  are against the ideal CX and will be low, because a constant drive over a
  fixed time does not implement a CX. The meaningful comparison is how leakage
  and operational infidelity move *between* conditions, not their absolute
  values. The command says so at the top of its output.
- **No decoherence.** `DriveConfig::decoherence` is a placeholder that is not
  applied, so the T1/T2-only condition from the seven-condition table is not
  available yet.
- **No leakage suppression.** There is no DRAG term or pulse shaping, so the
  "leakage suppression" condition cannot be run.
- **Constant drive only.** `Omega` does not vary with time, so there is no
  envelope to shape and no gate to calibrate.

## Anomaly discovery on the leakage sweep

`./qhal_research leakscan` sweeps the detuning from -0.5 to +0.1 GHz at drive
0.05 and runs the discovery layer over the result.

The curve is not monotone. Leakage peaks at **delta = -0.170 GHz** and falls to
3.4e-4 at the low end and 9.9e-4 at the high end. The peak is 6.5x the leakage
at zero detuning.

That position is not arbitrary. The drive couples both transitions, so a
two-photon path reaches |2> when

```
2 (w01 + delta) = 2 w01 + alpha    =>    delta = alpha / 2
```

With `alpha = -0.330` that is `-0.165` GHz, and the measured peak is at
`-0.170` on a 0.01 GHz grid. The detector reports it as a local maximum and
the test asserts the position to within 0.03 GHz.

This is the useful kind of anomaly: a feature the physics predicts in advance,
found at the place it was predicted, with a stated tolerance. A detector that
only ever finds things nobody expected cannot be checked.

## DRAG

A calibrated pi pulse from a gaussian envelope, with an optional DRAG
quadrature. Two conventions decide whether it works, and both were wrong in the
first Python harness:

- the quadrature scales with the **drive amplitude**, because DRAG corrects the
  derivative of the drive and the drive is `amplitude * envelope`;
- it divides by **|alpha|**, not alpha, because alpha is negative and dividing
  by it flips the correction so DRAG works against itself.

`T = 100` ns, `alpha = -0.330` GHz, calibrated amplitude 0.058792,
`P(|10>) = 0.994096`:

| beta | leakage | vs beta = 0 |
|---|---|---|
| 0.00 | 2.2539e-05 | 1.0x |
| 0.25 | 1.2779e-05 | 1.8x |
| 0.50 | 5.7241e-06 | 3.9x |
| 0.75 | 1.4577e-06 | 15.5x |
| **1.00** | **1.3429e-08** | **1678.3x** |
| 1.25 | 1.3733e-06 | 16.4x |
| 1.50 | 5.4689e-06 | 4.1x |

A minimum at beta = 1 with leakage rising on both sides is the textbook DRAG
shape. A wrong-sign correction would still produce a number, but not that
shape, which is why the test asserts the position of the minimum and not just
that leakage fell.

`drive_calibrate_pi` never inverts a trigonometric function. Solving
`theta = 2 asin(sqrt(P10))` folds past pi/2 and silently returns a wrong
amplitude; the scan takes the maximum transfer instead.

### Two resonances, not one

`./qhal_research leakscan` reports both, because they are different quantities:

| quantity | resonance | measured | expected |
|---|---|---|---|
| ensemble average | direct \|1>-\|2> | -0.330 | alpha = -0.330 |
| from \|00> | two-photon to \|2> | -0.170 | alpha/2 = -0.165 |

An earlier version asserted `alpha/2` for the ensemble average and was wrong:
the ensemble is dominated by states that already carry |1> population, so it
shows the direct transition.

## Decoherence

Lindblad evolution on the 9-dimensional space, with amplitude damping on each
qubit and pure dephasing:

```
d rho/dt = -i [H, rho] + sum_k (L_k rho L_k^dag - 1/2 {L_k^dag L_k, rho})
```

With `1/T2 = 1/(2 T1) + 1/Tphi`, the dephasing rate is `1/T2 - 1/(2 T1)`,
clamped at zero: a reported T2 longer than 2 T1 is not physical and must not
produce a negative rate.

Checked against the analytic answer before anything else — amplitude damping of
`|10>` with `T1 = 500` ns:

| T (ns) | P(\|10>) | exp(-T/T1) | trace |
|---|---|---|---|
| 50 | 0.904837 | 0.904837 | 1.000000 |
| 100 | 0.818731 | 0.818731 | 1.000000 |
| 200 | 0.670320 | 0.670320 | 1.000000 |
| 400 | 0.449329 | 0.449329 | 1.000000 |

The T1/T2-only condition, measured against the **ideal pulse** rather than the
ideal CX, because a pi pulse is not a CX:

| T1 (ns) | cond_fid | leakage | op_infid |
|---|---|---|---|
| off | 1.000000 | 0.000000 | 0.000000 |
| 2000 | 0.952425 | 0.000073 | 0.047644 |
| 1000 | 0.908163 | 0.000138 | 0.091962 |
| 500 | 0.828624 | 0.000247 | 0.171579 |
| 200 | 0.647685 | 0.000446 | 0.352599 |

An earlier attempt compared the decohered pulse against the ideal *CX* and got
the absurd result that more decoherence *improved* fidelity — the reference was
wrong, not the physics.

## DRAG against decoherence

The question this section answers: does DRAG's 1678x leakage suppression
survive a finite T1? Measured against the ideal pi pulse (not the ideal CX):

| T1 (ns) | beta | leakage | op_infid |
|---|---|---|---|
| off | 0 | 2.1646e-05 | 0.005002 |
| off | 1 | **5.8252e-08** | 0.005173 |
| 5000 | 0 | 5.2537e-05 | 0.024315 |
| 5000 | 1 | 3.0196e-05 | 0.024516 |
| 2000 | 0 | 9.6336e-05 | 0.052256 |
| 2000 | 1 | 7.2904e-05 | 0.052496 |
| 1000 | 0 | 1.6298e-04 | 0.096213 |
| 1000 | 1 | 1.3783e-04 | 0.096512 |

**The leakage win is real; the gate-fidelity win is not.** In the coherent
limit DRAG cuts leakage by ~370x (and 1678x on the `|00>`-only measure). At
T1 = 2000 ns the reduction is only 1.32x, and the total operational error is
unchanged to three decimal places: 0.052256 without DRAG, 0.052496 with it.
Decoherence sets the floor and DRAG cannot reach it.

That is the honest reading of a technique whose benefit is usually quoted from
the coherent limit.

### A measurement mistake worth recording

The first version of this comparison used the ideal **CX** as the reference and
produced the absurd result that more decoherence *improved* fidelity
(0.181 -> 0.200 as T1 fell). A pi pulse measured against a CX is a distance to
an unrelated gate; damping happened to move the state closer to it. The
reference was wrong, not the physics.

## The leakage optimum is not the fidelity optimum

Leakage falls monotonically with beta. Total operational error does not, because
the quadrature also perturbs the rotation, so past a point the pulse stops being
an exact pi pulse and rotation error replaces leakage error. Coherent limit,
`T = 100` ns, ideal pi target:

| beta | op_infid | leakage | P(\|10>) |
|---|---|---|---|
| 0.00 | 0.005002 | 2.1646e-05 | 0.993672 |
| 0.30 | 0.000947 | 1.1212e-05 | 0.998803 |
| 0.40 | 0.000378 | 8.3997e-06 | 0.999524 |
| **0.50** | **0.000202** | 5.9567e-06 | **0.999748** |
| 0.60 | 0.000417 | 3.9053e-06 | 0.999478 |
| 0.80 | 0.002019 | 1.0659e-06 | 0.997456 |
| **1.00** | 0.005173 | **5.8252e-08** | 0.993471 |

**Total error is 25x worse at the leakage optimum.** `P(|10>)` peaks at
beta = 0.5, which is where the total error is smallest; beta = 1 has ~1000x
less leakage and a noticeably worse rotation.

Optimising the leakage metric alone over-optimises the gate. `drive_optimal_beta`
scans beta against total error and recalibrates the amplitude at each point.

### Where the total error comes from

The total splits exactly into the two ways a gate can fail:

```
total = leakage + rotation        rotation = mean over states of survival*(1-cond)
```

The per-state product matters. The average of `survival * (1 - cond)` is not the
product of the averages unless survival is constant across the ensemble, and
with leakage it is not — using the product of averages left a residual that the
consistency check caught.

| beta | leakage | rotation | total |
|---|---|---|---|
| 0.00 | 2.1646e-05 | 4.9801e-03 | 5.0016e-03 |
| 0.40 | 8.3997e-06 | 3.6997e-04 | 3.7837e-04 |
| **0.50** | 5.9567e-06 | 1.9610e-04 | **2.0206e-04** |
| 0.80 | 1.0659e-06 | 2.0183e-03 | 2.0194e-03 |
| **1.00** | **5.8252e-08** | 5.1732e-03 | 5.1733e-03 |

The optimum is where the two are **comparable**, not where one dominates. At
beta = 1 leakage is negligible (5.8e-08) and rotation error is 89,000x larger —
DRAG has removed the leakage and replaced it with rotation error.

### And the rotation error splits again, into two MEASURED parts

Writing the 2x2 subspace block as `U = a0 I - i (a . sigma)`, the rotation angle
is `theta = 2 atan2(|a|, |a0|)` and the axis is `a/|a|`. Comparing with `RX(pi)`,
whose axis is X, the fidelity is `sin^2(theta/2) cos^2(phi)` with `phi` the tilt
of the axis away from X, so

```
infidelity = (1 - sin^2(theta/2))  +  sin^2(theta/2) sin^2(phi)
           = angle                 +  axis
```

exactly. Neither term is a remainder subtracted from the other: both come from
the same three numbers `a0`, `a`, `phi`.

| beta | leakage | tilt (rad) | angle | axis | block |
|---|---|---|---|---|---|
| 0.00 | 2.1646e-05 | 0.07807 | 2.2641e-04 | 6.0805e-03 | 6.3069e-03 |
| 0.20 | 1.4372e-05 | 0.04650 | 2.3776e-04 | 2.1605e-03 | 2.3983e-03 |
| 0.40 | 8.3997e-06 | 0.01497 | 2.4407e-04 | 2.2399e-04 | 4.6807e-04 |
| **0.50** | 5.9567e-06 | **0.00079** | 2.4524e-04 | **6.2069e-07** | **2.4586e-04** |
| 0.70 | 2.2677e-06 | 0.03228 | 2.4347e-04 | 1.0413e-03 | 1.2847e-03 |
| 1.00 | 5.8252e-08 | 0.07945 | 2.3059e-04 | 6.2981e-03 | 5.1733e-03 |

**The angle was nearly constant** at ~2.4e-04 across the whole sweep — it was
not what beta traded against. That constancy was a clue, and it turned out to be
an artefact: see "the angle floor was the calibration" below.

**The tilt is the whole story**: 0.078 rad (4.5 degrees) at beta = 0, 0.00079
rad at beta = 0.5, back to 0.079 rad at beta = 1. So DRAG's real action is to bring the rotation axis onto X. At beta = 0.5 it
does so almost perfectly, and the remaining error is the constant angle floor.
Past that it tilts the axis the other way.

An earlier version computed the axis as `total - angle`, a remainder that
absorbed every effect other than the angle. It agreed numerically, but it could
not have been wrong — it was defined to be whatever was left.

### The angle floor was the calibration

The floor did not move with beta, so it was not DRAG-related. Testing it against
three parameters found the cause immediately:

| parameter | swept | angle error |
|---|---|---|
| calibration grid | 10 points | 5.4e-03 |
| | 40 points | 2.3e-04 |
| | 160 points | **2.0e-07** |
| | 640 points | 4.7e-05 |
| envelope width | sigma 0.15 -> 0.45 | 1.3e-04 -> 4.6e-06 |
| gate time | 50 -> 400 ns | 3.1e-04 -> 9.1e-07 |

It is the calibration. But note the last column is **not monotone**: 640 points
is worse than 160. That is the real defect.

`drive_calibrate_pi` was maximising `P(|10>)`, and `P = sin^2(theta/2)` is
**flat at theta = pi** — its derivative vanishes exactly where the answer is. A
flat objective does not improve monotonically with resolution, so the recovered
amplitude wanders.

The fix is to bisect a quantity that crosses zero there instead of maximising
one that is stationary there. `cos(theta/2) = (Re Tr U2)/2` crosses zero at
`theta = pi` with slope -1/2:

| iterations | amplitude | theta | angle error |
|---|---|---|---|
| 20 | 0.05905639 | 3.141572 | **1.1e-10** |
| 40 | 0.05905640 | 3.141572 | 1.1e-10 |
| 160 | 0.05905640 | 3.141572 | 1.1e-10 |

Twenty iterations reach machine precision. The angle column in the table above
is now 1e-10 or smaller at every beta, which means **the rotation error is
entirely axis error** and the optimum is simply where the axis error is
minimised, with leakage a slowly varying floor underneath it.

### Block versus ensemble

The split above is the `{|00>,|10>}` block. The ensemble figure averages over
all four computational inputs and includes leakage, so the two differ where
leakage is not negligible: at beta = 0 the block reads 6.31e-03 against an
ensemble 5.00e-03. Both are printed, side by side, so neither is mistaken for
the other.

## The two-qubit exchange gate

The coupling `J (a (x) a^dag + a^dag (x) a)` swaps `|01>` and `|10>` with
period `pi/J`, so a full swap sits at `T = pi/(2J)`. Verified before anything
was built on it: with `J = 0.02` GHz that is 78.54 ns, and `P(|10>)` from
`|01>` reaches 0.999999 there and returns to `|01>` at 157.1 ns.

The gate is then measured with the same three metrics, against the ideal iSWAP:

| T (ns) | cond_fid | leakage | op_infid | phase on \|11> |
|---|---|---|---|---|
| 74.5 | 0.980376 | 9.9e-05 | 1.972e-02 | -0.3538 |
| 75.5 | 0.981343 | 8.2e-04 | **1.946e-02** | -0.3540 |
| 78.5 | 0.981742 | 6.1e-03 | 2.418e-02 | -0.3611 |
| 82.5 | 0.975547 | 1.2e-02 | 3.645e-02 | -0.3909 |

Three things to read out of that:

- **The optimum is before the swap time.** Leakage grows monotonically with the
  gate time, so the best total error sits at 75.5 ns rather than at 78.5. The
  trade-off is real, not noise.
- **The residual is the `|11>` phase.** The exchange leaves `|11>` alone, but it
  still evolves under `H0`, picking up about -0.35 rad from the anharmonicity.
  That caps the conditional fidelity near 0.982 no matter how well the swap
  itself is timed.
- **Leakage is small but nonzero** — 6e-03 at the swap time — because the
  three-level ladder lets the exchange reach `|2>`.

### Where the |11> phase comes from, and how to remove it

The exchange leaves `|11>` alone in first order, but `a (x) a^dag` also connects
it to `|02>` and `|20>` with amplitude `sqrt(2) J`, detuned by `alpha`. Second
order gives `(sqrt(2)J)^2/alpha` per channel, two channels, integrated over the
gate time:

```
phase = 4 J^2 T / alpha
```

Measured against the simulation across `J` from 0.010 to 0.030 and `alpha` from
-0.20 to -0.80, the ratio measured/predicted stays between 0.95 and 1.05. That
is the mechanism, not a coincidence of one parameter choice.

It can be cancelled. `RZ(phi)` on both qubits adds `phi` to `|01>`, `phi` to
`|10>` and `2 phi` to `|11>`, so `phi = -phase/2` removes the `|11>` phase and
leaves a common phase on the single-excitation states that iSWAP maps onto
itself:

| | cond_fid | total error | leakage |
|---|---|---|---|
| raw | 0.9817 | 2.418e-02 | 6.071e-03 |
| corrected | **0.9935** | **1.256e-02** | 6.071e-03 |

A 1.9x improvement, and the leakage is untouched — a local Z rotation cannot
remove population that has left the subspace. The correction is analytic, not a
search: it uses the measured phase directly, so it tests whether the phase is
the right thing to correct.

### Under decoherence

| T1 (ns) | raw total | corrected | ratio |
|---|---|---|---|
| off | 2.3949e-02 | 1.2434e-02 | 1.93x |
| 5000 | 3.9015e-02 | 2.7818e-02 | 1.40x |
| 2000 | 6.0991e-02 | 5.0257e-02 | 1.21x |
| 1000 | 9.6021e-02 | 8.6019e-02 | 1.12x |

The ZZ correction is a **coherent** rotation, so decoherence dilutes it rather
than removing it: the benefit falls from 1.93x to 1.21x at a realistic 2 us T1,
but never goes below 1. That is a different fate from DRAG's leakage win, which
decayed to 1.32x and bought nothing in total error — here the correction still
pays, just less.

**Leakage falls once damping is on** (6.0e-03 to 4.7e-03 at T1 = 500 ns), the
opposite of the single-qubit trend. Amplitude damping returns `|2>` population
to `|1>`, so it removes leakage instead of adding it. On one qubit the drive
creates leakage faster than damping removes it; on the exchange gate the
opposite holds.

### The optimal gate time, and how little decoherence moves it

| | best T | total error there |
|---|---|---|
| coherent | 75.50 ns | 8.249e-03 |
| T1 = 1000 ns | 74.50 ns | 7.844e-02 |
| swap time | 78.54 ns | - |

Two things to read out of that:

- **The optimum is earlier than the swap time** (75.5 against 78.5) because
  leakage grows monotonically with the gate time. Timing the gate for a perfect
  swap is not the same as timing it for the lowest error.
- **At T1 = 1000 ns decoherence moves it by 1 ns**, about 1.3%.

### ...but that 1 ns does not generalise

The 1 ns figure was measured at T1 >= 1 us. Sweeping T1 properly:

| T1 (ns) | T\* (ns) | shift | E\* | curvature |
|---|---|---|---|---|
| infinite | 75.462 | 0.000 | 8.248e-03 | 9.63e-04 |
| 5000 | 75.274 | -0.188 | 2.297e-02 | 9.74e-04 |
| 2000 | 74.996 | -0.466 | 4.439e-02 | 9.32e-04 |
| 1000 | 74.524 | -0.938 | 7.844e-02 | 8.86e-04 |
| 500 | 74.0 | -1.5 | 1.408e-01 | - |
| 250 | 71.0 | -4.5 | 2.452e-01 | - |

The shift grows as T1 falls and reaches about 4.5 ns at T1 = 250 ns. The
statement "decoherence barely moves the optimum" is true only for T1 of a
microsecond or more; below that the optimum moves substantially.

That correction came from widening the scan window. With the original +/-5 ns
window the T1 = 250 case returned an **invalid** vertex, because the minimum had
left the window entirely. A silently invalid result, not a wrong number.

### Why the optimum moves at all: the derivative split

The optimum satisfies dE/dT = 0, and E splits into a coherent and a
decoherence part. Around the optimum at T1 = 1000:

| T (ns) | dE_coh/dT | dE_dec/dT | sum |
|---|---|---|---|
| 74.5 | -9.25e-04 | +9.48e-04 | +2.4e-05 |
| 75.5 | +9.76e-05 | +8.10e-04 | +9.1e-04 |

At 74.5 the two slopes **cancel**, which is what makes it the optimum. At the
coherent optimum 75.5 the coherent slope is nearly zero and the decoherence
slope is still positive, pushing the optimum earlier.

Decoherence is the larger *magnitude* (7e-02 against 1e-02) but varies slowly
with T; the coherent term is small but steep. That is why a large increase in
error produces a small shift in timing — for weak decoherence.

### The optimum is converged and its curvature is stable

| T1 | substeps | vertex T | curvature |
|---|---|---|---|
| infinite | 300 / 600 / 1200 | 75.463 (identical) | 9.67e-04 |
| 1000 | 300 / 600 / 1200 | 74.524 (identical) | 8.87e-04 |

The vertex is stable to 3 decimal places and the curvature is similar with and
without decoherence, so the minimum is equally well defined in both cases.

### Adaptive search, and what it reports

The fixed-window search returned an invalid vertex when the minimum left the
interval. The adaptive one expands whichever side the minimum sits on, then
checks integration convergence, and reports its status rather than only a
number:

| T1 (ns) | status | T* (ns) | E* | boundary distance | converged |
|---|---|---|---|---|---|
| infinite | VALID | 75.46 | 8.248e-03 | 8.08 | yes |
| 2000 | VALID | 75.00 | 4.439e-02 | 8.54 | yes |
| 1000 | VALID | 74.52 | 7.844e-02 | 9.02 | yes |
| 500 | VALID | 73.53 | 1.408e-01 | 10.01 | yes |
| 250 | VALID | 71.01 | 2.452e-01 | 12.47 | yes |

`SearchStatus` is `Valid`, `Boundary` or `NotConverged`. The `NotConverged` path
is real and tested: at 60 substeps the step-to-step difference in `E` exceeds
the tolerance and the search says so instead of returning the number.

### Timing robustness

A sharp optimum that needs picosecond control is worth less than a slightly
worse one with a broad window, so the width of `{T : E(T) <= E* + eps}` is
reported too:

| T1 (ns) | width at eps = 1e-3 | width at eps = 1e-2 |
|---|---|---|
| infinite | 2.50 ns | 9.75 ns |
| 1000 | 3.00 ns | 10.25 ns |
| 250 | 4.50 ns | 21.00 ns |

The window widens as the gate degrades **under this definition**. That was
reported as "a noisier gate is more forgiving of timing error", and it is
wrong. The definition is relative to the minimum, so a higher `E*` widens the
window automatically.

### The absolute test refutes it

At a fixed absolute target `E <= E_abs`, with `E*` measured at J = 0.02:

| T1 (ns) | E* | E <= 0.05 | E <= 0.10 | E <= 0.15 | E <= 0.25 |
|---|---|---|---|---|---|
| infinite | 0.0082 | 29.75 ns | 40+ ns | 40+ ns | 40+ ns |
| 1000 | 0.0784 | **none** | 17.50 ns | 40+ ns | 40+ ns |
| 250 | 0.2452 | **none** | **none** | **none** | 15.75 ns |

Once `E*` exceeds the target there is no window at all. At a fixed absolute
quality the noisier gate is **strictly less** robust: higher minimum *and*
narrower window. `drive_iswap_timing_window_abs` returns a negative width when
the target is unreachable, so "no window" cannot be mistaken for "a small
window".

### Why the relative window widens: the curvature

| T1 (ns) | E* | curvature at T* | window at eps = 1e-2 | parabola would give |
|---|---|---|---|---|
| infinite | 8.248e-03 | 9.63e-04 | 9.75 ns | 9.11 ns |
| 1000 | 7.844e-02 | 8.86e-04 | 10.25 ns | 9.50 ns |
| 250 | 2.452e-01 | **4.07e-04** | 21.00 ns | 14.02 ns |

Two effects, both real. The curvature **halves** at T1 = 250, so the minimum is
genuinely flatter, not merely higher. And the measured window exceeds what the
local curvature predicts (21.0 against 14.0), so the curve flattens faster than
quadratic away from `T*`.

### Fitting T*(T1)

Both proposed forms, against the measured points and with the coherent optimum
as the intercept:

| model | a | b | RMSE | leave-one-out RMSE |
|---|---|---|---|---|
| `T0 - a/T1` | 1074.7 | - | 0.138 ns | 0.309 ns |
| `T0 - a/T1 - b/T1^2` | 850.6 | 65237 | 0.021 ns | 0.178 ns |

The one-term residuals are **systematic** (+0.027, +0.071, +0.137, +0.217,
-0.153), which is a sign the form is incomplete rather than noisy. The
second-order term improves both in-sample and out-of-sample error.

It is still an empirical description of five points, not a physical law. One
extra parameter on five points is weak evidence, and the fitter is validated
against synthetic data with known coefficients precisely because a good fit to
five points proves little on its own.

### Machine-readable report

`./qhal_research physicsjson` emits the model parameters, integration
resolution, optimizer status and every measured number as JSON, so results can
be compared without copying tables.

### Two wrong targets before the right one

The first iSWAP target put the exchange on indices `{1,4}`, which is `|01>` and
`|11>`; `|10>` is index 3. The second used `+i` where the Hamiltonian produces
`-i`, which makes two of the four basis states orthogonal to the target. Both
gave a conditional fidelity near 0.24 and neither was a bug in the physics —
they were wrong references, and the fidelity was correctly reporting that.

## Still not done

- **No two-qubit gate.** This is a single-qubit pi pulse on a two-qutrit space.
- **No T2 > 2 T1 handling beyond clamping.** The rate is clamped to zero, which
  silently drops the requested dephasing instead of reporting the input as
  unphysical.
- **No joint optimisation with decoherence.** The beta scan is coherent-limit.
  With T1 finite the optimum may move, and the earlier table suggests it does
  not move far, but that was not measured at the same resolution.
- **The remaining angle error is at machine precision**, so it is no longer a
  measurable quantity.
- **Axis error is a residual, not a physical angle.** It is computed as
  `total - angle`, so it absorbs every effect other than the rotation angle
  rather than being an independent measurement of the rotation axis.

## Model assumptions, for comparison with a real device

None of the numbers above mean anything experimentally without these, so they
are stated once here rather than scattered through the sections.

**Frame.** Rotating frame at `w01` for both qubits, so `H0` retains only the
anharmonicity: `diag(0, 0, alpha)` per qutrit, tensored. The 0-1 transition sits
at zero frequency in this frame and the 1-2 transition at `alpha`.

**Units.** Energies in GHz, times in ns, so `H t` is dimensionless and
`exp(-i H t)` needs no conversion. `alpha = -0.330` GHz, `J = 0.02` GHz unless
stated, gate times are tens of ns, `T1` and `T2` in ns.

**Signs.** `alpha` is negative, as for a transmon. `J` is positive and enters as
`J (a (x) a^dag + a^dag (x) a)`, which conserves excitation number. The exchange
phase convention is `-i` on `|01> <-> |10>`, which is what this Hamiltonian
produces; a `+i` target makes two of the four basis states orthogonal.

**Levels.** Three per transmon, nine total. `|2>` is carried through the whole
evolution, never projected out before the error is measured. Leakage is
therefore produced by the dynamics rather than added afterwards.

**Decoherence.** Lindblad with `d rho/dt = -i[H,rho] + sum_k (L_k rho L_k^dag -
1/2 {L_k^dag L_k, rho})`. Collapse operators are amplitude damping on **each
qubit independently** (`sqrt(1/T1) a (x) I` and `sqrt(1/T1) I (x) a`) plus pure
dephasing on each (`sqrt(gamma_phi) n (x) I` and the same on the other), with
`gamma_phi = 1/T2 - 1/(2 T1)` clamped at zero. `T1` and `T2` are the same for
both qubits in every measurement reported here; no qubit-to-qubit spread was
simulated.

**How leakage enters the total.** The three metrics are separate. `leakage` is
`1 - Tr[P E(rho)]`. `rotation` is the infidelity of the renormalised projected
state. `total` is `leakage + rotation`, where `rotation` is accumulated per
state, not as a product of averages. `total` is what "operational infidelity"
means throughout; it is not a process fidelity and is not a 2-design average.

**The correction is numerical, not physical.** `drive_zz_correction` multiplies
the output of the simulated evolution by a local `RZ` on both qubits. It does
not change the pulse. A physical implementation would need the phase compiled
into the waveform or applied as a real gate, and neither exists here.

**What has not been checked against a device.** No parameter set here was fitted
to measured hardware. The Hamiltonian is a standard three-level transmon model
with a fixed coupling, not a calibrated device model. The `T1` values are chosen
to sweep a range, not taken from a datasheet.

## The J and alpha map

90 combinations (5 J x 6 alpha x 3 T1), each with an adaptive gate-time search,
run as a background job in 8 min 38 s. Every point returned `VALID` - no
boundary-limited or non-converged results at these settings.

### T* tracks the swap time, roughly

At alpha = -0.33, coherent:

| J (GHz) | swap time (ns) | T* (ns) | T*/swap |
|---|---|---|---|
| 0.010 | 157.08 | 153.58 | 0.978 |
| 0.015 | 104.72 | 109.22 | 1.043 |
| 0.020 | 78.54 | 75.54 | 0.962 |
| 0.025 | 62.83 | 57.83 | 0.920 |
| 0.030 | 52.36 | 53.36 | 1.019 |

The optimum sits within about 8% of `pi/(2J)` across a 3x range in coupling, so
it is tracking the swap. The scatter around 1.0 is not smooth, and that is the
next point.

### The surface is not smooth, and that is a result

The first map looked noisy: leakage varying by orders of magnitude between
adjacent points, `T*` scattering by 10 ns. Two explanations were possible -
coarse grid, or competing solutions. The grid was not the cause: refining to the
continuous vertex moved `E*` by under 1% (for example 3.638e-02 to 3.611e-02 at
alpha = -0.20).

It is competing minima. At alpha = -0.36 the error curve has **two**:

| branch | T (ns) | E |
|---|---|---|
| deep | 82.5 | 1.168e-02 |
| shallow | 73.5 | 1.546e-02 |

Neighbouring anharmonicities have one minimum, at whichever branch happens to
win. A single-window scan reports the lower one and hides the switch, which is
what makes the map look erratic.

`drive_iswap_minima` returns **all** local minima with their depths and
curvatures, sorted deepest first, so a branch change is visible instead of
silently folded into a jagged table.

### Where the window itself fails

At alpha = -0.20 the minimum sits near 84.5 ns, outside the default `-20/+5`
window around the swap time, and `drive_iswap_minima` reports zero minima there.
The adaptive search expands and finds it; the fixed-window minima scan does not.
A zero count means "not in this window", not "no minimum exists".

### The optimal time is not a smooth function of alpha

Labelling each minimum by which side of the swap it sits on (`Branch::Short` for
`T < pi/(2J)`, `Long` for `T > pi/(2J)`) turns the jagged table into a question
about branches. At J = 0.02, coherent:

| alpha | minima found | which |
|---|---|---|
| -0.20 | 1 | Long, 84.5 ns |
| -0.25 | 1 | Short, 74.0 ns |
| -0.30 | 1 | Long, 80.0 ns |
| -0.33 | 1 | Short, 75.5 ns |
| -0.36 | **2** | Long 82.5 ns (deeper), Short 73.5 ns |
| -0.40 | 1 | Short, 77.5 ns |

The winner alternates between branches, and the **E(T) curves themselves are
smooth** - this is not numerical noise. At alpha = -0.25 there is a clean single
well at 74 ns; at -0.30 a clean single well at 80 ns. A 0.05 change in alpha
moves the optimum 6 ns.

So the optimal gate time is a **discontinuous** function of the anharmonicity.
Interpolating between measured alpha values would be wrong, and a map that
reports only "the optimum" hides this entirely.

The mechanism is plausible but not proven here: the error has several
contributing terms - leakage, the ZZ phase, and rotation error - whose balance
shifts with alpha, so the optimum jumps when a different term takes over the
trade-off. Confirming that would need the terms separated at each alpha, which
has not been done.

Two further cautions from the same sweep:

- At alpha = -0.28 the minimum lies beyond 84 ns, outside even a `-25/+10`
  window. A scan reports the window edge, and only the adaptive search would
  find the true minimum.
- The alternating pattern is consistent with the two branches being close in
  energy over this range, so small changes in alpha flip which wins. That is an
  inference from the pattern, not something measured.

### Which term drives the optimum, measured

The mechanism proposed above was that leakage and rotation trade off, and the
optimum jumps when a different term wins. **That is wrong.** Splitting the error
at the optimum for each alpha:

| alpha | T* (ns) | leakage | rotation | total |
|---|---|---|---|---|
| -0.20 | 84.5 | 3.002e-03 | 6.403e-02 | 6.677e-02 |
| -0.25 | 74.0 | 1.702e-03 | 3.040e-02 | 3.203e-02 |
| -0.28 | 83.5 | 2.561e-03 | 3.451e-02 | 3.695e-02 |
| -0.30 | 80.0 | 2.909e-04 | 2.430e-02 | 2.458e-02 |
| -0.33 | 75.5 | 7.993e-04 | 1.842e-02 | 1.920e-02 |
| -0.36 | 82.5 | 2.294e-03 | 2.094e-02 | 2.317e-02 |
| -0.40 | 77.5 | 9.745e-05 | 1.272e-02 | 1.282e-02 |

**Rotation dominates leakage by 10 to 100 times at every alpha.** There is no
trade-off to balance: the optimum is set by the rotation term alone.

Leakage does swing by 30x across the range (2.9e-04 at -0.30 against 2.6e-03 at
-0.28), so it is a sensitive quantity - but it is two orders of magnitude too
small to move the total, let alone the position of its minimum.

So the jump in `T*` must come from the **shape** of the rotation term changing
with alpha, not from one term displacing another. That is a different mechanism
from the one proposed, and it is the one the data supports.

This is the second time in this file a plausible mechanism has been replaced by
a measured one; the first was "leakage dominates the timing trade-off", which
turned out to be rotation.

### The ZZ phase contributes but does not drive the jump

The obvious candidate for the rotation term is the `|11>` ZZ phase, whose
alpha-dependence is already known as `4 J^2 T / alpha`. Tested by applying the
analytic correction at the optimum for each alpha:

| alpha | T* (ns) | rotation, raw | rotation, ZZ-corrected | phase on \|11> |
|---|---|---|---|---|
| -0.20 | 84.5 | 6.403e-02 | 3.279e-02 | -0.410 |
| -0.25 | 74.0 | 3.040e-02 | 1.365e-02 | -0.354 |
| -0.30 | 80.0 | 2.430e-02 | 9.245e-03 | -0.370 |
| -0.33 | 75.5 | 1.842e-02 | 7.457e-03 | -0.354 |
| -0.36 | 82.5 | 2.094e-02 | 9.462e-03 | -0.391 |
| -0.40 | 77.5 | 1.272e-02 | 4.922e-03 | -0.357 |

Two conclusions, one positive and one negative:

- **The ZZ phase is about half the rotation error.** Correcting it halves the
  term at every alpha, consistently, by a factor between 1.5 and 2.5.
- **It is not the driver.** The corrected values keep the same alpha-ordering
  and the same bump at `alpha = -0.36`. Whatever makes the optimum jump lives in
  the *residual* rotation error, the part the ZZ correction does not touch.

So the mechanism is narrowed but not identified. It is not leakage (too small),
and it is not the ZZ phase (it survives correction). The remaining candidate is
the distortion of the effective two-level exchange by the third level during the
swap, which has not been measured.

This is the third mechanism claim in this file to be tested and partially or
wholly rejected. Each time the value came from splitting the quantity rather
than reasoning about it.

### The residual is second order in J/alpha

The last candidate was the third level distorting the effective two-level
exchange. That distortion is second order in the dispersive parameter
`J / |alpha|`, so the residual rotation error should scale as its square:

| J | alpha | J/\|alpha\| | residual | residual / (J/\|alpha\|)^2 |
|---|---|---|---|---|
| 0.010 | -0.20 | 0.050 | 5.861e-03 | 2.344 |
| 0.010 | -0.40 | 0.025 | 1.277e-03 | 2.042 |
| 0.020 | -0.20 | 0.100 | 3.279e-02 | 3.279 |
| 0.020 | -0.40 | 0.050 | 4.922e-03 | 1.969 |
| 0.030 | -0.20 | 0.150 | 4.668e-02 | 2.075 |
| 0.030 | -0.40 | 0.075 | 1.665e-02 | 2.961 |

Across a 3x range in J and 2x in alpha the ratio stays between 1.9 and 3.3,
centred on **2.4**. The residual is second order in `J/|alpha|`, which is the
signature of the third level distorting the exchange.

This is the first mechanism claim in this file to survive its test. The three
before it were leakage, a leakage/rotation trade-off, and the ZZ phase - all
rejected. What distinguishes this one is that it predicted a *scaling law across
parameters*, not just a direction: a wrong mechanism can easily point the right
way, but it cannot produce a constant ratio across a 3x range in J.

The scatter of about 1.7x is larger than the measurement resolution, so the
prefactor is not universal - higher-order terms contribute, and the optimum time
differs between points. It is a scaling law with a modest spread, not a
precision formula.

### Summary of the error budget at the optimum

For J = 0.02, alpha = -0.33, coherent:

- leakage ~8e-04, two orders below the rest
- rotation ~1.8e-02, of which about half is the ZZ phase (removable by a local
  rotation) and the remainder is the third-level distortion, second order in
  J/alpha

So a calibrated gate at this operating point is limited by the third-level
distortion of the exchange, not by leakage and not by the ZZ phase.

## Phase C: the correction as a pulse, not post-processing

The ZZ correction has been a multiplication of the output by a local rotation.
That is not a physical pulse. It can be made one.

`RZ(phi)` on both qubits is a **frequency offset** applied to both: `H` includes
`-detuning (n0 + n1)`, so over a time `tau` the phase is `detuning*tau` on `|01>`
and `|10>` and `2*detuning*tau` on `|11>`. With `detuning*tau = -phase/2` the
`|11>` phase cancels exactly.

### It cannot be folded into the exchange

Setting the detuning during the swap looks natural and does not work: it detunes
the swap itself.

| variant | conditional fidelity |
|---|---|
| post-hoc rotation | 0.9935 |
| detuning during the exchange | **0.9469** |
| detuning as a separate 10 ns segment | 0.9935 |

The detuning has to be a separate segment with the coupling off, which a
flux-tunable coupler allows.

### And it is not free

The post-hoc rotation costs no time. A real segment does.

| T1 (ns) | post-hoc | Z segment | cost |
|---|---|---|---|
| infinite | 1.243e-02 | 1.243e-02 | 1.00x |
| 2000 | 5.026e-02 | 5.485e-02 | 1.09x |
| 1000 | 8.602e-02 | 9.469e-02 | 1.10x |

So the physical implementation is about **9 to 10 percent worse** at realistic
decoherence, purely from the added 10 ns. That is the honest comparison the
review asked for: pulse-level implementation does not improve the result here,
it trades a numerical operation for a real one at a measurable cost.

A shorter Z segment would cost less; `tau` is a free parameter and 10 ns was
chosen arbitrarily. It was not optimised.

### A bug worth recording

The first version of `drive_iswap_with_z_segment` returned a **unitary** in the
coherent case and a **density matrix** when decoherence was on. The test then
conjugated by the result, which is meaningless for a density matrix, and the
error came out 18x too large - a number that looked like a physics result and
was a type confusion.

Fixed by returning a `ChannelFn` in every case. One return type, no overloading
of meaning. The tell was that the coherent and decohered results disagreed by a
factor of 18 when the physical expectation was about 1.1.

## Phase D: the exchange gate cannot be compiled into a CX

The review warned: do not treat the exchange gate as an approximate CX; first
establish the native gate's actual local-equivalence properties. Doing that
first gives a definitive answer, and it is negative.

### The invariants

Two-qubit gates fall into local-equivalence classes under `A (x) B`. The
Makhlin invariants `G1` and `G2` are unchanged by any local operation, so gates
with different invariants **cannot** be converted into one another by any
sequence of local gates.

| gate | G1 | G2 |
|---|---|---|
| native exchange (calibrated) | 0.2466 | -0.9610 - 0.1767i |
| ideal iSWAP | 0.2500 | **-1.0000** |
| CX | 0.2500 | **0.0000** |
| CZ | 0.2500 | **0.0000** |

The native gate sits close to iSWAP in `G2` (difference 0.18, consistent with
its few-percent error) and far from CX (difference 0.98).

### What that means

`iSWAP` and `CX` are in **different local-equivalence classes**. Since `G2` is
preserved by local gates, no sequence of the native exchange gate and
single-qubit rotations can produce a CX. This is not a limitation of the
calibration or the gate time - it is a property of the interaction.

The structural reason is visible directly: the square of an ideal iSWAP is
`diag(1, -1, -1, 1) = Z (x) Z`, which is a **local** gate. Two iSWAPs compose to
something trivial in the nonlocal class, so the group generated by iSWAP modulo
local operations has order two, and CX is not in it.

### The consequence for the project

The exchange interaction cannot supply a CX, however well it is calibrated.
A CX on this hardware needs a different physical mechanism - a controlled-phase
coupling, or the cross-resonance drive that this framework already models
separately (`cr_drive_error`, the `cx` command). Those are different
interactions, not different calibrations of the same one.

Reporting an exchange-gate fidelity as a CX fidelity would be wrong, and the
distinction is now a checked property rather than a caveat in prose.

## The cross-resonance route to CX

The exchange gate cannot reach CX (`G2 = -1` against CX's `0`). A cross-resonance
drive is a different interaction, and it is in a different class.

The drive sits on qubit 0 and `delta` detunes qubit 0 relative to qubit 1. That
detuning is what makes it a **cross**-resonance: with `delta = 0` the drive is
resonant with both qubits, there is no conditional effect, and a scan returns
`G1 = 0.005` - a product gate. That was a parameter mistake on the first
attempt, not a property of the gate.

| gate | G1 | \|G2\| | block non-unitarity |
|---|---|---|---|
| exchange (calibrated) | 0.2466 | **0.977** | 2.7e-02 |
| CR, best CX-like point | 0.1342 | **0.011** | 3.8e-03 |
| CX target | 0.2500 | 0.000 | - |

So the two are in **different local-equivalence classes**, as expected: the
exchange gate is iSWAP-like, the CR drive is CZ-like. The CR route is the right
class; the exchange route provably is not.

### But it does not yet reach a CX

`G1 = 0.134` against the 0.25 needed for maximal entanglement: the gate is in
the right class but only weakly entangling at the best operating point found.
Scanning further does not settle it either - the invariants wander through the
classes as the gate time grows:

| Omega | T (ns) | G1 | \|G2\| |
|---|---|---|---|
| 0.02 | 1000 | 0.287 | 0.950 |
| 0.02 | 2000 | -0.428 | 2.017 |
| 0.02 | 4000 | 0.027 | 0.098 |
| 0.05 | 4000 | -0.258 | 1.545 |

Finding a CX therefore needs a proper two-parameter search over drive strength
and gate time with the leakage penalty, not a line scan. That has not been done,
and no CX is claimed.

## A units trap worth recording

Two constants describe the same anharmonicity in different units:

- `kAnharmonicity = -0.330` - used by the drive module
- `kAlpha = -2.0735` - used by the transmon and two-qubit modules

They differ by exactly `2*pi`. Both are labelled "GHz", but the drive module's
propagator applies `exp(-i H t)` with `t` in ns and no factor of 2*pi, so the
numbers are effectively **rad/ns**, not GHz.

The first cross-resonance measurement in this session used `kAlpha` while the
rest of the drive module uses `kAnharmonicity`, and reported `G1 = 0.2412`,
`|G2| = 0.103`. Re-measured with the module's own convention the same scan gives
`G1 = 0.1342`, `|G2| = 0.011` - a different gate. The reported numbers were
wrong because the constant was.

`test_units_convention` pins the relationship so the two cannot be silently
swapped again, and the drive module's numbers are documented as rad/ns.

## A compiled CX from the cross-resonance gate

The exchange gate cannot reach CX. The cross-resonance drive can, and this is
the sequence that gets there.

### The search

Two parameters, drive strength and gate time, on `kRealisticTransmon`
(alpha = 330 MHz, J = 20 MHz), with the objective

```
L = |G1 - 0.25|^2 + |G2|^2 + 10 * non_unitarity
```

over 2,806 points (46 drive strengths x 61 durations). The best point found:

| Omega (rad/ns) | T (ns) | G1 | \|G2\| | non-unitarity |
|---|---|---|---|
| 0.31 | 54.0 | 0.2239 | 0.147 | 2.96e-02 |

`G1 = 0.224` against the 0.25 that maximal entanglement requires, and
`|G2| = 0.147` against CX's 0. Close to the class, not exact.

### The compilation

The invariants only say the gate is in the right **class**. To get an actual CX,
local single-qubit rotations are allowed before and after, and 12 angles are
optimised by coordinate descent:

| stage | process fidelity to CX |
|---|---|
| raw CR evolution | 0.2207 |
| with local rotations | **0.9660** |

Against an ideal CX the compiled sequence gives conditional fidelity 0.9868,
leakage 1.86e-02, and operational infidelity 3.16e-02.

The raw fidelity of 0.22 is the important number in that table. It says the
local frame is wrong, not the gate: the same evolution, viewed through the right
local rotations, is a 97% CX. Without the 0.22 figure the 0.97 would be
uninterpretable - it could have been a gate that was already nearly a CX.

### What this is and is not

It **is** a CX built from the framework's own native interaction, with a
measured fidelity, leakage and duration, and it is checked against an ideal CX
rather than against an exchange-gate target.

It is **not** an optimised CX. The search was a coarse grid with a local
refinement in the compilation angles only; the drive strength and duration were
not refined, and decoherence was not included. The 54 ns gate at `T1 = 2000 ns`
would lose roughly 3% to decoherence on top of the 3% operational infidelity.

## The compiled CX under decoherence

The compiled sequence is `local` . `CR(Omega, T)` . `local`. The local rotations
are not free: they take time, and that time decoheres. Two models are reported -
instantaneous local rotations, and a 20 ns budget for them.

| T1 (ns) | tau_local = 0 | tau_local = 20 ns |
|---|---|---|
| infinite | 3.155e-02 | 3.155e-02 |
| 5000 | 4.252e-02 | 5.771e-02 |
| 2000 | 5.849e-02 | **9.492e-02** |
| 1000 | 8.425e-02 | 1.522e-01 |
| 500 | 1.327e-01 | 2.512e-01 |

(operational infidelity; conditional fidelity falls from 0.9868 to 0.9218 at
T1 = 2000 ns with the 20 ns budget.)

Two things to read out:

- **The gate degrades gracefully** in conditional fidelity: 0.987 to 0.922 at
  T1 = 2000 ns. It is the total error that triples, from 3.2e-02 to 9.5e-02.
- **The local rotations dominate the decoherence budget** at realistic T1. An
  80 ns budget for four single-qubit gates costs more than the 54 ns entangling
  segment does. Any claim about this CX that treats the compilation angles as
  free mathematical transformations is over-optimistic by roughly 60%.

### Metric definitions, kept distinct

The four numbers are not interchangeable:

| metric | definition | value at the operating point |
|---|---|---|
| process fidelity | `\|Tr(T^dag U)\|^2 / 16` on the 4-state subspace | 0.966015 |
| conditional ensemble fidelity | Haar average over the subspace, renormalised per state after projecting out leakage | 0.986827 |
| leakage | `1 - Tr[P E(rho)]` averaged | 1.803e-02 |
| operational infidelity | leakage + per-state rotation infidelity | 3.096e-02 |

The identity `leakage + (1 - conditional) = operational infidelity` holds to
2.4e-04 - the small gap is per-state averaging against a product of averages.
Process fidelity is **not** the same quantity as conditional fidelity: they
differ by 0.021 here because the process fidelity is not renormalised for
leakage.

### A bug the coherent limit caught

The first decohered implementation used `drive_lindblad`, which builds its
Hamiltonian from the drive envelope and therefore has **no cross-resonance term
at all** at `omega = 0`. It evolved a different system and gave a conditional
fidelity of 0.55 at T1 = 5000 ns - which looked like catastrophic decoherence
and was a missing Hamiltonian term.

The fix was to extract one `cr_hamiltonian` shared by both the unitary and the
Lindblad paths. `test_cr_lindblad_matches_propagator` now asserts they agree to
1e-4 in the coherent limit, which is the check that would have caught it first.

A second attempt failed the same way for a different reason: the local frames
were not exposed by `cx_from_cr`, so the decohered path compared a rotated gate
against an unrotated target. `CxCompilation` now carries `before` and `after`.

### Compilation stability

Ten independent random starts of the 12-angle optimiser all reach the same
answer: process fidelity between 0.965960 and 0.966016, a spread of 5.6e-05. The
0.966 is a genuine optimum of this objective, not a lucky start.

### Control sensitivity: the gate is sharp in timing

Holding the nominal local rotations fixed - what a laboratory sees after one
calibration - and perturbing drive strength and duration:

| timing error | op infidelity | relative to nominal |
|---|---|---|
| -2% | 6.165e-01 | 19.5x |
| -1% | 2.661e-01 | 8.4x |
| -0.5% | 1.173e-01 | 3.7x |
| 0 | 3.162e-02 | 1.0x |
| +0.5% | 2.864e-02 | 0.9x |
| +1% | 1.093e-01 | 3.5x |
| +2% | 4.337e-01 | 13.7x |

**A 1% timing error triples the error; 2% makes it an order of magnitude
worse.** Amplitude is far less critical: a 5% drive error costs 5.3e-02 against
1.1e-01 for 1% of timing.

So the gate needs timing control at the sub-percent level, which is demanding but
not unusual for a two-qubit gate. The asymmetry is the useful part: calibrate
the duration, not the amplitude.

### A better coherent optimum that is a worse gate

Searching directly on operational infidelity instead of on the invariants finds
`Omega = 0.36, T = 105 ns` at 1.99e-02, against 3.16e-02 for the nominal point -
38% better in the coherent limit.

It is the worse gate:

| point | coherent | 1% timing error | at T1 = 2000 ns, 20 ns local |
|---|---|---|---|
| Omega 0.31, T 54 ns | 3.162e-02 | 8.4x / 3.5x | **9.589e-02** |
| Omega 0.36, T 105 ns | **1.987e-02** | 28.4x / 23.0x | 1.129e-01 |

Three times more sensitive to timing, and 18% worse under decoherence because it
is twice as long. The nominal point wins on both counts that matter.

This is the case the review anticipated: a slightly worse optimum with a broad
acceptable window beats a sharp optimum needing extreme control. It also means
the original grid search optimised the wrong objective - it minimised invariant
distance, not operational infidelity - and the point it found was nonetheless the
better engineering choice, by luck rather than by design.

### The local rotations as real pulses: what they cost

The compiled local frames are ideal SU(2) operations. `CxCompilation` now also
carries the 12 angles, so a physical implementation can build pulses from them
rather than reverse-engineering the matrices. At the drive strength this gate
uses (`Omega = 0.31 rad/ns`, about 49 MHz):

| rotation | population flipped | leakage into \|2> |
|---|---|---|
| pi/2 | 0.4886 | 6.7e-03 |
| pi | 0.9844 | 1.0e-02 |
| 1.0 rad | 0.2253 | 2.1e-03 |

**A pi rotation leaks about 1%.** The compiled angles are

```
before: (0.787, -0.185, -0.847)  (0.887, -1.607, 0.016)
after: (-0.400, 0.186, 0.800)    (-0.037, 1.583, -0.800)
```

The four second angles, which are the ones that need a real pulse rather than a
virtual Z, are -0.185, -1.607, 0.186 and 1.583. **Two of them are near pi.** So
the local rotations roughly double the gate's own 1.9% leakage, on top of the
time they take.

That is the size of the idealisation. The decoherence study's 20 ns per pair was
a guess; from these angles the durations are about 0.6 ns for the small ones and
5.2 ns for the large ones, so roughly 12 ns total rather than 40.

### Not finished

The full pulse-level sequence - virtual Z, real X pulses, the CR segment, real X
pulses, virtual Z - is **not** implemented. The single-pulse cost above is
measured; the composed sequence is not. My attempt at composing it hit a matrix
shape bug extracting the per-qubit factors from the 9x9 frames, and rather than
ship an unverified composition I stopped at the measured single-pulse numbers.

So every decoherence figure in this document still assumes ideal local rotations
plus an idle budget. The single-pulse measurements say that assumption costs
roughly 2% extra leakage and 12 ns of time - a bound, not a measurement, until
the composition is built.

### The pulse-level composition: done, after three bugs

**Correction to the previous section.** The composition was abandoned as broken
and is now working. The three bugs found along the way were real, but the
failure that stopped it was a fourth: `su_pulse` already returns a full 9x9
operator, and wrapping it in `kron(..., i3)` made a 27x27 matrix.

An isolation ladder found it in one pass:

| layer | comparison | result |
|---|---|---|
| 1 | frames rebuilt from angles vs `cx.before` / `cx.after` | 2.2e-16 |
| 2 | `post * CR * pre` vs `cx.unitary` | 2.8e-16 |
| 3 | substitute `su_pulse` for the ideal Rx | 9.76e-01 |

Layers 1 and 2 exact, layer 3 broken, so the fault was in the pulse, not the
composition. The 9.76e-01 was itself misleading: most of it was a phase on the
unpopulated `|2>` level. Measured as gate fidelity rather than matrix distance,
the pulse version is 8.22e-02.

**The real number**, replacing the idle-budget estimate:

| frames | operational infidelity | leakage |
|---|---|---|
| ideal Rx | 3.162e-02 | 1.88e-02 |
| real pulses | **8.223e-02** | **6.703e-02** |

The local rotations roughly **double the gate error**, and essentially all of
the increase is leakage - 1.9% to 6.7%. The four pulses take 11.49 ns in total,
close to the 12 ns the angle sum predicted and well below the 40 ns the earlier
per-pair budget assumed.

### The earlier failure, kept for the record

Building the composed sequence - virtual Z, real X pulses, the CR segment, real X
pulses, virtual Z - was attempted and **abandoned**. The pieces that were
verified are kept; the composition is not shipped.

**What was established:**

- The ZXZ decomposition `Rz(a)Ry(b)Rz(c) = Rz(a+pi/2) Rx(b) Rz(c-pi/2)` holds to
  2e-16 over 27 angle triples, so only the middle rotation needs a pulse.
- `su_pulse` matches an ideal `Rx` to 4e-3 at the drive strength used (4e-2 for a
  pi/2 rotation), the deviation being anharmonicity leakage.

**What failed:** the composed channel returned an operational infidelity of 0.50
where the ideal-rotation version gives 0.032. Three defects were found and fixed
along the way - a missing `drive_h0` that left the levels degenerate, a frame
applied in the wrong order, and an `abs()` on the rotation angle that made every
negative angle rotate the wrong way (two of the four compiled angles are
negative) - and the result still did not agree.

The function was **removed** rather than shipped. A channel that returns 0.50
when the answer is 0.03 is worse than no channel: it looks like a result.

`virtual_rz` and the corrected `su_pulse` remain, both independently verified,
and `test_local_rotation_pulses` now also checks that a positive and a negative
rotation differ - the regression for the `abs()` bug.

### What this means for the numbers

Every decoherence figure in this document still assumes ideal local rotations
plus an idle budget. The single-pulse measurements bound that assumption at
roughly 2% extra leakage and 12 ns of time. The composed sequence would replace
that bound with a measurement; it does not exist yet.

### The complete noisy CX

Local frames as real pulses with decoherence, and the entangling segment under
the same Lindblad model. No free rotations, no uncharged time - the end of the
idealisation chain.

| T1 (ns) | conditional fidelity | leakage | operational infidelity |
|---|---|---|---|
| infinite | 0.9848 | 6.70e-02 | 8.223e-02 |
| 5000 | 0.9726 | 6.63e-02 | 9.187e-02 |
| 2000 | 0.9564 | 6.53e-02 | **1.060e-01** |
| 1000 | 0.9303 | 6.37e-02 | 1.288e-01 |
| 500 | 0.8813 | 6.05e-02 | 1.717e-01 |

Compare with the idle-budget estimate at T1 = 2000 ns, which gave 9.49e-02. The
complete model gives **1.06e-01**, 12% worse. The idle budget charged the pulses'
*time* but not their *leakage*: it put leakage at 1.82e-02 against 6.53e-02
here. Charging time alone underestimates a pulse that leaks.

### The chain, end to end

| stage | operational infidelity at T1 = 2000 ns |
|---|---|
| ideal rotations, no idle budget | 5.85e-02 |
| ideal rotations, 20 ns idle budget | 9.49e-02 |
| real pulses, coherent | 8.22e-02 |
| **real pulses, full Lindblad** | **1.06e-01** |

Each step removed an idealisation and each one cost error. The final figure is
the only one that has no free parameters left in the gate itself.

### The operating point was stale, and re-searching fixed it

The point `Omega = 0.31, T = 54 ns` was chosen while the local frames were still
ideal rotations. Once they became real pulses costing 6.7% leakage - more than
the entangling segment's own 1.9% - the optimum had no reason to stay put, and
it did not.

Re-searching on the real-pulse objective over drive strengths 0.30 to 0.80 and
durations 8 to 58 ns:

| point | coherent | at T1 = 2000 ns | 1% timing error |
|---|---|---|---|
| nominal (0.31, 54 ns) | 8.223e-02 | 1.060e-01 | 1.476e-01 |
| **re-searched (0.52, 30 ns)** | **4.783e-02** | **6.340e-02** | **1.167e-01** |

The re-searched point is **42% better coherently and 40% better at T1 = 2000 ns**.
It is a stronger drive over a shorter window, which is the direction the pulse
leakage pushes: shorter pulses leak less, and a stronger CR drive does the same
entangling work in less time.

The relative timing sensitivity is higher (2.4x against 1.8x), so the absolute
error under a 1% timing error is still lower but the margin is thinner. Unlike
the earlier ideal-rotation comparison, the sharper point is also the better one
here.

Both points are kept as named constants (`kCxNominal`, `kCxResearched`) so the
stale one is not quoted by accident.

### Final state of the CX

| quantity | value |
|---|---|
| process fidelity to CX, coherent | 0.978 |
| conditional fidelity, coherent | ~0.99 |
| leakage, coherent | 4.30e-02 |
| operational infidelity at T1 = 2000 ns | **6.34e-02** |
| gate duration | 30 ns CR + 12 ns pulses |
| timing tolerance | sub-percent |

This is a complete noisy gate with no free parameters in the gate itself. It is
not an optimised one: the search was a coarse grid, and the pulse amplitude was
held at 0.31 rather than searched.

### The pulse amplitude was the dimension that mattered

The (Omega, T) re-search held the pulse amplitude at 0.31. Searching it as a
third dimension is worth more than refining the other two:

| pulse amplitude | total duration | coherent | at T1 = 2000 ns | at T1 = 500 ns |
|---|---|---|---|---|
| 0.185 | 50.20 ns | **1.736e-02** | **3.373e-02** | **8.041e-02** |
| 0.200 | 48.68 ns | 3.237e-02 | 4.838e-02 | 9.403e-02 |
| 0.310 (previous) | 42.05 ns | 4.783e-02 | 6.340e-02 | 1.078e-01 |

**Nearly a factor of two better in every regime**, including decoherence, even
though the gate is 8 ns longer. The coherent gain outweighs the extra time.

That is the same lesson as the (Omega, T) re-search, one level down: the pulse
amplitude had been fixed while the thing it controls changed.

### The surface is rough, and that is physics

On a 0.005 grid the coherent error runs 5.4e-02 at 0.160, 2.3e-02 at 0.180,
1.7e-02 at 0.185, 3.2e-02 at 0.200 and 7.0e-02 at 0.220. That is not
integration error - 300, 1200 and 4800 substeps agree to six digits - it is the
pulse's spectral width moving across the anharmonicity as its duration changes.

Locally it is not razor-sharp: a 2% pulse-amplitude error moves the error from
1.736e-02 to between 1.69e-02 and 2.11e-02, about 20%. So the coarse grid's
roughness does not mean the gate needs extreme amplitude control - but it does
mean a coarse grid can miss the optimum by a factor of three, which is what
happened here.

### Final state

| quantity | value |
|---|---|
| process fidelity to CX, coherent | 0.983 |
| leakage, coherent | 2.2e-02 |
| operational infidelity at T1 = 2000 ns | **3.373e-02** |
| gate duration | 30 ns CR + 20 ns pulses |
| timing tolerance | sub-percent |

Against v3.63.0's 96.6% with free rotations, the complete noisy gate at
T1 = 2000 ns has gone from 1.06e-01 to **3.37e-02** - a factor of three, from
re-searching two dimensions that had been fixed while the model changed under
them.

### Joint refinement, and why the coarse grid lost

A coarse three-dimensional grid over drive strength (0.40 to 0.65 in 0.05 steps),
duration (20 to 40 ns in 4 ns steps) and pulse amplitude (0.15 to 0.25 in 0.01
steps) - 396 points - found only **3.66e-02**. That is worse than the fine
sequential point it was meant to improve on (1.736e-02).

The surface is rough enough that **resolution matters more than dimensionality**.
A 4 ns step in duration and a 0.05 step in drive strength simply step over the
optimum, and adding a third coarse dimension does not help.

Fine local refinement around the known good point - drive 0.48 to 0.56 in 0.01,
duration 26 to 34 ns in 1 ns, pulse amplitude 0.17 to 0.21 in 0.005, 729 points
- does help:

| point | coherent | at T1 = 2000 ns | at T1 = 500 ns |
|---|---|---|---|
| sequential (0.52, 30, 0.185) | 1.736e-02 | 3.373e-02 | 8.041e-02 |
| **joint local (0.50, 30, 0.185)** | **1.418e-02** | **3.049e-02** | **7.702e-02** |

A further 10% across every regime. The drive strength moved from 0.52 to 0.50
while duration and pulse amplitude stayed put - the sequential search had
already found the best values of those two, and only the drive strength had been
settled against a slightly stale neighbourhood.

### Final state

| quantity | value |
|---|---|
| process fidelity to CX, coherent | 0.986 |
| leakage, coherent | ~1.9e-02 |
| operational infidelity at T1 = 2000 ns | **3.049e-02** |
| gate duration | 30 ns CR + 20 ns pulses |
| timing tolerance | sub-percent |

From v3.63.0's 96.6% with free local rotations, the complete noisy gate at
T1 = 2000 ns has improved from 1.06e-01 to **3.05e-02** - a factor of 3.5, none
of it from new physics. All of it came from removing idealisations and then
re-optimising the parameters that had been fixed while the model changed.

## The number is a point solution, not a device specification

Every CX result since v3.63.0 was measured at `alpha = -2.0735 rad/ns` (330 MHz)
and `J = 0.1257 rad/ns` (20 MHz). Neither was fitted to hardware. Holding the
optimised operating point fixed and varying the device:

| J \ alpha | -1.26 | -1.57 | **-2.07** | -2.20 | -2.51 |
|---|---|---|---|---|---|
| 0.0314 | 1.902e-01 | 3.951e-01 | 9.148e-02 | 5.191e-02 | 6.607e-02 |
| 0.0628 | 1.728e-01 | 5.540e-01 | 6.090e-02 | 7.320e-02 | 1.276e-01 |
| 0.0942 | 2.486e-01 | 3.087e-01 | 3.005e-02 | 7.452e-02 | 1.316e-01 |
| **0.1257** | 3.101e-01 | 1.090e-01 | **1.546e-02** | 1.263e-01 | 1.288e-01 |

The tuned point is an **isolated spike**. Everywhere else the error is between
3e-02 and 5.5e-01 - two to thirty-five times worse. A 15% change in
anharmonicity, or a factor of four in coupling, destroys the gate.

### What that means

**3.05e-02 is not a specification.** It is the error at one parameter set, on a
surface that is rough in the device parameters as well as in the controls. The
gate as designed is a point solution.

This does not invalidate the earlier findings - the local-equivalence analysis,
the error budget, the scaling laws are all properties of the model, not of this
operating point. But it does bound what the CX number can be used for. It cannot
be quoted as "a CX at 3% error" without the device parameters attached, and it
says nothing about how a real device would perform, because the real device's
`alpha` and `J` will not be these values.

### What would fix it

A design that is optimised *over* a device distribution rather than at a point -
or one where the gate time tracks `pi/(2J)` so the gate follows the device rather
than assuming it. Neither has been attempted. The honest summary of the CX work
is: a complete, self-consistent, noisy gate at a nominal operating point, whose
performance is not robust to the device parameters that were never measured.

## No operating point makes this CX device-robust

The point-optimised design is a spike at `alpha = -2.07, J = 0.126`. The obvious
next question is whether some *other* operating point is robust across a
realistic device spread - `alpha` from 200 to 350 MHz, `J` from 5 to 20 MHz, 20
devices in all, with the local frames recompiled per device.

| design | mean over devices | worst case |
|---|---|---|
| point-optimised (0.50, 30, 0.185) | 1.92e-01 | 5.33e-01 |
| robust search (0.40, 35, 0.16) | 2.42e-01 | **2.84e-01** |
| gate time tracking `2.4 pi/(2J)` | 2.28e-01 | 4.50e-01 |

**None of them works.** Re-searching minimises the worst case from 53% to 28%,
but 28% is not a gate. The per-device breakdown at the robust point is uniformly
bad - every device lands between 18% and 28%, so the failure is not a few
outliers but the whole ensemble.

Making the gate time track `pi/(2J)` - the physically motivated fix, so the
pulse follows the coupling rather than assuming it - improves the mean slightly
and makes the worst case *worse*. It does not rescue the design.

### What that means

The CX result is a **point solution with no robust counterpart found**. The
honest statement is:

> At alpha = 330 MHz and J = 20 MHz, the compiled cross-resonance CX reaches
> 3.05e-02 operational infidelity at T1 = 2000 ns. Across a realistic spread of
> those two parameters it does not function: the best worst-case error found by
> any of three design strategies is 28%.

That is a real result, and a negative one. It says the gate as constructed is not
a device design; it is a demonstration that the compilation path works at a
chosen point.

### Why it fails, and what would be needed

The CR drive is at a fixed frequency and the gate runs for a fixed time. Both
depend on the device: the drive detuning from the target qubit sets the
conditional rate, and the anharmonicity sets the leakage. A design that worked
across devices would have to derive both from measured device parameters at
calibration time - a different kind of deliverable from a fixed operating point.

That is not attempted here, and the negative result above is the honest boundary
of the work.

## Correction: the CX is viable with per-device calibration

The previous section concluded that no operating point makes the gate
device-robust. That is true of a **fixed** operating point and it was the wrong
question.

Real hardware is calibrated per device. Deriving the drive strength, duration
and pulse amplitude from the measured `alpha` and `J` - which is what
`cx_calibrate` does - changes the answer:

| strategy | mean over 20 devices | worst case |
|---|---|---|
| one fixed point (tuned on one device) | 1.92e-01 | 5.33e-01 |
| **per-device calibration** | **3.35e-02** | **8.30e-02** |

Per-device calibrated error, by device:

| J \ alpha | -1.26 | -1.57 | -1.88 | -2.07 | -2.20 |
|---|---|---|---|---|---|
| 0.0314 | 4.29e-02 | 4.03e-02 | 2.90e-02 | 2.23e-02 | 1.79e-02 |
| 0.0628 | 2.53e-02 | 1.65e-02 | 5.39e-02 | 4.72e-03 | 8.59e-03 |
| 0.0942 | 3.32e-02 | 4.66e-02 | 3.52e-02 | 2.32e-02 | 2.41e-02 |
| 0.1257 | 7.71e-02 | 3.59e-02 | 8.30e-02 | 2.21e-02 | 2.88e-02 |

Worst case 8.3e-02, mean 3.4e-02. The gate is a viable device design provided it
is calibrated rather than assumed.

### The calibration needs refinement, not just a grid

A six-step grid alone gave 5.4e-02 on the device where 1.45e-02 is achievable -
the rough surface again. `cx_calibrate` therefore does a coarse grid followed by
three shrinking local passes. That is the same lesson as the joint search: on a
rough surface, resolution matters more than coverage.

### What this means for the earlier claim

The "point solution" framing was accurate about a fixed recipe and misleading
about the gate. The correct statement is:

> The compiled cross-resonance CX reaches 1.45e-02 coherently and 3.05e-02 at
> T1 = 2000 ns on a calibrated device. Across alpha 200-350 MHz and J 5-20 MHz,
> per-device calibration gives a worst case of 8.3e-02. A single fixed operating
> point does not transfer, so calibration is required, not optional.

### A derivative-free optimiser does not help here

The obvious next improvement is a proper optimiser instead of a grid. Tested,
it does not help, and the reason is instructive:

| method | mean over 20 devices | worst case |
|---|---|---|
| grid + three shrinking passes (shipped) | 3.35e-02 | **8.30e-02** |
| Nelder-Mead from a fixed simplex | 5.42e-02 | 2.33e-01 |
| coarse grid, then Nelder-Mead refine | **3.01e-02** | 8.67e-02 |

**Nelder-Mead alone is worse than the grid** - 5.4e-02 against 3.4e-02. It
converges to the nearest local minimum from wherever its simplex starts, and on
a surface this rough that is usually not the good one.

Grid-then-simplex recovers the mean (3.0e-02 against 3.4e-02) but the worst case
is slightly worse (8.7e-02 against 8.3e-02). Neither dominates, and the shipped
method is the better one where it matters - the worst device.

So the claim in the previous section, that "a better optimiser would improve it
further", was wrong. On a rough surface the search has to be broad before it is
local, and a simplex has no mechanism to be broad.

This is the third time in this project that a rough objective surface has
overturned the obvious optimisation strategy: the joint three-dimensional grid
lost to fine local refinement, the coarse pulse-amplitude grid missed the
optimum by 3x, and now a simplex loses to a grid. The surface is the thing to
understand, not the optimiser.

## Measuring the coupling instead of assuming it

`cx_calibrate` takes `J` and `alpha` as given. On real hardware they are measured,
and the loop was open. `estimate_coupling` closes half of it.

Starting in `|01>`, the population in `|10>` follows `sin^2(J T)`, so the first
half-transfer sits at `J T = pi/4`. Bisecting that crossing recovers `J` to
machine precision across a 4x range:

| J true | half-transfer | J estimated | relative error |
|---|---|---|---|
| 0.0314 | 25.0127 ns | 0.031400 | 3.9e-13 |
| 0.0628 | 12.5063 ns | 0.062800 | 3.9e-13 |
| 0.0942 | 8.3376 ns | 0.094200 | 3.9e-13 |
| 0.1257 | 6.2482 ns | 0.125700 | 3.9e-13 |

End to end - estimate `J` from simulated data, calibrate with the estimate, run
the gate - the result is a working CX, checked in `test_coupling_estimation`.

### An index bug worth recording

The first version of this returned exactly half the true coupling, every time.
The cause: it measured `U(3,0)` - `|00>` to `|10>` - which is identically zero
under an excitation-conserving exchange. The swap is `U(3,1)`, `|01>` to `|10>`.

A function that is always zero made the bisection march to its upper bound, and
the result was a clean, self-consistent, wrong number - a factor of two off with
no NaN and no warning. It was caught only by checking the estimator against
known inputs across a range, which is the same discipline the rest of this
project runs on.

### Still open

`alpha` is not estimated. The anharmonicity would be measured from the 1-2
transition or from the leakage resonance; that measurement is not implemented,
so `cx_calibrate` still assumes `alpha` is known.

### Estimating the anharmonicity

The other half of the loop. `alpha` cannot be read off a simple oscillation, but
it enters the `|11>` phase accumulated during a swap:

```
phase = 4 J^2 T / alpha   ->   alpha = 4 J^2 T / phase
```

so a measured phase and a measured `J` give `alpha`:

| alpha true | alpha estimated | relative error |
|---|---|---|
| -1.26 | -1.2913 | 2.5% |
| -1.88 | -1.9307 | 2.7% |
| -2.20 | -2.1889 | 0.5% |

Across J from 0.063 to 0.126 the error stays between 0.2% and 3.1%, typically
about 1.5%. That is much looser than `estimate_coupling`, which is exact by
construction, and it is looser because the relation is second-order perturbation
theory. Both facts are stated rather than averaged away.

### Two silent-default bugs on the way

The first attempt used `drive_iswap_11_phase(J, T)`, which has no `alpha`
parameter - it uses the default. Varying alpha changed nothing, and the phase
came out identical for every alpha tested. A function that ignores an argument
you think you are varying produces a perfectly consistent wrong answer.

The same pattern as `estimate_coupling`'s index bug: the estimator ran, returned
a number, and the number was wrong because an input was silently not used.
`test_anharmonicity_estimation` now checks the sign and the accuracy across
three values, which is what would catch it again.

### The loop, closed

```
estimate_coupling(J_true)        -> J    (machine precision)
estimate_anharmonicity(J, a)     -> alpha (about 1.5%)
cx_calibrate(J, alpha)           -> operating point
run the gate                     -> working CX
```

`test_anharmonicity_estimation` runs exactly that chain and asserts the result is
a usable gate. The two parameters that `cx_calibrate` used to assume are now
measured.

## The blind calibration experiment

Recovering `J` and `alpha` in isolation does not show that the calibration chain
works. The test is: estimate the parameters from simulated measurements,
calibrate using **only the estimates**, then run the gate on the **true** device.

| | median error | worst error |
|---|---|---|
| blind (estimated parameters) | 7.10e-02 | 3.08e-01 |
| true-parameter baseline (true parameters) | 2.31e-02 | 9.33e-02 |

**The calibration error costs a factor of three in the gate.** Zero failures and
no out-of-range estimates across 12 devices, but the precision does not survive
into gate performance.

### Why: the alpha error dominates

`J` is recovered to machine precision, so it contributes nothing. `alpha` is
recovered to about 5% at the realistic operating point, and the gate error is
several times more sensitive to `alpha` than to `J` - the anharmonicity sets the
leakage, and leakage is the dominant error term.

So the chain is sound and the weak link is one specific measurement.

### A validity map, not a single number

The `alpha` estimator inverts a perturbative relation, so its accuracy depends
on `J/|alpha|`:

| J/\|alpha\| | error | |
|---|---|---|
| 0.005 - 0.02 | 0.02 - 0.16% | good |
| 0.05 | 2.9% | usable |
| **0.061 (the realistic device)** | **5.45%** | the weak link |
| 0.13 | 13.8% | fails |

The earlier claim of "about 1.5%" was measured at `J = 0.0942` with `alpha`
between -1.26 and -2.20. The realistic device sits at `J = 0.1257,
alpha = -2.0735`, where the error is **5.45%**. Reporting the first number as the
estimator's accuracy was optimistic by 3.5x.

`test_alpha_estimator_validity` now pins the measured values at four points,
including that the realistic device is between 5% and 6% rather than under 5%.

### What this changes about the CX claim

The honest chain is:

> `J` is measured to machine precision; `alpha` to about 5% at the operating
> point of interest. Calibrating the CX from those estimates and running it on
> the true device gives a median error of 7.1e-02 against 2.3e-02 with perfect
> knowledge. **The calibration chain works; the anharmonicity measurement is
> what limits it.**

That is a narrower claim than "the loop is closed", and it is the one the
experiment supports.

## Measurement noise: the formula, the bias, and the gate

Everything above is model error - the simulator's deviation from the perturbative
relation. A real phase measurement adds noise and possibly an offset.

### The propagation formula checks out

`alpha = 4 J^2 T / phase`, so first order

```
sigma_alpha / |alpha| = sqrt( 4 (sigma_J/J)^2 + (sigma_phase/phase)^2 )
```

Monte Carlo at the realistic device (phase -0.361 rad):

| sigma_phase | measured spread | formula | ratio |
|---|---|---|---|
| 0.001 | 0.00287 | 0.00277 | 1.04 |
| 0.005 | 0.01442 | 0.01384 | 1.04 |
| 0.02 | 0.04971 | 0.05537 | 0.90 |
| 0.05 | 0.11587 | 0.13843 | 0.84 |

Good to 4% at small noise, 16% low at sigma_phase = 0.05 where the first-order
expansion runs out.

Note the factor of two on `J`: `alpha` goes as `J^2`, so a 1% coupling error is
a 2% anharmonicity error.

### The bias is worse than the noise

A systematic phase offset does not look noisy - it shifts the answer:

| offset | alpha estimated | shift |
|---|---|---|
| -0.02 rad | -2.0719 | +5.2% |
| 0 | -2.1866 | - |
| +0.02 rad | -2.3148 | -5.9% |

**A 0.02 rad offset is as large as the estimator's own model error.** It is also
invisible in the data: the estimate is perfectly self-consistent and the noise
is zero.

### From noise to the gate

Calibrating from noisy estimates and running on the true device:

| sigma_phase | median alpha error | median gate error | vs true-parameter baseline |
|---|---|---|---|
| 0 | 5.45% | 4.75e-02 | 3.4x |
| 0.005 | 7.1% | 4.93e-02 | 3.5x |
| 0.01 | 8.8% | 5.40e-02 | 3.9x |
| 0.02 | 12.4% | 7.15e-02 | 5.1x |
| 0.05 | 25.7% | 1.26e-01 | 9.0x |

At zero noise the model error already costs 3.4x the true-parameter baseline. Phase noise below
about 0.01 rad barely adds to that; above it, the gate error climbs roughly
linearly. The requirement for a 5% alpha estimate is a phase accurate to about
0.02 rad, and a *systematic* offset of that size does the same damage as noise
five times larger.

### What this does and does not say

It bounds what a real measurement would add. It does **not** make the model
experimental: every number here still comes from a simulated phase with an
imposed Gaussian. A real device's phase measurement has drift, crosstalk and
calibration-dependent systematics that this does not model.

## Identifiability: the factor of two is wrong

The review proposed propagating `J` uncertainty as `2 sigma_J/J`, since
`alpha = 4 J^2 T / phase` goes as `J^2`. Injecting a deliberate `J` error and
observing the recovered `alpha` shows the ratio is **1.00, not 2**:

| injected J error | alpha shift | ratio |
|---|---|---|
| 0.1% | 0.100% | 1.00 |
| 0.5% | 0.500% | 1.00 |
| 1% | 1.000% | 1.00 |
| 5% | 5.000% | 1.00 |

The reason: `T = pi/(2J)` is **derived from J**, not independent of it. So

```
alpha = 4 J^2 T / phase = 4 J^2 (pi/(2J)) / phase = 2 pi J / phase
```

which is linear in `J`. The `J^2` and the `1/J` in `T` cancel exactly.

The corrected relation is

```
sigma_alpha / |alpha| = sqrt( (sigma_J/J)^2 + (sigma_phase/phase)^2 )
```

`alpha_uncertainty` is corrected and the test now asserts the linear factor and
the injected-error ratio, rather than the quadratic one it previously asserted.

### Why the mistake survived a test

The previous test asserted `alpha_uncertainty(0.01, 0, phi) == 0.02` - it checked
the function against the formula I had written, not against the estimator. A test
of a formula against itself passes no matter which factor is in it. What caught
it was injecting a real error and measuring the response, which is the same
discipline the rest of the project runs on: compare against an independent
measurement, not against a restatement.

### Identifiability, stated

`phase = 4 J^2 T / alpha` does not determine `J` and `alpha` together - it
determines one given the other. The two-stage procedure (measure `J` from the
swap oscillation, then `alpha` from the phase) is what makes it identifiable, and
the two estimators share no assumption that would make their errors reinforce:
the `J` error propagates with factor 1, and it is independent of the phase noise.

## The perturbative relation has oscillatory corrections

The last check: does the measured phase respond with the sensitivity the
relation predicts? `phi = 4 J^2 T / alpha` implies `dphi/dalpha = -4 J^2 T / alpha^2`.

Finite difference of the simulated phase (step-converged: h = 1e-3 to 1e-6 all
give -1.7225e-01) against the prediction:

| alpha | measured dphi/da | predicted | ratio |
|---|---|---|---|
| -1.26 | -3.736e-01 | -4.975e-01 | 0.75 |
| -1.88 | -3.681e-01 | -2.235e-01 | 1.65 |
| -2.0735 | -1.723e-01 | -1.837e-01 | 0.94 |
| -2.20 | +4.1e-04 | -1.632e-01 | ~0 |

The derivative at alpha = -2.20 is essentially zero, and at -1.88 it is 65% too
large. The relation is not merely inaccurate by a constant - **its slope is
wrong, and in one place the sign is**.

### The reason

The ratio of measured phase to prediction is not a smooth function of alpha:

| alpha | phase | 4J^2T/a | ratio |
|---|---|---|---|
| -1.00 | -0.6902 | -0.7898 | 0.874 |
| -1.26 | -0.6391 | -0.6268 | 1.020 |
| -1.50 | -0.4917 | -0.5265 | 0.934 |
| -1.80 | -0.4490 | -0.4388 | 1.023 |
| -2.00 | -0.3798 | -0.3949 | 0.962 |
| -2.0735 | -0.3612 | -0.3809 | 0.948 |
| -2.20 | -0.3535 | -0.3590 | 0.985 |
| -2.50 | -0.3085 | -0.3159 | 0.977 |
| -3.00 | -0.2593 | -0.2633 | 0.985 |

It oscillates between 0.87 and 1.02 - about a 10% correction that changes sign.
The estimator inverts the smooth part of this relation, so its error samples the
oscillation. That is why the error is 0.5% at some alpha and 5.5% at others:
**it is not a smooth function of the parameters.**

### What it means

The earlier validity map (good to 1% below J/|alpha| = 0.02, 5.5% at the
realistic point, 14% at 0.13) is a slice through this oscillation rather than a
trend. A finer scan would show it wiggling, not decaying monotonically.

That does not change the practical conclusion - the estimator is usable at the
realistic operating point and not at strong coupling - but it changes what kind
of error it is. It is not a bias that could be calibrated away with a single
correction factor; it is a structure that would need a lookup, or a better
estimator that does not invert the perturbative form.

`test_phase_sensitivity` pins the behaviour: the derivative is within a factor
of two of the prediction but not within 10%, the correction is oscillatory, and
the slope near alpha = -2.2 is far from the prediction.

## An exact estimator, and it recovers the true-parameter baseline

The perturbative inversion is limited by oscillatory corrections. The fix is not
to correct for them but to stop being perturbative.

In the `{|11>, |20>, |02>}` block the exchange is

```
H = [[0, sqrt2 J, sqrt2 J], [sqrt2 J, alpha, 0], [sqrt2 J, 0, alpha]]
```

whose symmetric 2x2 block has splitting `Omega = sqrt(alpha^2 + 16 J^2)`. So the
`|11>` amplitude is exactly

```
A(T) = exp(-i alpha T/2) [ cos(Omega T/2) + i (alpha/Omega) sin(Omega T/2) ]
```

which matches the 9-level propagator to 1e-9. Inverting it:

| alpha | perturbative error | exact error |
|---|---|---|
| -1.00 | 14.4% | 0 |
| -1.26 | 1.9% | 0 |
| -1.88 | 1.2% | 0 |
| -2.0735 | 5.45% | 0 |
| -2.50 | 2.4% | 0 |

### Why matching the phase failed, and the amplitude works

A phase-matching inversion gives 10-18% errors even though the model is exact:
the `|11>` amplitude crosses zero, so `arg()` jumps by pi at some durations and
the inversion picks the wrong branch. Matching the **complex amplitude** removes
the ambiguity - the model is exact there and the match is unique.

### It recovers the true-parameter baseline

Blind calibration across 12 devices, calibrating from the estimated alpha:

| estimator | median gate error | worst |
|---|---|---|
| perturbative | 7.55e-02 | 3.02e-01 |
| **exact** | **2.24e-02** | **9.12e-02** |
| true-parameter baseline (true alpha) | 2.31e-02 | 9.33e-02 |

The exact estimator is at the true-parameter baseline level. The 3x cost of calibration error,
which was the finding of v3.82.0, is gone - it was a property of the estimator,
not of calibration.

### What this does not change

`J` still comes from the swap oscillation to machine precision, and the
identifiability argument is unchanged: the phase determines `alpha` given `J`,
and the two-stage procedure is what makes it identifiable.

The noise analysis is also unchanged in form - a noisy complex amplitude
perturbs the match the same way - but the systematic bias is now bounded by the
exact model rather than by a 5% perturbative error.

## Noise through the exact estimator

The map is `alpha -> A(alpha)` in the complex plane, so linear propagation gives

```
sigma_alpha / |alpha| = sigma_A / ( |dA/dalpha| * |alpha| )
```

with `|dA/dalpha| = 2.324e-01` at J = 0.1257, alpha = -2.0735. Monte Carlo at
N = 5000 with sigma_A = 1e-4 per component: measured spread 2.043e-04 against
2.076e-04 predicted, **ratio 0.984**.

A single-sample check is exact too: five random perturbations give
delta_alpha / prediction = 1.003, 0.997, 1.003, 0.998, 1.001.

### A Monte Carlo that lied at N = 200

The first run, at N = 200, gave a spread of 0.6x the prediction and I started
looking for a physical reason. There was none: at N = 5000 the ratio is 0.984.
The discrepancy was sampling noise in the estimate of a standard deviation from
200 points, plus a golden-section bracket wide enough to occasionally settle on
the wrong minimum.

The lesson is the same one the rest of the project runs on: a 40% discrepancy is
worth investigating, but the first thing to check is whether the measurement is
good enough to support the conclusion.

### The two uncertainties are not interchangeable

`alpha_uncertainty` (phase noise, perturbative estimator) and
`exact_alpha_uncertainty` (amplitude noise, exact estimator) are different
quantities. They are separate functions and both are tested, because using one
for the other would be a plausible-looking wrong number - the failure mode this
project keeps meeting.

## From measurement noise to the gate, with the exact estimator

The end of the chain: amplitude noise on the calibration measurement, through the
exact estimator, into the calibrated gate.

| sigma_A | median alpha error | median gate error | vs true-parameter baseline |
|---|---|---|---|
| 0 | 0 | 1.339e-02 | 1.00 |
| 1e-4 | 0.03% | 1.305e-02 | 0.97 |
| 1e-3 | 0.19% | 1.343e-02 | 1.00 |
| 1e-2 | 2.0% | 4.064e-02 | 3.04 |
| 3e-2 | 4.7% | 4.548e-02 | 3.40 |

**The tolerance is sigma_A ~ 1e-3.** Below it the gate sits at the true-parameter baseline (the
1.339e-02 coherent figure); by sigma_A = 1e-2 the error is three times worse.

That is a much tighter requirement than the perturbative estimator needed, and
it is the honest cost of the exact one: it inverts a steeper map, so it is more
sensitive to the amplitude measurement even though it is exact in the absence of
noise.

The practical statement is: the anharmonicity calibration needs a complex
amplitude measured to about 1e-3 for the gate to be unaffected.

## The tolerance is device-dependent, not universal

The v3.90.0 claim was "sigma_A ~ 1e-3 is the tolerance", measured at one device
(J = 0.1257, alpha = -2.0735). Tested across all 20 devices with a **paired**
comparison - calibrated minus true-parameter baseline, per device - it does not hold.

| sigma_A | median | p90 | p95 | worst |
|---|---|---|---|---|
| 1e-4 | 0 | 3.43e-03 | 5.08e-02 | 5.08e-02 |
| 1e-3 | 1.22e-03 | 5.21e-02 | 5.29e-02 | 5.29e-02 |
| 1e-2 | 8.95e-02 | 2.29e-01 | 2.50e-01 | 2.50e-01 |

The median at sigma_A = 1e-4 is exactly zero and p90 is 3.4e-3 - but p95 is
5.1e-2. A tail of devices is hurt even by tiny noise. Only the percentiles show
this; the median alone reads as "noise is irrelevant".

### Why: the sensitivity varies 117x

The tolerance is set by `|dA/dalpha|`, and that spans two orders of magnitude
across the ensemble: 5.0e-3 at J = 0.0314, alpha = -2.07 up to 5.8e-1. So
"sigma_A ~ 1e-3" is a statement about one device, not a measurement
specification.

The tail device is J = 0.0628, alpha = -1.88: `|A(alpha)|` has a **minimum**
near alpha = -1.86 (0.99107 there, 0.99141 at -1.88), so the amplitude barely
changes with alpha and the inversion is ill-conditioned. The estimator is
fragile exactly where the amplitude is flat.

### A bracket search is not good enough for the inversion

The first version of the ensemble study used a golden-section search in a
bracket around the true alpha, and produced p95 = 1.54e-01 at sigma_A = 1e-4 -
three times worse than the real number. `|A(alpha)|` is not unimodal, and the
bracket search lands on a different local minimum for some devices (alpha off by
2.7% on the tail device). The library's global scan does not.

That was a measurement artefact in the scratch program, not a property of the
estimator - but it would have been reported as "the tolerance fails at 1e-4" if
the bracket search had not been checked against the library.

### What this changes

The v3.90.0 statement should be read as:

> At J = 0.1257, alpha = -2.0735, a complex-amplitude noise of 1e-3 leaves the
> calibrated gate at the true-parameter baseline. Across 20 devices the median paired difference
> at 1e-3 is 1.2e-3, but p90 is 5.2e-2 - the tolerance is device-dependent
> because |dA/dalpha| varies by 117x.

A single tolerance number is not the right form for the result. The right form
is `sigma_alpha` from `exact_alpha_uncertainty`, evaluated per device.

## Shot count: how many measurements the tolerance needs

The review asked for the shot-count scaling. With a binomial model - N shots
estimate the population p = |A|^2 with variance p(1-p)/N, and the phase with
variance 1/N - both give amplitude noise:

```
sigma_A^2 = [ (1-p)/4 + p ] / N     ->     N = [ (1-p)/4 + p ] / sigma_A^2
```

Checked by binomial Monte Carlo: the measured spread matches the 1/sqrt(N) form
to 1% at N = 1000, 10000 and 100000.

| N | sigma_|A| | sigma_phi | sigma_A total |
|---|---|---|---|
| 1e4 | 8.2e-04 | 1.0e-02 | 1.0e-02 |
| 1e6 | 8.2e-05 | 1.0e-03 | 1.0e-03 |

**The phase term dominates by about 12x** at p = 0.973. The shot count is set by
the phase measurement, not the population - so improving the population
statistics buys almost nothing.

For sigma_A = 1e-3 at the realistic amplitude: **N = 9.8e5 shots**, about a
million.

### What the 1/sqrt(N) law does not cover

It holds for independent statistical noise only. A systematic error - the phase
offset that shifts alpha as much as the model error does - does not shrink with
N at all. So the shot count is a lower bound on the total measurement budget,
not the whole of it.

## Noise shape, anisotropy, systematic bias, repeatability

### Shape does not matter, variance does

Gaussian and bounded (uniform, matched variance) noise at sigma = 1e-3:

| noise | median rel err | p90 | p95 |
|---|---|---|---|
| gaussian | 1.45e-03 | 3.38e-03 | 3.86e-03 |
| bounded | 1.69e-03 | 3.38e-03 | 3.62e-03 |

Indistinguishable within the scatter. The tolerance is a statement about the
variance, not about the distribution - which is what linear propagation predicts.

### The sensitivity is isotropic

| noise | median rel err |
|---|---|
| complex (both quadratures) | 1.45e-03 |
| amplitude only | 9.65e-04 |
| phase only | 9.65e-04 |

Amplitude-only and phase-only are **equal** (ratio 1.000), and complex noise is
sqrt(2) larger - exactly what independent quadratures give.

**Correction.** A first measurement said amplitude-only noise was 3x less
damaging. That was a bug in the scratch program: it wrote
`(mod+g(rng))*cos(ph), (mod+g(rng))*sin(ph)`, drawing two *independent* noises,
so the "amplitude only" case was not amplitude-only. It is now measured with a
single draw and the result is isotropic.

### Systematic amplitude offset

| offset | alpha shift |
|---|---|
| 1e-3 | 0.07% |
| 1e-2 | 0.60% |

Smaller than the noise of the same magnitude (which gives 1.45e-3 median at
1e-3). Unlike the phase offset measured against the perturbative estimator -
where 0.02 rad was as large as the model error - the amplitude bias is the
milder failure mode here.

### Repeatability

Eight independent seeds at sigma = 1e-3: per-seed medians from 1.21e-03 to
1.69e-03, a ratio of 1.40. The values cluster on a few discrete levels because
the global scan's grid (5e-4 in alpha) quantises the estimate.

## Control tolerances at the calibrated point

"Timing tolerance is sub-percent" was stated early and never measured at the
calibrated operating point. Measured now, with the two amplitude tolerances for
comparison (J = 0.1257, alpha = -2.0735, base error 1.402e-02):

| rel error | timing | drive amplitude | pulse amplitude |
|---|---|---|---|
| 0.1% | 1.31e-02 | 1.40e-02 | 1.39e-02 |
| 0.5% | 1.93e-02 | 1.40e-02 | 1.37e-02 |
| 1% | **4.69e-02** | 1.42e-02 | 1.35e-02 |
| 2% | 1.98e-01 | 1.53e-02 | 1.39e-02 |
| 5% | 1.57e-01 | 2.46e-02 | 1.93e-02 |

**Timing is the only sharp control.** A 1% timing error costs 3.3x the base
error; 2% costs 14x. The drive amplitude and the pulse amplitude are forgiving:
5% on either still leaves the gate at 2.5e-02 and 1.9e-02.

So the sub-percent claim is right, and it is the timing that carries it - not
the amplitudes, which was not obvious.

Two details worth noting: the timing error is **not monotone** (2% gives 1.98e-01
but 5% gives 1.57e-01 - the error oscillates as the gate time moves through the
landscape), and a 1% *pulse-amplitude* error actually gives a slightly *lower*
error than the nominal point (1.35e-02 against 1.40e-02), so the calibrated
optimum is not exact in that coordinate.

## The calibrated CX with decoherence

Every earlier decohered figure was measured at a hand-picked operating point.
This is the gate at the point the calibration procedure produced, with the
Lindblad model active.

At the reference device (J = 0.1257, alpha = -2.0735), calibrated point
T = 30.0, Omega = 0.503, pulse amplitude 0.182:

| T1 (ns) | op infidelity | conditional | leakage |
|---|---|---|---|
| 5000 | 1.98e-02 | 0.9929 | 1.28e-02 |
| **2000** | **2.94e-02** | 0.9841 | 1.37e-02 |
| 1000 | 4.51e-02 | 0.9696 | 1.52e-02 |
| 500 | 7.54e-02 | 0.9414 | 1.79e-02 |

The calibrated point gives 2.94e-02 at T1 = 2000, matching the hand-tuned
2.98e-02 - the calibration chain lands on a point as good as the one found by
direct optimisation.

These numbers are 2.6% better than the 3.02e-02 of v3.95.0: the v3.98.0 grid
refinement moved the calibrated point slightly (pulse amplitude 0.182 to 0.185).
A doc-code consistency test caught the difference - the document still carried
the old value.

Across all 20 devices at T1 = 2000, calibrated:

| median | p90 | worst |
|---|---|---|
| 7.48e-02 | 1.16e-01 | 1.73e-01 |

So the 2.94e-02 figure is the reference device; the ensemble median is 7.5e-02
and the worst device is 1.7e-01. The device spread dominates the decohered
number in the same way it did the coherent one.

## Does decoherence move the optimum?

`cx_calibrate` optimises the coherent error. Under decoherence a shorter gate
should be favoured, so the optimum might shift. It does not:

| T1 (ns) | best T | error at best |
|---|---|---|
| 2000 | 30 | 2.98e-02 |
| 500 | 30 | 7.59e-02 |
| 200 | 30 | 1.58e-01 |

The coherent optimum (T = 30) is also the decohered optimum, at every T1
tested, down to 200 ns.

The reason is the sharpness of the coherent structure: moving T by 2 ns takes the
error from 3e-2 to 0.1-0.2, a factor of 5-7, while the decoherence contribution
at T1 = 2000 over that time is tiny by comparison. Decoherence would have to be
far harsher than T1 = 200 ns to move the optimum.

So the calibration needs no decohered objective - a useful negative result,
because the alternative (optimising the Lindblad channel inside the calibration
loop) would be far more expensive.

## A claims audit, and one overstatement

Re-measuring every headline number in STATUS.md against the code:

| claim | measured |
|---|---|
| coherent op_infid 1.45e-02 | 1.451e-02 |
| leakage 1.31e-02 | 1.308e-02 |
| process fidelity 0.985 | 0.9850 |
| raw process fidelity 0.21 | 0.2092 |
| exchange G2 0.98 / 0.70 | 0.977 / 0.703 |
| shots for sigma_A = 1e-3: 9.8e5 | 9.799e5 |
| \|dA/dalpha\| spread 117x | 117x |
| J recovered "exact" | 3.9e-13 |
| **alpha recovered "exact"** | **2.4e-05** |

Everything matched except the last: alpha is recovered to the **scan grid
resolution**, not to machine precision. The grid step is 5e-4 in alpha (2.4e-4
relative at the reference), and the realistic alpha = to_angular(-0.330) is not
on a grid point.

The 20-device ensemble had hidden this: those alpha values (-1.26, -1.57, -1.88,
-2.07, -2.20) all fall exactly on grid points, so the ensemble mean error came
out 4e-17 and the claim looked true.

### Fixed

`estimate_anharmonicity_exact` now refines locally inside a bracket of one grid
step around the scan minimum. The scan has already found the global minimum, so
a narrow bracket is safe - unlike the wide bracket that failed in the earlier
scratch program. Recovery goes from 2.4e-05 to 5.5e-09.

`test_exact_estimator_grid_refinement` asserts it.

## The blind calibration benchmark

30 devices drawn from alpha uniform in [-2.20, -1.26] rad/ns (200-350 MHz) and
J uniform in [0.0314, 0.1257] (5-20 MHz), seed 2024, **alpha drawn first then J**
- the order matters: drawing J first gives a different device set and a median of
5.26e-02 instead of 5.43e-02. Every pipeline is blind to
the true parameters and sees only noisy measurements. One shot budget:
sigma_A = 1e-3, which is 9.8e5 shots per device.

**These are one ensemble.** The five-ensemble means (v4.10.0) are 1.94e-01 for
nominal, 4.62e-02 for this pipeline and 3.57e-02 for the true-parameter baseline, with a 16-21%
spread on the median between ensembles. The single-ensemble numbers below are a
draw from that distribution, not the number to quote - the table is kept because
it is what v3.99.0 reported, and the ensemble spread was not known then.

| pipeline | median | p90 | p95 | worst | frac < 0.05 |
|---|---|---|---|---|---|
| nominal (no calibration) | 2.41e-01 | 3.51e-01 | 3.80e-01 | 4.15e-01 | 0.00 |
| swap only (J measured, alpha nominal) | 3.03e-01 | 4.57e-01 | 4.76e-01 | 5.69e-01 | 0.07 |
| sweep T (12-point gate-time sweep) | 2.24e-01 | 3.16e-01 | 3.38e-01 | 3.73e-01 | 0.10 |
| **this pipeline (J + alpha + cx_calibrate)** | **5.43e-02** | **2.12e-01** | **2.31e-01** | **3.32e-01** | **0.50** |
| true-parameter baseline (true parameters) | 4.15e-02 | 9.62e-02 | 1.24e-01 | 1.32e-01 | 0.57 |
| this pipeline, +1% drift in alpha and J | 6.41e-02 | 2.03e-01 | 2.13e-01 | 3.27e-01 | 0.37 |

Zero calibration failures and zero wrong-branch inversions out of 30 devices.
Calibration cost about 1.4 s per device, dominated by `cx_calibrate` (the
measurement itself is one propagation).

### What it shows

- Against **no calibration** the pipeline is 4.4x better at the median
  (5.4e-02 against 2.4e-01) and lifts the fraction below 0.05 from 0.00 to 0.50.
- Against a **gate-time sweep** - the conventional approach - it is 4.1x better
  at the median and 5x at the threshold (0.50 against 0.10).
- **Measuring J alone makes things worse than not calibrating** (3.03e-01
  against 2.41e-01): re-deriving the operating point from a measured J while
  assuming a nominal alpha moves the point off the nominal optimum and does not
  land on the true one. Half a calibration is worse than none.
- The gap to the **true-parameter baseline** is 1.3x at the median (5.43e-02 against 4.15e-02)
  and larger in the tail (p95 2.31e-01 against 1.24e-01): the measurement noise
  costs most where the device is worst.
- A **1% drift** in both parameters after calibration costs 18% at the median
  (6.41e-02 against 5.43e-02) and 26% at the threshold.

### A bug the benchmark found

The noisy estimator flagged **12 of 30 devices invalid** on the first run. Its
validity test was `residual < 1e-3` - inherited from the noiseless estimator -
but with sigma_A = 1e-3 the residual after the best fit *is* about 1e-3, so half
the good estimates were reported as failures. Validity is now compared with the
noise: `residual < max(1e-3, 5 sigma_A)`. After the fix: zero failures.

The benchmark is what surfaced it. Every unit test of the estimator used a
single device and never looked at the validity flag across a population.

## The baseline that nearly wins: direct search on the gate error

The comparison above is between calibration pipelines. The harder baseline is
not a pipeline at all - it is searching the gate error directly, which is what a
laboratory does when it sweeps parameters and keeps the best.

Random search over (Omega, T, pulse amplitude) on the measured gate error,
30 devices, same seed:

| evaluations | median | p90 | frac < 0.05 |
|---|---|---|---|
| 12 | 1.35e-01 | 2.47e-01 | 0.10 |
| 30 | 9.11e-02 | 1.96e-01 | 0.17 |
| 100 | 7.53e-02 | 1.37e-01 | 0.30 |
| 300 | 5.72e-02 | **1.02e-01** | 0.43 |
| this pipeline (2 measurements) | **5.43e-02** | 2.12e-01 | **0.50** |

**The direct search reaches the same median at about 300 evaluations, and beats
this pipeline in the tail** (p90 1.02e-01 against 2.12e-01). The pipeline is
still ahead at the median and at the threshold (50% of devices below 0.05
against 43%), but the tail is worse.

### What that means

Two things, both worth stating:

1. **Cost.** The pipeline needs 2 parameter measurements; the direct search needs
   ~300 gate measurements to match the median. If a gate measurement costs
   comparable shots, the pipeline is two orders of magnitude cheaper for the same
   median.

2. **Tail.** The tail is where the pipeline is weak, and it is weak for a
   specific reason: the noise tolerance is device-dependent (|dA/dalpha| spans
   117x). A device with small |dA/dalpha| gets a bad alpha estimate and lands
   badly, whereas a direct search never trusts the estimate - it just measures
   the gate.

So the honest summary is not "the pipeline wins". It is: **the pipeline gets the
same median for ~150x fewer measurements, and a worse tail.** A hybrid - the
model-based point, then a small number of direct evaluations to check it - is
the obvious next design and has not been tried.

## The hybrid, on held-out devices

Model-based prediction, then a local measurement-based correction: evaluate the
predicted point and a 12-point local set around it on the device, keep the best.
`cx_calibrate_hybrid` in the library.

Held-out devices (seed 7777, N = 20 - a different set from the 30 used for the
v4.0.0 headline):

| method | median | p90 | worst | frac < 0.05 | evals |
|---|---|---|---|---|---|
| model only | 4.31e-02 | 1.29e-01 | 2.43e-01 | 0.60 | 0 |
| + verify (1 eval) | 4.31e-02 | 1.29e-01 | 2.43e-01 | 0.60 | 1 |
| **+ local set (hybrid)** | **3.40e-02** | 1.29e-01 | **1.30e-01** | **0.65** | 13 |
| direct search, K = 13 | 1.35e-01 | 2.45e-01 | - | 0.00 | 13 |
| direct search, K = 50 | 9.02e-02 | 1.50e-01 | - | 0.10 | 50 |
| direct search, K = 300 | 5.45e-02 | 1.12e-01 | - | 0.50 | 300 |

**The hybrid halves the worst case** (2.43e-01 to 1.30e-01) and improves the
median, at 13 evaluations. Against direct search at the same 13 evaluations it is
4x better at the median; against direct search at 300 evaluations it is still
better at the median and the threshold, though direct search has the slightly
better p90 (1.12e-01 against 1.29e-01).

### The ablation

Verification alone - evaluating the predicted point without any candidates -
changes nothing, because a single evaluation cannot move the point. The gain is
in the candidate set. That is the component worth keeping.

### One caveat the review raised

"Evaluate the final gate on fresh measurements, not the ones used to select the
operating point." In this simulation the gate error is deterministic, so
selecting the best of 13 candidates carries no selection bias. With a noisy gate
measurement it would, and the reported number would be optimistic by roughly the
spread over the candidates. That is the first thing that would change on real
hardware, and the reason `cx_calibrate_hybrid` takes the measurement as a
callback rather than computing it.

## What the tail actually is

The v4.0.0 label "device-dependent noise tolerance" was a description, not a
cause. The nine tail devices (mine > 0.1) split three ways:

| cause | count | signature |
|---|---|---|
| intrinsic - the gate is hard on that device | 5 | true-parameter baseline also >= 0.087 |
| measurement - alpha error is large | 3 | alpha error 2e-02 to 6e-02 |
| conditioning - the calibration flips local minimum | 1 | alpha error 2.5e-03 but error 2.4x the true-parameter baseline |

The conditioning case is the interesting one: an alpha error of 0.25% is enough
for `cx_calibrate` to land on a different local minimum and cost 2.4x the gate
error. The candidate set in the hybrid is what fixes it - it does not need a
better alpha estimate.

## Selection bias with a noisy gate measurement

The hybrid picks the best of 13 candidates by measuring them. With a noisy gate
measurement that choice is biased toward points that happened to look good. The
v4.1.0 result was measured with a deterministic gate error, so it has no such
bias - this quantifies what would happen with one.

Relative noise on the measured gate error, averaged over the 20 held-out devices:

| rel noise | reported | true | bias | true error of the clean choice |
|---|---|---|---|---|
| 0 | 6.64e-02 | 6.64e-02 | 0 | 6.64e-02 |
| 1% | 6.62e-02 | 6.64e-02 | 1.55e-04 | 6.64e-02 |
| 5% | 6.56e-02 | 6.64e-02 | 7.77e-04 | 6.64e-02 |
| 10% | 6.47e-02 | 6.69e-02 | 2.19e-03 | 6.64e-02 |

**The bias is real and small**: 0.2% of the value at 1% noise, 3.3% at 10%. And
the true error of the point actually chosen stays at the clean value up to 5%
noise - the candidate set is dense enough that a noisy choice still lands on a
good point.

So the deterministic result of v4.1.0 is not much flattered by the missing noise.
What it does mean is that a real report should quote the **fresh** measurement,
not the best of the selection set - the difference is the bias column.

### What would change it

The bias grows with the number of candidates and with the noise. At 13 candidates
and 1% noise it is negligible; a larger candidate set at higher noise would need
the fresh-measurement rule to be enforced rather than noted.

## The fresh-measurement rule, enforced

The v4.2.0 bias estimate is turned into a design constraint: after the hybrid
picks its point, evaluate it once more on an independent measurement and report
that number.

| rel noise | reported (best of 13) | fresh evaluation | true of chosen |
|---|---|---|---|
| 0 | 6.64e-02 | 6.64e-02 | 6.64e-02 |
| 1% | 6.60e-02 | 6.65e-02 | 6.64e-02 |
| 5% | 6.43e-02 | 6.68e-02 | 6.64e-02 |

The fresh value tracks the true error of the chosen point (6.65e-02 against
6.64e-02 at 1% noise, 6.68e-02 against 6.64e-02 at 5%), while the best-of-13
number is optimistic by the bias of v4.2.0.

So the rule is not a formality: **report the fresh measurement, not the selection
minimum.** The difference is 0.6% of the value at 1% noise and 3.7% at 5% - small
enough that it would not change a conclusion here, large enough that it would in
a sharper comparison.

## Equal-budget sweep: hybrid against direct search

The review asked for several equal total budgets rather than one point. Held-out
devices (seed 7777, N = 20), both methods given the same number of evaluations:

| budget | hybrid median | hybrid p90 | direct median | direct p90 |
|---|---|---|---|---|
| 1 | 4.54e-02 | 2.06e-01 | 3.58e-01 | 5.37e-01 |
| 4 | 4.48e-02 | 1.56e-01 | 2.13e-01 | 3.00e-01 |
| 7 | 3.40e-02 | 1.42e-01 | 1.93e-01 | 2.65e-01 |
| 13 | 3.40e-02 | 1.10e-01 | 1.32e-01 | 2.53e-01 |
| 25 | 2.86e-02 | 1.10e-01 | 1.09e-01 | 2.05e-01 |
| 50 | 2.86e-02 | 1.10e-01 | 7.26e-02 | 1.58e-01 |

The hybrid wins at every budget, and the gap closes slowly: 7.9x at budget 1,
3.9x at 13, 2.5x at 50.

### The number that matters

The hybrid at **budget 1** - the model prediction alone, no correction - is
4.54e-02. Direct search needs about **300** evaluations to reach 5.45e-02.
So the model-based prediction is worth roughly 300 direct evaluations before any
correction is applied.

The correction adds less than the prediction: budgets 1 to 50 take the median
from 4.54e-02 to 2.86e-02, a factor of 1.6, while the prediction alone was worth
a factor of 8 over direct search at the same budget.

### What that says about the design

The value is in the model, not in the search. The hybrid is worth having because
it fixes the tail (worst case 2.43e-01 to 1.30e-01 at budget 13), not because it
improves the median much. A cheaper design that got the tail without the model
would not exist; a cheaper design that got the median without the model would
need ~300 evaluations.

## Adaptive stopping: expand only when verification fails

The last piece of the hybrid design: verify the prediction, and spend the local
candidate set only if it misses a target. `cx_calibrate_hybrid` takes an optional
`target`.

| target | mean evals | stopped early | median | p90 | worst |
|---|---|---|---|---|---|
| 0.03 | 7.6 | 9/20 | 4.18e-02 | 1.28e-01 | 1.45e-01 |
| 0.05 | 5.8 | 12/20 | 4.54e-02 | 1.28e-01 | 1.45e-01 |
| 0.08 | 4.6 | 14/20 | 4.54e-02 | 1.28e-01 | 1.45e-01 |
| fixed 13 | 13 | - | 3.40e-02 | 1.10e-01 | 1.30e-01 |

**A trade, not a free win.** At target 0.05 the mean cost falls from 13
evaluations to 5.8 and 12 of 20 devices stop at the first check, but the median
rises from 3.40e-02 to 4.54e-02 and the worst from 1.30e-01 to 1.45e-01.

So the stopping rule is worth using when an evaluation is expensive and a
slightly worse gate is acceptable. If the budget allows the full set, the full
set is better - which is the opposite of what a stopping rule is usually for.

The reason is that the verification measures the *predicted* point, and the
prediction is wrong on exactly the devices the candidate set would have fixed.
Stopping early keeps the bad prediction on those devices.

## A guard against a stale status document

STATUS.md has gone stale three times: two numbers carried over from a superseded
operating point (v3.76.0), a superseded estimator described as current (v3.89.0),
and a structure that had absorbed ten finished results into its Open section
(v3.97.0). Each time the document was accurate when written and decayed as the
work moved on.

`test_status_doc_matches_code` re-measures the headline numbers and requires
them to appear in STATUS.md as written:

- the coherent operational infidelity and the leakage at the calibrated point
- the shot count for sigma_A = 1e-3, written as `9.8e5`
- the |dA/dalpha| spread, written as `117x`

Checked that it fires: changing `1.45e-02` to `9.99e-02` in STATUS.md fails the
test, restoring it passes.

It is a partial guard - it covers four numbers, not every claim in the document,
and it cannot catch a claim that is worded correctly but argued wrongly. But it
would have caught all three of the past failures.

## Candidate-set shape: no clear improvement

Timing is 3.3x sharper than drive amplitude, so a candidate set concentrated on
T might be expected to beat the current mixed grid. Tested at the same budget
(13 evaluations) on the held-out devices (seed 7777, J drawn first then alpha):

| candidate set | median | p90 | worst |
|---|---|---|---|
| current grid (T and Omega, 12 offsets) | 4.18e-02 | 1.28e-01 | **1.45e-01** |
| T only (12 offsets) | 4.48e-02 | 1.75e-01 | 1.92e-01 |
| Omega only (6 offsets) | **4.00e-02** | 1.27e-01 | 1.75e-01 |

**No clear winner.** T-only is worse on every statistic, which is the opposite of
what the timing sensitivity would suggest. Omega-only has a slightly better
median and the same p90, but a worse worst case.

So the current mixed grid is kept. The timing sensitivity is about the *control*
(a 1% error in T costs 3.3x a 1% error in Omega); it does not mean the
calibration's residual error is mostly in T.

### A reminder about the draw order

The first run of this comparison gave completely different numbers (6.39e-02 for
the grid) because the devices were drawn alpha-first instead of J-first - the
same trap documented at v4.8.0, met again two releases later. With the correct
order the grid reproduces the 4.18e-02 of the v4.1.0 hybrid run exactly.

## Structural reproducibility, and what it changes

The draw-order bug was not a documentation problem: two programs both saying
"seed 2024, 30 devices" measured different populations. The fix is
`include/qhal/ensemble.hpp` - a counter-based generator keyed by
`(master_seed, device_id, parameter_id)`:

- `generate_device_ensemble(seed, count)` - each parameter keyed independently,
  so the order a caller reads them cannot matter
- `ensemble_fingerprint()` - a 16-hex hash of every device, to record with a
  result
- `noise_seed(seed, device, purpose)` - noise streams independent of the
  parameters

Adding a new parameter cannot change an existing one, which the stateful
`mt19937` draw could not promise.

## Confidence intervals across five ensembles

Every earlier benchmark used one 30-device ensemble. Five ensembles
(seeds 2024, 7777, 101, 202, 303):

| pipeline | mean median | sd | se | spread |
|---|---|---|---|---|
| nominal | 1.94e-01 | 4.12e-02 | 1.84e-02 | 21% |
| **mine** | **4.62e-02** | 7.53e-03 | 3.37e-03 | 16% |
| true-parameter baseline | 3.57e-02 | 7.31e-03 | 3.27e-03 | 20% |

| comparison | difference | significance |
|---|---|---|
| nominal - mine | 1.48e-01 +/- 1.87e-02 | **7.9 sigma** |
| mine - true-parameter baseline | 1.05e-02 +/- 4.69e-03 | **2.2 sigma** |

**The calibration gain is solid; the gap to the true-parameter baseline is not.** A single
ensemble has a 16% spread on the median, so a 1.3x difference cannot be
resolved from one draw. The honest benchmark claim is: calibration beats no
calibration at 7.9 sigma, and the residual gap to the true-parameter baseline is suggestive but
not established.

## Control uncertainty, and why the candidate set was too narrow

The covariance argument is `sigma_E^2 = grad E^T Sigma grad E`: sensitivity
alone does not allocate candidates, sensitivity times control uncertainty does.
Measured over 150 devices, the prediction error of the operating point:

| | mean | sd | p5 | p95 | max |
|---|---|---|---|---|---|
| dT (ns) | +1.76 | **14.95** | -15.88 | +23.30 | 78.39 |
| dOmega | +0.006 | **0.109** | -0.18 | +0.18 | 0.465 |

0 of 150 predictions coincide with the true-parameter baseline point. The hybrid's candidate set
(+-2/+-4 ns, +-0.03 Omega) is **an order of magnitude narrower than the actual
spread**. The reason the spread is large is the conditioning cause from the tail
diagnosis: the optimum jumps between local minima as alpha moves, so a small
alpha error can move the optimal T by tens of ns.

### A wider set helps the tail

At the same budget (13 evaluations, held-out seed 7777, 20 devices):

| set | median | p90 | worst |
|---|---|---|---|
| current (+-4 ns, +-0.03) | 3.99e-02 | 8.57e-02 | 2.24e-01 |
| **wide (+-16 ns, +-0.11)** | 3.96e-02 | 9.19e-02 | **1.59e-01** |
| wider (+-20 ns, +-0.15) | 4.70e-02 | 8.94e-02 | 1.54e-01 |

Matching the candidate width to the measured spread leaves the median unchanged
and improves the worst case by 29%. One ensemble and one noise seed - suggestive,
not established.

## The wide candidate set does not survive the ensemble test

v4.10.0 reported that a candidate set matched to the measured control spread
(+-16 ns, +-0.11) improved the worst case by 29% - from one ensemble and one
noise seed. Repeated across five ensembles (150 devices, noise from
`noise_seed(seed, device, 1)`):

| set | median mean | se | worst mean | se |
|---|---|---|---|---|
| current (+-4 ns, +-0.03) | 3.911e-02 | 3.33e-03 | 1.879e-01 | 3.70e-02 |
| wide (+-16 ns, +-0.11) | 3.819e-02 | 1.37e-03 | 1.453e-01 | 2.53e-02 |
| wider (+-20 ns, +-0.15) | 3.842e-02 | 2.77e-03 | 1.370e-01 | 7.26e-03 |

| comparison | difference | significance |
|---|---|---|
| current - wide, worst | 4.26e-02 +/- 4.48e-02 | **1.0 sigma** |
| current - wider, worst | 5.09e-02 +/- 3.77e-02 | **1.4 sigma** |
| current - wide, median | 9.2e-04 | not significant |

**The 29% improvement was noise.** With one ensemble the worst case varies from
1.20e-01 to 3.16e-01 across ensembles for the *same* candidate set - a factor of
2.6 - so a 29% difference from one draw means nothing.

The current candidate set stays. The measured control uncertainty (sd 14.95 ns
in T) is real, but the argument that it implies a wider set does not follow
empirically: the wide set's median is no better and its worst-case gain is
within the ensemble spread.

### What this says about the method

This is the second time in three releases that a single-ensemble result failed
the ensemble test (the first was the mine-versus-true-parameter baseline gap, 2.2 sigma). The
pattern is consistent: a 30-device ensemble has a 16-21% spread on the median
and a factor of 2.6 on the worst case, so single-ensemble comparisons can only
resolve effects larger than that.

Any future candidate-set or calibration claim should come with the five-ensemble
interval from the start.

## The hybrid's tail claim does not survive the ensemble test either

The v4.1.0 result - the hybrid halves the worst case, 2.43e-01 to 1.30e-01 -
came from one ensemble of 20 devices. Repeated across five ensembles of 30
devices (150 devices, noise from `noise_seed(seed, device, 1)`):

| | median mean | se | worst mean | se |
|---|---|---|---|---|
| model only | 4.300e-02 | 3.52e-03 | 2.710e-01 | 4.69e-02 |
| hybrid (13 evals) | 3.774e-02 | 3.93e-03 | 1.879e-01 | 3.70e-02 |

| comparison | difference | significance |
|---|---|---|
| median, model - hybrid | 5.26e-03 +/- 5.28e-03 | **1.0 sigma** |
| worst, model - hybrid | 8.31e-02 +/- 5.97e-02 | **1.4 sigma** |

The direction is consistent with v4.1.0 - the hybrid is better on both - but at
five ensembles the difference is not resolved.

### What that leaves standing

Of the calibration claims, only one survives the five-ensemble test:

| claim | significance |
|---|---|
| calibration beats no calibration | **7.9 sigma** |
| gap to true-parameter baseline | 2.2 sigma - not established |
| wide candidate set | 1.0-1.4 sigma - not established |
| hybrid halves the tail | 1.0-1.4 sigma - not established |

So the honest summary of the calibration work is narrower than it was two
releases ago: **the model-based calibration is clearly better than not
calibrating, and the refinements on top of it (the hybrid, the wider set, the
distance to the true-parameter baseline) are not resolved at 150 devices.**

### This is a power problem, not a refutation

The hybrid's median is lower on 5 of 5 ensembles (2.81 vs 3.67, 3.12 vs 3.51,
5.07 vs 5.42, 3.88 vs 4.74, 3.99 vs 4.17 e-02) and its worst case lower on 4 of
5. That is a consistent direction, not noise around zero - it is just too small
for five ensembles to certify. More ensembles, or more devices per ensemble,
would settle it; the claim is "not established", not "disproved".

## Twenty ensembles: the hybrid effect certifies

The five-ensemble test left the hybrid at 1.0-1.4 sigma. That was a power problem,
not a refutation - so the same comparison was run on 20 ensembles of 30 devices
(600 devices), using paired differences per ensemble (both methods run on the
same devices, so the ensemble-to-ensemble variation cancels):

| statistic | mean difference | sd | se | significance | positive in |
|---|---|---|---|---|---|
| median | 6.25e-03 | 4.49e-03 | 1.00e-03 | **6.2 sigma** | 19/20 |
| worst | 8.52e-02 | 5.73e-02 | 1.28e-02 | **6.6 sigma** | 19/20 |

**The hybrid effect is real.** The direction was consistent at five ensembles
(5 of 5) and it holds at twenty (19 of 20); what was missing was the sample size.

### Why pairing matters

The unpaired comparison at five ensembles had a standard error of about 5e-03 on
a difference of 5e-03. The paired comparison - subtracting within each ensemble
first - has a standard error of 1e-3 on a difference of 6.2e-03. Most of the
noise in the unpaired test was the ensemble-to-ensemble variation, which pairing
removes.

So the earlier "not established" verdict was correct for the test that was run,
and the paired test at the same sample size would have resolved it.

### What the calibration claims now stand at

| claim | test | significance |
|---|---|---|
| calibration beats no calibration | 5 ensembles | 7.9 sigma |
| **hybrid beats the model point** | **20 ensembles, paired** | **6.2 / 6.6 sigma** |
| gap to true-parameter baseline | 5 ensembles | 2.2 sigma - not established |
| wide candidate set | 5 ensembles | 1.0-1.4 sigma - not established |

Two claims certified, two still open. The two open ones have not been re-run with
the paired 20-ensemble design - that is the obvious next step.

## The paired test resolves both open claims

Pairing per ensemble (both methods on the same devices) certified the hybrid at
6.2 sigma where the unpaired test gave 1.0. Applied to the two claims still open,
over the same five ensembles of 30 devices:

| comparison | mean difference | se | significance | positive in |
|---|---|---|---|---|
| mine - true-parameter baseline (median) | +8.29e-03 | 2.17e-03 | **3.8 sigma** | 5/5 |
| mine - wide (median) | +6.87e-03 | 3.02e-03 | **2.3 sigma** | 4/5 |
| mine - wide (worst) | +1.26e-01 | 5.24e-02 | **2.4 sigma** | 5/5 |

(positive means the second method is better)

| | median | worst |
|---|---|---|
| mine | 4.300e-02 | 2.710e-01 |
| true-parameter baseline | 3.471e-02 | 1.408e-01 |
| wide candidate set | 3.613e-02 | 1.453e-01 |

**Both claims reverse the unpaired verdict.** The true-parameter baseline gap is real at 3.8 sigma
(it was 2.2 unpaired), and the wide candidate set - which v4.11.0 reported as
"does not survive" at 1.0-1.4 sigma - is positive at 2.3-2.4 sigma when paired.

The v4.11.0 conclusion was correct for the test that was run and wrong about the
effect: the wide set does help, by about 16% at the median and 46% at the worst
case. What was missing was pairing, not data.

The wide set is at 2.3-2.4 sigma, which is marginal - the hybrid needed 20
ensembles to go from 1.4 to 6.6. The same treatment is the obvious next step
before the library's default candidate set is changed.

## The device ensembles are exported

`corpus_calib/device_ensembles.json` - 25 ensembles of 30 devices (the 5
benchmark seeds and the 20 power-test seeds), each with its seed, count,
fingerprint and per-device alpha and coupling, plus the generator version, the
ranges and the parameter order.

`test_device_ensemble_file_matches_generator` checks the file still matches what
`generate_device_ensemble` produces today - a frozen copy that has drifted from
the code would fail.

## The wide candidate set: the gain was the extra evaluations

Twenty paired ensembles of the wide set against the current one:

| statistic | mean diff | se | significance | positive in |
|---|---|---|---|---|
| median | +3.66e-04 | 1.30e-03 | **0.3 sigma** | 9/20 |
| worst | +2.43e-02 | 8.60e-03 | **2.8 sigma** | 14/20 |

The median advantage seen at five ensembles (2.3 sigma) collapsed to nothing.
The worst-case gain survived - until the comparison was checked for budget.

### The confound

The "wide" set was 6 T-offsets x 3 Omega-offsets = **18 offsets, 19
evaluations**. The current set is 4 x 3 = **12 offsets, 13 evaluations**. The
comparison was never equal-budget: the wide set got six extra evaluations.

Equal-budget test - 18 offsets each, only the width differs (wide: +-16 ns,
+-0.11; narrow: +-8 ns, +-0.03), five ensembles paired:

| statistic | mean diff | se | significance |
|---|---|---|---|
| median | -1.86e-03 | 1.55e-03 | **-1.2 sigma** |
| worst | +5.59e-03 | 8.26e-03 | **+0.7 sigma** |

**No effect.** The wide set's worst-case gain was the extra evaluations.

### The whole wide-set sequence, in order

| release | test | verdict |
|---|---|---|
| v4.10.0 | 1 ensemble, 20 devices, unequal budget | "29% worst-case gain" |
| v4.11.0 | 5 ensembles, unpaired | "does not survive, 1.0-1.4 sigma" |
| v4.14.0 | 5 ensembles, paired | "resolves positively, 2.3-2.4 sigma" |
| v4.15.0 | 20 ensembles, paired | median 0.3 sigma, worst 2.8 sigma |
| v4.15.0 | equal budget, 5 ensembles paired | **no effect** |

Four verdicts on one hypothesis, each from a better test than the last. The
final answer is the simplest: **the candidate set width does not matter at equal
budget, and the current default stays.**

### What it teaches

The budget was the variable that mattered and it was never held fixed. Every
earlier test compared sets of different sizes and attributed the difference to
width. This is the same error as measuring at one operating point: the
comparison had a second difference in it that was not named.

## The gap to the true-parameter baseline is measurement-limited

The review asked whether the 3.8 sigma hybrid-to-true-parameter baseline gap is measurement
limited, model limited or a limitation of the search. The test: give the hybrid
progressively larger budgets, keep the true-parameter baseline fixed, and track the paired gap
(median(hybrid) - median(true-parameter baseline)) over five ensembles of 30 devices.

Candidates are drawn from the same local box (+-20 ns, +-0.15) by the keyed
generator, so the budgets are nested: budget 26 contains the 13 candidates and
13 more.

| budget | gap mean | se | significance |
|---|---|---|---|
| 13 (current) | +5.63e-03 | 1.91e-03 | +2.9 sigma |
| 26 | +1.96e-03 | 2.02e-03 | +1.0 sigma |
| 65 | **-4.23e-03** | 2.04e-03 | **-2.1 sigma** |

**The gap closes with budget.** At 13 evaluations the hybrid is 2.9 sigma worse
than the true-parameter baseline; at 26 the gap is within noise; at 65 the hybrid is 2.1 sigma
*better* than the true-parameter baseline.

So the gap is **measurement-limited**, not model-limited or a search limitation.

### The true-parameter baseline is not an upper bound

At budget 65 the hybrid beats the true-parameter baseline. That is not a contradiction: the
"true-parameter baseline" is `cx_calibrate` run with the true parameters - a coarse grid search
plus local refinement. A direct search over the box can find a better point than
that search returns. So the true-parameter baseline was never the achievable optimum; it was the
best point the calibration procedure finds with perfect knowledge.

The review warned about exactly this: "do not assume the true-parameter baseline is physically
achievable: it is a simulation benchmark using hidden parameters." It is also not
a ceiling.

### What it says about the design

The calibration chain is limited by how many evaluations it is allowed, not by
the model. If an evaluation is cheap enough, more of them is the answer; the
model-based prediction is what makes a small budget work at all (it is worth
~300 direct evaluations, v4.4.0).

## Where the hybrid's advantage comes from: the initialization

The review asked to separate the measurement benefit from the optimisation
benefit: give the baseline and the hybrid the **same number of direct
evaluations**, keeping their different initializations.

Both arms get the same 13 evaluations and the same 12-point local candidate set.
Only the starting point differs - `cx_calibrate` with the true parameters
(baseline) or with the measured parameters (hybrid). Paired over five ensembles:

| statistic | mean diff (baseline - hybrid) | se | significance | hybrid better in |
|---|---|---|---|---|
| median | -7.50e-03 | 2.23e-03 | **-3.4 sigma** | 5/5 |
| worst | -7.22e-02 | 4.04e-02 | -1.8 sigma | 4/5 |

**The hybrid still wins with the same budget.** So its advantage is not the
extra evaluations - it is the initialization: the operating point derived from
the *measured* parameters, then corrected by direct measurement.

That is a little surprising: the baseline starts from the point computed with
the true parameters, which should be at least as good. It is not - `cx_calibrate`
is a grid search, and the measured-parameter point lands in a better basin for
these devices. The true-parameter baseline is not the optimum (v4.19.0 showed a
direct search beats it at 65 evaluations).

### What the three experiments together say

| experiment | result |
|---|---|
| budget scaling (v4.19.0) | the gap closes with budget and goes negative at 65 |
| same budget, different initialization (this) | the hybrid still wins, 3.4 sigma |
| the baseline is not converged (v4.19.0) | a direct search beats it |

So the hybrid's advantage has two parts: the calibration-derived initialization
(3.4 sigma at equal budget) and, when the budget is larger, the direct search
itself overtakes the baseline.

## The crossover is reproducible, and the baseline is not converged

Two experiments the review asked for.

### More budgets between 26 and 65

The v4.19.0 sweep had three points (13, 26, 65). Three more (32, 40, 50), same
nested candidate draws, paired over five ensembles:

| budget | gap mean | se | significance |
|---|---|---|---|
| 13 | +5.63e-03 | 1.91e-03 | +2.9 sigma |
| 26 | +1.96e-03 | 2.02e-03 | +1.0 sigma |
| 32 | +4.95e-04 | 1.27e-03 | +0.4 sigma |
| 40 | -8.48e-04 | 1.14e-03 | -0.7 sigma |
| 50 | -2.63e-03 | 2.05e-03 | -1.3 sigma |
| 65 | -4.23e-03 | 2.04e-03 | -2.1 sigma |

**The gap falls monotonically with budget** and crosses zero between 26 and 32
evaluations. The crossover is reproducible - six points on one curve, no
reversal.

### The true-parameter baseline is not converged

`cx_calibrate` with the true parameters against 200 random starts over a wide
box (T 10-60 ns, Omega 0.2-0.8, pulse amplitude 0.12-0.24), 50 devices:

| ensemble | baseline median | multistart median |
|---|---|---|
| 2024 | 3.2328e-02 | 3.2328e-02 |
| 7777 | 2.7758e-02 | 2.4527e-02 |
| 101 | 4.5778e-02 | 3.4153e-02 |
| 202 | 2.7671e-02 | 2.3327e-02 |
| 303 | 2.5871e-02 | 1.8881e-02 |

baseline - multistart: **+5.24e-03 +/- 1.95e-03 = 2.7 sigma**.

So the baseline is a grid-search local point, not an optimum - the same thing the
budget sweep implies when the hybrid overtakes it. The name change was right:
"true-parameter baseline", not "oracle".

### What this settles

| claim | status |
|---|---|
| the gap closes with budget | six points, monotonic, crossover near 30 |
| the baseline is a grid-search local point | 2.7 sigma against multistart |
| the hybrid beats the baseline at equal budget | 3.4 sigma (v4.21.0) |
