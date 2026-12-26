# Anomaly discovery on sweeps

A sweep asks one question: how does a metric respond to a knob. The null
hypothesis is that the response is smooth. `discovery.hpp` finds everything
the scan itself cannot explain, traces each candidate, and reports it as a
candidate rather than a result.

## Two detectors, because they fail differently

**Shape.** Local extrema whose prominence — how far the point stands above the
lower of the two shoulders beside it — exceeds a fraction of the scan range.
Prominence is local, so a broad resonance is found even when it rides a steep
global trend. A median filter would miss it; it follows a broad feature.

**Jump.** First differences, median-filtered, with a robust sigma from the MAD
of the residual. This catches what is not an extremum at all: a step, or a
single bad point.

The jump detector runs first, because a median filter on the *values*
reconstructs a step exactly when the step sits at the centre of its window — so
the shape pass cannot be the only one — and because a spike makes the points
either side of it look like extrema. Points already reported as spikes are
skipped by the shape pass, as extrema and as shoulders.

A jump also has to clear an absolute gate (1% of the range by default).
Curvature leaves a small residual in the difference sequence however smooth the
curve is, and without that gate every turning point of a Gaussian reads as a
step.

## Traces

Every candidate carries a trace: the symmetry of its neighbourhood, as a
percentage of the scan range, computed over three points either side. A feature
that is symmetric to a fraction of a percent is a different animal from one
whose neighbours disagree by 20%, and that distinction is what the report
shows rather than a boolean "anomaly".

```
p_correct vs delta  (51 points)
  delta=0.038    local maximum  score=0.119  asymmetric about delta=0.038 (neighbours differ by 7.0% of the range)
  delta=0.016    local minimum  score=0.091  symmetric about delta=0.016 to 1.2% of the range
  delta=-0.018   local minimum  score=0.090  symmetric about delta=-0.018 to 4.1% of the range
  delta=0        local maximum  score=0.069  symmetric about delta=0 to 0.1% of the range
```

## What it finds in this tree

Sweeping the driven three-level response against detuning turns up a double dip
straddling zero: minima at `delta = -0.018` and `+0.017`, and a local maximum
at `delta = 0` that is symmetric to 0.1% of the range. The drive is not
resonant at zero detuning but either side of it.

An earlier version of this page said that structure was "the level structure
the ZZ term leaves behind". That was wrong, and `mechanism` is the test that
shows it: the dip survives with the ZZ coupling, the anharmonicity and the
exchange coupling each removed in turn. What moves it is the drive amplitude
(`d(delta)/d(Omega) = -0.59 +- 0.07`), not the anharmonicity (`+0.0008`) and
not the ZZ coupling, whose track jumps branch rather than moving.

The two control sweeps — CX coherence against gate time, CZ fidelity against
gate time — are monotone, and the tool reports nothing on either. That is the
check that matters: these curves are deterministic, so a detector that reports
round-off as a feature would be useless on real data.

The leakage sweep has a fine comb at the 1e-4 level. It is reported, sorted by
score, and shown truncated; structure that small is a property of the model,
not something to act on.

## Statistical layer

`discovery_stats.hpp` answers the question a deterministic prototype cannot:
*would a curve with no structure have produced the same answer?*

**Noise regimes.** Shot noise (binomial), Gaussian, AR(1) correlated, linear
drift, and injected outliers. The baseline the noise is added to is the caller's
null hypothesis.

**Null calibration.** `calibrate_null` runs the detector on null scans and
reports the empirical false-discovery rate. On a 101-point scan with shot noise,
a range-relative prominence floor fired on **100% of null scans at every shot
count down to 100** — the range is set by the trend while the features are set
by the noise, so a fraction-of-range floor is the wrong normalisation.

The floor is therefore measured in units of the scan's own noise, from the
median of the second differences (`estimate_noise`):

```
regime           q=3       q=4       q=5       q=6       q=8      q=10
shot 1e4      94.10%    38.95%     7.45%     0.85%     0.05%     0.00%
shot 1e3      94.20%    40.10%     6.25%     0.60%     0.05%     0.00%
gaussian      67.65%    16.95%     2.95%     0.45%     0.20%     0.00%
ar1 0.8       82.55%    43.75%    16.80%     5.30%     0.35%     0.05%
```

`q` is the prominence floor in units of the estimated noise. `q = 6` holds
white noise under 1% and correlated noise under 6%; `q = 8` is under 0.4%
everywhere. Correlated noise is the hard case, as it should be: neighbouring
points share a draw, so a scan is not n independent chances.

**Significance of the feature.** The double dip's prominence is 0.0078. On a
probability near 0.03 that is 4.6 sigma at 10^4 shots, 14.5 sigma at 10^5 and
46 sigma at 10^6. At `q = 6` it is **not** detectable at 10^4 shots and is
comfortably detectable from about 10^5.

**Characterisation.** `characterize` returns the feature centre from a
parabolic vertex fit with a half-grid-step uncertainty, the full width at half
prominence by interpolation, left and right depths, and the asymmetry between
them. Width is the number that makes two features comparable across scans and
resolutions.

**Interventions.** `track_feature` follows one feature across a series of scans
taken at increasing intervention strength, either by nearest position with a
shape-consistent identity, or by re-identifying the deepest minimum. A jump far
larger than every other step sets `branch_swap`, and a slope fitted through a
branch swap is not reported as a dependence.

## Rare events

A leakage probability near 3e-4 is not a Gaussian measurement. At 10^4 shots it
expects three events and returns zero 36.8% of the time, so an observed zero is
not evidence of absence. `rare_event.hpp` treats it properly: exact
Clopper-Pearson intervals, an explicit `detected / bounded / unresolved`
verdict, and a Sidak correction so scanning 51 points does not turn 51 chances
to fire into 51 discoveries.

```
10000 shots: 10 detected, 1 bounded, 40 unresolved
  point at delta=0: unresolved: 4/10000 events is below the 5 needed;
                    interval [3.56e-05, 0.00157] is too wide to claim an effect
1000000 shots: 51 detected, 0 bounded, 0 unresolved
  point at delta=0: detected: 313/1000000 = 0.000313 [0.000258, 0.000376]

Zero events in 10,000 shots:
  bounded: 0/10000 events, rate below 0.000369 at level 0.95;
  at the reference rate 0.000319 you would see zero 4% of the time
```

That last line is the one that matters: zero events is consistent with the
effect being present, and the report says so instead of printing a rate of zero.

## Competing mechanisms

`mechanism.hpp` ranks the hypotheses the tree can actually test — driven
response, one per coupling, and numerical artifact — and it is allowed to return
inconclusive.

```
hypothesis                     verdict   evidence
Omega-dependent structure      supported moves 23.7 grid steps over the range at 9 sigma
driven-response structure      supported survives removing every coupling tested (3 of them)
alpha-dependent structure      open      does not move it materially: moves 0.6 grid steps at 9 sigma
numerical artifact             ruled out the feature is stable under a change of grid resolution
zeta-dependent structure       open      the track jumps branch, so no continuous dependence can be fitted
```

Two rules do the work. A coupling only counts if the feature both **moves**
materially (several grid steps across the intervention range) and **moves
significantly** — the anharmonicity slope is nine sigma and still negligible,
which is the trap a pure significance test falls into. And a feature that moves
when the grid does is reported as an artifact before any physical explanation,
whatever the other scores say.

## Simultaneous coverage

A per-point interval is not a sweep-wide guarantee. `simultaneous.hpp` measures
the family-wise error rate instead of assuming it: a constant true leakage of
3.19e-4, 51 points, 10,000 shots, 400 null sweeps per cell, with the interval's
floor set to the true rate so that every detection is false by construction.

```
noise                        none   bonferroni      sidak
independent               55.75%     2.00%     2.00%
point dispersion 20%      69.75%     3.75%     3.75%
shared drift 20%          57.75%     5.25%     5.25%
shared drift 50%          55.50%    20.50%    20.50%
```

Bonferroni is the dependence-safe baseline: it controls the family-wise rate
under any dependence structure, while Sidak is exact only for independent tests,
conservative for positively dependent ones and liberal for negatively dependent
ones (Sidak 1967; the dependence conditions are set out in the multiple-testing
literature, e.g. Frane 2015 and the standard treatments of Bonferroni, Holm and
Sidak). At m = 51 the two levels differ in the fourth decimal, so nothing here
depends on which is used.

Two things defeat the correction, and only one of them is a multiplicity
problem:

- extra per-point dispersion breaks the *interval*, which assumes a pure
  binomial, not the correction;
- a shared calibration drift is **not a multiplicity failure at all**. With a
  common factor applied to every point, the realised rate in that sweep is
  `p_true * exp(eps)`, not `p_true`, so a sweep with a positive draw genuinely
  has a higher rate. The detections are not type-I errors; they are correct
  detections of a change that the readout produced and the physics did not.
  That is why no correction helps, and why the readout model is the only fix.
  It is also the measured form of the review's point about a drifting
  assignment matrix making leakage appear to rise or fall on its own.

Sidak's conservatism under positive dependence is the reason the 20% drift case
sits at 5.25% rather than above nominal: positive dependence buys back some of
the correction's slack. The 50% case is not dependence, it is bias.

The empirical per-test level needed under 20% drift is 0.99903, against
Bonferroni's 0.99902 — so the correction is about right for that case and the
failure at 50% is not something a threshold can fix.

## Blind benchmark

`benchmark.hpp` fixes the signal composition by a seed the detector never sees
and hands it only a `Scan`. Two seeds are run, so the first is a calibration and
the second a validation.

```
seed 12345
  case                   detected   false/scan     centre     width
  single dip                 100%         1.08      1.3     0.16
  overlapping extrema         75%         2.75      1.3     0.16
  weak dip beside spike      100%         4.08      2.4     0.25
  missing points             100%         3.33      3.6     0.21
  heavy-tailed noise         100%         1.75      0.9     0.13
  non-stationary noise       100%         3.33      3.4     0.25
  moving feature             100% association
```

The benchmark earned its keep twice over. It caught a wrong definition of my own
— it compared the fitted FWHM against the Gaussian's sigma, which read as a 100%
width error until the truth was corrected. And it caught a real defect: the
tracking path ran with the default detector settings while detection used the
noise-aware floor, so a feature found at q = 6 could not be followed. One seed
lost the track every time; after threading one `DetectionSettings` through both
paths, both seeds follow it to 100%.

The uncomfortable result is the false-discovery column: 1 to 4 false features
per scan at q = 6, far more than the smooth-null calibration predicts, because a
structured signal offers far more candidates at the same threshold. Detection
and measurement are good; the specificity on structured signals is not.

### Specificity is a property of the signal class, not of the detector

A single false-discovery rate would be wrong for this detector, so none is
published. It has two different operating characteristics, and they differ by
two orders of magnitude:

| signal class | false features per scan |
|---|---|
| smooth null (the calibration baseline) | 0.01 |
| single clean dip | 1.08 |
| heavy-tailed noise | 1.75 – 2.92 |
| overlapping extrema | 2.42 – 2.75 |
| missing sweep points | 3.17 – 3.33 |
| non-stationary noise | 3.33 – 3.75 |
| weak dip beside a large spike | 4.00 – 4.08 |

The calibration in `calibrate` measures the first row. It does not transfer to
the others, and quoting it as *the* false-discovery rate of the detector would
overstate the specificity by two orders of magnitude on real, structured data.
The per-class numbers above are what should be quoted.

One number that is **not** available: the probability of at least one false
feature per scan. It would need the benchmark to count scans rather than
features, which is a code change, and the pod could not be rebuilt.

## Tests

`tests/test_discovery.cpp` covers the cases a detector can get wrong: a smooth
line reports nothing, a Gaussian dip and peak are found once each and traced as
symmetric, a step and a spike are found and labelled, a flat scan does not
divide by zero, the two monotone physics sweeps stay quiet, and the real
detuning sweep recovers the double dip.
