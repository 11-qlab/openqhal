# Readout-aware discovery

A change in the measurement apparatus is indistinguishable, from counts alone,
from a change in the physics. This page records the prototype that makes that
statement precise, and the four-condition experiment that decides which of the
two the system is looking at.

## The model

    L_obs(t) = c02(t) (1 - p(t)) + c22(t) p(t)

where `p(t)` is the physical leakage probability, `c02(t)` is the chance that a
`|0>` is classified as leaked, `c22(t)` the chance that a real leak is counted
as one, and `L_obs(t)` the fraction the experiment reports. In matrix form this
is `p_obs = A(t) p_phys`, restricted to the two outcomes a leakage measurement
has. If `A` drifts, a constant `p` produces a changing `L_obs`.

## Four conditions, three analyses

`tools/readout_confounding.py` runs all four with finite-shot counting, at
20,000 shots per point and per calibration point over 21 points, with a physical
leakage of `3.19e-4` and a `c02` that drifts from `2e-4` to `1.5e-3`:

```
condition                                           naive slope       calibrated slope            truth
A constant leak, constant readout        -7.792e-06+-1.1e-04   +2.857e-05+-1.1e-04   3.19e-04->3.19e-04
B constant leak, drifting readout        +1.418e-03+-1.8e-04   +1.978e-04+-2.4e-04   3.19e-04->3.19e-04
C changing leak, constant readout        +9.221e-04+-1.4e-04   +8.106e-04+-1.4e-04   3.19e-04->1.02e-03
D both changing                          +1.966e-03+-1.8e-04   +4.947e-04+-2.3e-04   3.19e-04->1.02e-03
```

Three analyses are applied to each: **naive** (take the measured fraction as the
leakage), **calibrated** (subtract a calibration observation taken alongside,
preparing `|0>` and counting what is classified as leaked), and
**uncalibrated** (no calibration data, so nothing can be subtracted).

| condition | naive | calibrated | honest verdict |
|---|---|---|---|
| A | no change | no change | identified: nothing changed |
| B | **change** (+7.9 sigma) | no change | identified only after calibration |
| C | change | change | identified: the change survives calibration |
| D | change (+1.97e-3) | no change at this budget | **inconclusive** |
| no calibration | — | — | **inconclusive** |

Condition B is the one that matters: with the readout drifting and the physics
constant, the naive analysis reports a change at 7.9 sigma. Calibration removes
it and recovers `3.07e-4` against a true `3.19e-4`, an error of `1.2e-5`.

## Two budgets, two jobs

Condition D is inconclusive at 20,000 shots, and that is not a defect. The
correction removes the *bias*; it cannot remove the counting noise on the leaked
fraction. With ten times the calibration data the answer does not change, but
with ten times the counts per point it does:

```
D with ten times the counts (200000 shots per point) and the same calibration:
  calibrated slope +7.177e-04+-1.8e-04 -> change
```

So more calibration buys a better bias correction, and more counts buy the
resolution to see a change through it.

## Why "inconclusive" is the right answer without calibration

For one observed leaked fraction of `1.1e-3`, every one of these pairs
reproduces the observation exactly:

```
p_phys=0.0e+00 with c02=1.100e-03
p_phys=2.0e-04 with c02=9.002e-04
p_phys=4.0e-04 with c02=7.003e-04
p_phys=6.0e-04 with c02=5.003e-04
p_phys=8.0e-04 with c02=3.002e-04
```

`p` and `c02` are not separately identifiable from counts alone. A system that
returns a corrected number anyway is returning a guess, so this one returns
inconclusive and says why.

## Status

The prototype is Python, and it runs: `python3 tools/readout_confounding.py`,
which is a check in `verify.sh` and exits non-zero if any of the expected
properties fails. The C++ port (`readout_drift.hpp`, `readout_calibration.hpp`,
`leakage_inference.hpp`, `confounding_test.hpp`, `discovery_evidence.hpp`) is
**not written**. The pod this was developed on ran out of process slots — see
`VERIFY_ME.md` — so anything compiled would have been unverified, and an
unverified header is exactly what produced the original `VERIFY_ME.md`. The
prototype is the specification for the port, with its acceptance properties
already executable.

Acceptance criteria for the port, taken from the run above:

- condition A: neither analysis reports a change
- condition B: naive reports one, calibrated does not, and the calibrated mean
  is within `1.5e-4` of the truth
- condition C: both report the change
- condition D: inconclusive at 20,000 shots and identified at 200,000
- without calibration: inconclusive, never a corrected number
- the identifiability probe reproduces the observation to machine precision for
  at least three distinct parameter pairs
