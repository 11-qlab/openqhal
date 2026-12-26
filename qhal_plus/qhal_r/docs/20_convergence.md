# Numerical convergence of the gate metrics

The gate metrics are integrals over a time-dependent evolution. If a reported
leakage changes when the integrator takes twice as many steps, it is a property
of the step size, not of the device. Converging *populations* is not enough:
the three metrics have to converge separately, because leakage and operational
infidelity depend on out-of-subspace and off-diagonal structure that a
population check does not see.

## How it is measured

The pulse is **regenerated at each resolution** rather than interpolated:

```cpp
make_pulse("drag", 6.0, 0.8, nullptr, 2, kDt / f)
```

so the study measures the integrator alone. An earlier version refined by
linear interpolation, which adds an O(h^2) error of its own and would have
confounded the two. `refine_envelope` is kept and tested, but the physical
study does not use it.

Four resolutions are run — 1, 2, 4 and 8 times the base resolution — and the
finest is the reference the others are judged against. RK4 with `dt = 0.01` ns
over `T = 6` ns is 600 steps at `f = 1` and 4800 at `f = 8`.

## Declared acceptance

| metric | tolerance on the 4 -> 8 change |
|---|---|
| conditional ensemble fidelity | 1e-3 |
| ensemble leakage | 1e-6 |
| ensemble operational infidelity | 1e-3 |

Leakage gets the tightest tolerance because it is the quantity the drive work
is meant to expose: a leakage number that moves with the step size is not a
measurement.

## What is tested without physics

`test_convergence_harness` runs the harness on synthetic sequences, so the
harness logic is checked independently of any pulse:

- a sequence converging as `1e-7/f^2` is reported converged;
- a sequence converging as `0.1/f` is reported not converged, and its
  difference is checked against the exact expected value;
- a single refinement is rejected rather than silently passed.

An earlier version of that test used `1/f^4` as the "converging" case. It is
not converging under a 1e-6 tolerance — it leaves 3.7e-3 between 4 and 8 — so
the test would have failed for the right reason. Fixed to a sequence that
actually meets the declared tolerance.

## What is not done

- **No two-qutrit convergence study.** This measures a single qutrit. The CX
  metrics that the drive work needs are two-qutrit, and that study is not here.
- **No error estimate or observed order.** The study reports differences
  between consecutive refinements, not a fitted convergence order, so it cannot
  extrapolate to the zero-step limit.
- **Tolerances are declared, not calibrated.** They were chosen from the
  integrator's expected behaviour, not measured on this pulse.
