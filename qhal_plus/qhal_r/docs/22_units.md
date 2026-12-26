# Units: the convention, the inventory, and the correction

## The convention

Every propagator in this library evaluates

```
U(t) = exp(-i H t)      with t in ns and no factor of 2*pi
```

So **every Hamiltonian coefficient must be an angular frequency in rad/ns.**
A value in cycles/ns (which is what "GHz" means numerically) must be multiplied
by `2*pi` at the boundary, exactly once.

## The defect this documents

Several constants were labelled `GHz` while being used as rad/ns. A value of
`0.330` labelled GHz is really `0.330 rad/ns`, which is **52.5 MHz**, not
330 MHz. The labels overstated every frequency by a factor of `2*pi` (6.28).

The physics was internally self-consistent - all the propagators used the same
convention - so nothing was numerically wrong. What was wrong is that the
simulated device was not the device the labels described.

## Inventory

| quantity | labelled | actually used as | conversion | how it was checked |
|---|---|---|---|---|
| exchange coupling `J` | GHz | rad/ns | x 2pi | swap completes at `T = pi/(2J)` = 78.54 ns, confirmed numerically |
| anharmonicity `alpha` | GHz | rad/ns | x 2pi | `drive_h0` places it at the 1-2 transition with no 2pi |
| drive amplitude `Omega` | - | rad/ns | x 2pi | enters as `(Omega/2)(a + a^dag)`, a Hamiltonian coefficient |
| detuning `delta` | - | rad/ns | x 2pi | enters as `delta * n`, a Hamiltonian coefficient |
| `T1`, `T2` | ns | ns | x 1 | appear in rates `1/T1` against a time in ns |
| gate duration `T` | ns | ns | x 1 | the argument of the propagator |
| drive envelope | dimensionless | dimensionless | x 1 | multiplies `Omega` |

The drive amplitude row is the one that cannot be settled from the source alone:
a control parameter may be a Hamiltonian coefficient, a Rabi frequency, or a
calibrated pulse amplitude, and those are not interchangeable. Here it enters
the Hamiltonian directly, so it is rad/ns.

## What the legacy device actually is

| parameter | labelled | actual |
|---|---|---|
| anharmonicity | 330 MHz | **52.5 MHz** |
| exchange coupling | 20 MHz | **3.18 MHz** |

### Correction: the legacy model is not more leaky, it is slower

An earlier version of this section said the legacy model "produces more leakage
than a realistic device would at the same coupling". **That was wrong**, and the
measurement is simple enough to show why.

Both `J` and `alpha` in the legacy device are 2*pi times smaller than their
labelled values, so their **ratio** `J/|alpha| = 0.0606` is the same in both.
Coherent leakage depends on that ratio, not on the absolute frequencies:

| device | swap (ns) | J/\|alpha\| | leakage (coherent) | op_infid at T1 = 2000 ns |
|---|---|---|---|---|
| legacy | 78.54 | 0.0606 | 6.010e-03 | 6.099e-02 |
| realistic | 12.50 | 0.0606 | **6.010e-03** | **2.998e-02** |

The coherent leakage is **identical**. What differs is the gate duration: 78.5 ns
against 12.5 ns, a factor of 2*pi. At a fixed `T1` in ns the slower gate
accumulates twice the decoherence error.

So the legacy numbers are not pessimistic in their coherent physics. They are
pessimistic **under decoherence**, by roughly a factor of two, because the
device is 2*pi slower than the one the labels described. `test_device_scaling`
pins both facts.

## The correction record

This is preserved deliberately rather than overwritten.

**What was claimed.** In v3.60.0 the cross-resonance gate was reported as
`G1 = 0.2412`, `|G2| = 0.103`.

**Why it was wrong.** That measurement used `kAlpha = -2.0735` (the transmon
module's constant) while the drive module uses `kAnharmonicity = -0.330`. The
two differ by `2*pi`, so the measurement simulated a different device from the
one the rest of the release characterised.

**The corrected measurement.** Re-run with the drive module's own convention:
`G1 = 0.1342`, `|G2| = 0.011`. The gate is in the CZ class (`|G2|` small) but
only weakly entangling (`G1 = 0.134` against the 0.25 needed for maximal
entanglement).

**What survived.** The structural conclusion - that the cross-resonance drive is
in a different local-equivalence class from the exchange gate, and is therefore
the viable route to CX - is unchanged. Only the numbers moved.

**What is affected.** Every drive-module result from v3.20.0 onward is
numerically correct for the device it actually simulates (alpha = 52.5 MHz,
J = 3.18 MHz). Any statement that described that device as having alpha =
330 MHz or J = 20 MHz was wrong. The physics conclusions do not depend on the
labels; the comparison with real hardware does.

## The regression test

`test_units_physical` checks the convention through physical behaviour rather
than arithmetic: the swap completes at `pi/(2J)` and does **not** complete at
`pi/(2 * 2pi * J)`. A factor-of-2pi error would fail the first and pass the
second, so the pair pins the convention.

`test_units_conversion` checks the conversion, its round trip, and the worked
example: `0.330 GHz -> 2.0735 rad/ns`.

## Failures that name themselves

Three separate defects this project have the same shape: **a failure that looks
like a different failure**.

| symptom | what it actually was |
|---|---|
| `build failed - stopping` | the sandbox could not fork; the code was fine |
| conditional fidelity 0.55 at T1 = 5000 ns | the decohered path used a Hamiltonian with no CR term |
| optimal vertex silently invalid | the minimum had left the search window |

In each case the reported message was consistent with a different, more alarming
cause. The fixes were all the same in kind: make the failure mode say what it is.

### What was changed

**`verify.sh`** now tests whether it can fork *before* building, and if it cannot
reports

```
CANNOT FORK: the process table is exhausted (N zombie processes).
This is the environment, not the code. Nothing was built or checked.
```

and exits with code 2, distinct from a test failure. Repeated compiles leak
`zig` children that this environment never reaps, and after enough of them the
harness cannot start - which produced three false alarms in this project.

**`drive_iswap_time` and `drive_calibrate_pi`** returned `0.0` on degenerate
input. A zero duration or a zero-amplitude pulse is not a gate, but `0.0` flows
into the evolution and produces a gate that measures nothing while every metric
reports a plausible number. They now return `NaN`, which propagates into the
metrics instead of hiding.

`test_degenerate_inputs_signal` checks that both return `NaN`, that a valid input
still returns a number, and that the `NaN` survives into
`ensemble_operational_infidelity` rather than being swallowed.

### The general rule

A function should not return a value in the same range as its valid answers when
it has failed. `0.0` is a meaningful answer for "no phase", "no trend" and "no
error", which is exactly why it is a poor failure signal.

### Dead configuration fields

`DriveConfig` carried a `double decoherence = 0.0;` field marked "placeholder,
not applied". Nothing read it. A caller setting it would get no decoherence and
no warning, while `T1` and `T2` - which do work - sat alongside it.

That is the same trap as a function returning `0.0` on failure: a control that
looks functional and is not. The field has been **removed**, so setting it is now
a compile error rather than a silent no-op.

`DecodeGraph::check_of_edge` was likewise declared and never used, and is gone.

### A test that failed for the right reason

`test_decoherence_field_is_wired` checks the positive: that `T1` and `T2` have a
real, monotone effect. Its first version failed all three assertions - because it
measured the exchange gate at `T = 30 ns` against a **CX** target, a gate that is
already about 70% wrong. Decoherence on top of that is lost in the baseline.

Switching to the exchange gate at its own swap time, against an iSWAP target -
a gate that is nearly correct - makes the effect visible immediately.

The lesson generalises: **to measure a small perturbation, measure it on
something that is already working.** A test that measures a difference on top of
a large error is measuring noise. This is the same reason the derivative split
was done around the optimum rather than far from it, and why the device-ensemble
test compared designs rather than absolute errors.

### The process-table limit, measured

Repeated compiles leak `zig` children that this sandbox never reaps. The real
ceiling is the cgroup pid limit:

```
/sys/fs/cgroup/pids.max     4096
zombie processes            4091
```

Five slots left - enough to fork a shell, not enough to spawn a compiler, which
is why the build fails with `failed to spawn: SystemResources` while `sh -c :`
still succeeds.

`verify.sh` now reads that limit, counts the zombies, and refuses **before**
building with exit code 2. The first version of this check only tested whether
it could fork, which is true right up until it is not - and the build itself
consumes the remaining slots, so the test passed and the build failed anyway.
A check on the symptom was replaced with a check on the cause.
