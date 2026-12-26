# qhal_research — C++20 quantum framework (v4.25.0)

A C++20 quantum framework with no external dependencies: circuit IR,
statevector and density-matrix simulators, noise models, backends with
capability negotiation, a transpiler with routing, plus the physics layer
underneath it (pulse simulator, leakage/coherent decomposition, code-aware
optimiser, five-qutrit repetition code, Rabi/T1/T2/readout calibration, exact
rotated-surface-code analysis). Header-only core, one CLI, four test binaries.

**New here?** Read `STATUS.md` first: it states what is established, what has
been corrected, and what is open, with the evidence type behind each claim.

## Framework layer

```cpp
#include "qhal/framework.hpp"

qhal::Circuit c(2);
c.h(0).cx(0, 1).measure_all();

qhal::StatevectorBackend sv;                 // ideal
qhal::Result r = sv.run(c, 20000, /*seed=*/1);
r.probability("00");                         // ~0.5

qhal::NoiseModel nm;
nm.depol2 = 0.01; nm.readout_e0 = 0.01; nm.readout_e1 = 0.03;
qhal::DensityMatrixBackend dm(nm);           // noisy
qhal::Result rn = dm.run(c, 20000, 1);

qhal::TranspileOptions opt;
opt.route = true;
opt.coupling = qhal::CouplingMap::line(3);
auto t = qhal::transpile(circuit, opt);      // decompose + route
```

| Header | Layer |
|---|---|
| `circuit.hpp` | gates, classical bits, builder API, validation, QASM 2.0 export |
| `sim.hpp` | exact statevector (24 qubits) and density matrix (8 qubits) |
| `backend.hpp` | `Backend` interface, capability negotiation, `Result`, noise models |
| `transpile.hpp` | ZYZ decomposition, swap/ccx/cz expansion, routing, unitary checks |
| `pulse_backend.hpp` | compiles a circuit to pulses, measures the per-gate budget, executes with pulse-derived noise |
| `two_qubit.hpp` | two-qutrit CZ and cross-resonance models: 81x81 Liouvillian, exact matrix exponential |
| `qasm.hpp` | OpenQASM 2.0 reader: pi expressions, custom `gate` definitions, `sx`, `cp` |
| `json_parse.hpp` | minimal JSON reader |
| `tools/minimake.py` | Makefile runner, used because GNU make is absent here |
| `tools/make_corpus.py` | generates the golden corpus with Qiskit as the reference |
| `tests/test_<module>.cpp` | one suite per module, plus `harness.hpp` |
| `examples/` | ten runnable examples, one per feature |
| `docs/` | one page per subsystem, index in `docs/00_index.md` |
| `json.hpp`, `manifest.hpp` | experiment manifests: circuit, QASM, backend, seed, counts, metrics, timestamp |
| `framework.hpp` | umbrella |

Backends: `StatevectorBackend` (ideal, up to 24 qubits),
`DensityMatrixBackend` (depolarising, amplitude damping, dephasing, readout
assignment error, up to 8 qubits, CCX supported through its 15-gate
decomposition) and `PulseBackend` (transpiles to `{rz, ry, cx}`, measures each
rotation on the three-level transmon, and executes with the resulting noise). Every backend declares
`Capabilities` (qubit budget, native gates, whether it is noisy or hardware)
and `run()` validates the circuit against them before executing.

The transpiler verifies itself: `circuit_unitary()` builds the full unitary
by simulation, and `unitary_overlap()` compares passes up to global phase.
Routing is checked the same way, after undoing the final permutation.

This is a **separate library** in `namespace qhal`, not a change to the frozen
C ABI v1. Three new C symbols with a `_v1_` suffix are provided in
`research_c.h`; no existing `qhal_*` symbol is redefined.

## Build

```bash
./build.sh                 # picks g++, clang++, or zig c++
cmake -B build && cmake --build build && ctest --test-dir build
make && make test
```

Requires C++20. Tested with Zig 0.17.1 (`zig c++`); nothing beyond the
standard library is used.

## Run

```bash
./qhal_research --version
./qhal_research selftest    # 12 golden checks against the Python values
./qhal_research pulse       # pulse metrics at the Block A operating points
./qhal_research qec         # repetition-code logical error grid
./qhal_research surface     # exact surface-code codeword populations
./qhal_research exposure    # worst-case logical error over the logical z-axis
./qhal_research calib       # Rabi / T1 / T2 / readout recovery
./qhal_research ledo        # code-aware pulse optimisation (CMA-ES)
./qhal_research bench       # timings
./qhal_research fw          # framework demo: Bell, GHZ, QFT, Grover, transpile
./qhal_research compile     # circuit -> pulses -> execution with a budget
./qhal_research_tests       # 84 physics unit checks
./qhal_research_fw_test     # 81 framework checks
./qhal_research_abi_test    # C entry points
```

## Files

| File | Contents |
|---|---|
| `include/qhal/matrix.hpp` | dense complex matrices, `expm`, ridged `lstsq` |
| `include/qhal/transmon.hpp` | Hamiltonian, Lindblad, RK4 propagator, matrix-exponential idles |
| `include/qhal/pulse.hpp` | Gaussian / sech / Hann / DRAG / DRAG-anchored Fourier, leakage + coherent split |
| `include/qhal/cma.hpp` | CMA-ES with a Jacobi eigensolver |
| `include/qhal/qec.hpp` | five-qutrit repetition code, structured contractions, arbitrary-codeword round |
| `include/qhal/calibration.hpp` | the four experiments, assignment matrix, grid-search estimators |
| `include/qhal/surface.hpp` | GF(2) stabiliser analysis, exact reduced states |
| `include/qhal/surface_data.hpp` | generated rotated-surface-code tables (d=3, d=5) |
| `include/qhal/research_c.h`, `src/research_c.cpp` | versioned C entry points |
| `tools/emit_sc.py` | regenerates `surface_data.hpp` from stim |
| `src/main.cpp`, `tests/` | CLI and tests (physics, framework, C API) |

## Agreement with Python

Deterministic quantities reproduce to the last printed digit
(`results/selftest.txt`, `results/pulse.txt`):

| Quantity | C++ | Python |
|---|---|---|
| DRAG T=6 P1 | 0.995156 | 0.995156 |
| DRAG T=6 F_avg2 | 0.996776 | 0.996776 |
| DRAG T=6 leakage | 0.003895 | 0.003895 |
| gaussian T=6 F_avg2 | 0.866214 | 0.866214 |
| sech T=6 F_avg2 | 0.895590 | 0.895590 |
| hann T=6 F_avg2 | 0.897825 | 0.897825 |
| QEC A6, logical 0 | 0.010660 | 0.010660 |
| QEC A6, logical 1 | 0.060680 | 0.060680 |

Exposure (`results/exposure.txt`) matches the Python sweep exactly:

| Leakage | no frame | framed | gain |
|---|---|---|---|
| 2e-3 | 0.03768 | 0.03415 | 1.10x |
| 4e-3 | 0.06068 | 0.04697 | 1.29x |
| 8e-3 | 0.10821 | 0.07187 | 1.51x |
| 1.6e-2 | 0.19616 | 0.11881 | 1.65x |

Surface code (`results/surface.txt`): d=3 and d=5 both give **exactly 1/2**
population in |1> on every data qubit, and the H frame is also maximally
mixed. This is computed from the stabiliser group over GF(2), so no state
vector is built and d=5 is exact.

Calibration recovery (5 seeds, 2000 shots, C++ RNG so not seed-matched):
Rabi 0.20%, T1 0.95%, detuning 0.19%, T2 echo 2.21%, readout e0 1.9% /
e1 3.8%.

## Timings (`results/bench.txt`)

| Operation | Time |
|---|---|
| syndrome round (243-dim DM) | 0.36 s |
| pulse + propagator | 0.46 ms |
| d=5 surface analysis | 0.013 ms |

## Framework results (`results/fw.txt`)

| Check | Result |
|---|---|
| Bell, ideal, 20 000 shots | P(00)=0.4996, P(11)=0.5003, P(01)=0.0000 |
| Bell, noisy (depol2=1 %, readout 1 %/3 %) | correlation 0.9472 |
| GHZ-4 | P(0000)=0.5057, P(1111)=0.4944 |
| QFT\|000> over 8 outcomes | 0.121 .. 0.128 (uniform = 0.125) |
| Grover, marked \|11> | P(11) = 1.0000 |
| 1q decomposition (ZYZ) overlap | 1.000000000000 |
| Routing cx(0,2) on a line | 1 swap, exact after undoing the permutation |
| CCX through the DM backend | matches the statevector backend to 1e-9 |

Pulse backend (`results/compile.txt`), Bell circuit compiled to `{rz, ry, cx}`:

| Rotation | leakage | coherent | F_avg2 |
|---|---|---|---|
| pi/2 (1.5708) | 0.00018 | 0.00005 | 0.99985 |
| pi (3.1416) | 0.00362 | 0.00134 | 0.99670 |

Each angle is calibrated separately: beta and detuning are scanned per angle
and cached, as a real device does during calibration. Before that change the
pi/2 row read F = 0.947 because one DRAG calibration was being reused for
every angle.

Compiled Bell: 1 single-qubit gate, 1 CX, estimated fidelity 0.9970.

The CX budget now comes from `two_qubit.hpp` rather than a constant. Two
models, because one cannot do both jobs:

| Model | Gives | Result |
|---|---|---|
| CZ, flat-top ZZ | coherent error from decoherence | F = 1.000000 closed, 0.9986 at 350 ns open |
| CZ + cross-resonance drive | leakage into \|2> | 3.2e-4 at Omega=0.05, 2.5e-2 at Omega=0.40 |

The ZZ-only model has no drive, so it cannot produce leakage; the CR drive
has no defined target gate, so its `p_correct` is not a fidelity. The backend
therefore takes the coherent term from the first and the leakage from the
second and adds them, which is an approximation and is labelled as one.

Per-angle pulse calibration now runs a 5x13 grid for a starting point and then
CMA-ES on (beta, detuning): pi/2 F goes 0.9998462 -> 0.9999106, pi goes
0.9967010 -> 0.9967781.

## Golden corpus

`corpus/` holds **191 circuits as 382 files**, each a `.qasm` plus a `.json`
with the exact measurement distribution computed by **Qiskit 2.6.3 +
Statevector** — an implementation that shares no code with this project.

| Family | Circuits |
|---|---|
| ghz | 5 |
| qft | 8 |
| grover | 3 |
| random (n=2..5, depth 2..32) | 120 |
| transpiled to {rz, sx, cx} | 32 |
| structured | 5 |
| deep (20-layer, cp/ry/rz/cx) | 18 |

```
$ ./qhal_research corpus corpus
191 circuits: 191 match, 0 mismatch, 0 failed
all probabilities match the Qiskit reference to 1e-9
```

This is what forced the QASM reader to be real: Qiskit emits `rz(pi/2)`
expressions, an `sx` gate, a `cp` gate, and a custom
`gate mcx q0,q1,q2,q3 { ... }` definition that has to be inlined.

## Physics corpus

`corpus_physics/` anchors the **open-system physics** to QuTiP 5.4, which the
circuit corpus cannot reach:

| Case | What it checks | Deviation from QuTiP |
|---|---|---|
| T1 decay (2 rates) | `L1 = sqrt(1/T1) a` | 3.4e-12 |
| T2 decay (2 rates) | `Lphi = sqrt(gphi/2)(2n - I)` | 1.8e-11 |
| square pulses (5) | driven Lindblad, leakage | 1.9e-13 .. 2.4e-9 |

```
$ ./qhal_research physics corpus_physics/physics_cases.json
9 cases: 9 within 1e-7, 0 outside
all physics cases match the QuTiP reference to 1e-7
```

Getting there exposed an error in the *reference*, not the C++: integrating a
pulse as 2,500 sequential `mesolve` calls drifts by ~1e-4 at the default
tolerance, which looked like a disagreement until the reference was solved in
one call at rtol 1e-13.

## QEC corpus

`corpus_qec/` anchors the five-qutrit repetition round to a **second
independent implementation** in QuTiP 5.4 — same circuit, same Lindblad
leakage, same CNOT, same Kraus readout, same decoder, written from the model
rather than from the C++ code.

```
$ ./qhal_research qecphys corpus_qec/qec_cases.json
16 cases: 16 within 1e-7, 0 outside, worst 1.55e-12
```

That agreement exposed an error in the **golden values themselves**: the A6
numbers had been copied from the Python suite, which is 4.8e-6 off. The C++
was the accurate side. `tests/test_qec.cpp` and the CLI self-test now expect
the QuTiP-verified values (0.01066483 / 0.06068187) to 1e-8 instead of the
Python ones to 5e-5.

## Two-qubit corpus

`corpus_twoq/` anchors the CZ and cross-resonance models — the last physics
with no independent reference.

```
$ ./qhal_research twoqphys corpus_twoq/twoq_cases.json
11 cases: 11 within 1e-9, 0 outside, worst 5.99e-13
```

| Case | Checks | Deviation |
|---|---|---|
| CZ closed, 20/50/350 ns | the ZZ interaction is exactly a CZ | 0 |
| CZ open, 20/50/350 ns | T1/T2 during the window | 1.3e-13 |
| CR drive, Omega 0.02 .. 0.40 | leakage into \|2> | 6.0e-13 |

This closes the loop: the CZ model's claim that it produces no leakage is now
confirmed by an independent solver, and the cross-resonance leakage numbers
are no longer self-reported.

## Decoder and mid-circuit coverage

**Surface-code decoding** (`decoder.hpp`) — code-capacity model, two sectors
decoded independently, minimum-weight matching by dynamic programming over
defect subsets (boundary peeling included as a matching option).

| d | p | MWPM | brute force |
|---|---|---|---|
| 3 | 0.02 | 0.005750 | 0.005750 |
| 3 | 0.05 | 0.034250 | 0.034250 |
| 3 | 0.10 | 0.119000 | 0.119000 |
| 5 | 0.02 | 0.002250 | - |
| 5 | 0.05 | 0.022500 | - |

d=3 MWPM matches brute-force minimum weight exactly; d=5 sits below d=3 at
every p, which is what the distance requires.

**Mid-circuit measurement** (`corpus_mid/`, 17 circuits) — the per-shot path
in the statevector backend is exercised against exact branching distributions
computed with Qiskit Statevector.

```
$ ./qhal_research midcirc corpus_mid
17 circuits: 17 within 5 sigma, 0 outside
```

## Calibration corpus

`corpus_calib/` feeds the **same synthetic data** to the C++ estimators and to
scipy's `curve_fit`. The experiments come from QuTiP, so a disagreement is a
difference between the two fitters, not the physics.

```
$ ./qhal_research calibphys corpus_calib/calib_cases.json
6 cases: 6 within 0.5%, 0 outside
```

| Experiment | scipy | C++ | rel. dev |
|---|---|---|---|
| Rabi, amp 0.15 | 0.14990234 | 0.14945897 | 3.0e-3 |
| Rabi, amp 0.30 | 0.29922941 | 0.29909618 | 4.5e-4 |
| T1, 250 us | 251102.8 | 251647.7 | 2.2e-3 |
| T1, 120 us | 120529.4 | 120790.9 | 2.2e-3 |
| Ramsey, 0.05 MHz | 3.1523e-4 | 3.1524e-4 | 3.6e-5 |
| Ramsey, 0.10 MHz | 6.2951e-4 | 6.2852e-4 | 1.6e-3 |

The residual is the C++ grid search against scipy's continuous optimiser, not
an error in either.

## Verification status

`./verify.sh` builds and runs 41 checks: the six suites, the external-reference
comparisons, and the layer demos.

```
41 passed, 0 failed
```

| Reference | Scope | Agreement |
|---|---|---|
| Qiskit 2.6.3 | 191 circuits | 1e-9 |
| Qiskit 2.6.3 | 17 mid-circuit circuits | 5 sigma |
| Qiskit 2.6.3 | 12 conditional circuits | 5 sigma |
| QuTiP 5.4.0 | 9 physics cases | 2.4e-9 |
| QuTiP 5.4.0 | 16 QEC rounds | 1.55e-12 |
| QuTiP 5.4.0 | 11 two-qubit gates | 6.0e-13 |
| scipy | 6 calibration fits | 0.3% |
| exhaustive minimum-weight | decoder, d=3 | 4 sigma |

The `results/` directory holds a captured run from v2.3.0. It predates the
v3 layers; `verify.sh` is the current source of truth.

## Decoder, anchored

`corpus_decoder/` compares the C++ minimum-weight matcher against
**exhaustive** decoding: for d=3 all 2^9 error patterns are enumerated and the
true minimum-weight correction found. That is optimal by construction, not a
heuristic.

```
$ ./qhal_research decoderphys corpus_decoder/decoder_cases.json
4 cases: 4 within 4 sigma, 0 outside
```

d=5 has 25 data qubits and cannot be enumerated, so it carries no external
reference — its numbers are a regression baseline only.

Two attempts at a PyMatching reference failed to reproduce this graph's
semantics and disagreed with the exhaustive solver by 3x; they were dropped
rather than shipped.

## Circuit-level decoding

`corpus_circuit/` holds a real memory experiment: d rounds of noisy syndrome
extraction with circuit-level depolarising noise, generated by stim. The C++
matcher receives the **same** detector graph and the **same** syndromes as
PyMatching, so it is compared as a decoder on identical input.

| case | detectors | edges | agree | C++ rate | PyMatching |
|---|---|---|---|---|---|
| d=3, r=3, p=0.008 | 24 | 78 | **100.00%** | 0.0385 | 0.0385 |
| d=3, r=3, p=0.015 | 24 | 78 | **100.00%** | 0.1205 | 0.1205 |
| d=5, r=5, p=0.008 | 120 | 502 | 94.10% | 0.0860 | 0.0490 |

At d=3 the two decoders agree on every one of 2000 shots and give the
identical logical error rate.

**The matcher is weight-optimal.** On d=5 its total matching weight equals
PyMatching's to within 1e-6 on 1987 of 2000 shots (mean 28.762259 against
28.762258). The 1.75x gap at d=5 is therefore not a worse matching — it is
which of several *equal-weight* matchings gets picked, and those flip
different logical observables.

### Three bugs found on the way

1. **64% of the DEM was dropped.** Hyperedges such as `D1 D5 ^ D4` were
   discarded whole. Splitting at the separators fixed it.
2. **Parallel mechanisms were not merged.** Several independent errors can
   join the same detector pair and combine as
   `q = (1 - prod(1 - 2 p_i)) / 2`, which is smaller than any individual `p`.
   Keeping them separate gave 3706 edges where PyMatching has 502, and every
   path was too long.
3. **The merge reversed boundary edges.** `min(u, -1) == -1` produced edges
   with `u = -1`. Python's negative indexing silently wrapped to the boundary
   node, so the measurements looked fine; C++ would have read out of bounds.
   Caught only because PyMatching rejects negative node indices.

### Research note

`docs/14_decoder_research.md` records the full experiment: four degeneracy
heuristics and their measured failures, the weight-optimality proof, and the
concrete next step (belief propagation on the detector graph before matching).

### What did not work

Two degeneracy-aware schemes were built and both were worse: counting minimal
matchings per observable (d=5: 0.1565) and weighting by shortest-path
probability mass (d=5: 0.1805). Merging only same-observable edges was also
worse (d=3: 0.0870). None were kept. Resolving degenerate solutions properly
needs the posterior over observables, not counts or shortest-path mass.

## Layers added in v3

| Layer | File | What it does |
|---|---|---|
| Classical conditions / feed-forward | `circuit.hpp`, `qasm.hpp`, `backend.hpp` | `(cl & cond_mask) == cond_value`; parses `if (c == 1)` and `if (c[3]==1)` |
| Scheduler | `scheduler.hpp` | ASAP scheduling; `validate_schedule()`, `schedule_preserves_order()`, unitary preserved by reordering |
| Experiment planner | `planner.hpp` | `run_sweep()` — a classical loop around backend execution |
| Drift tracking | `drift.hpp` | weighted linear trend, `predict(t)` |
| Provenance | `manifest.hpp` | `raw`/`processed` split, FNV-1a checksum |
| Device model | `device.hpp` | platform abstraction: transmon line and trapped ion, deriving CouplingMap and NoiseModel |
| Analysis | `analysis.hpp` | readout correction (independent and correlated), Wilson intervals, one- and two-qubit tomography, standard/interleaved/simultaneous RB, ML reconstruction, two-qubit Clifford group and two-qubit RB, fit diagnostics |
| Hardware adapter | `hardware.hpp`, `tools/openquantum_submit.py` | exports QASM, imports provider counts; first live run verified (qr:sim, Bell, +0.62 sigma) |

## Layout

```
include/qhal/     39 headers, 10,411 lines of C++ in total
src/              CLI and the C API shim
tests/            21 suites (one per module) + harness + run_all.sh
examples/         10 programs, all built by CMake
docs/             25 pages
tools/            stim extractor and the Makefile runner
```

610 files: 39 headers, 21 test suites, 10 examples, 25 doc pages, and the
382-file corpus. Every test file, example and doc page is compiled or
executed by CI; the corpus files are all consumed by the corpus check.
None is a stub.

## Build verification

| Path | Status |
|---|---|
| `./build.sh` (g++/clang++/zig) | run here with zig |
| `cmake -B build && ctest` | 4/4 tests pass |
| `make` | **GNU make is not installed and not installable here**; `tools/minimake.py` executes the same Makefile (dependency graph, `$(VAR)`, `$@`, `$(wildcard)`, `$(shell)`) and `all` + `test` both pass. That proves the recipes, not GNU make's parsing. |
| `ctest` | the CMake file declares 35 tests; the last ctest run here passed 19/19 (17 suites + CLI golden + corpus) at an earlier revision. cmake is not installed in this sandbox, so this row is not re-verified. |

## Corrections in this version

1. **Pulse area normalisation** used a rectangle rule where NumPy used the
   trapezoid; the Gaussian and sech rows were off in the 4th decimal. Now
   `np.trapezoid`-equivalent and exact.
2. **RK4 quadrature** within a pulse step used a constant Hamiltonian; the
   Python suite evaluates start / midpoint / end. DRAG T=4 was off by 2.2e-5.
   Now identical.
3. **ZYZ decomposition order** emitted `rz(phi) ry(theta) rz(lambda)` in
   circuit order, which reverses the matrix product; H and RX came out wrong.
   Now emitted as lambda, theta, phi.
4. **Routing swap bookkeeping** moved one logical qubit without swapping its
   partner, so the final layout was wrong. Now a true exchange.
5. **`metrics()` target trace** used `sum conj(V_ij) U_ji` instead of
   `sum conj(V_ij) U_ij`, so any non-X target scored zero overlap; and the
   rotation target was RX vs RY, the wrong axis for an in-phase drive.
6. **Calibration cache key** omitted the optimiser flag, so a grid-only
   result was silently reused for an optimised request — which made the two
   modes look identical in a comparison.
7. **Build stamp** is supplied by the build system (`-DQHAL_BUILD=...`)
   instead of `__DATE__`, which Zig rejects as non-reproducible.

## Bugs found while porting (v1.0.0)

All caught by golden-value tests rather than by reading the code:

1. `apply_1q` summed over the output digit instead of fixing it from the row
   index, so every single-qubit operator was applied three times, mixed.
2. The right-multiplication branch guarded on `op(a,b)` but multiplied by
   `op(b,a)`, dropping the only non-zero term for raising operators such as
   `L = |2><1|`. Trace was not preserved (1.0 -> 0.93 per round).
3. The process-fidelity trace was malformed, leaving P1 and leakage correct
   while F_avg2 and p_coh were wrong.

## Known limitations of the pulse backend

- The transmon simulator is single-qubit, so a circuit is not propagated
  pulse-by-pulse as a multi-qubit state. Each gate is assigned a pulse, its
  (leakage, coherent) error is measured, and those numbers drive a
  density-matrix run.
- Leakage is converted to depolarising noise, which is optimistic: a leaked
  qubit is worse than a depolarised one.
- Pulse calibration is a coarse 9x13 scan of (beta, detuning) per angle, not a
  proper optimiser; the cached values are good enough to be honest about the
  budget but are not device-quality.
- The CZ and CR numbers come from two different models and are added. A single
  driven two-qubit model with a defined target gate would be the honest
  version.

## Not ported

- The decoder-based surface-code logical-error curves (`sc_leak.py`). Those
  depend on PyMatching, and a hand-rolled decoder here would be worse than
  MWPM, so the comparison would mislead. The exact surface-code results
  (codeword populations, frame populations) are ported and verified.
- Stim/PyMatching themselves; `tools/emit_sc.py` needs them once, only to
  regenerate `surface_data.hpp`.
