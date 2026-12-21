# Architecture

```
circuit.hpp      logical layer: gates, classical bits, QASM
sim.hpp          exact statevector + density matrix
backend.hpp      Backend interface, capabilities, Result, noise
transpile.hpp    decomposition + routing
pulse_backend.hpp circuit -> pulses -> execution
two_qubit.hpp    CZ and cross-resonance models
qec.hpp          repetition code
surface.hpp      surface-code stabiliser analysis
calibration.hpp  Rabi / T1 / T2 / readout
```

The research headers (transmon, pulse, qec, calibration, surface) sit under
the framework layer; nothing in `circuit.hpp`, `sim.hpp`, `backend.hpp` or
`transpile.hpp` depends on them.

`device.hpp` sits between them: it collects the per-qubit coherence times,
gate timing and connectivity into one object and derives the two things the
rest of the stack consumes -- a `CouplingMap` for the transpiler and a
`NoiseModel` for the backends. Two platforms ship (`transmon_device`,
`trapped_ion_device`); they differ in connectivity and gate timing, and that
difference is visible downstream: a CX between qubits 0 and 4 needs three
swaps on a five-qubit transmon line and none on a trapped-ion device, where
every pair couples.
