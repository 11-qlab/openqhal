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
