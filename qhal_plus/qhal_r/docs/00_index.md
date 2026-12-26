# qhal_research documentation

A C++20 quantum framework with no external dependencies.

| Page | Contents |
|---|---|
| [01_architecture](01_architecture.md) | layers and how they fit |
| [02_circuit](02_circuit.md) | circuit IR and gates |
| [03_simulators](03_simulators.md) | statevector and density matrix |
| [04_backends](04_backends.md) | backend interface, capabilities, results |
| [05_transpiler](05_transpiler.md) | decomposition and routing |
| [06_physics](06_physics.md) | transmon, pulses, two-qubit gates |
| [07_qec](07_qec.md) | repetition code and surface code analysis |
| [08_calibration](08_calibration.md) | Rabi / T1 / T2 / readout |
| [09_manifests](09_manifests.md) | experiment provenance |
| [10_building](10_building.md) | build systems |
| [11_testing](11_testing.md) | test layout |
| [12_limitations](12_limitations.md) | what this does not do |
| [13_qasm](13_qasm.md) | QASM reader and the golden corpus |
| [14_decoder_research](14_decoder_research.md) | decoding: results, failures, next step |
| [15_hardware](15_hardware.md) | hardware adapter, credentials, what is verified |
| [16_analysis](16_analysis.md) | readout correction, uncertainty, tomography |
| [17_discovery](17_discovery.md) | anomaly discovery on parameter sweeps |
| [21_drive](21_drive.md) | three-level drive, leakage produced by physics |
| [22_units](22_units.md) | the rad/ns convention, inventory, correction |
| [23_hardware_protocol](23_hardware_protocol.md) | what a lab would have to measure, and what would falsify the model |
| [24_pilot_preregistration](24_pilot_preregistration.md) | the pilot's frozen configuration, predictions and decision rules |
| [20_convergence](20_convergence.md) | numerical convergence of the gate metrics |
| [19_gate_metrics](19_gate_metrics.md) | three gate metrics on the two-qutrit space |
| [18_readout_aware](18_readout_aware.md) | readout drift vs physical change: prototype and port plan |
