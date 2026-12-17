# Simulators

**Statevector** — exact, up to 24 qubits. Measurement samples and collapses;
`reset` is measure-then-conditionally-flip.

**Density matrix** — up to 8 qubits, 4^n entries. Supports depolarising,
amplitude damping and pure dephasing as Kraus maps, and CCX through its
15-gate decomposition.

Both apply gates by index arithmetic, not by building dense 2^n x 2^n
operators, so a 20-qubit circuit stays cheap.
