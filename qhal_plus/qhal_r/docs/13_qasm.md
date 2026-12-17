# QASM reader and golden corpus

`parse_qasm(text)` reads OpenQASM 2.0. It handles what Qiskit emits:

- angle expressions: `pi/2`, `3*pi/4`, `-pi/4`, arithmetic and parentheses
- `sx`, mapped to RX(pi/2) — equal up to a global phase, so statistics match
- `p(t)` / `u1(t)`, mapped to RZ(t) for the same reason
- `cp(t)` as a native controlled phase
- custom `gate name(params) q0,q1 { body }` definitions, inlined recursively
  with structural substitution (operands only, so a body like `t t` — gate t
  on a qubit named t — survives)

`corpus/` holds 191 circuits, each with a `.json` reference produced by
Qiskit's Statevector. `qhal_research corpus corpus` re-simulates every one
and compares the full probability distribution to 1e-9.
