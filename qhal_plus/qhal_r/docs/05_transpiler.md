# Transpiler

`transpile(circuit, options)` decomposes and optionally routes.

- 1q gates to `rz ry rz` via a ZYZ decomposition
- `swap` to three `cx`, `cz` to `h cx h`, `ccx` to 15 gates
- `route` inserts swaps along a shortest path in a `CouplingMap`

Every pass is checked by `circuit_unitary()` and `unitary_overlap()`, which
compares full unitaries up to a global phase. Routing is checked after undoing
the final permutation.
