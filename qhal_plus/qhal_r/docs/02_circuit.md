# Circuit IR

`Circuit(n_qubits, n_clbits)` holds an ordered list of `Gate`.

```cpp
qhal::Circuit c(2);
c.h(0).cx(0, 1).measure_all();
```

Gates: `h x y z s sdg t tdg rx ry rz cx cz swap ccx measure reset barrier`.

Validation happens at insertion: qubit range, arity, repeated qubits in one
gate, clbit range, and the presence of a rotation angle. A bad gate throws.

`to_qasm()` emits OpenQASM 2.0. `depth()` is the critical-path depth.
