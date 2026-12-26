# Physics layer

**Transmon** — three levels, `H = (alpha/2)n(n-1) + delta n + drive`.
Lindblad with `L1 = sqrt(1/T1) a` and `Lphi = sqrt(gamma_phi/2)(2n-I)`,
`gamma_phi = 1/T2 - 1/(2 T1)`.

**Pulses** — Gaussian, sech, Hann, DRAG and a DRAG-anchored Fourier family
that reproduces DRAG at the origin.

**Metrics** — leakage, a leakage-free coherent rate, `F_avg2`, and the
repo's state-transfer `P1`.

**Two qubits** — a CZ from a flat-top ZZ interaction, a cross-resonance drive,
and a CX from a ZX interaction, all solved as a single matrix exponential of an
81x81 Liouvillian.

`cz_gate` and `cx_gate` are gate models with a defined target, and both report
a process error: the entanglement fidelity over all 16 computational operator
inputs, maximised over the single-qubit corrections the model's Hamiltonian
leaves behind (`CZ * Z x Z` for the ZZ model, `CX * local` for the ZX model).

```
  T (ns)   F_e (closed)    leakage F_e (open)   coherent
      20    1.000000000   -3.7e-14   0.999827   0.000173
     100    1.000000000    5.2e-15   0.999134   0.000866
     350    1.000000000    2.7e-13   0.996972   0.003028
```

A closed CX reaches `F_e = 1` exactly, which is what makes the number
trustworthy. Population survival is not reported for the CX: the ZX rotation
leaves it at 1/2 for a perfect gate, and that is why the cross-resonance
drive's population deficit could never be read as a CX process error.

`cr_drive_error` is a different thing: it models the drive that runs during the
CZ window and reports how far the state has drifted, with no target gate. Its
`coherent` is a population deficit, not a process error.
