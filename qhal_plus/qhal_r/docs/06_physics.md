# Physics layer

**Transmon** — three levels, `H = (alpha/2)n(n-1) + delta n + drive`.
Lindblad with `L1 = sqrt(1/T1) a` and `Lphi = sqrt(gamma_phi/2)(2n-I)`,
`gamma_phi = 1/T2 - 1/(2 T1)`.

**Pulses** — Gaussian, sech, Hann, DRAG and a DRAG-anchored Fourier family
that reproduces DRAG at the origin.

**Metrics** — leakage, a leakage-free coherent rate, `F_avg2`, and the
repo's state-transfer `P1`.

**Two qubits** — a CZ from a flat-top ZZ interaction and a cross-resonance
drive, both solved as a single matrix exponential of an 81x81 Liouvillian.
