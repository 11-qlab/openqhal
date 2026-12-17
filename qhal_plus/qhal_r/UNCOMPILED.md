# v3.2.0 — phase B in progress

## Status

- **Compiles** with `g++` (confirmed on Kali, `-O2 -std=c++20 -Wall -Wextra`).
- **v3.0.0 passed `verify.sh`: 16/16.**
- **v3.1.0 failed one check**: `ff_rand_0` at 183 sigma. Root cause found and
  fixed in v3.2.0 — see below.
- v3.2.0 needs one more run: `./verify.sh`.

## The bug v3.1.0 exposed

`ff_rand_0` measures `q[1]`, applies `h q[1]`, then measures `q[1]` again. The
backend wrote classical bits with

```cpp
if (out) cl |= 1 << g.clbit;      // WRONG
```

which can only set a bit, never clear it. So if the second measurement
returned 0, the clbit kept its old value of 1. The distribution came out
0.75/0.25 instead of 0.5/0.5 — 183 sigma.

Fixed at all three sites to overwrite:

```cpp
cl = (cl & ~(1 << g.clbit)) | (out ? (1 << g.clbit) : 0);
```

This is the first time any corpus produced a re-measurement with a gate in
between, which is why 191 circuit cases and 17 mid-circuit cases never caught
it. A regression test now isolates it directly.

## What changed in v3.1.0

Qiskit writes `if (c == 1)` — with a space, and conditioning on a **whole
register**, not a single bit. The v3.0.0 parser required `if(c[0]==1)` with no
space and rejected multi-bit registers. Both were wrong, and no test caught
them because nothing had compared against Qiskit's actual output.

Conditions are now a mask comparison, matching QASM 2 semantics:

```cpp
struct Gate {
    int cond_mask = 0;    // apply only when (cl & cond_mask) == cond_value
    int cond_value = 0;
};
```

- `c.if_(3, 1)`        → mask `1<<3`,  value `1<<3`
- `c.if_mask(m, v)`    → arbitrary mask
- `if (c[3]==1)`       → mask `1<<(base+3)`
- `if (c==1)` on 2 bits → mask `0b11 << base`, value `1 << base`

## New in this archive

| Item | What it does |
|---|---|
| `corpus_cond/` (12 circuits) | Qiskit `if_test` circuits with exact branching references |
| `./qhal_research condcirc corpus_cond` | compares C++ feed-forward to those references at 5 sigma |
| scheduler unitary check | rebuilds the circuit in schedule order and compares `circuit_unitary` |
| `verify.sh` | now runs 17 checks |

## Why this matters

`ff_flip_n2` is the load-bearing case: measure qubit 0, conditionally flip
qubit 1, measure both. The only possible outcomes are `00` and `11`. If the
C++ reports anything else, the conditional branch is broken.

## Still open

- Crosstalk is not modelled by the scheduler.
- A conditional on a user-defined QASM gate loses its condition during
  expansion (the parser carries it in locals the recursion resets).
- The density-matrix backend refuses conditionals.
