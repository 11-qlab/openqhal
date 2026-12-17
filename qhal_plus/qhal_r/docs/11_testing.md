# Testing

| Suite | Command | Checks |
|---|---|---|
| per-module | `./tests/run_all.sh` | 13 suites |
| physics | `./qhal_research_tests` | 84 |
| framework | `./qhal_research_fw_test` | 81 |
| C API | `./qhal_research_abi_test` | 3 |
| CLI golden | `./qhal_research selftest` | 12 |
| Qiskit corpus | `./qhal_research corpus corpus` | 191 circuits |
| QuTiP physics | `./qhal_research physics corpus_physics/...` | 9 cases |
| QuTiP QEC | `./qhal_research qecphys corpus_qec/...` | 16 cases |
| QuTiP two-qubit | `./qhal_research twoqphys corpus_twoq/...` | 11 cases |

Golden values come from the Python reference suite and are reproduced to
1e-5. Transpiler passes are checked by unitary overlap, not by inspecting the
rewritten circuit.
