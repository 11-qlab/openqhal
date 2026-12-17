# Contributing

- C++20, no external dependencies.
- Every pass or numerical routine gets a golden-value test.
- Compiler passes are verified by unitary comparison, not by inspection.
- Add a test file per module; `tests/run_all.sh` picks it up automatically.
- Run `./tests/run_all.sh` and `./qhal_research selftest` before sending work.
