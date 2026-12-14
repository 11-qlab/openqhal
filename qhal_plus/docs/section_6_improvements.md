# Audit §6 Improvements — Status

**Date:** 2026-12-15
**Source:** OpenQHAL audit §6 "Important improvements to the existing project"

## Summary

| # | Item | Status | Location |
|---|---|---|---|
| 1 | ABI compatibility tests | pending (C++) | — |
| 2 | Calibration schema validation | delivered | `python/qhal/calibration_schema.py` |
| 3 | Waveform DAC constraints | delivered | `python/qhal/waveform_constraints.py` |
| 4 | Scheduler resource/timing validation | delivered | `python/qhal/schedule_validator.py` |
| 5 | Simulator numerical convergence tests | delivered | `tests/test_physics.py` (9/9) |
| 6 | Backend error and timeout handling | pending (C++) | — |
| 7 | Measurements: preserve raw data | delivered | `python/qhal/raw_shots.py` |
| 8 | Benchmarks: repeated seeds + CI | delivered | `python/qhal/benchmarks.py` |
| 9 | Documentation tier labels | delivered | `CLAIMS_LEDGER.md` |

**Delivered: 7/9. Pending (need C++): 2/9.**

## Pending items

### Item 1 — ABI compatibility tests

Requires C++ work: build openqhal's C library and test the frozen C ABI
v1 functions (`qhal_compile`, `qhal_schedule`, `qhal_render`, etc.)
against a frozen reference. Out of the Python simulation layer's scope.

### Item 6 — Backend error and timeout handling

Requires C++ work on the backend abstraction: consistent handling of
network errors, timeout behavior, and retry semantics across
IBM/QICK/Zurich/MockAWG. Hardware-blocked for validation.
