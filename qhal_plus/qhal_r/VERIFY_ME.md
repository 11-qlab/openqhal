# v4.25.0 — polish: the README was four releases out of date

Documentation only. No physics, no code changed.

## What was wrong

- **stale statistics**: 19 headers (actual 39), 4,595 lines (10,411), 13 doc
  pages (25), 479 files (610), 16 test suites (21), 50 framework checks (81),
  and "verify.sh runs 17 checks" (41)
- **a corrupted heading**: `## Layers added in v3` repeated four times on one
  line
- **a stale ctest claim**: "19/19 tests pass" - the CMake file now declares 35
  tests, and cmake is not installed here, so the row is marked as not
  re-verified rather than left as a number that was true once

## What was checked and found clean

- no build warnings
- no TODO/FIXME
- every doc is in the index and every index entry exists
- no broken markdown links
- no duplicated lines (apart from repeated table headers in the log)
- no trailing whitespace, no tabs
- the selftest count (12 golden checks) matches the README

## Why it matters

A README that says 19 headers when there are 39 is the same class of defect as
the stale STATUS.md numbers - a true statement that stopped being true. The
stats are the first thing a reader sees.
