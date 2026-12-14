# Claims Ledger

**Date:** 2026-12-15
**Purpose:** Separate simulated, compile-verified, and hardware-verified claims.
Addresses audit §6: "Documentation: Separate simulated, compile-verified and hardware-verified claims."

## Tiers

- **SIMULATED** — derived entirely from simulation. Reproducible by running
  the cited script. No hardware execution.
- **COMPILE-VERIFIED** — the pulse/schedule/program compiled through the
  OpenQHAL pipeline, with the artifact inspected. No hardware execution.
- **HARDWARE-VERIFIED** — measured on a physical device (IBM / QICK /
  Zurich / etc.).

## Current tier assignment

| Claim | Tier | Artifact |
|---|---|---|
| Fourier family beats DRAG (+0.49 pts) | SIMULATED | `block_g_summary.json` |
| Joint (Δ, β) calibration ill-posed (corr ≥ 0.94) | SIMULATED | `block_b_summary.json` |
| Ramsey Δ recovery (0.005 MHz, 6/6) | SIMULATED | `ramsey_v9_*.json` |
| Ramsey contrast flat in β (spread 0.018) | SIMULATED | `ramsey_v9_*.json` |
| β from P1 at calibrated δ | SIMULATED | `block_a_summary.json` |
| Leakage-Pauli comparable at A6 (0.94×) | SIMULATED | `block_p2_summary.json` v3 |
| Bipartite scheduling dominates by 33% | SIMULATED | `p4_crosstalk_*.json` |
| Predictive Kalman cheapest safe (6 vs 9) | SIMULATED | `p5_drift_*.json` |
| ASAP dies at N=1000 (F_avg=8.76e-11) | SIMULATED | `c2_v2_*.json` |
| Block A6 waveform comparison | SIMULATED | `block_a_summary.json` |

**No HARDWARE-VERIFIED claims exist in this repository.** IBM Quantum
Bell/GHZ results cited elsewhere are from the parent OpenQHAL project.

## How to promote a claim

- **SIMULATED → COMPILE-VERIFIED:** compile the pulse through `qhalc`
  and inspect the compiled program / waveforms. Fourier family needs
  it added to the C++ compiler first.
- **COMPILE-VERIFIED → HARDWARE-VERIFIED:** upload to QICK / Zurich /
  IBM and measure.
- **SIMULATED → HARDWARE-VERIFIED directly:** for calibration (B14, B7),
  replace `rng.binomial(N, p1)` with a real hardware measurement call
  and re-run.

## Withdrawn (historical record)

See `WITHDRAWN.md`. Summary:

- **E2/E3 E2 v1 leakage validation** — withdrawn 2026-12-14,
  corrected by E2 v2 + E3 v3.
- **C2 v1 circuit-fidelity interpretation** — withdrawn 2026-12-14,
  corrected by C2 v2.
- **P4/P5 hardware-level implications** — withdrawn 2026-12-14;
  numeric values stand, hardware-claim layer withdrawn pending
  validation on QICK/Zurich.
