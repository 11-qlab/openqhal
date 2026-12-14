#!/usr/bin/env python3
"""Repeated-seed benchmarks with confidence intervals.

Addresses §6: "Benchmarks: Repeated seeds and confidence intervals."
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.stats import t as student_t


@dataclass
class BenchmarkResult:
    name: str
    n_seeds: int
    values: list[float]
    mean: float
    std: float
    sem: float
    ci_95_low: float
    ci_95_high: float
    ci_95: float
    median: float
    min_val: float
    max_val: float
    runtime_s: float
    seeds_used: list[int]


def benchmark(fn: Callable[[int], float], n_seeds: int = 10,
              base_seed: int = 42, name: str = "benchmark") -> BenchmarkResult:
    t0 = time.time()
    values = []
    seeds = []
    for k in range(n_seeds):
        seed = base_seed + k
        values.append(float(fn(seed)))
        seeds.append(seed)
    elapsed = time.time() - t0

    arr = np.array(values)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n_seeds > 1 else 0.0
    sem = float(std / np.sqrt(n_seeds)) if n_seeds > 1 else 0.0
    if n_seeds > 1:
        t_crit = float(student_t.ppf(0.975, df=n_seeds - 1))
        hw = t_crit * sem
    else:
        hw = 0.0

    return BenchmarkResult(
        name=name, n_seeds=n_seeds, values=values,
        mean=mean, std=std, sem=sem,
        ci_95_low=mean - hw, ci_95_high=mean + hw, ci_95=hw,
        median=float(np.median(arr)),
        min_val=float(arr.min()), max_val=float(arr.max()),
        runtime_s=elapsed, seeds_used=seeds,
    )


def bootstrap_ci(values: list[float], n_boot: int = 1000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    arr = np.array(values)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(arr), len(arr))
        boots.append(float(arr[idx].mean()))
    return (float(np.quantile(boots, alpha / 2)),
            float(np.quantile(boots, 1 - alpha / 2)))


def format_result(r: BenchmarkResult) -> str:
    return (f"{r.name}: {r.mean:.4g} +/- {r.ci_95:.4g} "
            f"(95% CI [{r.ci_95_low:.4g}, {r.ci_95_high:.4g}], "
            f"n={r.n_seeds}, {r.runtime_s:.2f}s)")
