#!/usr/bin/env python3
"""Calibration-estimator reference: same synthetic data, independent fitter.

QuTiP generates the experiments, scipy's least_squares does the fitting.
The C++ estimators are then run on the identical data points, so any
disagreement is a difference between the two fitters, not the physics.
"""
import json
import os

import numpy as np
import qutip as qt
from scipy.optimize import curve_fit

ALPHA = -0.33 * 2 * np.pi
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "corpus_calib")
rng = np.random.default_rng(4242)

a = qt.destroy(3)
n = a.dag() * a
H0 = 0.5 * ALPHA * (n * n - n)
Hd = 0.5 * (a + a.dag())


def collapse(T1, T2):
    gphi = max(1.0 / T2 - 1.0 / (2.0 * T1), 0.0)
    return [np.sqrt(1.0 / T1) * a, np.sqrt(gphi / 2.0) * (2 * n - qt.qeye(3))]


def evolve(rho, H, t, c_ops):
    """Exact evolution under a constant H: the ODE solver goes stiff."""
    if t == 0:
        return rho
    P = (qt.liouvillian(H, c_ops) * t).expm()
    return qt.vector_to_operator(P * qt.operator_to_vector(rho))


def rabi(amp, t, T1=250000.0, T2=150000.0):
    """P1 after a square drive of duration t."""
    rho = qt.ket2dm(qt.basis(3, 0))
    rho = evolve(rho, H0 + amp * Hd, t, collapse(T1, T2))
    return float(np.real(rho[1, 1]))


def t1_decay(t, T1, T2, pi_amp=0.15, pi_time=10.472):
    rho = qt.ket2dm(qt.basis(3, 0))
    rho = evolve(rho, H0 + pi_amp * Hd, pi_time, collapse(T1, T2))
    rho = evolve(rho, H0, t, collapse(T1, T2))
    return float(np.real(rho[1, 1]))


def ramsey(t, det, sigma, T1=250000.0, T2=150000.0,
           amp=0.15, half=5.236, draws=60):
    """Ramsey with quasi-static detuning noise averaged over draws."""
    acc = 0.0
    for _ in range(draws):
        d = det + rng.normal(0.0, sigma)
        rho = qt.ket2dm(qt.basis(3, 0))
        rho = evolve(rho, H0 + d * n + amp * Hd, half, collapse(T1, T2))
        rho = evolve(rho, H0 + d * n, t, collapse(T1, T2))
        rho = evolve(rho, H0 + d * n + amp * Hd, half, collapse(T1, T2))
        acc += float(np.real(rho[1, 1]))
    return acc / draws


def fit_cos(t, p, f0):
    def model(t, om, a, b, c):
        return a * np.cos(om * t) + b * np.sin(om * t) + c
    popt, _ = curve_fit(model, t, p, p0=[f0, 0.5, 0.0, 0.5],
                        maxfev=20000)
    return float(popt[0])


def fit_exp(t, p, tau0):
    def model(t, tau, a, c):
        return a * np.exp(-t / tau) + c
    popt, _ = curve_fit(model, t, p, p0=[tau0, 1.0, 0.0], maxfev=20000)
    return float(popt[0])


def fit_ramsey_scipy(t, p, om0, T0):
    def model(t, om, T, a, b, c):
        env = np.exp(-(t / T) ** 2)
        return env * (a * np.cos(om * t) + b * np.sin(om * t)) + c
    # bound the frequency below Nyquist and the envelope to a sane range,
    # otherwise the fit wanders off to a harmonic
    lo = [0.0, 1000.0, -2.0, -2.0, -1.0]
    hi = [0.9 * np.pi / np.median(np.diff(t)), 1e6, 2.0, 2.0, 2.0]
    popt, _ = curve_fit(model, t, p, p0=[om0, T0, 0.4, 0.0, 0.5],
                        bounds=(lo, hi), maxfev=40000)
    return float(popt[0]), float(abs(popt[1]))


def main():
    os.makedirs(OUT, exist_ok=True)
    cases = []

    # Rabi at two amplitudes
    for amp in (0.15, 0.30):
        t = np.arange(0.0, 85.0, 2.0)
        p = np.array([rabi(amp, x) for x in t])
        cases.append({"kind": "rabi", "amp": amp, "t": t.tolist(),
                      "p": p.tolist(), "scipy_freq": fit_cos(t, p, amp)})
        print(f"  rabi amp={amp}: scipy freq={cases[-1]['scipy_freq']:.8f}")

    # T1 decay at two rates
    for T1 in (250000.0, 120000.0):
        t = np.linspace(0.0, 2.5 * T1, 16)
        p = np.array([t1_decay(x, T1, 0.6 * T1) for x in t])
        cases.append({"kind": "t1", "T1": T1, "t": t.tolist(), "p": p.tolist(),
                      "scipy_tau": fit_exp(t, p, T1)})
        print(f"  t1 T1={T1:.0f}: scipy tau={cases[-1]['scipy_tau']:.1f}")

    # Ramsey at two detunings
    for det_MHz, sigma_MHz in ((0.05, 0.00375), (0.10, 0.00375)):
        det = det_MHz * 2 * np.pi / 1000.0
        sigma = sigma_MHz * 2 * np.pi / 1000.0
        t = np.linspace(0.0, 120000.0, 61)
        p = np.array([ramsey(x, det, sigma) for x in t])
        om, T = fit_ramsey_scipy(t, p, det, 60000.0)
        cases.append({"kind": "ramsey", "det_MHz": det_MHz, "t": t.tolist(),
                      "p": p.tolist(), "scipy_freq": om, "scipy_T": T})
        print(f"  ramsey {det_MHz} MHz: scipy freq={om:.8e} T={T:.0f}")

    with open(os.path.join(OUT, "calib_cases.json"), "w") as f:
        json.dump({"source": "qutip " + qt.__version__ + " / scipy fits",
                   "cases": cases}, f, indent=1)
    print(f"wrote {len(cases)} cases")


if __name__ == "__main__":
    main()
