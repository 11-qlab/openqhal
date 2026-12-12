#!/usr/bin/env python3
"""Blind IBM prediction: simulate -> predict -> submit -> measure -> compare.

Run order (the ordering matters — it makes the test blind):
  1. Read live calibration from ibm_kingston
  2. Predict P(00)+P(11) from the OpenQHAL model using those exact parameters
  3. Transpile and submit the Bell circuit
  4. Wait for the result
  5. Compare. Print |dP|. Do NOT re-fit after seeing the measurement.

The prediction is printed BEFORE submission. The log records this.

Usage:
    export QISKIT_IBM_TOKEN="..."
    python scripts/ibm_blind_prediction.py                  # full run
    python scripts/ibm_blind_prediction.py --dry-run        # predict only
    python scripts/ibm_blind_prediction.py --shots 2048
    python scripts/ibm_blind_prediction.py --backend ibm_fez
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np


# ---- Step 0: dependencies ---------------------------------------------------

def require_deps():
    try:
        from qiskit import QuantumCircuit
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
    except ImportError as e:
        print(f"ERROR: {e}")
        print("Install with:")
        print("  pip install 'qiskit>=2.0' 'qiskit-ibm-runtime>=0.40'")
        sys.exit(1)
    return QuantumCircuit, generate_preset_pass_manager, QiskitRuntimeService, Sampler


# ---- Step 1: connect + read live calibration --------------------------------

def connect_and_pick_pair(service, backend_name, manual_qubits=None):
    """Return (backend, (q0, q1), calibration_dict)."""
    backends = service.backends(operational=True, simulator=False)
    names = [b.name for b in backends]
    print(f"  available QPUs: {names}")

    if backend_name not in names:
        # Try the requested backend anyway (it may be in a different instance)
        try:
            backend = service.backend(backend_name)
            print(f"  WARNING: {backend_name} not in default list, using it directly")
        except Exception as e:
            print(f"  ERROR: cannot access {backend_name}: {e}")
            sys.exit(1)
    else:
        backend = service.backend(backend_name)

    print(f"  backend: {backend.name} ({backend.num_qubits} qubits)")

    props = _safe_properties(backend)

    def qcal(q):
        t1 = props["t1"](q)
        t2 = props["t2"](q)
        ro = props["readout"](q)
        return {"t1_s": t1, "t2_s": t2, "readout": ro}

    if manual_qubits:
        q0, q1 = manual_qubits
        print(f"  using user-specified pair ({q0}, {q1})")
    else:
        # Pick the best-connected pair by combined readout error, then T1/T2
        cm = _coupling_map(backend)
        best = None
        for (a, b) in cm:
            if a >= backend.num_qubits or b >= backend.num_qubits:
                continue
            ca, cb = qcal(a), qcal(b)
            score = ca["readout"] + cb["readout"]
            # tie-break by T1/T2 magnitude
            score -= 1e-6 * (min(ca["t1_s"], cb["t1_s"]) +
                             min(ca["t2_s"], cb["t2_s"]))
            if best is None or score < best[0]:
                best = (score, (a, b))
        if best is None:
            print("  ERROR: no coupled pair found")
            sys.exit(1)
        q0, q1 = best[1]
        print(f"  selected pair ({q0}, {q1}) by lowest combined readout error")

    cal = {
        "backend": backend.name,
        "q0": q0, "q1": q1,
        "q0_cal": qcal(q0),
        "q1_cal": qcal(q1),
    }

    # Gate durations if available, else documented defaults
    cal["T_h_ns"]  = _gate_duration_ns(backend, "sx", q0) or 35.0
    cal["T_cz_ns"] = _gate_duration_ns(backend, "cx", (q0, q1)) or 350.0
    cal["durations_from_hardware"] = {
        "T_h_ns":  _gate_duration_ns(backend, "sx", q0) is not None,
        "T_cz_ns": _gate_duration_ns(backend, "cx", (q0, q1)) is not None,
    }
    return backend, (q0, q1), cal


def _safe_properties(backend):
    """Return dict of callables {t1, t2, readout} working across Qiskit versions."""
    # Preferred: backend.properties()
    try:
        p = backend.properties()
        if p is not None:
            return {
                "t1":     lambda q: p.t1(q),
                "t2":     lambda q: p.t2(q),
                "readout": lambda q: p.readout_error(q),
            }
    except Exception:
        pass
    # Fallback: backend.target.qubit_properties + measure error
    target = backend.target

    def _t1(q):
        qp = target.qubit_properties[q]
        return qp.t1 if qp and qp.t1 else 100e-6

    def _t2(q):
        qp = target.qubit_properties[q]
        return qp.t2 if qp and qp.t2 else 100e-6

    def _readout(q):
        inst = target["measure"].get((q,))
        if inst is not None and inst.error is not None:
            return inst.error
        return 1e-2

    return {"t1": _t1, "t2": _t2, "readout": _readout}


def _coupling_map(backend):
    """Return list of (a, b) pairs from the backend target."""
    target = backend.target
    pairs = []
    for name in ("cx", "cz", "ecr"):
        if name in target.operation_names:
            for qargs in target[name]:
                if len(qargs) == 2:
                    pairs.append(tuple(qargs))
    return pairs


def _gate_duration_ns(backend, op_name, qargs):
    try:
        target = backend.target
        if op_name == "sx":
            inst = target["sx"].get((qargs,))
        elif op_name == "cx":
            inst = target["cx"].get(tuple(qargs))
        else:
            return None
        if inst is None or inst.duration is None:
            return None
        return float(inst.duration) * 1e9  # s -> ns
    except Exception:
        return None


# ---- Step 2: predict (blind) ------------------------------------------------

def predict(cal, shots):
    """Run the OpenQHAL Bell model with the live calibration. Returns dict."""
    from qhal_plus.simulation.bell import (
        bell_fidelity, prepare_bell, prepare_bell_noiseless,
    )
    from qhal_plus.simulation.readout import bell_target_probability

    q0c, q1c = cal["q0_cal"], cal["q1_cal"]

    rho_ideal = prepare_bell_noiseless(
        T_h_ns=cal["T_h_ns"], T_cz_ns=cal["T_cz_ns"],
    )
    p_ideal = bell_target_probability(rho_ideal, 0.0, 0.0)

    p_readout_only = bell_target_probability(
        rho_ideal, q0c["readout"], q1c["readout"],
    )

    rho_noisy = prepare_bell(
        T_h_ns=cal["T_h_ns"], T_cz_ns=cal["T_cz_ns"],
        t1_q0_ns=q0c["t1_s"] * 1e9, t2_q0_ns=q0c["t2_s"] * 1e9,
        t1_q1_ns=q1c["t1_s"] * 1e9, t2_q1_ns=q1c["t2_s"] * 1e9,
    )
    f_bell = bell_fidelity(rho_noisy)
    p_model = bell_target_probability(
        rho_noisy, q0c["readout"], q1c["readout"],
    )

    return {
        "p_ideal":         p_ideal,
        "p_readout_only":  p_readout_only,
        "p_model":         p_model,
        "bell_fidelity_no_readout": f_bell,
        "predicted_target": p_model,
    }


# ---- Step 3: submit ---------------------------------------------------------

def submit(QuantumCircuit, generate_preset_pass_manager,
           Sampler, backend, pair, shots):
    q0, q1 = pair
    qc = QuantumCircuit(2)
    qc.ry(np.pi / 2.0, 0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])

    pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
    isa = pm.run(qc)

    print(f"  transpiled depth: {isa.depth()}, "
          f"ops: {dict(isa.count_ops())}")

    sampler = Sampler(mode=backend)
    job = sampler.run([isa], shots=shots)
    print(f"  job id: {job.job_id()}   (state: {job.status()})")
    return job


# ---- Step 4: compare --------------------------------------------------------

def compare(measured_counts, shots, prediction):
    total = sum(measured_counts.values())
    p00 = measured_counts.get("00", 0) / total
    p01 = measured_counts.get("01", 0) / total
    p10 = measured_counts.get("10", 0) / total
    p11 = measured_counts.get("11", 0) / total
    p_target = p00 + p11

    p_model = prediction["predicted_target"]
    d = p_target - p_model

    # Statistical uncertainty on p_target (binomial, k = p00*N + p11*N)
    n_target = measured_counts.get("00", 0) + measured_counts.get("11", 0)
    sigma = np.sqrt(p_target * (1.0 - p_target) / total)

    print()
    print(f"== Measured ==")
    print(f"  shots      = {total}")
    print(f"  P(00)      = {p00:.4f}  ({measured_counts.get('00', 0)})")
    print(f"  P(01)      = {p01:.4f}  ({measured_counts.get('01', 0)})")
    print(f"  P(10)      = {p10:.4f}  ({measured_counts.get('10', 0)})")
    print(f"  P(11)      = {p11:.4f}  ({measured_counts.get('11', 0)})")
    print(f"  P(00)+P(11) = {p_target:.4f}")
    print()
    print(f"== Compare ==")
    print(f"  Model prediction : {p_model:.4f}")
    print(f"  Measured         : {p_target:.4f}")
    print(f"  |dP|             : {abs(d)*100:.2f} pp")
    print(f"  sigma (stat)     : {sigma*100:.2f} pp")
    print(f"  sigma_units      : {abs(d)/sigma if sigma > 0 else float('inf'):.2f}")
    print()

    if abs(d) <= 2 * sigma:
        verdict = "PASS (within 2 sigma of statistical noise)"
    elif abs(d) < 0.02:
        verdict = "PASS (within 2 pp; residual consistent with coherent CNOT error)"
    elif abs(d) < 0.05:
        verdict = "WARN (2-5 pp; investigate readout model or CNOT coherent error)"
    else:
        verdict = "FAIL (>5 pp; model and hardware disagree)"
    print(f"  VERDICT: {verdict}")

    return {
        "measured_p_target": p_target,
        "measured_counts": dict(measured_counts),
        "shots": total,
        "p00": p00, "p01": p01, "p10": p10, "p11": p11,
        "sigma_stat": float(sigma),
        "abs_delta_pp": abs(d) * 100,
        "sigma_units": float(abs(d) / sigma) if sigma > 0 else None,
        "verdict": verdict,
    }


# ---- main ------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="ibm_kingston")
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--qubits", type=int, nargs=2, default=None,
                    metavar=("Q0", "Q1"),
                    help="manual qubit pair (default: auto-select)")
    ap.add_argument("--dry-run", action="store_true",
                    help="read calibration and predict, do not submit")
    ap.add_argument("--poll-seconds", type=float, default=5.0)
    args = ap.parse_args()

    QuantumCircuit, generate_preset_pass_manager, QiskitRuntimeService, Sampler = \
        require_deps()

    token = os.environ.get("QISKIT_IBM_TOKEN")
    if not token:
        print("ERROR: QISKIT_IBM_TOKEN not set")
        sys.exit(1)

    print(f"== {dt.datetime.utcnow().isoformat(timespec='seconds')} ==")
    print(f"Connecting to IBM Quantum...")
    try:
        service = QiskitRuntimeService(
            channel="ibm_quantum_platform", token=token,
        )
    except Exception as e:
        print(f"  ERROR: {e}")
        print("  If your account uses a CRN instance, add:")
        print('    QiskitRuntimeService(channel="ibm_quantum_platform",'
              ' token=..., instance="<CRN>")')
        sys.exit(1)

    print(f"\n== Step 1: live calibration ==")
    backend, pair, cal = connect_and_pick_pair(
        service, args.backend, manual_qubits=args.qubits,
    )

    q0c, q1c = cal["q0_cal"], cal["q1_cal"]
    print(f"  q{cal['q0']}: T1 = {q0c['t1_s']*1e6:.1f} us, "
          f"T2 = {q0c['t2_s']*1e6:.1f} us, "
          f"readout = {q0c['readout']*100:.2f}%")
    print(f"  q{cal['q1']}: T1 = {q1c['t1_s']*1e6:.1f} us, "
          f"T2 = {q1c['t2_s']*1e6:.1f} us, "
          f"readout = {q1c['readout']*100:.2f}%")
    print(f"  gate durations: T_h = {cal['T_h_ns']:.0f} ns "
          f"({'hw' if cal['durations_from_hardware']['T_h_ns'] else 'default'}), "
          f"T_cz = {cal['T_cz_ns']:.0f} ns "
          f"({'hw' if cal['durations_from_hardware']['T_cz_ns'] else 'default'})")

    print(f"\n== Step 2: BLIND PREDICTION (before submission) ==")
    pred = predict(cal, args.shots)
    print(f"  Ideal (no noise)           : {pred['p_ideal']*100:.4f}%")
    print(f"  + Readout only             : {pred['p_readout_only']*100:.4f}%")
    print(f"  + Decoherence over gates   : {pred['predicted_target']*100:.4f}%")
    print(f"  Bell F (no readout)        : {pred['bell_fidelity_no_readout']:.6f}")
    print()
    print(f"  >>> Prediction locked: P(00)+P(11) = "
          f"{pred['predicted_target']*100:.4f}% <<<")
    print()

    if args.dry_run:
        print("--dry-run: stopping before submission.")
        _save_experiment(cal, pred, None)
        return

    print(f"== Step 3: submit Bell circuit ({args.shots} shots) ==")
    job = submit(QuantumCircuit, generate_preset_pass_manager,
                 Sampler, backend, pair, args.shots)

    print(f"\n== Step 4: wait for result ==")
    t0 = time.time()
    while True:
        status = job.status()
        if status in ("DONE", "ERROR", "CANCELLED"):
            break
        if time.time() - t0 > 1800:
            print("  timeout (30 min)")
            break
        time.sleep(args.poll_seconds)
        print(f"  [{time.time()-t0:6.1f}s] {status}")
    print(f"  final: {job.status()}  ({time.time()-t0:.1f}s)")

    if job.status() != "DONE":
        print(f"  job did not complete: {job.status()}")
        sys.exit(1)

    print(f"\n== Step 5: measured vs prediction ==")
    result = job.result()
    counts = result[0].data.meas.get_counts()

    measured = compare(counts, args.shots, pred)
    _save_experiment(cal, pred, measured, job_id=job.job_id())


def _save_experiment(cal, pred, measured, job_id=None):
    out_dir = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "experiments")
    os.makedirs(out_dir, exist_ok=True)
    ts = dt.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_dir, f"ibm_blind_{ts}.json")
    payload = {
        "timestamp_utc": dt.datetime.utcnow().isoformat(),
        "backend": cal["backend"],
        "qubit_pair": [cal["q0"], cal["q1"]],
        "q0_cal": cal["q0_cal"],
        "q1_cal": cal["q1_cal"],
        "gate_durations_ns": {"T_h": cal["T_h_ns"], "T_cz": cal["T_cz_ns"]},
        "prediction": pred,
        "measurement": measured,
        "job_id": job_id,
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=float)
    print(f"\n  saved: {path}")


if __name__ == "__main__":
    main()
