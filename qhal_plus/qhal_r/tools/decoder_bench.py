#!/usr/bin/env python3
"""Decoder benchmark: MWPM vs BP+OSD on identical shots.

Every decoder sees the same sampled syndromes from the same stim circuit, so
differences are the decoder and nothing else.

    python3 tools/decoder_bench.py --d 5 --rounds 5 --p 0.008 --shots 400

Requires: stim, pymatching, ldpc (see tools/requirements-decoder.txt).
"""
import argparse
import numpy as np
import stim
import pymatching
from ldpc import BpOsdDecoder


def make_circuit(d, rounds, p):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=d, rounds=rounds,
        after_clifford_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
        before_round_data_depolarization=p)


def parity_check(circuit):
    """H (detectors x mechanisms), L (observables x mechanisms), priors."""
    dem = circuit.detector_error_model(decompose_errors=True)
    cols = []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        dets = [t.val for t in inst.targets_copy() if t.is_relative_detector_id()]
        obs = [t.val for t in inst.targets_copy() if t.is_logical_observable_id()]
        cols.append((dets, obs, inst.args_copy()[0]))
    H = np.zeros((circuit.num_detectors, len(cols)), dtype=np.uint8)
    L = np.zeros((circuit.num_observables, len(cols)), dtype=np.uint8)
    priors = np.zeros(len(cols))
    for j, (dets, obs, pr) in enumerate(cols):
        H[dets, j] = 1
        L[obs, j] = 1
        priors[j] = pr
    return H, L, priors


def run(d, rounds, p, shots, seed):
    circuit = make_circuit(d, rounds, p)
    sampler = circuit.compile_detector_sampler(seed=seed)
    dets, obs = sampler.sample(shots, separate_observables=True)

    dem = circuit.detector_error_model(decompose_errors=True)
    mwpm = pymatching.Matching.from_detector_error_model(dem)
    pm = mwpm.decode_batch(dets)
    mwpm_rate = float(np.mean(np.any(pm != obs, axis=1)))

    H, L, priors = parity_check(circuit)
    results = {"MWPM (PyMatching)": mwpm_rate}
    for name, kw in (
        ("BP+OSD-0 (min-sum)", dict(bp_method="minimum_sum",
                                    ms_scaling_factor=0.625, osd_method="osd0")),
        ("BP+OSD-CS10 (product-sum)", dict(bp_method="product_sum",
                                           osd_method="osd_cs", osd_order=10)),
    ):
        dec = BpOsdDecoder(H, error_channel=list(priors), max_iter=100, **kw)
        fails = 0
        for k in range(shots):
            corr = dec.decode(dets[k].astype(np.uint8))
            if int((L @ corr)[0] % 2) != int(obs[k][0]):
                fails += 1
        results[name] = fails / shots

    print(f"d={d} rounds={rounds} p={p} shots={shots} "
          f"(H {H.shape[0]}x{H.shape[1]})")
    best = min(results.values())
    for name, rate in results.items():
        mark = "  <-- best" if rate == best else ""
        print(f"  {name:28s} {rate:.4f}{mark}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--p", type=float, default=0.008)
    ap.add_argument("--shots", type=int, default=400)
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()
    run(a.d, a.rounds if a.rounds else a.d, a.p, a.shots, a.seed)


if __name__ == "__main__":
    main()
