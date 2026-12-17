#!/usr/bin/env python3
"""Circuit-level decoding corpus.

A real memory experiment: d rounds of noisy syndrome extraction with
circuit-level depolarising noise.  stim builds the circuit and its detector
error model; PyMatching decodes the sampled syndromes.

The C++ side receives the *same* detector graph and the *same* syndromes, so
it is compared as a decoder against a production decoder on identical input —
not against a different noise sampler.
"""
import json
import os

import numpy as np
import pymatching
import stim

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "corpus_circuit")


def build(d, p, rounds, shots, seed):
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d, rounds=rounds,
        after_clifford_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
        before_round_data_depolarization=p)
    dem = c.detector_error_model(decompose_errors=True)
    m = pymatching.Matching.from_detector_error_model(dem)

    sampler = c.compile_detector_sampler(seed=seed)
    dets, obs = sampler.sample(shots, separate_observables=True)
    pred = m.decode_batch(dets)
    errs = int(np.sum(np.any(pred != obs, axis=1)))
    return dem, dets, obs, pred, errs / shots


def main():
    os.makedirs(OUT, exist_ok=True)
    cases = []
    for d, rounds, p in ((3, 3, 0.008), (3, 3, 0.015), (5, 5, 0.008)):
        shots, seed = 2000, 12345
        dem, dets, obs, pred, rate = build(d, p, rounds, shots, seed)
        name = f"d{d}_r{rounds}_p{p:g}"
        print(f"  {name}: {dets.shape[1]} detectors, "
              f"{obs.shape[1]} observable(s), logical rate {rate:.5f}")

        nd = int(dets.shape[1])
        edges = []
        dropped = 0
        for inst in dem.flattened():
            if inst.type != "error":
                continue
            obits = 0
            for t in inst.targets_copy():
                if t.is_logical_observable_id():
                    obits |= 1 << t.val
            # split at the decomposition separators: each component is one
            # graph edge, and together they account for the whole error.
            # The observable is assigned to the FIRST component only, so that
            # using all components flips it exactly once.
            comps, cur = [], []
            for t in inst.targets_copy():
                if t.is_separator():
                    comps.append(cur); cur = []
                elif t.is_relative_detector_id():
                    cur.append(t.val)
            comps.append(cur)
            prob = inst.args_copy()[0] if inst.args_copy() else 0.5
            prob = min(max(prob, 1e-12), 1 - 1e-12)
            w = -np.log(prob / (1 - prob))
            for idx, comp in enumerate(comps):
                ob = obits if idx == 0 else 0
                if len(comp) == 2:
                    edges.append({"u": comp[0], "v": comp[1],
                                  "w": round(float(w), 9), "obs": ob})
                elif len(comp) == 1:
                    edges.append({"u": comp[0], "v": -1,
                                  "w": round(float(w), 9), "obs": ob})
                else:
                    dropped += 1
        if dropped:
            print(f"      warning: {dropped} components with >2 detectors dropped")

        # Merge parallel edges.  Several independent error mechanisms can
        # connect the same detector pair, and their combined flip probability
        # is  q = (1 - prod(1 - 2 p_i)) / 2,  which is *smaller* than any
        # individual p.  Keeping them separate and taking the minimum weight
        # gives longer paths and a measurably worse decoder.
        merged = {}
        for e in edges:
            # merge by detector pair.  Merging only same-observable edges
            # leaves parallel edges, and then the distance and the observable
            # can come from different edges - measured worse at every d.
            # normalise the boundary sentinel BEFORE keying: min(u, -1) is
            # -1, which reversed the edge and produced u = -1.  Python's
            # negative indexing hid it; C++ would have read out of bounds.
            uu = e["u"]
            vv = nd if e["v"] < 0 else e["v"]
            key = (min(uu, vv), max(uu, vv))
            prob = 1.0 / (1.0 + np.exp(min(e["w"], 60.0)))
            if key not in merged:
                merged[key] = {"u": key[0], "v": key[1], "q": prob,
                               "obs": e["obs"], "best": prob}
            else:
                m0 = merged[key]
                m0["q"] = (1.0 - (1.0 - 2 * m0["q"]) * (1.0 - 2 * prob)) / 2.0
                if prob > m0["best"]:
                    m0["best"] = prob
                    m0["obs"] = e["obs"]
        edges = []
        for key, m0 in merged.items():
            q = min(max(m0["q"], 1e-12), 1 - 1e-12)
            edges.append({"u": m0["u"], "v": -1 if m0["v"] == nd else m0["v"],
                          "w": round(float(-np.log(q / (1 - q))), 9),
                          "obs": m0["obs"]})

        print(f"      {len(merged)} merged edges from {sum(1 for _ in dem.flattened() if _.type == 'error')} errors")

        shot_list = []
        for k in range(shots):
            shot_list.append({
                "d": "".join("1" if b else "0" for b in dets[k]),
                "o": int(sum(int(obs[k][j]) << j for j in range(obs.shape[1]))),
                "p": int(sum(int(pred[k][j]) << j for j in range(pred.shape[1]))),
            })

        with open(os.path.join(OUT, name + ".json"), "w") as f:
            json.dump({"source": f"pymatching {pymatching.__version__} / "
                                 f"stim {stim.__version__}",
                       "d": d, "rounds": rounds, "p": p,
                       "num_detectors": int(dets.shape[1]),
                       "num_observables": int(obs.shape[1]),
                       "pymatching_rate": rate,
                       "edges": edges, "shots": shot_list}, f)
        cases.append({"name": name, "d": d, "rounds": rounds, "p": p,
                      "num_detectors": int(dets.shape[1]),
                      "pymatching_rate": rate, "edges": len(edges)})

    with open(os.path.join(OUT, "index.json"), "w") as f:
        json.dump({"cases": cases}, f, indent=1)
    print(f"wrote {len(cases)} cases")


if __name__ == "__main__":
    main()
