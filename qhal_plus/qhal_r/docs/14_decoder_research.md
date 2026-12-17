# Circuit-level decoding: what was tried, what failed, what is left

## 1. The question

Does the C++ minimum-weight matcher decode circuit-level surface-code
syndromes as well as PyMatching, and if not, why?

## 2. Method

stim generates `surface_code:rotated_memory_z` with `d` rounds and
circuit-level depolarising noise. Its detector error model is converted to a
weighted graph, and PyMatching decodes 2000 sampled syndromes. The C++ matcher
is given **the same graph and the same syndromes**, so any difference is the
decoder, not the noise model.

Three cases: d=3 r=3 p=0.008, d=3 r=3 p=0.015, d=5 r=5 p=0.008.

## 3. Results

| decoder | d=3 p=.008 | d=3 p=.015 | d=5 p=.008 |
|---|---|---|---|
| PyMatching (reference) | 0.0385 | 0.1205 | **0.0490** |
| C++ MWPM, shipped | 0.0385 | 0.1205 | 0.0860 |
| count minimal matchings per observable | — | — | 0.1565 |
| shortest-path probability mass | 0.0445 | 0.1255 | 0.1805 |
| merge same-observable edges only | 0.0870 | 0.1805 | 0.2680 |
| weight-window enumeration (delta=1) | 0.0370* | — | 0.0400* |

\* measured on a 300-1000 shot subset; identical to plain MWPM there, i.e. the
window changed no decision on the sampled shots.

Agreement with PyMatching's predictions: 100.00%, 100.00%, 94.10%.

## 4. The decisive measurement

Rates are a noisy proxy. Matching **weight** is not:

```
d=5, 2000 shots:  C++ weight 28.762259   PyMatching weight 28.762258
                  within 1e-6 on 1987/2000 shots
```

The C++ matcher finds the same minimum-weight matching as sparse blossom. It
is not searching badly. The d=5 gap is which of several *equal-weight*
matchings gets selected, and those flip different logical observables.

This also rules out a large class of explanations: the graph is not wrong (502
edges, identical weights), the distances are not wrong, and the DP is not
suboptimal (verified against brute-force enumeration on 40 syndromes, 0
mismatches).

## 5. Why each attempt failed

**Counting minimal matchings.** Assumes equal-weight matchings are equally
likely. They are not: a matching of weight W has probability ~exp(-W), and
within a tie the individual edge probabilities still differ. Counting discards
that and is strictly worse than the arbitrary tie-break, which is what the
numbers show (0.1565 vs 0.0860).

**Shortest-path probability mass.** Tries to fix the above by weighting paths
by product of edge probabilities. Two errors: it multiplies the masses of
different matched paths as if the paths were independent (they can share
edges), and it only sums over *shortest* paths, excluding configurations that
are one edge longer but far more numerous.

**Merging only same-observable edges.** Keeps parallel edges so the observable
is never discarded, but then the distance and the observable can come from
different parallel edges — the DP's cost says one thing and the path it
reconstructs says another. Measured worse at every distance.

**Weight-window enumeration.** The most principled of the four: enumerate every
matching with W <= W_min + delta and sum exp(-(W - W_min)) per observable.
On the sampled subsets it changed no decision. The reason is scale: at d=5 a
syndrome with 8 defects has 105 matchings, and the near-minimal ones are
mostly *equivalent* up to stabilisers, so they carry the same observable and
the sum does not move.

## 6. What the literature says is required

MWPM is not the maximum-likelihood decoder. The ML decoder computes

    P(o | syndrome) ∝ sum over error configurations consistent with the
                      syndrome that flip observable o of prod_i p_i

and picks the larger. MWPM keeps only the minimum-weight term. Beating MWPM
means summing the series, and there are three established ways:

1. **Belief-matching** (Panteleev & Kalachev): run belief propagation on the
   detector graph; use its marginals to reweight the matching graph, then run
   MWPM. BP is exact on trees and captures most of the degeneracy on the
   surface code. Reported gains of 10-30% in logical error rate over plain
   MWPM at circuit level.
2. **Tensor-network decoding** (Bravyi, Suchara, Vargo): contract the
   syndrome's tensor network exactly. Optimal, but exponential in the
   contraction width; practical only for small d or with approximation.
3. **Neural decoders** (Torlai & Melko and successors): learn the posterior
   directly. Competitive at small d, hard to scale and to certify.

## 7. The next experiment, concretely

Belief propagation is the tractable one and it fits the existing code:

1. Build the Tanner graph from the same 502-edge detector graph.
2. Run min-sum BP on the syndrome; it returns per-edge marginals.
3. Reweight each edge as `w' = log((1-m)/m)` where `m` is the marginal.
4. Run the existing MWPM on the reweighted graph.
5. Measure against PyMatching on the same 2000 shots.

Success criterion: d=5 rate below 0.0490 while d=3 stays at 0.0385. If BP
reaches parity but not below, the honest conclusion is that this framework
matches a production decoder at small distance and needs a different decoder
family to exceed it.

## 8. Honest summary

- The matcher is correct and weight-optimal.
- At d=3 it reproduces PyMatching exactly, on every shot.
- At d=5 it is 1.75x worse, entirely because of degenerate solutions.
- Four degeneracy heuristics were tried; all failed; the failures are
  explained above rather than hidden.
- Beating a production decoder needs belief propagation at minimum, which is
  the next piece of work and is not done.
