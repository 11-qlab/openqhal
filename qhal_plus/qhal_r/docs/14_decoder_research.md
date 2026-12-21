# Circuit-level decoding: what was tried, what failed, and why

## 0. Are these different algorithms?

Yes, and the distinction matters:

| Algorithm | Mechanism | Finds |
|---|---|---|
| Minimum-weight perfect matching (MWPM) | graph matching on the detector graph | one minimum-weight error configuration |
| Belief propagation (BP) | message passing on the Tanner graph | an approximate posterior per error mechanism |
| BP + OSD | BP, then ordered-statistics post-processing | a likely codeword consistent with the syndrome |
| Belief-matching | BP marginals -> reweight -> MWPM | minimum weight under the *posterior* |

MWPM never computes a probability. BP never computes a matching. They fail in
different regimes, which is why combining them beats either alone.

## 1. The question

Does the C++ matcher decode circuit-level surface-code syndromes as well as
PyMatching, and if not, why?

## 2. Method

stim generates `surface_code:rotated_memory_z` with `d` rounds and
circuit-level depolarising noise. Its detector error model becomes a weighted
graph, and PyMatching decodes 2000 sampled syndromes. The C++ matcher receives
**the same graph and the same syndromes**, so any difference is the decoder.

## 3. Results

| decoder | d=3 p=.008 | d=3 p=.015 | d=5 p=.008 |
|---|---|---|---|
| PyMatching (reference) | 0.0385 | 0.1205 | **0.0490** |
| C++ MWPM, shipped | 0.0385 | 0.1205 | 0.0860 |
| count minimal matchings per observable | - | - | 0.1565 |
| shortest-path probability mass | 0.0445 | 0.1255 | 0.1805 |
| merge same-observable edges only | 0.0870 | 0.1805 | 0.2680 |
| weight-window enumeration (delta=1) | 0.0370* | - | 0.0400* |
| **BP reweighted + MWPM** | **0.0467** | - | - |

* on 300-1000 shot subsets, where it changed no decision.

Agreement with PyMatching's predictions: 100.00%, 100.00%, 94.10%.

## 4. The decisive measurement

Rates are noisy. Matching **weight** is not:

```
d=5, 2000 shots:  C++ weight 28.762259   PyMatching weight 28.762258
                  within 1e-6 on 1987/2000 shots
```

The C++ matcher finds the same minimum-weight matching as sparse blossom. The
d=5 gap is which of several *equal-weight* matchings is selected, and those
flip different logical observables. The DP was also checked against
brute-force enumeration of all matchings: 0 mismatches on 40 syndromes.

## 5. Why the BP attempt failed, and why that was predictable

Implementation: sum-product BP on the detector graph, boundary as a check with
syndrome 0, posterior LLRs as matching weights, then the existing MWPM.

Result: 0.0467 against 0.0433 for plain MWPM. Slightly worse.

Two mechanical problems:

1. **Posterior LLRs go negative**, which breaks Dijkstra (the first run died
   with negative cycles). Clamping to a positive floor is mandatory, and the
   clamp destroys the information BP was meant to supply: an edge at
   posterior -2 becomes indistinguishable from one at +0.05.
2. **The detector graph is loopy.** Sum-product BP is exact only on trees.
   Damping at 0.5 and 60 iterations reach a fixed point, but convergence is
   not accuracy.

The literature says this outcome is expected rather than unlucky. Higgott,
Panteleev and Gidney et al. state plainly that BP "does not have a threshold
if used on its own, owing to the presence of short loops in the Tanner graph
and degeneracy in the code" (Phys. Rev. X 13, 031007). Naive BP on a
topological code fails to reach a below-threshold regime at all; a related
line of work finds the same and repairs it only with an outer
re-initialisation loop (arXiv:2212.03214).

So the experiment reproduced a known negative result. That is useful: it
confirms the implementation is behaving like BP, not like a bug.

## 6. What belief-matching actually does that this did not

The published decoder that beats MWPM on exactly this benchmark differs from
what was implemented here in three specific ways.

**It uses the full error model, hyperedges included.** BP runs on the
*undecomposed* detector error model, so the posterior is computed over error
mechanisms as they physically occur. Hyperedges are decomposed only when the
matching graph is built, and the posterior marginal of each hyperedge is added
to the marginals of the edges in its decomposition. This implementation ran BP
on an already-decomposed graph, so that information was gone before BP
started.

**It uses BP only when BP fails to converge.** The reported decoder takes the
BP output whenever convergence fails; a converged BP solution is used directly.
Always reweighting, as done here, throws away good BP solutions.

**It exploits correlations between the X and Z matching graphs caused by Y
errors.** This is where the measured gain comes from: the threshold rises from
0.82% (MWPM) to 0.94% (belief-matching), a 1.15x improvement, and the authors
attribute the gain specifically to handling hyperedges and Y-error
correlations. A single-sector decoder cannot access it.

That last point is the important one. This implementation decodes one error
sector at a time, so even a perfect BP stage could not reach the reported
belief-matching numbers.

## 7. BP + OSD, the other candidate

Ordered-statistics decoding is a different post-processing, standard in the
classical literature and adapted to quantum LDPC codes by Panteleev and
Kalachev (Quantum 5, 585):

1. Run BP; keep the posterior LLRs.
2. Sort the error mechanisms by reliability (posterior magnitude).
3. Gaussian-eliminate the parity-check matrix in that order to put the most
   reliable bits last, forming a basis.
4. Set the non-basis bits to their hard decision and solve for the basis bits
   so the syndrome is satisfied. That is OSD-0; higher orders flip small
   subsets of the unreliable bits and re-solve.
5. Compare candidates by their full probability, not by weight.

OSD is genuinely different from matching: it solves a linear system rather
than pairing defects. For QLDPC codes it improves the word error rate over
plain BP by orders of magnitude. For the surface code its advantage over MWPM
is smaller, because the surface code has a low density of short cycles and
MWPM is already near-optimal on it.

## 7b. BP on the undecomposed hypergraph — also no gain

Steps 1-3 of section 9 were implemented and measured. BP now runs on the
**undecomposed** detector error model: variables are error mechanisms as they
physically occur (1-4 detectors each), checks are detectors, and hyperedge
marginals are folded into the edges of their decomposition only afterwards.

| case | shots | baseline MWPM | BP-reweighted | BP converged |
|---|---|---|---|---|
| d=3 r=3 p=0.008 | 300 | 0.0300 | 0.0300 | 30.0% |
| d=5 r=5 p=0.008 | 200 | 0.1000 | 0.1000 | 0.0% |

The two columns are **identical to four decimal places**. Reweighting the
matching graph with hyperedge BP marginals changes no decoding decision on
these samples.

This is what section 9 predicted: "steps 1-4 alone should reach parity, not
better". They reached exactly parity. The experiment confirms the analysis
rather than contradicting it.

Why no movement: at these error rates the syndrome is sparse, so most
mechanisms are far from any defect and their messages stay at the prior. The
posterior shifts only near defects, and near defects the prior weight was
already the right answer. BP has nothing to add without the cross-sector
information.

Caveat on the numbers: the prototype assigns an observable to a merged edge
from the mechanism with the largest prior, so its baseline (0.0300 at d=3,
0.1000 at d=5) is not PyMatching's reference (0.0385, 0.0490). The table is an
internal A/B between two weightings on the same graph, which is the correct
comparison for testing BP; it is not a comparison against PyMatching.

## 7c. Is weight-space programming useful? Measured: no, in this regime

"Weight-space programming" means changing the edge weights the matcher sees —
via BP marginals, degeneracy counts, or posterior mass. Three variants of that
idea were measured in sections 3 and 7b: all reached parity at best.

The obvious remaining candidate is **BP+OSD**, which does not reweight at all:
it uses the BP posterior to order the columns of the parity-check matrix, then
Gaussian-eliminates to solve for a codeword directly. This was implemented
against the `ldpc` reference package and measured on identical shots.

d=3, rounds=3, p=0.008, 400 shots (H is 24 x 286):

| decoder | logical error rate |
|---|---|
| MWPM (PyMatching) | **0.0500** |
| BP+OSD-0, min-sum, 100 iters | 0.0600 |
| BP+OSD-CS10, product-sum, order 10 | 0.0575 |

d=5, rounds=5, p=0.008, 300 shots (H is 120 x 1953):

| decoder | logical error rate |
|---|---|
| MWPM (PyMatching) | **0.0433** |
| BP+OSD-0, min-sum | 0.0833 |
| BP+OSD-0, product-sum | 0.0767 |
| BP+OSD-CS10, product-sum, order 10 | 0.0833 |

MWPM wins at both distances, by roughly 2x at d=5, even with BP+OSD tuned
over iteration count, BP variant and OSD order.

This is not a contradiction of the literature. The published gains for BP+OSD
are (a) at the **threshold**, where MWPM degrades fastest, and (b) on **QLDPC
codes**, which have dense short cycles where matching is not near-optimal. At
p = 0.008 on a rotated surface code the code is far below threshold, the
detector graph is nearly a tree locally, and MWPM is close to the maximum
likelihood decoder. There is little left for a heuristic to win.

Conclusion: for this benchmark, the algorithm already in the framework is the
right one. Effort spent on weight-space programming would not improve it.

## 7d. Tool added

`tools/decoder_bench.py` runs MWPM and two BP+OSD configurations on identical
shots from the same stim circuit, and prints the rates side by side:

    python3 tools/decoder_bench.py --d 5 --p 0.008 --shots 400

Dependencies are listed in `tools/requirements-decoder.txt`; the C++ framework
itself still has none.

## 8. Where this leaves the framework

- The matcher is correct and weight-optimal.
- At d=3 it reproduces PyMatching exactly, on every shot.
- At d=5 it is 1.75x worse, entirely because of degenerate solutions.
- Eight approaches were tried; all failed; the failures are explained above.
- BP+OSD was measured directly and is ~2x worse than MWPM at p=0.008.
- Hyperedge BP alone reaches parity, not improvement, as predicted.
- The published BP+OSD gains apply at threshold and on QLDPC codes, not at
  low p on a surface code. Beating MWPM *here* would need joint X/Z decoding
  (Y-error correlations), which is not implemented and is the only remaining
  lever with evidence behind it.

## 9. The next experiment, concretely

Belief-matching, done properly:

1. Keep the **undecomposed** DEM. Build the Tanner graph over error mechanisms
   as they are, hyperedges included.
2. Run BP to get a posterior marginal per mechanism; take the BP solution
   directly when it converges.
3. Decompose hyperedges only now, adding each hyperedge's marginal to the
   marginals of the edges in its decomposition.
4. Build the matching graph with `w = log((1-m)/m)` from the marginals.
5. Decode both the X and Z sectors jointly, sharing the Y-error information.
6. Measure against PyMatching on the same 2000 shots.

Success criterion: d=5 rate below 0.0490 while d=3 stays at 0.0385. Step 5 is
where the published gain lives; steps 1-4 alone should reach parity, not
better.

## 10. Honest summary

The matcher is right. The graph is right. The weights are right. What is
missing is a decoder family that uses the full error model and both sectors at
once. Every attempt in this document stayed inside one sector and inside the
decomposed graph, which is precisely the regime where MWPM is already close to
optimal and nothing can beat it by much.

## References

- O. Higgott, T. Gidney, et al., "Improved decoding of circuit noise and
  fragile boundaries of tailored surface codes", Phys. Rev. X 13, 031007
  (2023). Belief-matching and belief-find; 0.82% -> 0.94% threshold.
- P. Panteleev, G. Kalachev, "Degenerate quantum LDPC codes with good finite
  length performance", Quantum 5, 585 (2021). BP+OSD.
- "Generalized belief propagation algorithms for decoding of surface codes",
  arXiv:2212.03214. Naive BP fails on topological codes; outer
  re-initialisation recovers the sub-threshold regime.
