// Surface-code decoding, code-capacity model.
//
// The two error sectors (X-type errors caught by Z checks, and vice versa)
// decode independently.  Two decoders:
//   exact   - brute force minimum weight, valid up to 12 data qubits (d=3)
//   greedy  - pair syndrome nodes by shortest path; suboptimal, so its
//             logical error rate is an upper bound
#pragma once

#include <algorithm>
#include <functional>
#include <cstdint>
#include <queue>
#include <random>
#include <vector>

#include "qhal/surface_data.hpp"

namespace qhal {

struct DecodeGraph {
    int n = 0;                        // data qubits
    int boundary = 0;                 // node id for the boundary
    std::vector<std::vector<int>> adj;   // node -> neighbouring nodes
    std::vector<std::vector<int>> via;   // node -> data qubits on that edge
    std::vector<int> check_of_edge;      // unused placeholder
};

// Build the decoding graph for one sector (type = 0 for Z checks, 1 for X).
inline DecodeGraph build_graph(const SurfaceDef& def, int type) {
    std::vector<int> checks;
    for (std::size_t i = 0; i < def.checks.size(); ++i)
        if (def.checks[i].type == type) checks.push_back(static_cast<int>(i));
    std::vector<int> id(def.checks.size(), -1);
    for (std::size_t k = 0; k < checks.size(); ++k) id[checks[k]] = static_cast<int>(k);

    DecodeGraph g;
    g.n = def.n;
    g.boundary = static_cast<int>(checks.size());
    g.adj.assign(checks.size() + 1, {});
    g.via.assign(checks.size() + 1, {});

    // which checks touch each data qubit
    std::vector<std::vector<int>> touch(def.n);
    for (int c : checks)
        for (int q : def.checks[c].support) touch[q].push_back(id[c]);

    for (int q = 0; q < def.n; ++q) {
        if (touch[q].size() == 2) {
            const int a = touch[q][0], b = touch[q][1];
            g.adj[a].push_back(b); g.via[a].push_back(q);
            g.adj[b].push_back(a); g.via[b].push_back(q);
        } else if (touch[q].size() == 1) {
            const int a = touch[q][0];
            g.adj[a].push_back(g.boundary); g.via[a].push_back(q);
            g.adj[g.boundary].push_back(a); g.via[g.boundary].push_back(q);
        }
    }
    return g;
}

// Shortest path between two nodes; returns the data qubits along it.
inline std::vector<int> path_qubits(const DecodeGraph& g, int from, int to) {
    const int N = static_cast<int>(g.adj.size());
    std::vector<int> prev(N, -1), prevq(N, -1);
    std::queue<int> q;
    q.push(from);
    prev[from] = from;
    while (!q.empty()) {
        const int u = q.front(); q.pop();
        if (u == to) break;
        for (std::size_t k = 0; k < g.adj[u].size(); ++k) {
            const int v = g.adj[u][k];
            if (prev[v] != -1) continue;
            prev[v] = u;
            prevq[v] = g.via[u][k];
            q.push(v);
        }
    }
    std::vector<int> out;
    if (prev[to] == -1) return out;
    for (int v = to; v != from; v = prev[v]) out.push_back(prevq[v]);
    return out;
}

// Minimum-weight perfect matching by dynamic programming over subsets.
// Each defect either pairs with another defect or peels out to the boundary;
// the cheapest total is found exactly.  Cost is O(2^k k) in the number of
// defects k, so the caller falls back to a greedy pass above a cap.
inline std::vector<int> decode_mwpm(const DecodeGraph& g,
                                    const std::vector<int>& syndrome,
                                    int defect_cap = 16) {
    std::vector<int> defects;
    for (std::size_t i = 0; i < syndrome.size(); ++i)
        if (syndrome[i]) defects.push_back(static_cast<int>(i));
    const int k = static_cast<int>(defects.size());
    if (k == 0) return {};
    if (k > defect_cap) {
        // too many defects for the exact search: peel everything to the
        // boundary, which is a valid correction and never crashes
        std::vector<int> corr;
        for (int d : defects) {
            const auto p2 = path_qubits(g, d, g.boundary);
            corr.insert(corr.end(), p2.begin(), p2.end());
        }
        return corr;
    }

    // pairwise shortest paths, cached
    std::vector<std::vector<int>> dist(k, std::vector<int>(k + 1, -1));
    std::vector<std::vector<std::vector<int>>> path(
        k, std::vector<std::vector<int>>(k + 1));
    for (int a = 0; a < k; ++a) {
        for (int b = a + 1; b < k; ++b) {
            auto q = path_qubits(g, defects[a], defects[b]);
            dist[a][b] = dist[b][a] = q.empty() ? (1 << 20) : static_cast<int>(q.size());
            path[a][b] = path[b][a] = q;
        }
        auto qb = path_qubits(g, defects[a], g.boundary);
        dist[a][k] = qb.empty() ? (1 << 20) : static_cast<int>(qb.size());
        path[a][k] = qb;
    }

    const int full = (1 << k) - 1;
    std::vector<int> memo(1 << k, -1);
    std::vector<std::vector<int>> choice(1 << k);
    std::function<int(int)> best = [&](int mask) -> int {
        if (mask == 0) return 0;
        if (memo[mask] >= 0) return memo[mask];
        const int a = __builtin_ctz(static_cast<unsigned>(mask));
        int best_cost = dist[a][k] + best(mask ^ (1 << a));
        int pick = -1;
        choice[mask] = {a, -1};
        for (int b = 0; b < k; ++b) {
            if (b == a || !(mask >> b & 1)) continue;
            const int c = dist[a][b] + best(mask ^ (1 << a) ^ (1 << b));
            if (c < best_cost) {
                best_cost = c;
                pick = b;
                choice[mask] = {a, b};
            }
        }
        (void)pick;
        memo[mask] = best_cost;
        return best_cost;
    };
    best(full);

    std::vector<int> corr;
    int mask = full;
    while (mask) {
        const int a = choice[mask][0];
        const int b = choice[mask][1];
        const auto& pth = path[a][b < 0 ? k : b];
        corr.insert(corr.end(), pth.begin(), pth.end());
        mask ^= (1 << a);
        if (b >= 0) mask ^= (1 << b);
    }
    return corr;
}

// Exact minimum-weight correction for small codes (d=3): try every subset.
inline std::vector<int> decode_exact(const SurfaceDef& def, int type,
                                     const std::vector<int>& syndrome) {
    std::vector<int> checks;
    for (std::size_t i = 0; i < def.checks.size(); ++i)
        if (def.checks[i].type == type) checks.push_back(static_cast<int>(i));
    std::vector<int> best;
    std::size_t best_w = static_cast<std::size_t>(-1);
    const int n = def.n;
    for (std::uint32_t mask = 0; mask < (1u << n); ++mask) {
        const std::size_t w = __builtin_popcount(mask);
        if (w >= best_w) continue;
        bool ok = true;
        for (std::size_t c = 0; c < checks.size() && ok; ++c) {
            int par = 0;
            for (int q : def.checks[checks[c]].support)
                if (mask >> q & 1) par ^= 1;
            if (par != syndrome[c]) ok = false;
        }
        if (!ok) continue;
        best_w = w;
        best.clear();
        for (int q = 0; q < n; ++q)
            if (mask >> q & 1) best.push_back(q);
    }
    return best;
}

// Logical failure: (error xor correction) commutes with the logical Z.
inline bool logical_failure(const SurfaceDef& def, const std::vector<int>& err,
                            const std::vector<int>& corr) {
    std::vector<int> par(def.n, 0);
    for (int q : err) par[q] ^= 1;
    for (int q : corr) par[q] ^= 1;
    int s = 0;
    for (int q : def.logical_z) s ^= par[q];
    return s != 0;
}

struct LogicalRate {
    double p_logical = 0.0;
    int trials = 0;
    int failures = 0;
};

// Monte Carlo over independent X errors on the data qubits.
inline LogicalRate code_capacity_rate(const SurfaceDef& def, double p, int trials,
                                      std::uint64_t seed, bool exact) {
    std::vector<int> checks;
    for (std::size_t i = 0; i < def.checks.size(); ++i)
        if (def.checks[i].type == 0) checks.push_back(static_cast<int>(i));
    const DecodeGraph g = build_graph(def, 0);
    std::mt19937_64 rng(seed);
    std::bernoulli_distribution coin(p);

    LogicalRate out;
    out.trials = trials;
    for (int t = 0; t < trials; ++t) {
        std::vector<int> err;
        for (int q = 0; q < def.n; ++q)
            if (coin(rng)) err.push_back(q);
        std::vector<int> syn(checks.size(), 0);
        for (std::size_t c = 0; c < checks.size(); ++c) {
            int par = 0;
            for (int q : def.checks[checks[c]].support)
                for (int e : err)
                    if (e == q) { par ^= 1; break; }
            syn[c] = par;
        }
        const std::vector<int> corr = exact ? decode_exact(def, 0, syn)
                                            : decode_mwpm(g, syn);
        if (logical_failure(def, err, corr)) ++out.failures;
    }
    out.p_logical = static_cast<double>(out.failures) / trials;
    return out;
}

}  // namespace qhal
