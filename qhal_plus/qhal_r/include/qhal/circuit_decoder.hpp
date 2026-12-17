// Circuit-level decoding: minimum-weight matching on a detector graph.
//
// Unlike decoder.hpp (code capacity, checks derived from geometry), the graph
// here comes from a detector error model: nodes are detectors, node `n` is
// the boundary, and every edge carries a weight (-log p/(1-p)) and a mask of
// the logical observables it flips.
//
// The matcher is exact minimum-weight perfect matching by dynamic programming
// over defect subsets, with weighted shortest paths from Dijkstra.  It is
// exponential in the number of defects, so a cap falls back to peeling.
#pragma once

#include <algorithm>
#include <functional>
#include <queue>
#include <utility>
#include <vector>

namespace qhal {

struct DemGraph {
    int n = 0;                                   // detectors; n is the boundary
    std::vector<std::vector<std::pair<int, double>>> adj;
    std::vector<std::vector<int>> obs;           // observable mask per edge
};

inline int dem_boundary(const DemGraph& g) { return g.n; }

// Weighted shortest distances from `src` over detectors plus the boundary.
inline std::vector<double> dem_distances(const DemGraph& g, int src) {
    const double INF = 1e300;
    std::vector<double> dist(g.n + 1, INF);
    using Item = std::pair<double, int>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
    dist[src] = 0.0;
    pq.push({0.0, src});
    while (!pq.empty()) {
        const auto [d, u] = pq.top();
        pq.pop();
        if (d > dist[u]) continue;
        for (std::size_t k = 0; k < g.adj[u].size(); ++k) {
            const int v = g.adj[u][k].first;
            const double w = g.adj[u][k].second;
            if (d + w < dist[v]) {
                dist[v] = d + w;
                pq.push({dist[v], v});
            }
        }
    }
    return dist;
}

// Observable mask accumulated along a shortest path src -> dst.
inline int dem_path_obs(const DemGraph& g, int src, int dst) {
    const double INF = 1e300;
    std::vector<double> dist(g.n + 1, INF);
    std::vector<int> prev(g.n + 1, -1), prev_obs(g.n + 1, 0);
    using Item = std::pair<double, int>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
    dist[src] = 0.0;
    pq.push({0.0, src});
    while (!pq.empty()) {
        const auto [d, u] = pq.top();
        pq.pop();
        if (d > dist[u]) continue;
        for (std::size_t k = 0; k < g.adj[u].size(); ++k) {
            const int v = g.adj[u][k].first;
            const double w = g.adj[u][k].second;
            if (d + w < dist[v]) {
                dist[v] = d + w;
                prev[v] = u;
                prev_obs[v] = g.obs[u][k];
                pq.push({dist[v], v});
            }
        }
    }
    if (prev[dst] == -1) return 0;
    int mask = 0;
    for (int v = dst; v != src; v = prev[v]) mask ^= prev_obs[v];
    return mask;
}

// Decode one syndrome.  Returns the predicted observable mask.
inline int dem_decode(const DemGraph& g, const std::vector<int>& defects,
                      int defect_cap = 18) {
    const int k = static_cast<int>(defects.size());
    if (k == 0) return 0;
    if (k == 1) return dem_path_obs(g, defects[0], g.n);

    if (k > defect_cap) {
        // too many defects for the exact search: peel each to the boundary
        int mask = 0;
        for (int d : defects) mask ^= dem_path_obs(g, d, g.n);
        return mask;
    }

    // pairwise distances to each other and to the boundary
    std::vector<std::vector<double>> dist(k, std::vector<double>(k + 1, 0.0));
    for (int a = 0; a < k; ++a) {
        const std::vector<double> d = dem_distances(g, defects[a]);
        for (int b = 0; b < k; ++b)
            if (b != a) dist[a][b] = d[defects[b]];
        dist[a][k] = d[g.n];
    }

    const int full = (1 << k) - 1;
    std::vector<double> memo(1 << k, -1.0);
    std::vector<std::pair<int, int>> choice(1 << k, {-1, -1});
    std::function<double(int)> best = [&](int mask) -> double {
        if (mask == 0) return 0.0;
        if (memo[mask] >= 0.0) return memo[mask];
        const int a = __builtin_ctz(static_cast<unsigned>(mask));
        double best_cost = dist[a][k] + best(mask ^ (1 << a));
        choice[mask] = {a, -1};
        for (int b = 0; b < k; ++b) {
            if (b == a || !((mask >> b) & 1)) continue;
            const double c = dist[a][b] + best(mask ^ (1 << a) ^ (1 << b));
            if (c < best_cost) {
                best_cost = c;
                choice[mask] = {a, b};
            }
        }
        memo[mask] = best_cost;
        return best_cost;
    };
    best(full);

    int mask = full, out = 0;
    while (mask) {
        const int a = choice[mask].first;
        const int b = choice[mask].second;
        out ^= dem_path_obs(g, defects[a], b < 0 ? g.n : defects[b]);
        mask ^= (1 << a);
        if (b >= 0) mask ^= (1 << b);
    }
    return out;
}

}  // namespace qhal
