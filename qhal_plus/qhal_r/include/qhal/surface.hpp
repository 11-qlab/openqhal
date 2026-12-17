// Exact stabiliser analysis of the rotated surface code.
//
// No state vector is built: for a stabiliser state the expectation of a
// Pauli P is +1/-1 when +/-P is in the stabiliser group and 0 otherwise, so
// the single-qubit reduced state follows from the group alone.  That keeps
// d = 5 (25 data qubits) exact and instant.
#pragma once

#include <cstdint>
#include <vector>

#include "qhal/surface_data.hpp"

namespace qhal {

// Row-echelon basis of a set of GF(2) vectors, for span membership.
struct Gf2Span {
    int width = 0;
    std::vector<std::vector<uint8_t>> rows;   // reduced, pivot-first
    std::vector<int> pivot;                   // pivot column of each row

    void build(int w, const std::vector<std::vector<uint8_t>>& vecs) {
        width = w;
        rows.clear();
        pivot.clear();
        for (const auto& v : vecs) add(v);
    }

    // Returns true if the vector was independent (added).
    bool add(std::vector<uint8_t> v) {
        for (std::size_t r = 0; r < rows.size(); ++r) {
            if (v[pivot[r]]) {
                for (int i = 0; i < width; ++i) v[i] ^= rows[r][i];
            }
        }
        int p = -1;
        for (int i = 0; i < width; ++i)
            if (v[i]) { p = i; break; }
        if (p < 0) return false;
        // keep the basis reduced so membership tests stay cheap
        for (std::size_t r = 0; r < rows.size(); ++r)
            if (rows[r][p]) {
                for (int i = 0; i < width; ++i) rows[r][i] ^= v[i];
            }
        rows.push_back(std::move(v));
        pivot.push_back(p);
        return true;
    }

    bool contains(std::vector<uint8_t> v) const {
        for (std::size_t r = 0; r < rows.size(); ++r)
            if (v[pivot[r]])
                for (int i = 0; i < width; ++i) v[i] ^= rows[r][i];
        for (int i = 0; i < width; ++i)
            if (v[i]) return false;
        return true;
    }
};

struct SurfaceResult {
    int d = 0, n = 0;
    std::vector<double> pop1;          // per data qubit, codeword |0L>
    std::vector<double> pop1_hadamard; // after H on every data qubit
    bool all_half = false;
    bool all_half_hadamard = false;
    bool commute = false;
    int rank = 0;
};

// Build the state's stabiliser group <checks, Zbar> and read off populations.
inline SurfaceResult analyse_surface(const SurfaceDef& def, bool hadamard = false) {
    const int n = def.n, w = 2 * n;
    auto check_vec = [&](const SurfaceCheck& c) {
        std::vector<uint8_t> v(w, 0);
        for (int q : c.support) {
            if (c.type == 1) v[q] = 1;        // X part
            else v[n + q] = 1;                // Z part
        }
        return v;
    };

    std::vector<std::vector<uint8_t>> gens;
    for (const auto& c : def.checks) gens.push_back(check_vec(c));
    {   // the logical Z completes the codeword's stabiliser group
        std::vector<uint8_t> v(w, 0);
        for (int q : def.logical_z) v[n + q] = 1;
        gens.push_back(v);
    }

    if (hadamard) {
        for (auto& v : gens)
            for (int i = 0; i < n; ++i) std::swap(v[i], v[n + i]);
    }

    Gf2Span span;
    span.build(w, gens);

    SurfaceResult r;
    r.d = def.d;
    r.n = n;
    r.rank = static_cast<int>(span.rows.size());
    r.commute = true;
    for (std::size_t a = 0; a < gens.size() && r.commute; ++a)
        for (std::size_t b = a + 1; b < gens.size(); ++b) {
            int s = 0;
            for (int i = 0; i < n; ++i)
                s ^= gens[a][i] & gens[b][n + i];
            for (int i = 0; i < n; ++i)
                s ^= gens[a][n + i] & gens[b][i];
            if (s) { r.commute = false; break; }
        }

    auto& out = hadamard ? r.pop1_hadamard : r.pop1;
    out.assign(n, 0.5);
    bool all_half = true;
    for (int q = 0; q < n; ++q) {
        // population is 1/2 exactly when <Z_q> = 0, i.e. Z_q is not in the group
        std::vector<uint8_t> zq(w, 0);
        zq[n + q] = 1;
        std::vector<uint8_t> xq(w, 0);
        xq[q] = 1;
        std::vector<uint8_t> yq = xq;
        for (int i = 0; i < n; ++i) yq[n + i] = 0;
        yq[n + q] = 1;
        const bool z_in = span.contains(zq);
        const bool x_in = span.contains(xq);
        const bool y_in = span.contains(yq);
        if (!z_in) out[q] = 0.5;
        else out[q] = 0.0;                 // <Z_q> = +1 for the codeword
        if (z_in || x_in || y_in) all_half = false;
    }
    if (hadamard) r.all_half_hadamard = all_half;
    else r.all_half = all_half;
    return r;
}

}  // namespace qhal
