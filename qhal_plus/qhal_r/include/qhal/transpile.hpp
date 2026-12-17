// Transpiler: decomposition to a native gate set, and routing on a coupling map.
//
// Every pass is checked by comparing unitaries, not by trusting the rewrite.
#pragma once

#include <algorithm>
#include <cmath>
#include <map>
#include <queue>
#include <set>
#include <vector>

#include "qhal/circuit.hpp"
#include "qhal/sim.hpp"

namespace qhal {

struct CouplingMap {
    int n = 0;
    std::vector<std::pair<int, int>> edges;

    bool adjacent(int a, int b) const {
        for (const auto& e : edges)
            if ((e.first == a && e.second == b) || (e.first == b && e.second == a))
                return true;
        return false;
    }
    std::vector<int> neighbours(int a) const {
        std::vector<int> out;
        for (const auto& e : edges) {
            if (e.first == a) out.push_back(e.second);
            if (e.second == a) out.push_back(e.first);
        }
        return out;
    }
    // shortest path (inclusive), empty if disconnected
    std::vector<int> path(int a, int b) const {
        if (a == b) return {a};
        std::vector<int> prev(n, -1);
        std::queue<int> q;
        q.push(a);
        prev[a] = a;
        while (!q.empty()) {
            const int u = q.front(); q.pop();
            for (int v : neighbours(u)) {
                if (prev[v] != -1) continue;
                prev[v] = u;
                q.push(v);
            }
        }
        if (prev[b] == -1) return {};
        std::vector<int> p;
        for (int v = b; v != a; v = prev[v]) p.push_back(v);
        p.push_back(a);
        std::reverse(p.begin(), p.end());
        return p;
    }
    static CouplingMap line(int n) {
        CouplingMap m; m.n = n;
        for (int i = 0; i + 1 < n; ++i) m.edges.push_back({i, i + 1});
        return m;
    }
    static CouplingMap grid(int rows, int cols) {
        CouplingMap m; m.n = rows * cols;
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) {
                const int i = r * cols + c;
                if (c + 1 < cols) m.edges.push_back({i, i + 1});
                if (r + 1 < rows) m.edges.push_back({i, i + cols});
            }
        return m;
    }
};

// Unitary of a circuit on n qubits (n <= 6), by simulating every basis state.
inline Mat circuit_unitary(const Circuit& c) {
    const int n = c.num_qubits();
    const std::size_t dim = std::size_t{1} << n;
    Mat U(dim, dim);
    for (std::size_t j = 0; j < dim; ++j) {
        State psi = basis_state(n, static_cast<int>(j));
        for (const auto& g : c.ops())
            if (gate_is_unitary(g.kind)) apply_gate(psi, g, n);
        for (std::size_t i = 0; i < dim; ++i) U(i, j) = psi[i];
    }
    return U;
}

// |Tr(U1^dag U2)| / d == 1 means equal up to global phase.
inline double unitary_overlap(const Mat& a, const Mat& b) {
    cx t{0.0, 0.0};
    for (std::size_t i = 0; i < a.r; ++i)
        for (std::size_t j = 0; j < a.c; ++j) t += std::conj(a(i, j)) * b(i, j);
    return std::abs(t) / static_cast<double>(a.r);
}

// ZYZ angles for a 1-qubit unitary: U = e^{i a} RZ(phi) RY(theta) RZ(lambda).
struct Zyz { double phi, theta, lambda; };

inline Zyz decompose_1q(const Mat& u) {
    const cx det = u(0, 0) * u(1, 1) - u(0, 1) * u(1, 0);
    const cx phase = (std::abs(det) > 1e-12) ? det / std::abs(det) : cx{1.0, 0.0};
    const cx root = std::sqrt(phase);
    Mat v = u * (cx{1.0, 0.0} / root);
    const double th = 2.0 * std::atan2(std::abs(v(1, 0)), std::abs(v(0, 0)));
    const double a00 = (std::abs(v(0, 0)) > 1e-12) ? std::arg(v(0, 0)) : 0.0;
    const double a10 = (std::abs(v(1, 0)) > 1e-12) ? std::arg(v(1, 0)) : 0.0;
    Zyz z;
    z.phi = a10 - a00;
    z.lambda = -a10 - a00;
    z.theta = th;
    return z;
}

struct TranspileOptions {
    bool decompose_single_qubit = true;   // 1q gates -> rz ry rz
    bool decompose_swap = true;           // swap -> 3 cx
    bool decompose_ccx = true;            // ccx -> h t tdg cx
    bool route = false;
    CouplingMap coupling;
};

struct TranspileResult {
    Circuit circuit{1};
    std::vector<int> initial_layout;   // logical -> physical
    std::vector<int> final_layout;     // physical -> logical
    int swaps_inserted = 0;
    int gates_before = 0, gates_after = 0;
};

inline void emit_1q(Circuit& out, int q, const Mat& u) {
    // circuit order is reversed relative to the matrix product:
    // U = RZ(phi) RY(theta) RZ(lambda)  =>  emit lambda, theta, phi
    const Zyz z = decompose_1q(u);
    if (std::abs(z.lambda) > 1e-12) out.rz(q, z.lambda);
    if (std::abs(z.theta) > 1e-12) out.ry(q, z.theta);
    if (std::abs(z.phi) > 1e-12) out.rz(q, z.phi);
}

inline TranspileResult transpile(const Circuit& in, const TranspileOptions& opt) {
    const int n = in.num_qubits();
    TranspileResult res{Circuit(n, in.num_clbits()), {}, {}, 0,
                        static_cast<int>(in.size()), 0};
    Circuit& out = res.circuit;

    std::vector<int> logical_to_phys(n);
    for (int i = 0; i < n; ++i) logical_to_phys[i] = i;
    res.initial_layout = logical_to_phys;

    auto physical = [&](int logical) { return logical_to_phys[logical]; };

    for (const auto& g : in.ops()) {
        if (g.kind == GateKind::MEASURE) {
            out.measure(physical(g.qubits[0]), g.clbit);
            continue;
        }
        if (g.kind == GateKind::BARRIER) { out.barrier(); continue; }
        if (g.kind == GateKind::RESET) { out.reset(physical(g.qubits[0])); continue; }

        if (g.qubits.size() == 1) {
            const int q = physical(g.qubits[0]);
            if (opt.decompose_single_qubit) {
                emit_1q(out, q, g1(g.kind, g.params.empty() ? 0.0 : g.params[0]));
            } else {
                if (g.kind == GateKind::RX) out.rx(q, g.params[0]);
                else if (g.kind == GateKind::RY) out.ry(q, g.params[0]);
                else if (g.kind == GateKind::RZ) out.rz(q, g.params[0]);
                else out.append(Gate{g.kind, {q}, {}, -1});
            }
            continue;
        }

        if (g.kind == GateKind::SWAP && opt.decompose_swap) {
            const int a = physical(g.qubits[0]), b = physical(g.qubits[1]);
            out.cx(a, b).cx(b, a).cx(a, b);
            continue;
        }
        if (g.kind == GateKind::CCX && opt.decompose_ccx) {
            const int a = physical(g.qubits[0]), b = physical(g.qubits[1]),
                      t = physical(g.qubits[2]);
            out.h(t).cx(b, t).tdg(t).cx(a, t).t(t).cx(b, t).tdg(t).cx(a, t)
               .t(b).t(t).h(t).cx(a, b).t(a).tdg(b).cx(a, b);
            continue;
        }
        if (g.kind == GateKind::CZ) {
            // CZ = H(t) CX H(t)
            const int a = physical(g.qubits[0]), b = physical(g.qubits[1]);
            out.h(b).cx(a, b).h(b);
            continue;
        }
        if (g.kind == GateKind::CP) {
            out.cp(physical(g.qubits[0]), physical(g.qubits[1]), g.params[0]);
            continue;
        }
        if (g.kind == GateKind::CX) {
            int a = physical(g.qubits[0]), b = physical(g.qubits[1]);
            if (opt.route) {
                // bring a next to b along a shortest path
                while (!opt.coupling.adjacent(a, b)) {
                    const std::vector<int> p = opt.coupling.path(a, b);
                    if (p.size() < 2) throw std::runtime_error("no route");
                    const int nxt = p[1];
                    out.cx(a, nxt).cx(nxt, a).cx(a, nxt);
                    ++res.swaps_inserted;
                    // a SWAP exchanges the two logical qubits' positions
                    int ia = -1, ib = -1;
                    for (int i = 0; i < n; ++i) {
                        if (logical_to_phys[i] == a) ia = i;
                        if (logical_to_phys[i] == nxt) ib = i;
                    }
                    if (ia >= 0 && ib >= 0)
                        std::swap(logical_to_phys[ia], logical_to_phys[ib]);
                    a = nxt;
                }
            }
            out.cx(a, b);
            continue;
        }
        out.append(g);
    }

    res.final_layout.assign(n, 0);
    for (int i = 0; i < n; ++i) res.final_layout[logical_to_phys[i]] = i;
    res.gates_after = static_cast<int>(out.size());
    return res;
}

}  // namespace qhal
