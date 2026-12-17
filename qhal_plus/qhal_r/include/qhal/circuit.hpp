// Circuit IR: gates, classical bits, builder API, validation, QASM export.
//
// This is the framework layer. The research headers (transmon, pulse, qec,
// calibration, surface) sit underneath as a physics backend; nothing here
// depends on them.
#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace qhal {

enum class GateKind {
    H, X, Y, Z, S, Sdg, T, Tdg,
    RX, RY, RZ,
    CX, CZ, CP, SWAP, CCX,
    MEASURE, RESET, BARRIER
};

struct Gate {
    GateKind kind;
    std::vector<int> qubits;
    std::vector<double> params;
    int clbit = -1;          // for MEASURE
    // classical feed-forward: apply only when (cl & cond_mask) == cond_value.
    // A single-bit condition uses a one-bit mask; a whole-register condition
    // (`if (c == 3)`) uses the register's bits, matching QASM 2 semantics.
    int cond_mask = 0;
    int cond_value = 0;

    bool conditional() const { return cond_mask != 0; }
};

inline const char* gate_name(GateKind k) {
    switch (k) {
        case GateKind::H: return "h";
        case GateKind::X: return "x";
        case GateKind::Y: return "y";
        case GateKind::Z: return "z";
        case GateKind::S: return "s";
        case GateKind::Sdg: return "sdg";
        case GateKind::T: return "t";
        case GateKind::Tdg: return "tdg";
        case GateKind::RX: return "rx";
        case GateKind::RY: return "ry";
        case GateKind::RZ: return "rz";
        case GateKind::CX: return "cx";
        case GateKind::CP: return "cp";
        case GateKind::CZ: return "cz";
        case GateKind::SWAP: return "swap";
        case GateKind::CCX: return "ccx";
        case GateKind::MEASURE: return "measure";
        case GateKind::RESET: return "reset";
        case GateKind::BARRIER: return "barrier";
    }
    return "?";
}

inline int gate_arity(GateKind k) {
    switch (k) {
        case GateKind::CX: case GateKind::CZ: case GateKind::CP:
        case GateKind::SWAP: return 2;
        case GateKind::CCX: return 3;
        default: return 1;
    }
}

inline bool gate_is_unitary(GateKind k) {
    return k != GateKind::MEASURE && k != GateKind::RESET
        && k != GateKind::BARRIER;
}

class Circuit {
public:
    Circuit(int n_qubits, int n_clbits = 0)
        : nq_(n_qubits), nc_(n_clbits > 0 ? n_clbits : n_qubits) {
        if (nq_ < 1 || nq_ > 30) throw std::runtime_error("qubit count out of range");
    }

    int num_qubits() const { return nq_; }
    int num_clbits() const { return nc_; }
    const std::vector<Gate>& ops() const { return ops_; }
    std::size_t size() const { return ops_.size(); }
    int depth() const;                       // critical-path depth

    // ---- single-qubit gates -------------------------------------------
    Circuit& h(int q) { return push(GateKind::H, {q}); }
    Circuit& x(int q) { return push(GateKind::X, {q}); }
    Circuit& y(int q) { return push(GateKind::Y, {q}); }
    Circuit& z(int q) { return push(GateKind::Z, {q}); }
    Circuit& s(int q) { return push(GateKind::S, {q}); }
    Circuit& sdg(int q) { return push(GateKind::Sdg, {q}); }
    Circuit& t(int q) { return push(GateKind::T, {q}); }
    Circuit& tdg(int q) { return push(GateKind::Tdg, {q}); }
    Circuit& rx(int q, double th) { return push(GateKind::RX, {q}, {th}); }
    Circuit& ry(int q, double th) { return push(GateKind::RY, {q}, {th}); }
    Circuit& rz(int q, double th) { return push(GateKind::RZ, {q}, {th}); }

    // ---- multi-qubit gates --------------------------------------------
    Circuit& cx(int c, int t) { return push(GateKind::CX, {c, t}); }
    Circuit& cz(int a, int b) { return push(GateKind::CZ, {a, b}); }
    Circuit& cp(int a, int b, double th) { return push(GateKind::CP, {a, b}, {th}); }
    Circuit& swap(int a, int b) { return push(GateKind::SWAP, {a, b}); }
    Circuit& ccx(int a, int b, int t) { return push(GateKind::CCX, {a, b, t}); }

    // ---- non-unitary ---------------------------------------------------
    Circuit& measure(int q, int c) {
        Gate g{GateKind::MEASURE, {q}, {}, c};
        check(g);
        ops_.push_back(g);
        return *this;
    }
    Circuit& measure_all() {
        for (int q = 0; q < nq_; ++q) measure(q, q);
        return *this;
    }
    Circuit& reset(int q) { return push(GateKind::RESET, {q}); }

    // Classical feed-forward: the next gate (or measure) is applied only when
    // c[clbit] == value.  Set it, append one operation, and it clears itself.
    Circuit& if_(int clbit, int value) {
        if (clbit < 0 || clbit >= nc_)
            throw std::runtime_error("condition clbit out of range");
        pending_mask_ = 1 << clbit;
        pending_value_ = (value ? 1 : 0) << clbit;
        return *this;
    }

    // Whole-register condition: (cl & mask) == value.
    Circuit& if_mask(int mask, int value) {
        if (mask == 0) throw std::runtime_error("empty condition mask");
        pending_mask_ = mask;
        pending_value_ = value;
        return *this;
    }
    Circuit& barrier() { return push(GateKind::BARRIER, {}); }

    void append(const Gate& g) {
        Gate h = g;
        if (!h.conditional() && pending_mask_ != 0) {
            h.cond_mask = pending_mask_;
            h.cond_value = pending_value_;
        }
        pending_mask_ = 0;
        pending_value_ = 0;
        check(h);
        ops_.push_back(h);
    }

    // ---- validation -----------------------------------------------------
    void validate() const {
        for (const auto& g : ops_) check(g);
    }

    std::string to_qasm() const;

    // Classical-register bitstring for a measurement outcome.
    static std::string format_bits(int value, int nbits) {
        std::string s(nbits, '0');
        for (int i = 0; i < nbits; ++i)
            if (value >> i & 1) s[nbits - 1 - i] = '1';
        return s;
    }

private:
    Circuit& push(GateKind k, std::vector<int> qs,
                  std::vector<double> ps = {}) {
        Gate g{k, std::move(qs), std::move(ps), -1, pending_mask_, pending_value_};
        pending_mask_ = 0;
        pending_value_ = 0;
        check(g);
        ops_.push_back(g);
        return *this;
    }

    void check(const Gate& g) const {
        const int need = gate_arity(g.kind);
        if (static_cast<int>(g.qubits.size()) != need)
            throw std::runtime_error(std::string("arity mismatch for ")
                                     + gate_name(g.kind));
        for (int q : g.qubits)
            if (q < 0 || q >= nq_)
                throw std::runtime_error(std::string("qubit out of range for ")
                                         + gate_name(g.kind));
        for (std::size_t i = 0; i < g.qubits.size(); ++i)
            for (std::size_t j = i + 1; j < g.qubits.size(); ++j)
                if (g.qubits[i] == g.qubits[j])
                    throw std::runtime_error("repeated qubit in gate");
        if (g.kind == GateKind::MEASURE && (g.clbit < 0 || g.clbit >= nc_))
            throw std::runtime_error("clbit out of range");
        if (g.cond_mask != 0) {
            if (g.cond_mask >= (1 << nc_))
                throw std::runtime_error("condition mask wider than the clbits");
            if (g.cond_value & ~g.cond_mask)
                throw std::runtime_error("condition value outside its mask");
        }
        if ((g.kind == GateKind::RX || g.kind == GateKind::RY
             || g.kind == GateKind::RZ || g.kind == GateKind::CP)
            && g.params.size() != 1)
            throw std::runtime_error("missing rotation angle");
    }

    int nq_, nc_;
    std::vector<Gate> ops_;
    int pending_mask_ = 0;
    int pending_value_ = 0;
};

inline int Circuit::depth() const {
    std::vector<int> last(nq_ + nc_, 0);
    int best = 0;
    for (const auto& g : ops_) {
        int start = 0;
        for (int q : g.qubits) start = std::max(start, last[q]);
        if (g.kind == GateKind::MEASURE) start = std::max(start, last[g.clbit]);
        if (g.conditional())
            for (int b = 0; b < nc_; ++b)
                if ((g.cond_mask >> b) & 1) start = std::max(start, last[b]);
        const int end = start + 1;
        for (int q : g.qubits) last[q] = end;
        if (g.kind == GateKind::MEASURE) last[g.clbit] = end;
        best = std::max(best, end);
    }
    return best;
}

inline std::string Circuit::to_qasm() const {
    std::string s = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
    s += "qreg q[" + std::to_string(nq_) + "];\n";
    s += "creg c[" + std::to_string(nc_) + "];\n";
    for (const auto& g : ops_) {
        const std::string n = gate_name(g.kind);
        std::string cond;
        if (g.conditional()) {
            const bool one_bit = (g.cond_mask & (g.cond_mask - 1)) == 0;
            if (one_bit) {
                int b = 0;
                while (!((g.cond_mask >> b) & 1)) ++b;
                cond = "if(c[" + std::to_string(b) + "]=="
                     + std::to_string((g.cond_value >> b) & 1) + ") ";
            } else {
                cond = "if(c==" + std::to_string(g.cond_value) + ") ";
            }
        }
        if (g.kind == GateKind::MEASURE) {
            s += cond + "measure q[" + std::to_string(g.qubits[0]) + "] -> c["
               + std::to_string(g.clbit) + "];\n";
            continue;
        }
        if (g.kind == GateKind::BARRIER) { s += "barrier;\n"; continue; }
        s += cond;
        s += n;
        if (!g.params.empty()) {
            char buf[64];
            std::snprintf(buf, sizeof buf, "(%.6g)", g.params[0]);
            s += buf;
        }
        s += " ";
        for (std::size_t i = 0; i < g.qubits.size(); ++i)
            s += (i ? "," : "") + std::string("q[")
               + std::to_string(g.qubits[i]) + "]";
        s += ";\n";
    }
    return s;
}

}  // namespace qhal
