// Scheduling pass: assign each operation a start slot so that operations on
// the same qubit never overlap, barriers synchronise, and a classical
// condition waits for the measurement that writes its clbit.
//
// Scheduling never changes the unitary: it only reorders operations that act
// on disjoint qubits, which commute.  validate_schedule() checks that
// property rather than assuming it.
#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "qhal/circuit.hpp"
#include "qhal/transpile.hpp"

namespace qhal {

struct ScheduledOp {
    int index = 0;      // index into Circuit::ops()
    int start = 0;      // in slots
    int duration = 1;
    int end() const { return start + duration; }
};

struct Schedule {
    std::vector<ScheduledOp> ops;
    int length = 0;     // total slots
    int gates = 0;
};

// one_q / two_q are the durations in slots of a single- and two-qubit gate.
//
// With a coupling map the scheduler also serialises neighbouring two-qubit
// gates: a gate on (a,b) blocks any gate on an edge adjacent to a or b, which
// is the usual conservative stand-in for ZZ crosstalk.  Without a map only
// qubit conflicts are prevented.
inline Schedule schedule_circuit(const Circuit& c, int one_q = 1, int two_q = 2,
                                 const CouplingMap* coupling = nullptr) {
    const int n = c.num_qubits();
    const int nc = c.num_clbits();
    Schedule s;
    std::vector<int> ready_q(n, 0);
    std::vector<int> ready_c(nc, 0);

    for (std::size_t i = 0; i < c.size(); ++i) {
        const Gate& g = c.ops()[i];
        if (g.kind == GateKind::BARRIER) {
            int t = 0;
            for (int v : ready_q) t = std::max(t, v);
            for (int& v : ready_q) v = t;
            continue;
        }
        int start = 0;
        for (int q : g.qubits) start = std::max(start, ready_q[q]);
        if (g.conditional())
            for (int b = 0; b < nc; ++b)
                if ((g.cond_mask >> b) & 1) start = std::max(start, ready_c[b]);
        if (g.kind == GateKind::MEASURE) start = std::max(start, ready_c[g.clbit]);

        const bool twoq = g.qubits.size() > 1;
        if (coupling && twoq) {
            // wait until every neighbour of both qubits is free
            for (int q : g.qubits)
                for (int nb : coupling->neighbours(q))
                    start = std::max(start, ready_q[nb]);
        }
        const int dur = twoq ? two_q : one_q;
        ScheduledOp so;
        so.index = static_cast<int>(i);
        so.start = start;
        so.duration = dur;
        s.ops.push_back(so);

        for (int q : g.qubits) ready_q[q] = start + dur;
        if (coupling && twoq) {
            // and hold the neighbours for the same window
            for (int q : g.qubits)
                for (int nb : coupling->neighbours(q))
                    ready_q[nb] = std::max(ready_q[nb], start + dur);
        }
        if (g.kind == GateKind::MEASURE) ready_c[g.clbit] = start + dur;
        s.length = std::max(s.length, start + dur);
        ++s.gates;
    }
    return s;
}

// True when no two scheduled operations share a qubit in overlapping slots.
inline bool validate_schedule(const Circuit& c, const Schedule& s,
                              std::string* why = nullptr) {
    const int n = c.num_qubits();
    std::vector<int> busy_until(n, 0);
    for (const auto& so : s.ops) {
        const Gate& g = c.ops()[so.index];
        for (int q : g.qubits) {
            if (so.start < busy_until[q]) {
                if (why) *why = "overlap on qubit " + std::to_string(q)
                                + " at slot " + std::to_string(so.start);
                return false;
            }
        }
        for (int q : g.qubits) busy_until[q] = so.end();
    }
    return true;
}

// Order is preserved: the scheduled sequence is the circuit sequence.
inline bool schedule_preserves_order(const Schedule& s) {
    for (std::size_t k = 1; k < s.ops.size(); ++k)
        if (s.ops[k].index <= s.ops[k - 1].index) return false;
    return true;
}

}  // namespace qhal
