// OpenQASM 2.0 reader.
//
// Handles what Qiskit emits: pi expressions in gate angles, arbitrary
// register names, `sx`, and measurement into a named classical register.
// `sx` is mapped to RX(pi/2), which is equal up to a global phase, so
// measurement statistics are unchanged.
#pragma once

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "qhal/circuit.hpp"
#include "qhal/matrix.hpp"

namespace qhal {

// Recursive-descent evaluator for angle expressions: numbers, pi, + - * / ().
class AngleExpr {
public:
    explicit AngleExpr(const std::string& s) : s_(s) {}
    double eval() {
        i_ = 0;
        const double v = expr();
        skip();
        if (i_ != s_.size()) throw std::runtime_error("qasm: bad angle '" + s_ + "'");
        return v;
    }

private:
    void skip() { while (i_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[i_]))) ++i_; }
    double expr() {
        double v = term();
        while (true) {
            skip();
            if (i_ < s_.size() && (s_[i_] == '+' || s_[i_] == '-')) {
                const char op = s_[i_++];
                const double r = term();
                v = (op == '+') ? v + r : v - r;
            } else return v;
        }
    }
    double term() {
        double v = factor();
        while (true) {
            skip();
            if (i_ < s_.size() && (s_[i_] == '*' || s_[i_] == '/')) {
                const char op = s_[i_++];
                const double r = factor();
                v = (op == '*') ? v * r : v / r;
            } else return v;
        }
    }
    double factor() {
        skip();
        if (i_ >= s_.size()) throw std::runtime_error("qasm: truncated angle");
        if (s_[i_] == '-') { ++i_; return -factor(); }
        if (s_[i_] == '+') { ++i_; return factor(); }
        if (s_[i_] == '(') { ++i_; const double v = expr(); skip();
                             if (s_[i_] != ')') throw std::runtime_error("qasm: unbalanced (");
                             ++i_; return v; }
        if (s_.compare(i_, 2, "pi") == 0) { i_ += 2; return kPi; }
        const std::size_t start = i_;
        while (i_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[i_])) ||
                                  s_[i_] == '.' || s_[i_] == 'e' || s_[i_] == 'E'))
            ++i_;
        if (start == i_) throw std::runtime_error("qasm: bad token in angle '" + s_ + "'");
        return std::strtod(s_.substr(start, i_ - start).c_str(), nullptr);
    }
    const std::string& s_;
    std::size_t i_ = 0;
};

inline double eval_angle(const std::string& s) { return AngleExpr(s).eval(); }

// A user-defined gate: `gate name(formals) q0,q1 { body }`.
struct QasmGateDef {
    std::string name;
    std::vector<std::string> params;   // formal parameter names
    std::vector<std::string> qubits;   // formal qubit names
    std::string body;                  // text between the braces
};

// Replace whole-word occurrences of `from` with `to`.
inline std::string word_replace(std::string s, const std::string& from,
                                const std::string& to) {
    if (from.empty()) return s;
    std::string out;
    std::size_t i = 0;
    auto isword = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; };
    while (i < s.size()) {
        const std::size_t p = s.find(from, i);
        if (p == std::string::npos) { out += s.substr(i); break; }
        const bool left_ok = (p == 0) || !isword(s[p - 1]);
        const std::size_t after = p + from.size();
        const bool right_ok = (after >= s.size()) || !isword(s[after]);
        out += s.substr(i, p - i);
        if (left_ok && right_ok) out += to;
        else out += from;
        i = after;
    }
    return out;
}

// Parse OpenQASM 2.0 into a Circuit.
inline Circuit parse_qasm(const std::string& text) {
    // ---- strip comments, keep line structure ----
    std::string src;
    {
        std::istringstream in(text);
        std::string line;
        while (std::getline(in, line)) {
            const std::size_t c = line.find("//");
            if (c != std::string::npos) line = line.substr(0, c);
            src += line + "\n";
        }
    }

    auto trim = [](std::string s) {
        const std::size_t a = s.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) return std::string();
        const std::size_t b = s.find_last_not_of(" \t\r\n");
        return s.substr(a, b - a + 1);
    };

    // ---- collect `gate` definitions (brace matched, may span lines) ----
    std::map<std::string, QasmGateDef> defs;
    {
        std::size_t i = 0;
        while (i < src.size()) {
            const std::size_t line_start = i;
            std::size_t line_end = src.find('\n', i);
            if (line_end == std::string::npos) line_end = src.size();
            std::string head = trim(src.substr(line_start, line_end - line_start));
            if (head.rfind("gate", 0) == 0 && head.size() > 4
                && std::isspace(static_cast<unsigned char>(head[4]))) {
                // find the opening brace and its match
                const std::size_t open = src.find('{', line_start);
                if (open == std::string::npos) throw std::runtime_error("qasm: gate without body");
                int depth = 0;
                std::size_t close = open;
                for (; close < src.size(); ++close) {
                    if (src[close] == '{') ++depth;
                    else if (src[close] == '}' && --depth == 0) break;
                }
                if (close >= src.size()) throw std::runtime_error("qasm: unbalanced gate body");
                const std::string header = trim(src.substr(line_start + 4, open - line_start - 4));
                QasmGateDef d;
                std::string h = header;
                const std::size_t par = h.find('(');
                if (par != std::string::npos) {
                    const std::size_t pc = h.find(')', par);
                    std::string ps = h.substr(par + 1, pc - par - 1);
                    std::stringstream ps_stream(ps);
                    std::string t;
                    while (std::getline(ps_stream, t, ',')) {
                        t = trim(t);
                        if (!t.empty()) d.params.push_back(t);
                    }
                    h = trim(h.substr(0, par)) + " " + trim(h.substr(pc + 1));
                }
                std::stringstream hs(h);
                std::string t;
                bool first = true;
                while (std::getline(hs, t, ',')) {
                    t = trim(t);
                    if (t.empty()) continue;
                    if (first) {
                        std::stringstream ts(t);
                        ts >> d.name;
                        std::string rest;
                        std::getline(ts, rest);
                        rest = trim(rest);
                        if (!rest.empty()) d.qubits.push_back(rest);
                        first = false;
                    } else {
                        d.qubits.push_back(t);
                    }
                }
                d.body = src.substr(open + 1, close - open - 1);
                defs[d.name] = d;
                for (std::size_t k = line_start; k <= close; ++k) src[k] = ' ';
                i = close + 1;
                continue;
            }
            i = line_end + 1;
        }
    }

    // ---- expand user gates into plain statements ----
    std::function<std::vector<std::string>(const std::string&, int)> expand;
    expand = [&](const std::string& stmt, int depth) -> std::vector<std::string> {
        if (depth > 8) throw std::runtime_error("qasm: gate expansion too deep");
        std::string name;
        std::size_t p = 0;
        while (p < stmt.size() && (std::isalnum(static_cast<unsigned char>(stmt[p])) || stmt[p] == '_'))
            name += stmt[p++];
        auto it = defs.find(name);
        if (it == defs.end()) return {stmt};
        const QasmGateDef& d = it->second;
        std::string actual_params;
        if (p < stmt.size() && stmt[p] == '(') {
            const std::size_t close = stmt.find(')', p);
            actual_params = stmt.substr(p + 1, close - p - 1);
            p = close + 1;
        }
        std::string rest = trim(stmt.substr(p));
        if (!rest.empty() && rest.back() == ';') rest.pop_back();
        std::vector<std::string> actual_q;
        std::stringstream ss(rest);
        std::string t;
        while (std::getline(ss, t, ',')) {
            t = trim(t);
            if (!t.empty()) actual_q.push_back(t);
        }
        if (actual_q.size() != d.qubits.size())
            throw std::runtime_error("qasm: wrong qubit count for gate " + d.name);
        // Substitute structurally: only the operand list and the angle carry
        // formal names.  A plain text replace corrupts a body like "t t"
        // (gate t on a qubit named t).
        std::vector<std::string> ap;
        if (!d.params.empty()) {
            std::stringstream ps(actual_params);
            while (std::getline(ps, t, ',')) { t = trim(t); if (!t.empty()) ap.push_back(t); }
            if (ap.size() != d.params.size())
                throw std::runtime_error("qasm: wrong parameter count for gate " + d.name);
        }
        std::vector<std::string> out;
        std::stringstream bs(d.body);
        std::string body_stmt;
        while (std::getline(bs, body_stmt, ';')) {
            body_stmt = trim(body_stmt);
            if (body_stmt.empty()) continue;
            // split into "name", optional "(angle)", and operands
            std::string gname;
            std::size_t q = 0;
            while (q < body_stmt.size() && (std::isalnum(static_cast<unsigned char>(body_stmt[q])) || body_stmt[q] == '_'))
                gname += body_stmt[q++];
            std::string angle_txt;
            if (q < body_stmt.size() && body_stmt[q] == '(') {
                const std::size_t close = body_stmt.find(')', q);
                angle_txt = body_stmt.substr(q + 1, close - q - 1);
                q = close + 1;
            }
            std::string operands = trim(body_stmt.substr(q));
            for (std::size_t i = 0; i < d.qubits.size(); ++i)
                operands = word_replace(operands, d.qubits[i], actual_q[i]);
            for (std::size_t i = 0; i < ap.size(); ++i)
                angle_txt = word_replace(angle_txt, d.params[i], ap[i]);
            std::string rebuilt = gname;
            if (!angle_txt.empty()) rebuilt += "(" + angle_txt + ")";
            if (!operands.empty()) rebuilt += " " + operands;
            for (const auto& e : expand(rebuilt, depth + 1)) out.push_back(e);
        }
        return out;
    };

    std::istringstream in(src);
    std::string line;
    int nq = -1, nc = 0, line_no = 0;
    struct Op { GateKind kind; std::vector<int> q; double angle; bool has_angle;
                int clbit; int cond_mask; int cond_value; };
    std::vector<Op> ops;
    std::map<std::string, int> qreg_size, creg_size, creg_base;

    auto parse_ref = [&](const std::string& r) {
        const std::size_t lb = r.find('[');
        const std::size_t rb = r.find(']');
        if (lb == std::string::npos || rb == std::string::npos)
            throw std::runtime_error("qasm: bad register reference " + r);
        const std::string name = trim(r.substr(0, lb));
        const int idx = std::atoi(r.substr(lb + 1, rb - lb - 1).c_str());
        auto it = qreg_size.find(name);
        if (it != qreg_size.end() && idx >= it->second)
            throw std::runtime_error("qasm: qubit index out of range in " + r);
        return idx;
    };

    int cond_m = 0, cond_v = 0;
    std::function<void(const std::string&)> handle;
    handle = [&](const std::string& stmt) {
        std::string s = trim(stmt);
        if (s.empty()) return;
        // leading classical condition: if(c[n]==v) or if(creg==v)
        // Qiskit writes "if (c == 1)" with a space, so skip whitespace
        std::size_t ip = 0;
        while (ip < s.size() && std::isspace(static_cast<unsigned char>(s[ip]))) ++ip;
        if (s.compare(ip, 2, "if") == 0) {
            std::size_t k = ip + 2;
            while (k < s.size() && std::isspace(static_cast<unsigned char>(s[k]))) ++k;
            if (k >= s.size() || s[k] != '(')
                throw std::runtime_error("qasm: malformed if()");
            const std::size_t close = s.find(')', k);
            if (close == std::string::npos)
                throw std::runtime_error("qasm: malformed if()");
            const std::string inner = trim(s.substr(k + 1, close - k - 1));
            const std::size_t eq = inner.find("==");
            if (eq == std::string::npos)
                throw std::runtime_error("qasm: if() without ==");
            const std::string lhs = trim(inner.substr(0, eq));
            const int v = std::atoi(trim(inner.substr(eq + 2)).c_str());
            const std::size_t lb = lhs.find('[');
            if (lb != std::string::npos) {
                const std::string nm = trim(lhs.substr(0, lb));
                auto bit = creg_base.find(nm);
                if (bit == creg_base.end())
                    throw std::runtime_error("qasm: unknown register " + nm);
                const int idx = std::atoi(lhs.substr(lb + 1).c_str());
                cond_m = 1 << (bit->second + idx);
                cond_v = (v ? 1 : 0) << (bit->second + idx);
            } else {
                auto bit = creg_base.find(lhs);
                if (bit == creg_base.end())
                    throw std::runtime_error("qasm: unknown register in if(): " + lhs);
                const int size = creg_size[lhs];
                const int m = ((1 << size) - 1) << bit->second;
                cond_m = m;
                cond_v = (v << bit->second) & m;
            }
            s = trim(s.substr(close + 1));
            if (s.empty()) return;
        } else {
            cond_m = 0;
            cond_v = 0;
        }
        if (s.rfind("OPENQASM", 0) == 0 || s.rfind("include", 0) == 0) return;
        if (s.rfind("barrier", 0) == 0) return;
        if (s.rfind("qreg", 0) == 0) {
            const std::size_t lb = s.find('['), rb = s.find(']');
            nq = std::atoi(s.substr(lb + 1, rb - lb - 1).c_str());
            qreg_size[trim(s.substr(4, lb - 4))] = nq;
            return;
        }
        if (s.rfind("creg", 0) == 0) {
            const std::size_t lb = s.find('['), rb = s.find(']');
            const int n = std::atoi(s.substr(lb + 1, rb - lb - 1).c_str());
            const std::string nm = trim(s.substr(4, lb - 4));
            creg_base[nm] = nc;
            creg_size[nm] = n;
            nc += n;
            return;
        }
        if (s.rfind("measure", 0) == 0) {
            const std::size_t arrow = s.find("->");
            if (arrow == std::string::npos) throw std::runtime_error("qasm: bad measure");
            const int q = parse_ref(trim(s.substr(7, arrow - 7)));
            const int c = parse_ref(trim(s.substr(arrow + 2)));
            ops.push_back({GateKind::MEASURE, {q}, 0.0, false, c, 0, 0});
            return;
        }
        for (const auto& e : expand(s, 0)) {
            if (e != s) {
                // expansion recurses through handle(), which resets the
                // pending condition, so carry it across explicitly
                const int saved_m = cond_m, saved_v = cond_v;
                handle(e);
                cond_m = saved_m;
                cond_v = saved_v;
                continue;
            }
            std::string name;
            double angle = 0.0;
            bool has_angle = false;
            std::size_t p = 0;
            while (p < s.size() && (std::isalnum(static_cast<unsigned char>(s[p])) || s[p] == '_'))
                name += s[p++];
            if (p < s.size() && s[p] == '(') {
                const std::size_t close = s.find(')', p);
                if (close == std::string::npos) throw std::runtime_error("qasm: bad angle");
                angle = eval_angle(s.substr(p + 1, close - p - 1));
                has_angle = true;
                p = close + 1;
            }
            std::string rest = trim(s.substr(p));
            if (!rest.empty() && rest.back() == ';') rest.pop_back();
            std::vector<int> qs;
            std::stringstream ss(rest);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                tok = trim(tok);
                if (!tok.empty()) qs.push_back(parse_ref(tok));
            }
            GateKind k;
            if (name == "h") k = GateKind::H;
            else if (name == "x") k = GateKind::X;
            else if (name == "y") k = GateKind::Y;
            else if (name == "z") k = GateKind::Z;
            else if (name == "s") k = GateKind::S;
            else if (name == "sdg") k = GateKind::Sdg;
            else if (name == "t") k = GateKind::T;
            else if (name == "tdg") k = GateKind::Tdg;
            else if (name == "rx") k = GateKind::RX;
            else if (name == "ry") k = GateKind::RY;
            else if (name == "rz") k = GateKind::RZ;
            else if (name == "p") k = GateKind::RZ;      // equal up to global phase
            else if (name == "u1") k = GateKind::RZ;
            else if (name == "sx") { k = GateKind::RX; angle = kPi / 2; has_angle = true; }
            else if (name == "cx" || name == "cnot") k = GateKind::CX;
            else if (name == "cz") k = GateKind::CZ;
            else if (name == "cp" || name == "cu1") k = GateKind::CP;
            else if (name == "swap") k = GateKind::SWAP;
            else if (name == "ccx" || name == "mcx") k = GateKind::CCX;
            else throw std::runtime_error("qasm: unsupported gate '" + name + "'");
            ops.push_back({k, qs, angle, has_angle, -1, cond_m, cond_v});
            return;
        }
    };

    while (std::getline(in, line)) {
        ++line_no;
        (void)line_no;
        std::string s = trim(line);
        if (s.empty()) continue;
        if (!s.empty() && s.back() != ';' && s.find('{') == std::string::npos
            && s.find('}') == std::string::npos)
            s += ';';
        handle(s);
    }

    if (nq < 0) throw std::runtime_error("qasm: no qreg");
    Circuit c(nq, nc > 0 ? nc : nq);
    for (const auto& o : ops) {
        if (o.kind == GateKind::MEASURE) {
            if (o.cond_mask != 0) c.if_mask(o.cond_mask, o.cond_value);
            c.measure(o.q[0], o.clbit);
            continue;
        }
        Gate g{o.kind, o.q, o.has_angle ? std::vector<double>{o.angle}
                                        : std::vector<double>{}, -1,
               o.cond_mask, o.cond_value};
        c.append(g);
    }
    return c;
}

inline Circuit load_qasm(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("qasm: cannot open " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return parse_qasm(ss.str());
}

}  // namespace qhal
