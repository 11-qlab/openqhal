#include "qhal/circuit.hpp"
#include "harness.hpp"
using namespace qhal;
using namespace qtest;
int main() {
    Circuit c(3,3); c.h(0).cx(0,1).measure(1,0);
    truth("size", c.size()==3);
    truth("depth", c.depth()==3);
    const std::string q = c.to_qasm();
    truth("qasm header", q.find("OPENQASM 2.0") != std::string::npos);
    truth("qasm measure", q.find("measure q[1] -> c[0]") != std::string::npos);
    bool threw=false;
    try { Circuit b(2); b.cx(0,5); } catch(...) { threw=true; }
    truth("range check", threw);
    threw=false;
    try { Circuit b(2); b.cx(1,1); } catch(...) { threw=true; }
    truth("repeated qubit check", threw);
    return report("circuit");
}
