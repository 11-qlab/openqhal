// Write an experiment manifest
#include <cstdio>
#include "qhal/framework.hpp"
int main() {
    qhal::Circuit c(3);
    c.h(0).cx(0, 1).cx(1, 2).measure_all();
    qhal::PulseConfig cfg;
    qhal::PulseBackend pb(cfg);
    const qhal::Result r = pb.run(c, 4000, 99);
    std::printf("%s\n", qhal::manifest_json(c, r, "example").c_str());
}
