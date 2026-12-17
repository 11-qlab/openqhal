#include "qhal/manifest.hpp"
#include "harness.hpp"
using namespace qhal;
using namespace qtest;
int main() {
    Circuit c(2); c.h(0).cx(0,1).measure_all();
    StatevectorBackend sv;
    const Result r = sv.run(c, 1000, 77);
    const std::string js = manifest_json(c, r, "test-build");
    truth("schema", js.find("qhal.experiment/1") != std::string::npos);
    truth("qasm", js.find("OPENQASM") != std::string::npos);
    truth("seed", js.find("\"seed\":77") != std::string::npos);
    truth("braces balanced", std::count(js.begin(),js.end(),'{') == std::count(js.begin(),js.end(),'}'));
    truth("writes", write_manifest("/tmp/qhal_m.json", c, r, "test-build"));
    return report("manifest");
}
