#include "qhal/cma.hpp"
#include "harness.hpp"
using namespace qhal;
using namespace qtest;
int main() {
    CmaEs es({0.0,0.0,0.0}, 0.5, 7u);
    const auto x = es.run([](const std::vector<double>& v){
        return (v[0]-1)*(v[0]-1)+(v[1]+2)*(v[1]+2)+(v[2]-0.5)*(v[2]-0.5);
    }, 900);
    near("CMA x0", x[0], 1.0, 2e-2);
    near("CMA x1", x[1], -2.0, 2e-2);
    near("CMA x2", x[2], 0.5, 2e-2);
    return report("cma");
}
