#include "qhal/surface.hpp"
#include "harness.hpp"
using namespace qhal;
using namespace qtest;
int main() {
    for (int d : {3,5}) {
        const SurfaceDef def = (d==3) ? surface_d3() : surface_d5();
        const SurfaceResult r = analyse_surface(def);
        truth("checks commute", r.commute);
        truth("rank = n", r.rank == r.n);
        truth("maximally mixed", r.all_half);
        for (double v : r.pop1) near("population 1/2", v, 0.5, 1e-12);
        truth("H frame still mixed", analyse_surface(def, true).all_half_hadamard);
    }
    return report("surface");
}
