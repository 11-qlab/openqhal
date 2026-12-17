// Exact surface-code codeword populations
#include <cstdio>
#include "qhal/surface.hpp"
int main() {
    for (int d : {3, 5}) {
        const qhal::SurfaceDef def = (d == 3) ? qhal::surface_d3() : qhal::surface_d5();
        const qhal::SurfaceResult r = qhal::analyse_surface(def);
        std::printf("d=%d n=%d rank=%d maximally_mixed=%s\n", r.d, r.n, r.rank,
                    r.all_half ? "yes" : "no");
    }
}
