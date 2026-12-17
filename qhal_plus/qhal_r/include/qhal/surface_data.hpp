// Generated from stim 1.15 surface_code:rotated_memory_z (rounds=1).
// Do not edit by hand; see tools/emit_sc.py.
#pragma once

#include <array>
#include <vector>

namespace qhal {

struct SurfaceCheck { int type; std::vector<int> support; };  // 0=Z 1=X
struct SurfaceDef {
    int d; int n;
    std::vector<SurfaceCheck> checks;
    std::vector<int> logical_z;
};

inline SurfaceDef surface_d3() {
    SurfaceDef s{ 3, 9, {
        { 1, {0, 1} },
        { 0, {0, 1, 3, 4} },
        { 1, {1, 2, 4, 5} },
        { 0, {2, 5} },
        { 0, {3, 6} },
        { 1, {3, 4, 6, 7} },
        { 0, {4, 5, 7, 8} },
        { 1, {7, 8} },
    }, {
        0, 1, 2
    } };
    return s;
}

inline SurfaceDef surface_d5() {
    SurfaceDef s{ 5, 25, {
        { 1, {0, 1} },
        { 1, {2, 3} },
        { 0, {0, 1, 5, 6} },
        { 1, {1, 2, 6, 7} },
        { 0, {2, 3, 7, 8} },
        { 1, {3, 4, 8, 9} },
        { 0, {4, 9} },
        { 0, {5, 10} },
        { 1, {5, 6, 10, 11} },
        { 0, {6, 7, 11, 12} },
        { 1, {7, 8, 12, 13} },
        { 0, {8, 9, 13, 14} },
        { 0, {10, 11, 15, 16} },
        { 1, {11, 12, 16, 17} },
        { 0, {12, 13, 17, 18} },
        { 1, {13, 14, 18, 19} },
        { 0, {14, 19} },
        { 0, {15, 20} },
        { 1, {15, 16, 20, 21} },
        { 0, {16, 17, 21, 22} },
        { 1, {17, 18, 22, 23} },
        { 0, {18, 19, 23, 24} },
        { 1, {21, 22} },
        { 1, {23, 24} },
    }, {
        0, 1, 2, 3, 4
    } };
    return s;
}

}  // namespace qhal
