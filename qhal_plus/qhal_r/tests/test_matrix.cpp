#include "qhal/matrix.hpp"
#include "harness.hpp"
using namespace qhal;
using namespace qtest;
int main() {
    near("eye trace", std::real(trace(Mat::eye(3))), 3.0, 1e-15);
    Mat x(2,2); x(0,1)=x(1,0)=cx{1,0};
    near("X^2 = I", std::abs((x*x)(0,0) - cx{1,0}), 0.0, 1e-15);
    Mat d(2,2); d(0,0)=cx{-1,0}; d(1,1)=cx{-2,0};
    near("expm -1", std::abs(expm(d)(0,0) - std::exp(-1.0)), 0.0, 1e-14);
    std::vector<std::vector<double>> A{{1,0},{0,1},{1,1},{2,1}};
    const auto c = lstsq(A, {1,2,3,4});
    near("lstsq c0", c[0], 1.0, 1e-9);
    near("lstsq c1", c[1], 2.0, 1e-9);
    return report("matrix");
}
