// Small dense complex linear algebra for the qutrit research code.
// No external dependencies; everything here is sized for n <= 256.
#pragma once

#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace qhal {

inline constexpr double kPi = 3.14159265358979323846;

using cx = std::complex<double>;

struct Mat {
    std::size_t r = 0, c = 0;
    std::vector<cx> d;

    Mat() = default;
    Mat(std::size_t r_, std::size_t c_, cx fill = cx{0.0, 0.0})
        : r(r_), c(c_), d(r_ * c_, fill) {}

    static Mat eye(std::size_t n) {
        Mat m(n, n);
        for (std::size_t i = 0; i < n; ++i) m(i, i) = cx{1.0, 0.0};
        return m;
    }

    cx& operator()(std::size_t i, std::size_t j) { return d[i * c + j]; }
    const cx& operator()(std::size_t i, std::size_t j) const { return d[i * c + j]; }

    Mat operator+(const Mat& o) const {
        Mat m(r, c);
        for (std::size_t k = 0; k < d.size(); ++k) m.d[k] = d[k] + o.d[k];
        return m;
    }
    Mat operator-(const Mat& o) const {
        Mat m(r, c);
        for (std::size_t k = 0; k < d.size(); ++k) m.d[k] = d[k] - o.d[k];
        return m;
    }
    Mat operator*(double s) const {
        Mat m(r, c);
        for (std::size_t k = 0; k < d.size(); ++k) m.d[k] = d[k] * s;
        return m;
    }
    Mat operator*(cx s) const {
        Mat m(r, c);
        for (std::size_t k = 0; k < d.size(); ++k) m.d[k] = d[k] * s;
        return m;
    }
};

inline Mat operator*(const Mat& a, const Mat& b) {
    if (a.c != b.r) throw std::runtime_error("matmul shape");
    Mat m(a.r, b.c);
    for (std::size_t i = 0; i < a.r; ++i)
        for (std::size_t k = 0; k < a.c; ++k) {
            const cx aik = a(i, k);
            if (aik == cx{0.0, 0.0}) continue;
            for (std::size_t j = 0; j < b.c; ++j) m(i, j) += aik * b(k, j);
        }
    return m;
}

inline Mat dag(const Mat& a) {
    Mat m(a.c, a.r);
    for (std::size_t i = 0; i < a.r; ++i)
        for (std::size_t j = 0; j < a.c; ++j) m(j, i) = std::conj(a(i, j));
    return m;
}

inline cx trace(const Mat& a) {
    cx t{0.0, 0.0};
    for (std::size_t i = 0; i < a.r && i < a.c; ++i) t += a(i, i);
    return t;
}

inline Mat kron(const Mat& a, const Mat& b) {
    Mat m(a.r * b.r, a.c * b.c);
    for (std::size_t i = 0; i < a.r; ++i)
        for (std::size_t j = 0; j < a.c; ++j) {
            const cx aij = a(i, j);
            for (std::size_t k = 0; k < b.r; ++k)
                for (std::size_t l = 0; l < b.c; ++l)
                    m(i * b.r + k, j * b.c + l) = aij * b(k, l);
        }
    return m;
}

inline Mat comm(const Mat& a, const Mat& b) { return a * b - b * a; }

inline double norm2(const Mat& a) {
    double s = 0.0;
    for (const auto& z : a.d) s += std::norm(z);
    return std::sqrt(s);
}

inline Mat hermitize(const Mat& a) {
    Mat m(a.r, a.c);
    for (std::size_t i = 0; i < a.r; ++i)
        for (std::size_t j = 0; j < a.c; ++j)
            m(i, j) = 0.5 * (a(i, j) + std::conj(a(j, i)));
    return m;
}

// exp(A) by scaling and squaring with a Taylor series. Accurate to ~1e-15
// for the small matrices used here (n <= 243, ||A|| up to a few hundred).
inline Mat expm(const Mat& a) {
    double nrm = 0.0;
    for (std::size_t i = 0; i < a.r; ++i) {
        double s = 0.0;
        for (std::size_t j = 0; j < a.c; ++j) s += std::abs(a(i, j));
        nrm = std::max(nrm, s);
    }
    int s = 0;
    if (nrm > 0.5) s = static_cast<int>(std::ceil(std::log2(nrm / 0.5)));
    const double scale = std::ldexp(1.0, -s);
    Mat x = a * scale;

    Mat r = Mat::eye(a.r);
    Mat term = Mat::eye(a.r);
    for (int k = 1; k < 60; ++k) {
        term = term * x * (1.0 / k);
        r = r + term;
        if (norm2(term) < 1e-18 * (norm2(r) + 1e-300)) break;
    }
    for (int i = 0; i < s; ++i) r = r * r;
    return r;
}

// Solve A x = b for a small dense system (Gaussian elimination with
// partial pivoting). Used by the least-squares fits.
inline std::vector<double> solve(std::vector<std::vector<double>> A,
                                 std::vector<double> b) {
    const std::size_t n = b.size();
    for (std::size_t col = 0; col < n; ++col) {
        std::size_t piv = col;
        for (std::size_t r2 = col + 1; r2 < n; ++r2)
            if (std::abs(A[r2][col]) > std::abs(A[piv][col])) piv = r2;
        if (std::abs(A[piv][col]) < 1e-300) throw std::runtime_error("singular");
        std::swap(A[col], A[piv]);
        std::swap(b[col], b[piv]);
        for (std::size_t r2 = col + 1; r2 < n; ++r2) {
            const double f = A[r2][col] / A[col][col];
            if (f == 0.0) continue;
            for (std::size_t k = col; k < n; ++k) A[r2][k] -= f * A[col][k];
            b[r2] -= f * b[col];
        }
    }
    std::vector<double> x(n);
    for (std::size_t i = n; i-- > 0;) {
        double s = b[i];
        for (std::size_t k = i + 1; k < n; ++k) s -= A[i][k] * x[k];
        x[i] = s / A[i][i];
    }
    return x;
}

// Least squares by normal equations: min ||A x - b||.
inline std::vector<double> lstsq(const std::vector<std::vector<double>>& A,
                                 const std::vector<double>& b) {
    const std::size_t n = A[0].size();
    std::vector<std::vector<double>> N(n, std::vector<double>(n, 0.0));
    std::vector<double> rhs(n, 0.0);
    for (std::size_t r2 = 0; r2 < A.size(); ++r2) {
        for (std::size_t i = 0; i < n; ++i) {
            rhs[i] += A[r2][i] * b[r2];
            for (std::size_t j = 0; j < n; ++j) N[i][j] += A[r2][i] * A[r2][j];
        }
    }
    // Tikhonov ridge: a degenerate basis (e.g. exp(-t/T) ~ 1 for large T)
    // makes the normal matrix singular otherwise.
    double trN = 0.0;
    for (std::size_t i = 0; i < n; ++i) trN += N[i][i];
    const double ridge = 1e-12 * (trN / n) + 1e-300;
    for (std::size_t i = 0; i < n; ++i) N[i][i] += ridge;
    return solve(N, rhs);
}

}  // namespace qhal
