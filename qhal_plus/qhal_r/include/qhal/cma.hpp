// CMA-ES (mu/mu_w, lambda), with the deviation taken from the OLD mean.
#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

namespace qhal {

struct CmaEs {
    std::vector<double> x, pc, ps, D, C, B;
    double sigma;
    int n, lam, mu;
    std::vector<double> w;
    double mueff, cc, cs, c1, cmu, damps, chiN;
    long counteval = 0;
    int gen = 0, eigeneval = 0;
    std::mt19937_64 rng;

    CmaEs(std::vector<double> x0, double sigma0, unsigned long seed = 0,
          int popsize = 0)
        : x(std::move(x0)), sigma(sigma0), rng(seed) {
        n = static_cast<int>(x.size());
        lam = popsize > 0 ? popsize : 4 + static_cast<int>(3 * std::log(n));
        mu = lam / 2;
        w.resize(mu);
        double s = 0.0;
        for (int i = 0; i < mu; ++i) {
            w[i] = std::log(mu + 0.5) - std::log(i + 1.0);
            s += w[i];
        }
        for (auto& v : w) v /= s;
        mueff = 0.0;
        for (auto v : w) mueff += v * v;
        mueff = 1.0 / mueff;
        cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n);
        cs = (mueff + 2) / (n + mueff + 5);
        c1 = 2 / ((n + 1.3) * (n + 1.3) + mueff);
        cmu = std::min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) * (n + 2) + mueff));
        damps = 1 + 2 * std::max(0.0, std::sqrt((mueff - 1) / (n + 1)) - 1) + cs;
        pc.assign(n, 0.0); ps.assign(n, 0.0); D.assign(n, 1.0);
        C.assign(n * n, 0.0); B.assign(n * n, 0.0);
        for (int i = 0; i < n; ++i) { C[i * n + i] = 1.0; B[i * n + i] = 1.0; }
        chiN = std::sqrt((double)n) * (1 - 1.0 / (4 * n) + 1.0 / (21.0 * n * n));
    }

    std::vector<std::vector<double>> ask() {
        std::normal_distribution<double> g(0.0, 1.0);
        std::vector<std::vector<double>> out(lam, std::vector<double>(n));
        for (int k = 0; k < lam; ++k) {
            std::vector<double> z(n);
            for (int i = 0; i < n; ++i) z[i] = g(rng);
            // y = B * D * z
            std::vector<double> y(n, 0.0);
            for (int i = 0; i < n; ++i) {
                double t = 0.0;
                for (int j = 0; j < n; ++j) t += B[i * n + j] * D[j] * z[j];
                y[i] = t;
            }
            for (int i = 0; i < n; ++i) out[k][i] = x[i] + sigma * y[i];
        }
        return out;
    }

    void tell(const std::vector<std::vector<double>>& X,
              const std::vector<double>& F) {
        std::vector<int> order(lam);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
                  [&](int a, int b) { return F[a] < F[b]; });
        const std::vector<double> xold = x;
        for (int i = 0; i < n; ++i) x[i] = 0.0;
        for (int k = 0; k < mu; ++k)
            for (int i = 0; i < n; ++i) x[i] += w[k] * X[order[k]][i];
        ++gen;
        counteval += lam;

        // C^{-1/2} y_w
        std::vector<double> yw(n);
        for (int i = 0; i < n; ++i) yw[i] = (x[i] - xold[i]) / sigma;
        std::vector<double> tmp(n, 0.0), Cm12yw(n, 0.0);
        for (int i = 0; i < n; ++i) {
            double t = 0.0;
            for (int j = 0; j < n; ++j) t += B[i * n + j] * yw[j] / D[j];
            tmp[i] = t;
        }
        for (int i = 0; i < n; ++i) {
            double t = 0.0;
            for (int j = 0; j < n; ++j) t += B[i * n + j] * tmp[j];
            Cm12yw[i] = t;
        }
        const double csn = std::sqrt(cs * (2 - cs) * mueff);
        for (int i = 0; i < n; ++i) ps[i] = (1 - cs) * ps[i] + csn * Cm12yw[i];

        double psn = 0.0;
        for (auto v : ps) psn += v * v;
        psn = std::sqrt(psn);
        const double hsig = (psn / std::sqrt(1 - std::pow(1 - cs, 2.0 * gen)) / chiN)
                            < (1.4 + 2.0 / (n + 1));
        const double ccn = hsig ? std::sqrt(cc * (2 - cc) * mueff) : 0.0;
        for (int i = 0; i < n; ++i) pc[i] = (1 - cc) * pc[i] + ccn * yw[i];

        // C update
        std::vector<double> Cn = C;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                double r = 0.0;
                for (int k = 0; k < mu; ++k) {
                    const double yi = (X[order[k]][i] - xold[i]) / sigma;
                    const double yj = (X[order[k]][j] - xold[j]) / sigma;
                    r += w[k] * yi * yj;
                }
                Cn[i * n + j] = (1 - c1 - cmu) * C[i * n + j]
                              + c1 * (pc[i] * pc[j]
                                      + (hsig ? 0.0 : cc * (2 - cc) * C[i * n + j]))
                              + cmu * r;
            }
        C = Cn;
        sigma *= std::exp((cs / damps) * (psn / chiN - 1));

        if (gen - eigeneval > lam / (c1 + cmu) / n / 10) {
            eigeneval = gen;
            jacobi_eigen(C, B, D);
        }
    }

    // Cyclic Jacobi on the symmetric covariance matrix.
    static void jacobi_eigen(const std::vector<double>& A,
                             std::vector<double>& V, std::vector<double>& D) {
        const int m = static_cast<int>(std::sqrt((double)A.size()));
        std::vector<double> a = A;
        V.assign(m * m, 0.0);
        for (int i = 0; i < m; ++i) V[i * m + i] = 1.0;
        for (int sweep = 0; sweep < 30; ++sweep) {
            double off = 0.0;
            for (int i = 0; i < m; ++i)
                for (int j = i + 1; j < m; ++j) off += a[i * m + j] * a[i * m + j];
            if (off < 1e-22) break;
            for (int p = 0; p < m; ++p)
                for (int q = p + 1; q < m; ++q) {
                    if (std::abs(a[p * m + q]) < 1e-18) continue;
                    const double theta = (a[q * m + q] - a[p * m + p])
                                         / (2 * a[p * m + q]);
                    const double t = (theta >= 0 ? 1.0 : -1.0)
                        / (std::abs(theta) + std::sqrt(theta * theta + 1));
                    const double c = 1 / std::sqrt(t * t + 1), s = t * c;
                    for (int k = 0; k < m; ++k) {
                        const double akp = a[k * m + p], akq = a[k * m + q];
                        a[k * m + p] = c * akp - s * akq;
                        a[k * m + q] = s * akp + c * akq;
                    }
                    for (int k = 0; k < m; ++k) {
                        const double apk = a[p * m + k], aqk = a[q * m + k];
                        a[p * m + k] = c * apk - s * aqk;
                        a[q * m + k] = s * apk + c * aqk;
                    }
                    for (int k = 0; k < m; ++k) {
                        const double vkp = V[k * m + p], vkq = V[k * m + q];
                        V[k * m + p] = c * vkp - s * vkq;
                        V[k * m + q] = s * vkp + c * vkq;
                    }
                }
        }
        D.resize(m);
        for (int i = 0; i < m; ++i) D[i] = std::sqrt(std::max(a[i * m + i], 1e-20));
    }

    template <class F>
    std::vector<double> run(F f, long maxeval) {
        std::vector<double> best = x;
        double bestf = f(x);
        while (counteval < maxeval) {
            auto X = ask();
            std::vector<double> Fv(lam);
            for (int k = 0; k < lam; ++k) Fv[k] = f(X[k]);
            tell(X, Fv);
            for (int k = 0; k < lam; ++k)
                if (Fv[k] < bestf) { bestf = Fv[k]; best = X[k]; }
        }
        return best;
    }
};

}  // namespace qhal
