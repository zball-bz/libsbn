// SPDX-License-Identifier: LGPL-3.0-or-later
// The bases' lattice levels (series/exp_basis.cpp, series/trig_basis.cpp; docs/proofs/fp-exp.md 22): LLL on the vectors
// (omega c, 2^sigma sum_j c_j v_j) of the basis's values v_j (logs of primes, angles of Gaussian primes), each level's
// record for Babai's nearest plane (plan/fexp_parts_run.hpp babai). Internal to the two translation units.
#pragma once
#include "core/word.hpp"
#include "core/fp/kernel.hpp"
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>

namespace sbn4::series {
namespace {

// ---- the lattice levels (LLL, then Babai's data) ----
struct lattice {
    unsigned n;
    int64_t wl, L;
    const fp::limb *logs;   // the rows
    const int64_t *om;
    int64_t *U;         // n x n
    fp::limb *E;            // n x (wl + 2): sum_j U_kj log p_j's top wl fraction limbs, two's complement
    double *v, *bs;     // n x (n + 1)
    double *mu, *Bn;
    int64_t sigma;

    int64_t *u(unsigned k) const noexcept { return U + uint64_t(k) * n; }
    fp::limb *e(unsigned k) const noexcept { return E + uint64_t(k) * (wl + 2); }
    double *vec(unsigned k) const noexcept { return v + uint64_t(k) * (n + 1); }
    double last(unsigned k) const noexcept {   // E_k 2^sigma
        const fp::limb *a = e(k);
        const bool neg = a[wl + 1] >> 63;
        auto at = [&](int64_t j) { return neg ? ~a[j] : a[j]; };
        int64_t i = wl + 1;
        while (i > 0 && !at(i)) --i;
        double d = 0;
        for (int64_t j = i; j >= 0 && j >= i - 1; --j) d += std::ldexp(double(at(j)), int(64 * (j - wl) + sigma));
        return neg ? -d : d;
    }
    void refresh(unsigned k) noexcept {
        double *x = vec(k);
        for (unsigned j = 0; j < n; ++j) x[j] = double(om[j]) * double(u(k)[j]);
        x[n] = last(k);
    }
    double dot(const double *a, const double *b) const noexcept {
        double s = 0;
        for (unsigned j = 0; j <= n; ++j) s += a[j] * b[j];
        return s;
    }
    // b_k -= q b_l (exact coefficients and residual)
    void sub(unsigned k, unsigned l, int64_t q) noexcept {
        for (unsigned j = 0; j < n; ++j) u(k)[j] -= q * u(l)[j];
        if (q > 0) (void)core::submul_1(e(k), e(l), size_t(wl + 2), fp::limb(q));
        else (void)core::addmul_1(e(k), e(l), size_t(wl + 2), fp::limb(-q));
        refresh(k);
    }
    void swap_rows(unsigned a, unsigned b) noexcept {
        for (unsigned j = 0; j < n; ++j) std::swap(u(a)[j], u(b)[j]);
        for (int64_t j = 0; j < wl + 2; ++j) std::swap(e(a)[j], e(b)[j]);
        for (unsigned j = 0; j <= n; ++j) std::swap(vec(a)[j], vec(b)[j]);
    }
    double &M(unsigned i, unsigned j) const noexcept { return mu[uint64_t(i) * n + j]; }
    // Cohen's algorithm 2.6.3 (floating Gram-Schmidt, delta 0.99); false past the iteration cap or coefficients past
    // 2^40
    bool reduce() noexcept {
        if (n == 1) return true;
        unsigned k = 1, kmax = 0;
        Bn[0] = dot(vec(0), vec(0));
        const uint64_t cap = 4000ull * n * n;
        auto red = [&](unsigned a, unsigned l) {
            const double m = M(a, l);
            if (std::fabs(m) <= 0.5) return true;
            if (!(std::fabs(m) < 0x1p40)) return false;
            const int64_t q = int64_t(std::nearbyint(m));
            sub(a, l, q);
            M(a, l) -= double(q);
            for (unsigned i = 0; i < l; ++i) M(a, i) -= double(q) * M(l, i);
            return true;
        };
        for (uint64_t it = 0; k < n; ++it) {
            if (it > cap) return false;
            if (k > kmax) {
                kmax = k;
                for (unsigned j = 0; j < k; ++j) {
                    double s = dot(vec(k), vec(j));
                    for (unsigned i = 0; i < j; ++i) s -= M(j, i) * M(k, i) * Bn[i];
                    M(k, j) = s / Bn[j];
                }
                double b = dot(vec(k), vec(k));
                for (unsigned j = 0; j < k; ++j) b -= M(k, j) * M(k, j) * Bn[j];
                Bn[k] = b;
            }
            if (!red(k, k - 1)) return false;
            if (Bn[k] < (0.99 - M(k, k - 1) * M(k, k - 1)) * Bn[k - 1]) {
                swap_rows(k, k - 1);
                for (unsigned j = 0; j + 1 < k; ++j) std::swap(M(k, j), M(k - 1, j));
                const double m = M(k, k - 1), B = Bn[k] + m * m * Bn[k - 1];
                M(k, k - 1) = m * Bn[k - 1] / B;
                Bn[k] = Bn[k - 1] * Bn[k] / B;
                Bn[k - 1] = B;
                for (unsigned i = k + 1; i <= kmax; ++i) {
                    const double t = M(i, k);
                    M(i, k) = M(i, k - 1) - m * t;
                    M(i, k - 1) = t + M(k, k - 1) * M(i, k);
                }
                if (k > 1) --k;
            } else {
                for (unsigned l = k - 1; l-- > 0;)
                    if (!red(k, l)) return false;
                ++k;
            }
        }
        return true;
    }
    // the level's record: sigma, U (int32), Q = b*_i / |b*_i|^2, vl (fresh Gram-Schmidt); false if U leaves int32
    bool store(uint64_t *w) noexcept {
        for (uint64_t i = 0; i < uint64_t(n) * n; ++i)
            if (U[i] > INT32_MAX || U[i] < -INT32_MAX) return false;
        const uint64_t uw = (uint64_t(n) * n + 1) / 2;
        w[0] = uint64_t(sigma);
        int32_t *Uo = reinterpret_cast<int32_t *>(w + 1);
        std::memset(Uo, 0, uw * 8);
        for (uint64_t i = 0; i < uint64_t(n) * n; ++i) Uo[i] = int32_t(U[i]);
        double *Q = reinterpret_cast<double *>(w + 1 + uw), *vl = Q + uint64_t(n) * (n + 1);
        for (unsigned i = 0; i < n; ++i) {
            double *b = bs + uint64_t(i) * (n + 1);
            for (unsigned j = 0; j <= n; ++j) b[j] = vec(i)[j];
            for (unsigned l = 0; l < i; ++l) {
                const double *c = bs + uint64_t(l) * (n + 1);
                const double m = dot(vec(i), c) / dot(c, c);
                for (unsigned j = 0; j <= n; ++j) b[j] -= m * c[j];
            }
            const double bb = dot(b, b);
            for (unsigned j = 0; j <= n; ++j) Q[uint64_t(i) * (n + 1) + j] = b[j] / bb;
            vl[i] = vec(i)[n];
        }
        return true;
    }
};

}  // namespace
}  // namespace sbn4::series
