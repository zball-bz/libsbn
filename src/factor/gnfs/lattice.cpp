// SPDX-License-Identifier: LGPL-3.0-or-later
// GNFS 2D special-q Gauss reduction, ideal projection, Franke-Kleinjung plattice,
// and piecewise-linear norm log threshold initialization. Zero heap, zero TLS (contract 01).
#include "factor/gnfs/lattice.hpp"
#include "common/algo.hpp"
#include "common/check.hpp"
#include "nt/word.hpp"
#include <cmath>
#include <cstring>

namespace sbn4::factor::gnfs {

namespace {

// Fast unsigned 32-bit modular inverse via 2x-unrolled alternating Euclidean algorithm (zero 64-bit idivq!).
inline uint32_t invmod32(uint32_t a, uint32_t m) noexcept {
    if (a <= 1u) return a;
    uint32_t r0 = m, r1 = a;
    uint32_t t0 = 0u, t1 = 1u;
    while (r1 > 1u) {
        uint32_t q = r0 / r1;
        r0 -= q * r1;
        t0 += q * t1;
        if (r0 <= 1u) return r0 == 1u ? (m - t0) : 0u;
        q = r1 / r0;
        r1 -= q * r0;
        t1 += q * t0;
    }
    return r1 == 1u ? t1 : 0u;
}

inline uint32_t smod32_fast(int64_t x, uint32_t p) noexcept {
    if (x >= 0 && x <= int64_t(UINT32_MAX)) return uint32_t(x) % p;
    if (x < 0 && x >= -int64_t(UINT32_MAX)) {
        const uint32_t r = uint32_t(-x) % p;
        return r ? (p - r) : 0u;
    }
    return uint32_t(nt::smod(x, p));
}

// Conservative IEEE-754 fast log2(v) for v >= 1.0: exact to [-0.086, 0] bits with zero libm call!
inline double fast_log2_ge1(double v) noexcept {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return double(int64_t(bits >> 52) - 1023) + double(bits & ((1ull << 52) - 1ull)) * (1.0 / 4503599627370496.0);
}

}  // namespace

void qlattice_reduce(uint64_t q, uint64_t rq, double skew, qlattice &out) noexcept {
    out = {};
    out.q = q;
    out.rq = rq;
    out.log2_q = std::log2(double(q));

    const double s = (skew > 1e-6 && skew < 1e12) ? skew : 1.0;
    const double inv_s = 1.0 / s;

    // Initial basis: e0 = (q, 0), e1 = (rq, 1)
    int64_t a0 = int64_t(q), b0 = 0;
    int64_t a1 = int64_t(rq), b1 = 1;

    auto norm_s = [&](int64_t a, int64_t b) noexcept -> double {
        return double(a) * double(a) * inv_s + double(b) * double(b) * s;
    };
    auto dot_s = [&](int64_t x0, int64_t y0, int64_t x1, int64_t y1) noexcept -> double {
        return double(x0) * double(x1) * inv_s + double(y0) * double(y1) * s;
    };

    // Standard 2D Gauss reduction in skewed metric
    for (int it = 0; it < 128; ++it) {
        double n0 = norm_s(a0, b0);
        double n1 = norm_s(a1, b1);
        if (n1 < n0) {
            algo::swap(a0, a1);
            algo::swap(b0, b1);
            algo::swap(n0, n1);
        }
        if (n0 <= 0.0) break;
        const double mu_d = dot_s(a0, b0, a1, b1) / n0;
        const int64_t mu = int64_t(std::llround(mu_d));
        if (mu == 0) break;
        a1 -= mu * a0;
        b1 -= mu * b0;
    }

    // Ensure e0 is the shorter vector (used for the wider i-direction)
    if (norm_s(a1, b1) < norm_s(a0, b0)) {
        algo::swap(a0, a1);
        algo::swap(b0, b1);
    }
    // Orient e1 so b1 >= 0 (if b1 == 0, a1 > 0); orient e0 so b0 >= 0 (if b0 == 0, a0 > 0)
    if (b1 < 0 || (b1 == 0 && a1 < 0)) {
        a1 = -a1;
        b1 = -b1;
    }
    if (b0 < 0 || (b0 == 0 && a0 < 0)) {
        a0 = -a0;
        b0 = -b0;
    }

    out.a0 = a0;
    out.b0 = b0;
    out.a1 = a1;
    out.b1 = b1;
}

uint32_t qlattice_effective_j(const qlattice &L, double skew, uint32_t W, uint32_t J, uint32_t rows_in_reg) noexcept {
    if (rows_in_reg == 0u || J <= rows_in_reg) return J;
    const double s = (skew > 1e-6 && skew < 1e12) ? skew : 1.0;
    const double inv_s = 1.0 / s;
    const double n0 = double(L.a0) * double(L.a0) * inv_s + double(L.b0) * double(L.b0) * s;
    const double n1 = double(L.a1) * double(L.a1) * inv_s + double(L.b1) * double(L.b1) * s;
    if (n0 <= 0.0 || n1 <= n0) return J;
    // Only truncate genuinely skewed bases (||e1||_s > 2.5 * ||e0||_s) where upper rows yield negligible relations,
    // preserving high per-special-q yield so fixed K1 projection cost isn't inflated!
    const double ratio = std::sqrt(n0 / n1) * 2.5;
    if (ratio >= 1.0) return J;
    const double j_raw = double(W >> 1u) * ratio;
    uint32_t j_eff = (j_raw < double(rows_in_reg)) ? rows_in_reg : uint32_t(j_raw + 0.5);
    // Round up to a multiple of rows_in_reg and clamp to [rows_in_reg, J]
    j_eff = ((j_eff + rows_in_reg - 1u) / rows_in_reg) * rows_in_reg;
    if (j_eff < rows_in_reg) j_eff = rows_in_reg;
    if (j_eff > J) j_eff = J;
    return j_eff;
}

uint32_t transform_ideal_to_qlat(const qlattice &L, uint32_t p, uint32_t r) noexcept {
    // Check if (p, r) == (q, rq) (the special-q ideal itself!)
    if (uint64_t(p) == L.q && uint64_t(r) == L.rq) return UINT32_MAX;

    const uint32_t a0m = smod32_fast(L.a0, p);
    const uint32_t b0m = smod32_fast(L.b0, p);
    const uint32_t a1m = smod32_fast(L.a1, p);
    const uint32_t b1m = smod32_fast(L.b1, p);

    uint32_t u0 = 0, u1 = 0;
    if (r < p) {
        // Affine ideal: i*(a0 - b0*r) + j*(a1 - b1*r) == 0 (mod p)
        const uint32_t b0r = uint32_t((uint64_t(b0m) * r) % p);
        const uint32_t b1r = uint32_t((uint64_t(b1m) * r) % p);
        u0 = a0m >= b0r ? (a0m - b0r) : (a0m + p - b0r);
        u1 = a1m >= b1r ? (a1m - b1r) : (a1m + p - b1r);
    } else {
        // Projective ideal (r == p): b == 0 (mod p) <=> i*b0 + j*b1 == 0 (mod p)
        u0 = b0m;
        u1 = b1m;
    }

    if (u0 == 0) {
        if (u1 == 0) return UINT32_MAX;
        return p;  // projective in (i, j): p | j
    }
    if (u1 == 0) return 0u;  // i == 0 (mod p)
    const uint32_t u0_inv = invmod32(u0, p);
    const uint32_t t = uint32_t((uint64_t(u1) * u0_inv) % p);
    return t ? (p - t) : 0u;
}

void plattice_reduce(uint32_t p, uint32_t R_p, uint32_t W, plattice_step &out) noexcept {
    SBN4_REQUIRE(p >= W && R_p > 0 && R_p < p, "plattice_reduce: invalid (p, R_p, W)");
    // Maintain two positive pairs:
    //   (a0, b0) representing (-a0, +b0) in L_p
    //   (a1, b1) representing (+a1, +b1) in L_p
    // Invariant: a0 * b1 + a1 * b0 == p.
    uint32_t a0 = p, b0 = 0;
    uint32_t a1 = R_p, b1 = 1;

    while (a1 >= W) {
        const uint32_t q0 = a0 / a1;
        a0 -= q0 * a1;
        b0 += q0 * b1;
        if (a0 < W) break;
        const uint32_t q1 = a1 / a0;
        a1 -= q1 * a0;
        b1 += q1 * b0;
    }

    // Final partial step so BOTH 0 < a0 < W and 0 < a1 < W and a0 + a1 >= W!
    if (a0 >= W) {
        const uint32_t k = (a0 - W) / a1 + 1u;
        a0 -= k * a1;
        b0 += k * b1;
    } else if (a1 >= W) {
        const uint32_t k = (a1 - W) / a0 + 1u;
        a1 -= k * a0;
        b1 += k * b0;
    }

    out.a0 = a0;
    out.w_minus_a1 = W - a1;
    out.inc0 = uint64_t(b0) * uint64_t(W) - uint64_t(a0);
    out.inc1 = uint64_t(b1) * uint64_t(W) + uint64_t(a1);
    out.inc2 = out.inc0 + out.inc1;
}

namespace {

inline double eval_f_double(const gnfs_poly &P, double a, double b) noexcept {
    double fv = P.cd[P.deg];
    double bp = 1.0;
    for (uint32_t i = P.deg; i-- > 0;) {
        fv = fv * a + P.cd[i] * (bp *= b);
    }
    return fv;
}

inline uint8_t quantize_thresh(double log2_val, float fudge, float scale) noexcept {
    const double t = (log2_val - double(fudge)) * double(scale);
    if (t <= 1.0) return 1u;
    if (t >= 254.0) return 254u;
    return uint8_t(int(t + 0.5));
}

}  // namespace

void init_region_thresholds(const gnfs_poly &P, const qlattice &L, uint32_t W, uint32_t j_beg, uint32_t rows_in_reg,
                            float log_scale0, float log_scale1, float fudge0, float fudge1, uint8_t *rat_thresh,
                            uint8_t *alg_thresh) noexcept {
    const int64_t i_half = int64_t(W >> 1);
    const double a0d = double(L.a0), b0d = double(L.b0);
    const double a1d = double(L.a1), b1d = double(L.b1);
    constexpr uint32_t kSeg = 32u;  // 32-point sub-segments => max log error < 0.2 bit away from roots

    for (uint32_t r = 0; r < rows_in_reg; ++r) {
        const double jd = double(j_beg + r);
        const double base_a = jd * a1d;
        const double base_b = jd * b1d;
        uint8_t *rrow = rat_thresh + size_t(r) * W;
        uint8_t *arow = alg_thresh + size_t(r) * W;

        for (uint32_t x = 0; x < W; x += kSeg) {
            const uint32_t x_end = (x + kSeg <= W) ? (x + kSeg) : W;
            const double i0 = double(int64_t(x) - i_half);
            const double i1 = double(int64_t(x_end - 1u) - i_half);
            const double im = 0.5 * (i0 + i1);

            const double al = base_a + i0 * a0d, bl = base_b + i0 * b0d;
            const double am = base_a + im * a0d, bm = base_b + im * b0d;
            const double ar = base_a + i1 * a0d, br = base_b + i1 * b0d;

            // Rational norm G(a, b) = g1 * a - g0 * b
            const double gl = P.g1_d * al - P.g0_d * bl;
            const double gm = P.g1_d * am - P.g0_d * bm;
            const double gr = P.g1_d * ar - P.g0_d * br;
            double log_g = fast_log2_ge1(std::fabs(gm) + 1.0);
            // Root-crossing guard: if G changes sign in segment, drop threshold aggressively so zero smooth points miss!
            if ((gl <= 0.0 && gr >= 0.0) || (gl >= 0.0 && gr <= 0.0)) {
                const double g_min = algo::min(std::fabs(gl), std::fabs(gr));
                log_g = fast_log2_ge1(g_min + 1.0) - 6.0;
            } else {
                const double g_min = algo::min(std::fabs(gl), std::fabs(gr));
                const double lmin = fast_log2_ge1(g_min + 1.0);
                if (lmin < log_g) log_g = lmin;
            }
            const uint8_t t0 = quantize_thresh(log_g, fudge0, log_scale0);
            std::memset(rrow + x, t0, x_end - x);

            // Algebraic norm F(a, b) / q
            const double fl = eval_f_double(P, al, bl);
            const double fm = eval_f_double(P, am, bm);
            const double fr = eval_f_double(P, ar, br);
            double log_f = fast_log2_ge1(std::fabs(fm) + 1.0) - L.log2_q;
            if ((fl <= 0.0 && fr >= 0.0) || (fl >= 0.0 && fr <= 0.0) || (fl <= 0.0 && fm >= 0.0) ||
                (fl >= 0.0 && fm <= 0.0) || (fm <= 0.0 && fr >= 0.0) || (fm >= 0.0 && fr <= 0.0)) {
                const double f_min = algo::min(std::fabs(fl), algo::min(std::fabs(fm), std::fabs(fr)));
                log_f = fast_log2_ge1(f_min + 1.0) - L.log2_q - 8.0;
            } else {
                const double f_min = algo::min(std::fabs(fl), std::fabs(fr));
                const double lmin = fast_log2_ge1(f_min + 1.0) - L.log2_q;
                if (lmin < log_f) log_f = lmin;
            }
            const uint8_t t1 = quantize_thresh(log_f, fudge1, log_scale1);
            std::memset(arow + x, t1, x_end - x);
        }
    }
}

}  // namespace sbn4::factor::gnfs
