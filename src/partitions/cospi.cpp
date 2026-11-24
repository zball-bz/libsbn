// SPDX-License-Identifier: LGPL-3.0-or-later
// cos(pi a / b) by Newton's method on U_{b-1} in fixed point (partitions/cospi.hpp).
#include "common/algo.hpp"
#include "partitions/cospi.hpp"
#include <cmath>

namespace sbn4::partitions::detail {

namespace {

constexpr int64_t start_bits = 180;   // the start's error < 2^-189 (proofs 5.2)

struct schedule {
    int64_t prec[64];
    int np = 0;
    int64_t g = 0;
    int hb = 0;
};
schedule schedule_of(size_t Fz, uint64_t a, uint64_t b) noexcept {
    schedule s;
    s.hb = 63 - __builtin_clzll(b);
    s.g = 4 * int64_t(s.hb + 1) + 12;
    const double sl = std::sin(3.14159265358979323846 * double(a) / double(b)) * (1.0 - 0x1p-40);
    const int64_t h = int64_t(std::ceil(-std::log2(sl))) + 3;
    for (int64_t P = 64 * int64_t(Fz) + 2; P > start_bits && s.np < 64; P = (P + 2 * h + 1) / 2) s.prec[s.np++] = P;
    return s;
}
constexpr size_t frac_of(int64_t P, int64_t g) noexcept { return size_t((P + g) / 64 + 2); }

}  // namespace

template <bool Meter> void cospi_run(ctx<Meter> &c, limb *z, size_t Fz, const fx &pi, uint64_t a, uint64_t b) noexcept {
    SBN4_REQUIRE(a > 0 && 2 * a < b && b < (uint64_t(1) << 40) && Fz >= 1, "cospi: 0 < a / b < 1/2");
    const schedule sc = schedule_of(Fz, a, b);
    // the start: theta = pi a / b within 2^-200 and its cosine within 2^-190, inline (3 limbs: no frame)
    limb x0[4] = {};
    if constexpr (!Meter) {
        limb aw = a, bw = b, t1[12], th[12], cz[12];
        const fx af{&aw, 1, 1}, bf{&bw, 1, 1};
        const int64_t pn = fp::len(pi.ns), keep = pn < 5 ? pn : 5;
        const fx pt{pi.d + (pn - keep), pi.e, uint64_t(keep)};
        const fxr r1 = core::fp::mul(t1, pt, af, -200 + 64);
        const fxr r2 = core::fp::div(th, fx{t1, r1.e, r1.ns}, bf, -201);
        const fxr r3 = core::fp::cos(cz, fx{th, r2.e, r2.ns}, -190);
        align_copy(x0, 3, 0, fx{cz, r3.e, r3.ns});   // 3 fraction limbs (c < 1)
    }
    if (!sc.np) {   // the start is fine enough (Fz <= 2)
        if constexpr (!Meter)
            for (size_t i = 0; i < Fz; ++i) z[i] = x0[3 - Fz + i];
        return;
    }
    const size_t Fmax = frac_of(sc.prec[0], sc.g), nmax = Fmax + 1;
    const auto m0 = c.save();
    limb *X[2] = {c.take(nmax), c.take(nmax)}, *TB[2] = {c.take(nmax), c.take(nmax)}, *UB[2] = {c.take(nmax), c.take(nmax)};
    limb *S = c.take(nmax), *P = c.take(2 * nmax);
    size_t Fx = 3;   // x's fraction limbs (x < 1: its integer limb is zero)
    int xi = 0;
    if constexpr (!Meter) {
        std::memset(X[0], 0, nmax * 8);
        for (int i = 0; i < 3; ++i) X[0][i] = x0[i];
    }
    for (int i = sc.np - 1; i >= 0; --i) {
        const size_t F = frac_of(sc.prec[i], sc.g), n = F + 1;
        const auto ms = c.save();
        // x at F fraction limbs: shifted up by F - Fx limbs (zeros below)
        limb *x = X[xi ^ 1];
        if constexpr (!Meter) {
            const size_t up = F - Fx;
            for (size_t j = n; j-- > 0;) x[j] = j >= up ? X[xi][j - up] : 0;
        }
        xi ^= 1;
        Fx = F;
        // s = 1 - x^2
        c.mul(P, x, n, x, n, true);
        if constexpr (!Meter) {
            std::memset(S, 0, n * 8);
            S[F] = 1;
            core::sub_n(S, S, P + F, n);
        }
        // the ladder over b's bits below the top: (T_n, U_{n-1}) from (T_1, U_0) = (x, 1)
        int ti = 0;
        bool sT = false, sU = false;
        if constexpr (!Meter) {
            std::memcpy(TB[0], x, n * 8);
            std::memset(UB[0], 0, n * 8);
            UB[0][F] = 1;
        }
        // (the meter: one level with the odd bit's products, every level of a step takes the same shapes; hb >= 1)
        for (int bit = sc.hb - 1; bit >= (Meter ? sc.hb - 1 : 0); --bit) {
            const auto ml = c.save();
            limb *T2 = c.take(n), *U2 = c.take(n), *t = c.take(n), *u = c.take(n);
            const limb *T = TB[ti], *U = UB[ti];
            bool sT2 = false, sU2 = false;
            // T2 = 2 T^2 - 1 (one: u)
            c.mul(P, T, n, T, n, true);
            if constexpr (!Meter) {
                core::add_n(t, P + F, P + F, n);
                std::memset(u, 0, n * 8);
                u[F] = 1;
                sT2 = sm_add(T2, t, false, u, true, n);
            }
            // U2 = 2 T U
            c.mul(P, T, n, U, n);
            if constexpr (!Meter) {
                core::add_n(U2, P + F, P + F, n);
                sU2 = sT != sU;
            }
            if (Meter || ((b >> bit) & 1)) {
                // T3 = x T2 - s U2 (into u), U3 = T2 + x U2 (into U2); x > 0, s > 0
                c.mul(P, x, n, T2, n);
                if constexpr (!Meter) std::memcpy(t, P + F, n * 8);
                c.mul(P, S, n, U2, n);
                bool s3 = false;
                if constexpr (!Meter) s3 = sm_add(u, t, sT2, P + F, !sU2, n);
                c.mul(P, x, n, U2, n);
                if constexpr (!Meter) {
                    sU2 = sm_add(U2, T2, sT2, P + F, sU2, n);
                    std::memcpy(T2, u, n * 8);
                    sT2 = s3;
                }
            }
            ti ^= 1;
            if constexpr (!Meter) {
                std::memcpy(TB[ti], T2, n * 8);
                std::memcpy(UB[ti], U2, n * 8);
                sT = sT2, sU = sU2;
            }
            c.rewind(ml);
        }
        // d = U s / b; x <- x + (-1)^a d
        limb *d = c.take(n);
        c.mul(P, UB[ti], n, S, n);
        if constexpr (!Meter) {
            div_word(d, P + F, n, b);
            const bool sx = sm_add(X[xi ^ 1], x, false, d, sU != ((a & 1) == 1), n);
            SBN4_REQUIRE(!sx, "cospi: a positive cosine");
            (void)sx;
        }
        xi ^= 1;
        c.rewind(ms);
    }
    if constexpr (!Meter)
        for (size_t i = 0; i < Fz; ++i) z[i] = X[xi][Fx - Fz + i];
    c.rewind(m0);
}

template void cospi_run<false>(ctx<false> &, limb *, size_t, const fx &, uint64_t, uint64_t) noexcept;
template void cospi_run<true>(ctx<true> &, limb *, size_t, const fx &, uint64_t, uint64_t) noexcept;

uint64_t cospi_frame_bound(size_t fz_max, unsigned threads) noexcept {
    // the buffers at the finest step (hb < 40: g <= 176 bits), one ladder level's values and d, the largest product
    // frame of any n up to there (the frames are not monotone in n)
    const size_t nmax = size_t((64 * int64_t(fz_max) + 2 + 176) / 64 + 3);
    uint64_t f = 0;
    for (size_t n = 1; n <= nmax; ++n) {
        plan::mul_limits ml;
        ml.threads = threads;
        plan::mul_plan p;
        if (plan::mul_query(n, n, false, ml, p).ok()) f = sbn4::algo::max(f, p.frame_bytes);
        if (plan::mul_query(n, n, true, ml, p).ok()) f = sbn4::algo::max(f, p.frame_bytes);
    }
    return (8 * nmax * 8 + 8 * 63) + (5 * nmax * 8 + 5 * 63) + f;
}

}  // namespace sbn4::partitions::detail
