// SPDX-License-Identifier: LGPL-3.0-or-later
// The parts of exp the S kernel (core/fp/exp.cpp) and the planned paths above it (plan/fexp.cpp) share
// (docs/proofs/fp-exp.md): the one-limb division, the series' rectangular splitting (its product a parameter), the
// reduction mod log 2 and the output's cut to the grid; and the tiny arguments' cubic the S kernels of expm1, log1p and
// the trig family share (core/fp/log.cpp, trig.cpp). One implementation each (contract 03).
#pragma once
#include "core/div_word.hpp"
#include "core/fp/kernel.hpp"
#include "core/word.hpp"
#include <bit>
#include <cstdint>
#include <cstring>

namespace sbn4::core::fp::xp {

using limb = uint64_t;
using u128 = unsigned __int128;
namespace fpn = sbn4::fp;

extern "C" {
// src/core/fp/x86_64/shift_add.s: rp = up + (vp << cnt) (returns the top bits plus the carry); rp += the window of up
// shifted right by cnt (in place for rp <= up; returns the carry). n >= 1, 1 <= cnt <= 63.
uint64_t sbn4_fp_addlsh_n(uint64_t *rp, const uint64_t *up, const uint64_t *vp, long n, unsigned cnt) noexcept;
uint64_t sbn4_fp_addrsh_n(uint64_t *rp, const uint64_t *up, long n, unsigned cnt) noexcept;
}

// y (n limbs) += floor(y / 2^s), s >= 1, in one pass (shift_add.s; s a multiple of 64: plain limbs)
inline void shift_add(limb *y, int64_t n, int64_t s) noexcept {
    const int64_t q = s >> 6, m = n - q;
    const unsigned b = unsigned(s & 63);
    if (m <= 0) return;
    unsigned long long c;
    if (b) {
        c = sbn4_fp_addrsh_n(y, y + q, long(m), b);
    } else {
        c = 0;
        for (int64_t i = 0; i < m; ++i) y[i] = __builtin_addcll(y[i], y[i + q], c, &c);
    }
    if (c && m < n) core::add_1(y + m, size_t(n - m), c);
}

// u[0 .. n) -= (Add: +=) the sum of rows[0 .. J)[0 .. n): the rows summed column by column in blocks of 8 limbs (32-bit
// halves in 64-bit lanes: vectorized, no carries, J < 2^32), each block's columns folded with the running carry and
// subtracted from (added to) u in the same pass; returns what leaves the top limb (the columns' carry plus the pass's
// borrow, resp. carry; exp's u >= the sum: zero)
namespace {   // (internal linkage: each kernel inlines it as its own)
template <bool Add>
inline u128 fold_rows(limb *u, int64_t n, const limb *const *rows, int J) noexcept {
    if (J == 0) return 0;
    if (J == 1) {
        if constexpr (Add) return core::add_n(u, u, rows[0], size_t(n));
        core::sub_n(u, u, rows[0], size_t(n));
        return 0;
    }
    u128 carry = 0;
    unsigned long long br = 0;
    int64_t l = 0;
    using v8 = uint64_t __attribute__((vector_size(64)));
    for (; l + 8 <= n; l += 8) {
        v8 alo = {}, ahi = {};
        for (int j = 0; j < J; ++j) {
            v8 r;
            std::memcpy(&r, rows[j] + l, 64);
            alo += r & 0xffffffffu;
            ahi += r >> 32;
        }
        for (int k = 0; k < 8; ++k) {
            const u128 x = u128(alo[k]) + (u128(ahi[k]) << 32) + carry;
            carry = x >> 64;
            u[l + k] = Add ? __builtin_addcll(u[l + k], limb(x), br, &br) : __builtin_subcll(u[l + k], limb(x), br, &br);
        }
    }
    for (; l < n; ++l) {
        u128 x = carry;
        for (int j = 0; j < J; ++j) x += rows[j][l];
        carry = x >> 64;
        u[l] = Add ? __builtin_addcll(u[l], limb(x), br, &br) : __builtin_subcll(u[l], limb(x), br, &br);
    }
    if constexpr (Add) return carry + br;
    return 0;
}
}  // namespace

// floor(a / d) into r (n limbs, r may equal a); the remainder returned.
// Below 48 limbs: one 2-by-1 chain; from 48 limbs: 5-way parallel mod_1s_2p Pass 1 (unshifted, 1 mul/limb)
// followed by 5-way parallel bottom-up Hensel exact division Pass 2 (~4.0-4.8 cyc/limb vs ~8.8 cyc/limb).
inline limb inv_odd64(limb d) noexcept {
    limb x = d;   // exact mod 8 for odd d; 5 Newton steps -> mod 2^64
    x *= 2 - d * x;
    x *= 2 - d * x;
    x *= 2 - d * x;
    x *= 2 - d * x;
    x *= 2 - d * x;
    return x;
}
// (x * 2^-tz) mod d_odd for 0 <= x < d_odd (d_odd odd, 1 <= tz < 64): exact in one multiply
inline limb div_pow2_mod_odd(limb x, int tz, limb d_odd, limb dinv) noexcept {
    const limb m = (limb(0) - x) * dinv & ((limb(1) << tz) - 1);
    return limb((u128(x) + u128(m) * d_odd) >> tz);
}
inline limb div1(limb *r, const limb *a, int64_t n, limb d) noexcept {
    namespace dw = core::divword;
    const int tz = __builtin_ctzll(d);
    const limb d_odd = d >> tz;
    if (d_odd == 1) {
        const limb rem_lo = tz ? (a[0] & ((limb(1) << tz) - 1)) : 0;
        if (tz) {
            const int lsh = 64 - tz;
            for (int64_t i = 0; i < n - 1; ++i) r[i] = (a[i] >> tz) | (a[i + 1] << lsh);
            r[n - 1] = a[n - 1] >> tz;
        } else if (r != a) {
            std::memcpy(r, a, size_t(n) * 8);
        }
        return rem_lo;
    }
    if (n < 48) {
        const int sh = __builtin_clzll(d);
        const limb dn = d << sh, v = dw::reciprocal_2by1(dn);
        limb rem = sh ? a[n - 1] >> (64 - sh) : 0;
        if (sh) {
            const int rsh = 64 - sh;
            for (int64_t i = n - 1; i >= 0; --i) {
                const limb u = (a[i] << sh) | (i ? a[i - 1] >> rsh : 0);
                r[i] = dw::div_2by1(rem, rem, u, dn, v);
            }
        } else {
            for (int64_t i = n - 1; i >= 0; --i) r[i] = dw::div_2by1(rem, rem, a[i], dn, v);
        }
        return rem >> sh;
    }
    constexpr int K = 5;
    const int sh = __builtin_clzll(d_odd);
    const limb dn = d_odd << sh, v = dw::reciprocal_2by1(dn);
    const limb dinv = inv_odd64(d_odd);
    const limb rem_lo = tz ? (a[0] & ((limb(1) << tz) - 1)) : 0;

    limb b1s;
    (void)dw::div_2by1(b1s, limb(1) << sh, 0, dn, v);   // d_odd >= 3 -> 2^sh < dn
    const limb b1 = b1s >> sh;
    auto mulmod_d = [&](limb x, limb y) noexcept -> limb {
        const u128 p = u128(x << sh) * y;
        limb rem;
        (void)dw::div_2by1(rem, limb(p >> 64), limb(p), dn, v);
        return rem >> sh;
    };
    const limb b2 = mulmod_d(b1, b1);
    const limb b3 = mulmod_d(b2, b1);
    const limb b4 = mulmod_d(b2, b2);

    const int64_t L = n / K, ex = n - K * L;
    auto powmod_d = [&](int64_t e) noexcept {
        limb res = 1, b = b1;
        for (; e; e >>= 1) {
            if (e & 1) res = mulmod_d(res, b);
            if (e > 1) b = mulmod_d(b, b);
        }
        return res;
    };
    const limb bL = powmod_d(L);

    // Pass 1: K parallel unshifted 2-limb Horner remainders mod d_odd
    limb r0[K] = {}, r1[K] = {}, r2[K] = {};
    int64_t top_i = n;
    for (int64_t s = 0; s < ex; ++s) {
        --top_i;
        const u128 p1 = u128(r1[K - 1]) * b2;
        const u128 p2 = u128(r2[K - 1]) * b3;
        const u128 u = (u128(r0[K - 1]) << 64) | a[top_i];
        const u128 s1 = p1 + p2;
        limb c = s1 < p1;
        const u128 s2 = s1 + u;
        c += s2 < s1;
        r0[K - 1] = limb(s2);
        r1[K - 1] = limb(s2 >> 64);
        r2[K - 1] = c;
    }
    int64_t pos = L;
    if (pos & 1) {
        --pos;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (int k = 0; k < K; ++k) {
            const limb w = a[k * L + pos];
            if (k == K - 1 && ex) {
                const u128 p1 = u128(r1[k]) * b2;
                const u128 p2 = u128(r2[k]) * b3;
                const u128 u = (u128(r0[k]) << 64) | w;
                const u128 s1 = p1 + p2;
                limb c = s1 < p1;
                const u128 s2 = s1 + u;
                c += s2 < s1;
                r0[k] = limb(s2);
                r1[k] = limb(s2 >> 64);
                r2[k] = c;
            } else {
                r0[k] = w;
            }
        }
    }
    while (pos >= 2) {
        pos -= 2;
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(full)
#endif
        for (int k = 0; k < K; ++k) {
            const int64_t idx = k * L + pos;
            const u128 p1 = u128(r1[k]) * b3;
            const u128 p0 = u128(r0[k]) * b2;
            const u128 p2 = u128(r2[k]) * b4;
            const u128 u = (u128(a[idx + 1]) << 64) | a[idx];
            const u128 s1 = p1 + p0;
            limb c = s1 < p1;
            const u128 s2 = s1 + p2;
            c += s2 < s1;
            const u128 s3 = s2 + u;
            c += s3 < s2;
            r0[k] = limb(s3);
            r1[k] = limb(s3 >> 64);
            r2[k] = c;
        }
    }
    auto fold_d = [&](limb x2, limb x1, limb x0) noexcept -> limb {
        const u128 t = u128(x2) * b2 + u128(x1) * b1;
        const u128 s = t + x0;
        const limb c = s < t;
        const u128 s2 = s + (c ? u128(b2) : 0);
        const u128 s3 = u128(limb(s2 >> 64)) * b1 + limb(s2);
        const limb hi3 = limb(s3 >> 64), lo3 = limb(s3);
        const limb h_s = sh ? ((hi3 << sh) | (lo3 >> (64 - sh))) : hi3;
        const limb l_s = lo3 << sh;
        limb rem;
        (void)dw::div_2by1(rem, h_s, l_s, dn, v);
        return rem >> sh;
    };
    limb rem_out[K];
    rem_out[K - 1] = fold_d(r2[K - 1], r1[K - 1], r0[K - 1]);
    for (int k = K - 2; k >= 0; --k) {
        const limb rk = fold_d(r2[k], r1[k], r0[k]);
        const limb t = mulmod_d(rem_out[k + 1], bL);
        limb sum = t + rk;
        if (sum < t || sum >= d_odd) sum -= d_odd;
        rem_out[k] = sum;
    }
    if (tz) {
        const limb mask = (limb(1) << tz) - 1;
        for (int k = 0; k < K; ++k) {
            limb lo_bits = a[k * L] & mask;
            if (lo_bits >= d_odd) lo_bits %= d_odd;
            const limb diff = rem_out[k] >= lo_bits ? rem_out[k] - lo_bits : rem_out[k] + (d_odd - lo_bits);
            rem_out[k] = div_pow2_mod_odd(diff, tz, d_odd, dinv);
        }
    }

    // Pass 2: K parallel bottom-up Hensel exact-division chains (Q_k * d_odd == A'_k - rem_out[k] mod B^L)
    limb brw[K];
    for (int k = 0; k < K; ++k) brw[k] = rem_out[k];
    if (!tz) {
        for (int64_t s = 0; s < L; ++s) {
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(full)
#endif
            for (int k = 0; k < K; ++k) {
                const int64_t i = k * L + s;
                const limb ai = a[i];
                const limb sub = ai - brw[k];
                const limb b_out = ai < brw[k];
                const limb q = sub * dinv;
                r[i] = q;
                brw[k] = limb((u128(q) * d_odd) >> 64) + b_out;
            }
        }
        for (int64_t i = K * L; i < n; ++i) {
            const limb ai = a[i];
            const limb sub = ai - brw[K - 1];
            const limb b_out = ai < brw[K - 1];
            const limb q = sub * dinv;
            r[i] = q;
            brw[K - 1] = limb((u128(q) * d_odd) >> 64) + b_out;
        }
    } else {
        limb saved[K];
        for (int k = 0; k < K - 1; ++k) saved[k] = a[(k + 1) * L];
        saved[K - 1] = (K * L < n) ? a[K * L] : 0;
        const int lsh = 64 - tz;
        for (int64_t s = 0; s < L - 1; ++s) {
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(full)
#endif
            for (int k = 0; k < K; ++k) {
                const int64_t i = k * L + s;
                const limb ai = (a[i] >> tz) | (a[i + 1] << lsh);
                const limb sub = ai - brw[k];
                const limb b_out = ai < brw[k];
                const limb q = sub * dinv;
                r[i] = q;
                brw[k] = limb((u128(q) * d_odd) >> 64) + b_out;
            }
        }
        for (int k = 0; k < K; ++k) {
            const int64_t i = k * L + L - 1;
            const limb ai = (a[i] >> tz) | (saved[k] << lsh);
            const limb sub = ai - brw[k];
            const limb b_out = ai < brw[k];
            const limb q = sub * dinv;
            r[i] = q;
            brw[k] = limb((u128(q) * d_odd) >> 64) + b_out;
        }
        for (int64_t i = K * L; i < n; ++i) {
            const limb ai = (a[i] >> tz) | (i + 1 < n ? (a[i + 1] << lsh) : 0);
            const limb sub = ai - brw[K - 1];
            const limb b_out = ai < brw[K - 1];
            const limb q = sub * dinv;
            r[i] = q;
            brw[K - 1] = limb((u128(q) * d_odd) >> 64) + b_out;
        }
    }
    return (rem_out[0] << tz) | rem_lo;
}


// The series' terms at compile time: the smallest N with (N + 1) R + lg((N + 1)!) >= 64 W + 3, lg(j!) by its lower
// bound sum floor(log2 i) (N at least the exact one's)
constexpr int terms_c(int W, int R) noexcept {
    int lf = 0;
    for (int N = 1;; ++N) {
        lf += int(std::bit_width(unsigned(N + 1))) - 1;
        if ((N + 1) * R + lf >= 64 * W + 3) return N;
    }
}

// a (n limbs) = -a mod B^n (the alternating series' running sum)
inline void negate_window(limb *a, int64_t n) noexcept {
    unsigned long long c = 1;
    for (int64_t i = 0; i < n; ++i) a[i] = __builtin_addcll(~a[i], 0, c, &c);
}

// sum_j c_j u^j into y (W + 1 limbs) for u (W limbs) < 2^-R, N terms (j <= N), blocks of m (docs/proofs/fp-exp.md
// section 3), c_0 = 1 and c_j / c_(j+1) = mult(j) a word (exp: j + 1; the sinh sum in u = t^2: (2j + 2)(2j + 3)):
// G_j = 1 + u G_(j+1) / mult(j) down to G_0, the powers P_i = u^i (i <= m) at block boundaries: within block b, H_i =
// P_i + H_(i+1) / mult(bm + i) from H_m = P_m K_(b+1), H_0 = K_b; the value kept as T / d with d < 2^64 (T += P_i d
// after d *= mult; T divided by d only when d would leave a limb), T on the block's top W_b limbs and two integer
// limbs; ws: (m + 3) (W + 3) limbs. hmul(r, a, b, n): r ~ floor(a b / B^n) (n limbs, at most its value; the S tier's
// mulhigh, or a routed high product above it). Alt: the alternating sum_j (-1)^j c_j u^j (m even): H_i = P_i - H_(i+1) /
// mult(bm + i) stays positive (H_(i+1) / mult < P_(i+1) (1 + u) / mult << P_i), so T is negated before each term after
// the first (docs/proofs/fp-trig.md)
template <bool Alt = false, class Hmul, class Mult>
inline void series_rect(const limb *u, int64_t W, int R, int N, int m, limb *y, limb *ws, Hmul &&hmul,
                        Mult &&mult) noexcept {
    const int64_t S = W + 3;   // a slot's stride
    limb *P = ws, *T = P + int64_t(m + 1) * S, *prod = T + S;
    std::memcpy(P + S, u, size_t(W) * 8);
    // P_i < 2^-(i R): its top z(i) = floor(i R / 64) limbs are zero (every product here is at most its true value), so
    // P_a P_b / B^W from the top n' = W - z(a) - z(b) limbs of each (section 3: < 3 units)
    auto zl = [&](int i) { const int64_t z = (int64_t(i) * R) >> 6; return z < W - 1 ? z : W - 1; };
    for (int i = 2; i <= m; ++i) {
        const int a = i % 2 == 0 ? i / 2 : i - 1, b = i - a;
        const int64_t za = zl(a), zb = zl(b), n1 = W - za - zb;
        limb *Pi = P + i * S;
        if (n1 >= 1) hmul(Pi, P + a * S + zb, P + b * S + za, n1);
        for (int64_t k = n1 > 0 ? n1 : 0; k < W; ++k) Pi[k] = 0;
    }
    const int64_t zm = zl(m);
    const int nb = (N + 1 + m - 1) / m;
    int64_t lo_prev = W;
    limb d = 0;   // 0: nothing summed yet
    for (int b = nb - 1; b >= 0; --b) {
        const int64_t drop = (int64_t(b) * m * R) / 64, Wb = W - drop > 1 ? W - drop : 1, lo = W - Wb;
        for (int64_t i = lo; i < lo_prev; ++i) T[i] = 0;
        if (d) {   // T = P_m T: P_m's window has its top z limbs zero, so its low n' = Wb - z limbs times T's top n'
            // (section 3: T's low z limbs cut, < 1 unit more); T's integer limbs t0, t1 by addmul_1 on the n' limbs
            const int64_t z = zm < Wb - 1 ? zm : Wb - 1, n1 = Wb - z;
            const limb *Pm = P + m * S + lo;
            const limb t0 = T[W], t1 = T[W + 1];
            hmul(prod + lo, Pm, T + lo + z, n1);
            std::memcpy(T + lo, prod + lo, size_t(n1) * 8);
            for (int64_t k = lo + n1; k < W + 2; ++k) T[k] = 0;
            u128 acc = 0;
            if (t0) acc += core::addmul_1(T + lo, Pm, size_t(n1), t0);
            if (t1) {   // P_m t1 B: one limb up (its part below lo + 1 cut)
                if (n1 > 1) acc += core::addmul_1(T + lo + 1, Pm, size_t(n1 - 1), t1);
                acc += u128(Pm[n1 - 1]) * t1;
            }
            for (int64_t k = lo + n1; acc && k < W + 2; ++k) {   // acc at limb lo + n1 and up
                const u128 sm = u128(T[k]) + limb(acc);
                T[k] = limb(sm);
                acc = (acc >> 64) + (sm >> 64);
            }
        }
        for (int i = m - 1; i >= 0; --i) {
            const int j = b * m + i;
            if (j > N) continue;
            if (!d) {   // the first term: T = P_i
                for (int64_t l = lo; l < W + 2; ++l) T[l] = 0;
                if (i) std::memcpy(T + lo, P + i * S + lo, size_t(Wb) * 8);
                else T[W] = 1;
                d = 1;
                continue;
            }
            const limb mu = mult(j);
            if ((u128(d) * mu) >> 64) {
                div1(T + lo, T + lo, Wb + 2, d);
                d = 1;
            }
            d *= mu;
            if constexpr (Alt) negate_window(T + lo, Wb + 2);
            int64_t at = W;   // the carry's limb
            u128 acc = d;
            if (i) {   // P_i d on the window's low Wb - z(i) limbs (the rest zero)
                const int64_t z = zl(i) < Wb - 1 ? zl(i) : Wb - 1;
                at = W - z;
                acc = core::addmul_1(T + lo, P + i * S + lo, size_t(Wb - z), d);
            }
            for (int64_t k = at; acc && k < W + 2; ++k) {
                const u128 sm = u128(T[k]) + limb(acc);
                T[k] = limb(sm);
                acc = (acc >> 64) + (sm >> 64);
            }
        }
        lo_prev = lo;
    }
    div1(T, T, W + 2, d);
    std::memcpy(y, T, size_t(W + 1) * 8);
}

// Two such sums over the same u and powers (series_rect's, each with its own ratios mult1, mult2, terms N1 >= N2): y1, y2
// (W + 1 limbs each); the boundary product per block for each. Alt: both alternating (m even). ws: (m + 4) (W + 3) limbs.
// (sin r and 1 - cos r in u = r^2: docs/proofs/fp-trig.md section 3)
template <bool Alt, class Hmul, class Mult1, class Mult2>
inline void series_rect2(const limb *u, int64_t W, int R, int N1, int N2, int m, limb *y1, limb *y2, limb *ws,
                         Hmul &&hmul, Mult1 &&mult1, Mult2 &&mult2) noexcept {
    const int64_t S = W + 3;
    limb *P = ws, *T1 = P + int64_t(m + 1) * S, *T2 = T1 + S, *prod = T2 + S;
    std::memcpy(P + S, u, size_t(W) * 8);
    auto zl = [&](int i) { const int64_t z = (int64_t(i) * R) >> 6; return z < W - 1 ? z : W - 1; };
    for (int i = 2; i <= m; ++i) {
        const int a = i % 2 == 0 ? i / 2 : i - 1, b = i - a;
        const int64_t za = zl(a), zb = zl(b), n1 = W - za - zb;
        limb *Pi = P + i * S;
        if (n1 >= 1) hmul(Pi, P + a * S + zb, P + b * S + za, n1);
        for (int64_t k = n1 > 0 ? n1 : 0; k < W; ++k) Pi[k] = 0;
    }
    const int64_t zm = zl(m);
    const int nb = (N1 + 1 + m - 1) / m;
    int64_t lo_prev = W;
    limb d1 = 0, d2 = 0;
    auto carry_up = [&](limb *T, int64_t at, u128 acc) {
        for (int64_t k = at; acc && k < W + 2; ++k) {
            const u128 sm = u128(T[k]) + limb(acc);
            T[k] = limb(sm);
            acc = (acc >> 64) + (sm >> 64);
        }
    };
    auto boundary = [&](limb *T, int64_t lo, int64_t Wb) {   // T = P_m T (series_rect's)
        const int64_t z = zm < Wb - 1 ? zm : Wb - 1, n1 = Wb - z;
        const limb *Pm = P + m * S + lo;
        const limb t0 = T[W], t1 = T[W + 1];
        hmul(prod + lo, Pm, T + lo + z, n1);
        std::memcpy(T + lo, prod + lo, size_t(n1) * 8);
        for (int64_t k = lo + n1; k < W + 2; ++k) T[k] = 0;
        u128 acc = 0;
        if (t0) acc += core::addmul_1(T + lo, Pm, size_t(n1), t0);
        if (t1) {
            if (n1 > 1) acc += core::addmul_1(T + lo + 1, Pm, size_t(n1 - 1), t1);
            acc += u128(Pm[n1 - 1]) * t1;
        }
        carry_up(T, lo + n1, acc);
    };
    auto term = [&](limb *T, limb &d, int i, int j, int64_t lo, int64_t Wb, limb mu) {
        if (!d) {
            for (int64_t l = lo; l < W + 2; ++l) T[l] = 0;
            if (i) std::memcpy(T + lo, P + i * S + lo, size_t(Wb) * 8);
            else T[W] = 1;
            d = 1;
            return;
        }
        (void)j;
        if ((u128(d) * mu) >> 64) {
            div1(T + lo, T + lo, Wb + 2, d);
            d = 1;
        }
        d *= mu;
        if constexpr (Alt) negate_window(T + lo, Wb + 2);
        int64_t at = W;
        u128 acc = d;
        if (i) {
            const int64_t z = zl(i) < Wb - 1 ? zl(i) : Wb - 1;
            at = W - z;
            acc = core::addmul_1(T + lo, P + i * S + lo, size_t(Wb - z), d);
        }
        carry_up(T, at, acc);
    };
    for (int b = nb - 1; b >= 0; --b) {
        const int64_t drop = (int64_t(b) * m * R) / 64, Wb = W - drop > 1 ? W - drop : 1, lo = W - Wb;
        for (int64_t i = lo; i < lo_prev; ++i) T1[i] = T2[i] = 0;
        if (d1) boundary(T1, lo, Wb);
        if (d2) boundary(T2, lo, Wb);
        for (int i = m - 1; i >= 0; --i) {
            const int j = b * m + i;
            if (j <= N1) term(T1, d1, i, j, lo, Wb, mult1(j));
            if (j <= N2) term(T2, d2, i, j, lo, Wb, mult2(j));
        }
        lo_prev = lo;
    }
    div1(T1, T1, W + 2, d1);
    div1(T2, T2, W + 2, d2);
    std::memcpy(y1, T1, size_t(W + 1) * 8);
    std::memcpy(y2, T2, size_t(W + 1) * 8);
}

// sum_(j <= N) u^j / (2j + 1) into y (W + 1 limbs, the units limb on top) for u (W limbs) < 2^-R: atanh(t) / t at u = t^2
// (docs/proofs/fp-log.md section 3). series_rect's powers, blocks, windows and boundary products; the coefficients by
// groups (FLINT's series_rs.c): descending j, the consecutive j whose odd numbers' product D stays below 2^62 form a
// group, H = T / D within it and each term P_i (D / (2j + 1)) added by addmul_1 (exact numerators); a new group rescales
// T to floor(T / D) D' (div1, mul_1). H_b < 4 / 3 (u < 2^-2) keeps T < 2^63 B^W. ws: (m + 3) (W + 3) limbs. Alt: sum_j
// (-1)^j u^j / (2j + 1) (atan(t) / t; m even): H'_i = (-1)^i H_i = P_i / (2j + 1) - H'_(i+1) stays positive, T negated
// before each term after the first (docs/proofs/fp-trig.md)
template <bool Alt = false, class Hmul>
inline void series_odd(const limb *u, int64_t W, int R, int N, int m, limb *y, limb *ws, Hmul &&hmul) noexcept {
    const int64_t S = W + 3;
    limb *P = ws, *T = P + int64_t(m + 1) * S, *prod = T + S;
    std::memcpy(P + S, u, size_t(W) * 8);
    auto zl = [&](int i) { const int64_t z = (int64_t(i) * R) >> 6; return z < W - 1 ? z : W - 1; };
    for (int i = 2; i <= m; ++i) {
        const int a = i % 2 == 0 ? i / 2 : i - 1, b = i - a;
        const int64_t za = zl(a), zb = zl(b), n1 = W - za - zb;
        limb *Pi = P + i * S;
        if (n1 >= 1) hmul(Pi, P + a * S + zb, P + b * S + za, n1);
        for (int64_t k = n1 > 0 ? n1 : 0; k < W; ++k) Pi[k] = 0;
    }
    const int64_t zm = zl(m);
    const int nb = (N + 1 + m - 1) / m;
    int64_t lo_prev = W;
    bool any = false;
    limb D = 1;
    int glo = N + 1;   // the current group: the j from glo up
    for (int b = nb - 1; b >= 0; --b) {
        const int64_t drop = (int64_t(b) * m * R) / 64, Wb = W - drop > 1 ? W - drop : 1, lo = W - Wb;
        for (int64_t i = lo; i < lo_prev; ++i) T[i] = 0;
        if (any) {   // T = P_m T (series_rect's boundary product)
            const int64_t z = zm < Wb - 1 ? zm : Wb - 1, n1 = Wb - z;
            const limb *Pm = P + m * S + lo;
            const limb t0 = T[W], t1 = T[W + 1];
            hmul(prod + lo, Pm, T + lo + z, n1);
            std::memcpy(T + lo, prod + lo, size_t(n1) * 8);
            for (int64_t k = lo + n1; k < W + 2; ++k) T[k] = 0;
            u128 acc = 0;
            if (t0) acc += core::addmul_1(T + lo, Pm, size_t(n1), t0);
            if (t1) {
                if (n1 > 1) acc += core::addmul_1(T + lo + 1, Pm, size_t(n1 - 1), t1);
                acc += u128(Pm[n1 - 1]) * t1;
            }
            for (int64_t k = lo + n1; acc && k < W + 2; ++k) {
                const u128 sm = u128(T[k]) + limb(acc);
                T[k] = limb(sm);
                acc = (acc >> 64) + (sm >> 64);
            }
        }
        for (int i = m - 1; i >= 0; --i) {
            const int j = b * m + i;
            if (j > N) continue;
            if (j < glo) {   // a new group from j down
                limb Dn = limb(2 * j + 1);
                int l = j - 1;
                while (l >= 0 && !((u128(Dn) * limb(2 * l + 1)) >> 62)) Dn *= limb(2 * l + 1), --l;
                glo = l + 1;
                if (any) {
                    div1(T + lo, T + lo, Wb + 2, D);
                    (void)core::mul_1(T + lo, T + lo, size_t(Wb + 2), Dn);
                }
                D = Dn;
            }
            const limb a = D / limb(2 * j + 1);
            if (!any) {   // the first term: T = P_i a
                for (int64_t l = lo; l < W + 2; ++l) T[l] = 0;
                if (i) T[W] = core::mul_1(T + lo, P + i * S + lo, size_t(Wb), a);
                else T[W] = a;
                any = true;
                continue;
            }
            if constexpr (Alt) negate_window(T + lo, Wb + 2);
            int64_t at = W;   // the carry's limb
            u128 acc = a;
            if (i) {   // P_i a on the window's low Wb - z(i) limbs (the rest zero)
                const int64_t z = zl(i) < Wb - 1 ? zl(i) : Wb - 1;
                at = W - z;
                acc = core::addmul_1(T + lo, P + i * S + lo, size_t(Wb - z), a);
            }
            for (int64_t k = at; acc && k < W + 2; ++k) {
                const u128 sm = u128(T[k]) + limb(acc);
                T[k] = limb(sm);
                acc = (acc >> 64) + (sm >> 64);
            }
        }
        lo_prev = lo;
    }
    div1(T, T, W + 2, D);
    std::memcpy(y, T, size_t(W + 1) * 8);
}

// floor(|x| B^WF) into T (WF + 1 limbs: one integer limb; |x| < B)
[[gnu::always_inline]] inline void scaled(limb *T, const fpn::fx &x, int64_t WF) noexcept {
    const int64_t n = fpn::len(x.ns);
    for (int64_t i = 0; i <= WF; ++i) T[i] = 0;
    for (int64_t i = 0; i < n; ++i) {   // x's limb i at position x.e - n + i, T's limb j at position j - WF
        const int64_t j = x.e - n + i + WF;
        if (j >= 0 && j <= WF) T[j] = x.d[i];
    }
}

// The reduction mod log 2 (docs/proofs/fp-exp.md section 1): T = floor(|x| B^WF) (WF + 1 limbs, one integer limb, T < 2^63
// LN), LN = floor(log 2 B^WF) (WF limbs, log 2's top limb 0xb17217f7d1cf79ab: the ln2 table's or plog's prefix): q1 =
// floor(T / LN) by the estimate from the top two limbs, then up; t (WF limbs) = T - q1 LN, or LN minus it for x < 0
// (q = -q1 - 1, t in (0, LN]); returns q. T is consumed.
[[gnu::always_inline]] inline int64_t reduce_log2(limb *T, limb *t, const limb *LN, int64_t WF, bool neg) noexcept {
    // q1 = floor(T / LN2), T < 2^63 LN2 (one limb): the estimate from the top two limbs, then up
    limb q1 = 0;
    {
        // floor((T[WF] B + T[WF-1]) / (LN's top limb + 1)): LN's top limb is log 2's first, 0xb17217f7d1cf79ab
        constexpr limb d = 0xb17217f7d1cf79acull, v = 0x71547652b82fe177ull;   // v = floor((B^2 - 1) / d) - B
        static_assert(~u128(0) - ((u128(1) << 64) + v) * d < u128(d));
        limb r_unused;
        q1 = T[WF] < d ? core::divword::div_2by1(r_unused, T[WF], T[WF - 1], d, v) : ~limb(0);
        const limb hi = core::submul_1(T, LN, size_t(WF), q1);
        T[WF] -= hi;
        for (;;) {   // while T >= LN2
            bool ge = T[WF] != 0;
            if (!ge) {
                int64_t j = WF - 1;
                while (j >= 0 && T[j] == LN[j]) --j;
                ge = j < 0 || T[j] > LN[j];
            }
            if (!ge) break;
            T[WF] -= core::sub_n(T, T, LN, size_t(WF));
            ++q1;
        }
    }
    // x < 0 folds: q = -q1 - 1, t = LN2 - rem in (0, LN2] (rem = 0 included: exp(x) just below 2^-q1)
    int64_t q;
    if (!neg) {
        q = int64_t(q1);
        std::memcpy(t, T, size_t(WF) * 8);
    } else {
        q = -int64_t(q1) - 1;
        core::sub_n(t, LN, T, size_t(WF));
    }
    return q;
}

// The output (section 1): y (W + 1 limbs: exp(t) B^W, the units limb on top) clamped into [B^W, 2 B^W - 1], then Z =
// floor(y 2^(s - 64 W)) on grid L2 into z (at most k limbs; above them B^k - 1: q one high at a multiple of log 2)
[[gnu::always_inline]] inline fpn::fxr exp_cut(limb *z, limb *y, int64_t W, int64_t s, int64_t L2, int64_t k) noexcept {
    // clamp y into [B^W, 2 B^W - 1] (exp(t) in [1, 2))
    if (y[W] >= 2) {
        for (int64_t i = 0; i < W; ++i) y[i] = ~limb(0);
        y[W] = 1;
    } else if (y[W] == 0) {
        for (int64_t i = 0; i < W; ++i) y[i] = 0;
        y[W] = 1;
    }
    // Z = floor(y 2^(s - 64 W)): s + 1 bits; above k limbs (q one high at a multiple of log 2 within the truncations:
    // Z = 2^s = B^k while Z_true < B^k) Z = B^k - 1
    const int64_t sh = 64 * W - s, nz = (s + 1 + 63) / 64, ql = sh >> 6;
    if (nz <= 0) return fpn::fxr{0, 0};   // s = -1: Z < 1
    if (nz > k) {
        for (int64_t i = 0; i < k; ++i) z[i] = ~limb(0);
        return fpn::fxr{L2 + k, uint64_t(k)};
    }
    const unsigned bsh = unsigned(sh & 63);
    for (int64_t i = 0; i < nz; ++i) {
        const int64_t a = i + ql;
        const limb lo = a <= W ? y[a] : 0, hi = a + 1 <= W ? y[a + 1] : 0;
        z[i] = bsh ? (lo >> bsh) | (hi << (64 - bsh)) : lo;
    }
    return fpn::fxr{L2 + nz, uint64_t(nz)};
}

// The tiny arguments' cubic, the one S-tier copy (expm1 Sq = 1, log1p Sq = -1; sin, tan, atan, asin and atan2's small
// angle Sq = 0; docs/proofs/fp-exp.md 5, fp-log.md 7, fp-trig.md 1, 9): z = x + Sq x^2 / 2 + (plus ? x^3 : -x^3) / d3
// for |x| < 1 with x.e - L2 <= k (the result's need), on grid G = L2 - 1 by the S kernels (sqr; mul by 1/2; mul; x^3
// extended down to grid G and divided by d3, floored; the adds at 64 G + 1), then cut to L2 (the magnitude floored), at
// most k limbs. The products take x, or its top k + 4 limbs when it is longer (their windows read at most the top k + 1:
// the same bits), the sums all of x; so the frame, (Sq ? 6 : 4) buffers of 2 k + 8 limbs (every product's and sum's need
// within 2 (x.e - L2) + 3), is k's whatever x's length. Always inline (its alloca kept clang from inlining it: expm1 and
// log1p at k = 1 took 1.4-2 ns more per call); trig.cpp's tiny3 is the trig entries' one copy. (bench/runs/2026-11-11_tiny)
namespace {   // (internal linkage: each kernel inlines it as its own)
template <int Sq>
[[gnu::always_inline]] inline fpn::fxr tiny_cubic(limb *z, const fpn::fx &x, int64_t L2, int64_t k, limb d3, bool plus) noexcept {
    SBN4_CHECKED_INVARIANT(x.e <= 0 && x.e - L2 <= k, "fp tiny_cubic: |x| < 1 within the result's need");
    const int64_t G = L2 - 1, lg = 64 * G + 2, nx = fpn::len(x.ns), cap = 2 * k + 8;
    fpn::fx xc;   // (x itself unless cut: an operand stored just before the products cost 1-2 ns per call at k <= 16)
    const fpn::fx *xt = &x;
    if (nx > k + 4) {
        xc = fpn::fx{x.d + (nx - (k + 4)), x.e, uint64_t(k + 4) | (x.ns & fpn::sign_bit)};
        xt = &xc;
    }
    limb *buf = static_cast<limb *>(__builtin_alloca(size_t((Sq ? 6 : 4) * cap) * 8));
    limb *b2 = buf, *b3 = b2 + cap, *b3s = b3 + cap, *s1 = b3s + cap, *s2 = s1 + cap, *b2h = s2 + cap;
    fpn::fxr r = sbn4_fp_sqr(b2, xt, lg);
    const fpn::fx X2{b2, r.e, r.ns};
    fpn::fx X2h{b2h, 0, 0}, X3s{b3s, 0, 0};
    if (fpn::len(X2.ns)) {
        if constexpr (Sq != 0) {   // +- x^2 / 2 (an exact dyadic factor)
            static constexpr limb half = limb(1) << 63;
            const fpn::fx h{&half, 0, 1};
            r = sbn4_fp_mul(b2h, &X2, &h, lg);
            X2h = fpn::fx{b2h, r.e, Sq > 0 ? r.ns : r.ns | fpn::sign_bit};
        }
        r = sbn4_fp_mul(b3, &X2, xt, lg);
        const fpn::fx X3{b3, r.e, r.ns};
        if (const int64_t n3 = fpn::len(X3.ns)) {   // +- x^3 / d3: X3 extended down to grid G, divided (floor)
            const int64_t g3 = X3.e - n3, pad = g3 > G ? g3 - G : 0, n3g = n3 + pad;
            for (int64_t i = 0; i < pad; ++i) b3s[i] = 0;
            std::memcpy(b3s + pad, X3.d, size_t(n3) * 8);
            div1(b3s, b3s, n3g, d3);
            int64_t n6 = n3g, e3 = X3.e;
            while (n6 && !b3s[n6 - 1]) --n6, --e3;
            if (n6) X3s = fpn::fx{b3s, e3, uint64_t(n6) | ((plus ? X3.ns : X3.ns ^ fpn::sign_bit) & fpn::sign_bit)};
        }
    }
    fpn::fxr s = {x.e, x.ns};
    const limb *sd = x.d;
    if constexpr (Sq != 0) {
        if (fpn::len(X2h.ns)) {
            s = sbn4_fp_add(s1, &x, &X2h, lg - 1);
            sd = s1;
        }
    }
    if (fpn::len(X3s.ns) && fpn::len(s.ns)) {
        const fpn::fx S1{sd, s.e, s.ns};
        limb *so = sd == x.d ? s1 : s2;
        s = sbn4_fp_add(so, &S1, &X3s, lg - 1);
        sd = so;
    }
    // cut to grid L2 (the magnitude floored), at most k limbs
    const int64_t ns = fpn::len(s.ns), gs = s.e - ns;
    int64_t n = s.e - L2;
    if (ns == 0 || n <= 0) return fpn::fxr{0, 0};
    if (n > k) n = k;   // (never: the sum is below B^top, top - L2 = k)
    for (int64_t i = 0; i < n; ++i) {
        const int64_t at = L2 + i - gs;
        z[i] = at >= 0 && at < ns ? sd[at] : 0;
    }
    while (n && !z[n - 1]) --n;
    return n ? fpn::fxr{L2 + n, uint64_t(n) | (s.ns & fpn::sign_bit)} : fpn::fxr{0, 0};
}
}  // namespace

}  // namespace sbn4::core::fp::xp
