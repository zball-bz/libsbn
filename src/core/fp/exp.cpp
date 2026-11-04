// SPDX-License-Identifier: LGPL-3.0-or-later
// fp kernels exp and expm1 (contract: src/core/fp/kernel.hpp; docs/proofs/fp-exp.md; docs/design/functions.md 4.2, 7
// step 3): z = exp(x), resp. exp(x) - 1, within 2^leps, at k = exp_need (expm1_need) result limbs on grid L2 =
// floor((leps - 2) / 64), the top one possibly zero (then stripped). Fixed point on the core products, the read-only
// tables of core/fp/gen/elem_tables.hpp, the machine stack only, never fails.
//
// exp (proof sections 1-4). x = q log 2 + t, q = floor(x / log 2) and t in [0, log 2) exactly from the integer quotient
// of |x| B^WF by floor(log 2 B^WF) (x < 0 folded: q = -q1 - 1, t = log 2 - rem); exp(x) = 2^q exp(t), the result Z =
// exp(x) / B^L2 = exp(t) 2^s, s = q - 64 L2, of s + 1 bits; exp(t) at W = ceil((s + 12) / 64) fraction limbs:
//   W <= 12 (the fixed kernels, section 4): two table levels t = a / 2^8 + b / 2^16 + u (exp8, exp16: (exp(.) - 1)
//     B^n), the greedy bitwise reduction of u by L_i = floor(log(1 + 2^-i) B^W), i = 16 .. R (branch-free), the series
//     1 + u + u^2 H_2 by a tapered Horner from floor(B^n / j!), the factors (1 + 2^-i) by shift-adds, the levels back;
//   W <= 72 (the bitwise table's limbs, sections 2, 3): the same with the table levels to W = 24, the greedy from 16
//     (from 1 above 24), the Taylor series in rectangular splitting (integer coefficients, a pending denominator: one
//     one-limb division where it would leave a limb, block b on the top W - floor(b m R / 64) limbs);
//   above (section 6): u = t / 2^h at W + 1 limbs, the series, h squarings of 1 + f (f' = 2 f + f^2).
// Within E = 4 |S| + 36 units of B^-W (|S| <= R + 2 bitwise factors), so Z = floor(y 2^(s - 64 W)) within 1.07 units.
//
// expm1 (section 5): exp(x) - 1 on the same grid (the subtraction exact: the absolute error is exp's); x tiny (|x| <
// 2^-z, 4 z >= -64 L2 + 8): x + x^2 / 2 + x^3 / 6 on grid L2 - 1 directly (exp's leading 1 not carried).
#include "core/fp/kernel.hpp"
#include "core/fp/gen/elem_tables.hpp"
#include "core/div_word.hpp"
#include "core/word.hpp"
#include "core/x86_64/gen/mulhigh_l0.hpp"
#include <array>
#include <bit>
#include <cstring>
#include <utility>

namespace {

namespace fp = sbn4::fp;
namespace core = sbn4::core;
namespace tab = sbn4::core::fp::gen;
using fp::fx;
using fp::fxr;
using fp::limb;
using u128 = unsigned __int128;

constexpr int RMAX = tab::log1p2_count;

// floor(a / d) into r (n limbs, r may equal a); the remainder returned
inline limb div1(limb *r, const limb *a, int64_t n, limb d) noexcept {
    namespace dw = core::divword;
    const int sh = __builtin_clzll(d);
    const limb dn = d << sh, v = dw::reciprocal_2by1(dn);
    limb rem = sh ? a[n - 1] >> (64 - sh) : 0;
    for (int64_t i = n - 1; i >= 0; --i) {
        const limb u0 = (a[i] << sh) | (sh && i ? a[i - 1] >> (64 - sh) : 0);
        r[i] = dw::div_2by1(rem, rem, u0, dn, v);
    }
    return rem >> sh;
}

// y (n limbs) += floor(y / 2^s), s >= 1; tmp: n limbs
inline void shift_add(limb *y, int64_t n, int64_t s, limb *tmp) noexcept {
    const int64_t q = s >> 6, m = n - q;
    const unsigned b = unsigned(s & 63);
    if (m <= 0) return;
    if (b) {
        for (int64_t i = 0; i < m - 1; ++i) tmp[i] = (y[i + q] >> b) | (y[i + q + 1] << (64 - b));
        tmp[m - 1] = y[n - 1] >> b;
    } else {
        for (int64_t i = 0; i < m; ++i) tmp[i] = y[i + q];
    }
    const limb c = core::add_n(y, y, tmp, size_t(m));
    if (c && m < n) core::add_1(y + m, size_t(n - m), c);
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

// ---- the fixed sizes W <= FIXED_W (section 4): the same reduction and reconstruction unrolled, the series
// 1 + u + u^2 H_2, H_2 = sum_{j >= 2} u^(j-2) / j! by Horner from the table's floor(B^n / j!), step j on the top
// W - floor(j R / 64) limbs ----
constexpr int FIXED_W = 12;

// r = floor(a b / B^n) - (0 or 1) on n limbs (n <= 8: the inline L0 kernels; above: core::mulhigh)
template <int n>
inline void mhi(limb *r, const limb *a, const limb *b) noexcept {
    if constexpr (n <= 8) core::l0::mulhigh<n>(r, a, b);
    else core::mulhigh(r, a, b, size_t(n));
}
template <int n>
inline void shi(limb *r, const limb *a) noexcept {
    if constexpr (n <= 8) core::l0::sqrhigh<n>(r, a);
    else core::mulhigh(r, a, a, size_t(n));
}

// Horner from j = J down to 2 on H (W limbs, H_{J+1} on its top limbs, zeros below)
template <int W, int R, int J, int Jtop>
inline void horner(limb *H, const limb *u) noexcept {
    if constexpr (J >= 2) {
        constexpr int w = W - (J * R) / 64 > 0 ? W - (J * R) / 64 : 1;
        constexpr int wp = W - ((J + 1) * R) / 64 > 0 ? W - ((J + 1) * R) / 64 : 1;   // H_{J+1}'s width
        for (int i = W - w; i < W - wp; ++i) H[i] = 0;
        limb t[w];
        const limb *c = tab::inv_fact[J] + (tab::inv_fact_limbs - w);
        if constexpr (J == Jtop) {
            for (int i = 0; i < w; ++i) H[W - w + i] = c[i];
        } else {
            mhi<w>(t, u + (W - w), H + (W - w));
            limb cy = 0;
            for (int i = 0; i < w; ++i) {
                const u128 s = u128(t[i]) + c[i] + cy;
                H[W - w + i] = limb(s);
                cy = limb(s >> 64);
            }
        }
        horner<W, R, J - 1, Jtop>(H, u);
    }
}

// y (W + 1 limbs) += floor(y / 2^s), 1 <= s < 64
template <int W>
inline void fshift_add(limb *y, int s) noexcept {
    limb t[W + 1];
    for (int i = 0; i < W; ++i) t[i] = (y[i] >> s) | (y[i + 1] << (64 - s));
    t[W] = y[W] >> s;
    limb cy = 0;
    for (int i = 0; i <= W; ++i) {
        const u128 a = u128(y[i]) + t[i] + cy;
        y[i] = limb(a);
        cy = limb(a >> 64);
    }
}

// The fixed sizes' reduction bits (>= 16: the table levels take the first 16; measured, section 4.4)
constexpr int r_fixed(int W) noexcept {
#ifdef EXP_R_FIXED
    return W <= 4 ? 16 : EXP_R_FIXED;
#else
    return W <= 4 ? 16 : W <= 7 ? 24 : 32;
#endif
}

template <int W>
void exp_frac_fixed(const limb *tin, limb *y) noexcept {
    static_assert(W <= tab::tang_limbs);
    constexpr int R = r_fixed(W);
    constexpr int N = terms_c(W, R);
    static_assert(N + 1 < tab::inv_fact_count && W <= tab::inv_fact_limbs && R >= 16 && R <= 63);
    // the table levels (section 4.1): a, b the bits 2^-1 .. 2^-8, 2^-9 .. 2^-16 of t (t < log 2: a <= 177);
    // u = t - a / 2^8 - b / 2^16 in [0, 2^-16)
    const unsigned a = unsigned(tin[W - 1] >> 56), b = unsigned(tin[W - 1] >> 48) & 255;
    limb u[W];
    for (int i = 0; i < W; ++i) u[i] = tin[i];
    u[W - 1] &= (limb(1) << 48) - 1;
    // the greedy reduction from i = 16 (u < 2^-16 < 2 L_16), branch-free
    uint64_t used = 0;
    constexpr int off = tab::log1p2_limbs - W;
    for (int i = 16; i <= R; ++i) {
        const limb *L = tab::log1p2[i - 1] + off;
        limb d[W], bw = 0;
        for (int j = 0; j < W; ++j) {
            const u128 v = u128(u[j]) - L[j] - bw;
            d[j] = limb(v);
            bw = limb(v >> 64) & 1;
        }
        const limb keep = limb(0) - bw;
        for (int j = 0; j < W; ++j) u[j] = (u[j] & keep) | (d[j] & ~keep);
        used |= (bw ^ 1) << (i - 1);
    }
    int extra = 0;
    for (;;) {   // while u >= L_R (rare)
        const limb *L = tab::log1p2[R - 1] + off;
        limb d[W], bw = 0;
        for (int j = 0; j < W; ++j) {
            const u128 v = u128(u[j]) - L[j] - bw;
            d[j] = limb(v);
            bw = limb(v >> 64) & 1;
        }
        if (bw) break;
        for (int j = 0; j < W; ++j) u[j] = d[j];
        ++extra;
    }
    // exp(u) = 1 + u + u^2 H_2
    limb H[W];
    horner<W, R, N, N>(H, u);
    constexpr int w2 = W - (2 * R) / 64 > 0 ? W - (2 * R) / 64 : 1;
    for (int i = 0; i < W - w2; ++i) H[i] = 0;
    limb u2[W], p[W];
    shi<W>(u2, u);
    mhi<W>(p, u2, H);
    limb cy = 0;
    for (int i = 0; i < W; ++i) {
        const u128 sm = u128(p[i]) + u[i] + cy;
        y[i] = limb(sm);
        cy = limb(sm >> 64);
    }
    y[W] = 1 + cy;
    // the factors (1 + 2^-i)
    for (int e = 0; e < extra; ++e) fshift_add<W>(y, R);
    while (used) {   // largest i first
        const int bt = 63 - __builtin_clzll(used);
        used &= ~(uint64_t(1) << bt);
        fshift_add<W>(y, bt + 1);
    }
    // the table levels back: (1 + E8[a]) (1 + E16[b]) = 1 + f12, f12 = E1 + E2 + E1 E2 < 1 (a / 2^8 + b / 2^16 <= t <
    // log 2, every part floored), then (1 + f12) (1 + f) = 1 + f12 + f + f12 f (y = 1 + f, f < 2^-14)
    const limb *E1 = tab::exp8[a] + (tab::tang_limbs - W), *E2 = tab::exp16[b] + (tab::tang_limbs - W);
    limb f12[W], q[W];
    mhi<W>(q, E1, E2);
    limb c1 = 0;
    for (int i = 0; i < W; ++i) {
        const u128 sm = u128(E1[i]) + E2[i] + q[i] + c1;
        f12[i] = limb(sm);
        c1 = limb(sm >> 64);
    }
    mhi<W>(q, f12, y);   // f12 f (y's fraction limbs are f)
    limb c2 = 0;
    for (int i = 0; i < W; ++i) {
        const u128 sm = u128(f12[i]) + y[i] + q[i] + c2;
        y[i] = limb(sm);
        c2 = limb(sm >> 64);
    }
    y[W] = 1 + c1 + c2;   // (c1 = 0)
}

using frac_fn = void (*)(const limb *, limb *) noexcept;
template <int... Ws>
constexpr std::array<frac_fn, sizeof...(Ws)> fixed_table(std::integer_sequence<int, Ws...>) noexcept {
    return {&exp_frac_fixed<Ws + 1>...};
}
constexpr auto fixed_fns = fixed_table(std::make_integer_sequence<int, FIXED_W>{});

// The general path's parameters per W (compile time): R, the terms N, the block m (about sqrt(N / 1.5), Q_b < 2^64)
struct frac_params {
    int R, N, m;
};
constexpr frac_params params_c(int W) noexcept {
    // (W <= FIXED_W: the fixed kernels' r_fixed; measured 2026-11-04, bench/runs/2026-11-04_exp)
    int R = W <= 15 ? 32 : W <= 24 ? 48 : 64;
    if (R > 64 * W - 16) R = 64 * W - 16 > 8 ? 64 * W - 16 : 8;
    if (R > RMAX) R = RMAX;
    const int N = terms_c(W, R);
    int m = 1;
    while ((m + 1) * (m + 1) * 3 <= 2 * N && m < 32) ++m;   // floor(sqrt(N / 1.5)), at most 32
    if (m < 2) m = 2;
    if (m > N + 1) m = N + 1;
    return {R, N, m};
}
constexpr int PARAM_W = tab::log1p2_limbs;
struct param_table {
    frac_params p[PARAM_W + 1];
    constexpr param_table() noexcept : p{} {
        for (int W = 1; W <= PARAM_W; ++W) p[W] = params_c(W);
    }
};
constexpr param_table params{};

// The workspace of exp_frac at W fraction limbs (limbs)
constexpr int64_t frac_ws(int64_t W, int m) noexcept { return int64_t(m + 6) * (W + 3) + 8; }

// exp(u) into y (W + 1 limbs) for u (W limbs) < 2^-R, N terms, blocks of m (section 3): G_j = 1 + u G_(j+1) / (j + 1)
// down to G_0 = exp(u), the powers P_i = u^i (i <= m) at block boundaries: within block b, H_i = P_i + H_(i+1) / (bm +
// i + 1) from H_m = P_m K_(b+1), H_0 = K_b; the value kept as T / d with d < 2^64 (T += P_i d after d *= bm + i + 1;
// T divided by d only when d would leave a limb), T on the block's top W_b limbs and two integer limbs; ws: (m + 3)
// (W + 3) limbs
void series_rect(const limb *u, int64_t W, int R, int N, int m, limb *y, limb *ws) noexcept {
    const int64_t S = W + 3;   // a slot's stride
    limb *P = ws, *T = P + int64_t(m + 1) * S, *prod = T + S;
    std::memcpy(P + S, u, size_t(W) * 8);
    for (int i = 2; i <= m; ++i) {
        if (i % 2 == 0) core::mulhigh(P + i * S, P + (i / 2) * S, P + (i / 2) * S, size_t(W));
        else core::mulhigh(P + i * S, P + (i - 1) * S, P + S, size_t(W));
    }
    const int nb = (N + 1 + m - 1) / m;
    int64_t lo_prev = W;
    limb d = 0;   // 0: nothing summed yet
    for (int b = nb - 1; b >= 0; --b) {
        const int64_t drop = (int64_t(b) * m * R) / 64, Wb = W - drop > 1 ? W - drop : 1, lo = W - Wb;
        for (int64_t i = lo; i < lo_prev; ++i) T[i] = 0;
        if (d) {   // T = P_m T (its fraction by mulhigh, its integer limbs T[W], T[W+1] by addmul_1)
            const limb *Pm = P + m * S + lo;
            const limb t0 = T[W], t1 = T[W + 1];
            core::mulhigh(prod + lo, Pm, T + lo, size_t(Wb));
            std::memcpy(T + lo, prod + lo, size_t(Wb) * 8);
            u128 acc = 0;
            if (t0) acc += core::addmul_1(T + lo, Pm, size_t(Wb), t0);
            if (t1) {   // P_m t1 B: one limb up (its part below lo + 1 cut)
                if (Wb > 1) acc += core::addmul_1(T + lo + 1, Pm, size_t(Wb - 1), t1);
                acc += u128(Pm[Wb - 1]) * t1;
            }
            T[W] = limb(acc);
            T[W + 1] = limb(acc >> 64);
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
            const limb mult = limb(j + 1);
            if ((u128(d) * mult) >> 64) {
                div1(T + lo, T + lo, Wb + 2, d);
                d = 1;
            }
            d *= mult;
            u128 acc = u128(T[W]) + (u128(T[W + 1]) << 64);
            if (i) acc += core::addmul_1(T + lo, P + i * S + lo, size_t(Wb), d);
            else acc += d;
            T[W] = limb(acc);
            T[W + 1] = limb(acc >> 64);
        }
        lo_prev = lo;
    }
    div1(T, T, W + 2, d);
    std::memcpy(y, T, size_t(W + 1) * 8);
}

// y (W + 1 limbs: the units limb on top) = exp(t) for t (W limbs, a fraction in [0, log 2)), within 4 |S| + 36 units of
// B^-W (sections 2, 3, 4); ws: frac_ws(W, m) limbs. W <= FIXED_W: the fixed kernels. Above: the table levels (W <=
// tang_limbs) and the greedy reduction from i = 16, or the greedy from i = 1; the series in rectangular splitting with
// a pending denominator D (the accumulator A = acc D, divided only when D Q_b would leave a limb); the factors.
void exp_frac_notab(const limb *t, int64_t W, limb *y, limb *ws) noexcept;
void exp_frac(const limb *tin, int64_t W, limb *y, limb *ws) noexcept {
    if (W <= FIXED_W) return fixed_fns[size_t(W - 1)](tin, y);
    if (W > PARAM_W) return exp_frac_notab(tin, W, y, ws);
    const frac_params &pr = params.p[W];
    const int R = pr.R, N = pr.N, m = pr.m;
    const int64_t S = W + 3;   // a slot's stride
    limb *u = ws, *P = ws + S, *A = P + int64_t(m + 1) * S, *tmp = A + S, *prod = tmp + S, *sa = prod + S;
    std::memcpy(u, tin, size_t(W) * 8);
    const bool tang = W <= tab::tang_limbs;
    unsigned ta = 0, tb = 0;
    int i0 = 1;
    if (tang) {   // u = t - a / 2^8 - b / 2^16 < 2^-16 (section 4.1)
        ta = unsigned(u[W - 1] >> 56);
        tb = unsigned(u[W - 1] >> 48) & 255;
        u[W - 1] &= (limb(1) << 48) - 1;
        i0 = 16;
    }
    // the greedy reduction (section 2.2): after step i, u < L_i (< 2^-i, all limbs above W - 1 - floor((i - 1) / 64)
    // zero); then L_R subtracted while u >= L_R
    uint64_t used[2] = {0, 0};
    int extra = 0;
    const int64_t off = tab::log1p2_limbs - W;
    for (int i = i0; i <= R; ++i) {
        const limb *L = tab::log1p2[i - 1] + off;
        const int64_t top = W - 1 - (i - 1) / 64;
        int64_t j = top;
        while (j >= 0 && u[j] == L[j]) --j;
        if (j < 0 || u[j] > L[j]) {
            core::sub_n(u, u, L, size_t(top + 1));
            used[(i - 1) >> 6] |= uint64_t(1) << ((i - 1) & 63);
        }
    }
    {
        const limb *L = tab::log1p2[R - 1] + off;
        for (;;) {
            int64_t j = W - 1;
            while (j >= 0 && u[j] == L[j]) --j;
            if (!(j < 0 || u[j] > L[j])) break;
            core::sub_n(u, u, L, size_t(W));
            ++extra;
        }
    }
    series_rect(u, W, R, N, m, y, P);
    // the factors (1 + 2^-i) (section 2.3)
    for (int e = 0; e < extra; ++e) shift_add(y, W + 1, R, sa);
    for (int i = R; i >= i0; --i)
        if (used[(i - 1) >> 6] >> ((i - 1) & 63) & 1) shift_add(y, W + 1, i, sa);
    if (tang) {   // the table levels back (section 4.1): (1 + f12) (1 + f), f = y - 1 (f12 < 1: c1 = 0)
        const limb *E1 = tab::exp8[ta] + (tab::tang_limbs - W), *E2 = tab::exp16[tb] + (tab::tang_limbs - W);
        limb *f12 = tmp, *q = prod;
        core::mulhigh(q, E1, E2, size_t(W));
        limb c1 = 0;
        for (int64_t i = 0; i < W; ++i) {
            const u128 sm = u128(E1[i]) + E2[i] + q[i] + c1;
            f12[i] = limb(sm);
            c1 = limb(sm >> 64);
        }
        core::mulhigh(q, f12, y, size_t(W));
        limb c2 = 0;
        for (int64_t i = 0; i < W; ++i) {
            const u128 sm = u128(f12[i]) + y[i] + q[i] + c2;
            y[i] = limb(sm);
            c2 = limb(sm >> 64);
        }
        y[W] = 1 + c1 + c2;
    }
}

// ---- the table-free path (W above the bitwise table's limbs; section 6): u = t / 2^h at Wg = W + 1 limbs, exp(u) by
// the series, then h squarings of y = 1 + f, f' = 2 f + f^2 (exp(t) < 2: f < 1 throughout); the guard limb takes the
// squarings' growth 2^(h + 2) ----
struct notab_params {
    int h, N, m;
};
notab_params notab_for(int64_t W) noexcept {
    const int64_t Wg = W + 1;
    int h = 16;   // about cbrt(128 Wg), in [16, 48]
    while (h < 48 && int64_t(h + 1) * (h + 1) * (h + 1) <= 128 * Wg) ++h;
    int lf = 0, N = 1;
    for (;; ++N) {   // (N + 1) h + lg((N + 1)!) >= 64 Wg + 3 (u < 2^-h)
        lf += int(std::bit_width(unsigned(N + 1))) - 1;
        if (int64_t(N + 1) * h + lf >= 64 * Wg + 3) break;
    }
    int m = 1;
    while ((m + 1) * (m + 1) * 3 <= 2 * N && m < 16) ++m;   // (16: the powers' stack)
    if (m < 2) m = 2;
    return {h, N, m};
}
constexpr int64_t notab_ws(int64_t W) noexcept { return int64_t(16 + 3) * (W + 4) + 3 * (W + 4) + 16; }

void exp_frac_notab(const limb *t, int64_t W, limb *y, limb *ws) noexcept {
    const notab_params np = notab_for(W);
    const int64_t Wg = W + 1;
    limb *u = ws, *yg = u + (Wg + 3), *q = yg + (Wg + 3), *sw = q + (Wg + 3);
    // u = floor(t B / 2^h)
    u[0] = t[0] << (64 - np.h);
    for (int64_t i = 1; i < Wg; ++i) u[i] = (t[i - 1] >> np.h) | (i < W ? t[i] << (64 - np.h) : 0);
    series_rect(u, Wg, np.h, np.N, np.m, yg, sw);
    limb *f = yg;   // exp(u) = 1 + f (yg[Wg] = 1)
    for (int j = 0; j < np.h; ++j) {   // f = 2 f + f^2
        core::mulhigh(q, f, f, size_t(Wg));
        const limb top = f[Wg - 1] >> 63;
        for (int64_t i = Wg - 1; i > 0; --i) f[i] = (f[i] << 1) | (f[i - 1] >> 63);
        f[0] <<= 1;
        const limb c = core::add_n(f, f, q, size_t(Wg));
        if (top || c)   // f >= 1 (exp(t) < 2: only from the roundings at the end): 1 - B^-Wg
            for (int64_t i = 0; i < Wg; ++i) f[i] = ~limb(0);
    }
    for (int64_t i = 0; i < W; ++i) y[i] = f[i + 1];
    y[W] = 1;
}

// floor(|x| B^WF) into T (WF + 1 limbs: one integer limb; |x| < B)
void scaled(limb *T, const fx &x, int64_t WF) noexcept {
    const int64_t n = fp::len(x.ns);
    for (int64_t i = 0; i <= WF; ++i) T[i] = 0;
    for (int64_t i = 0; i < n; ++i) {   // x's limb i at position x.e - n + i, T's limb j at position j - WF
        const int64_t j = x.e - n + i + WF;
        if (j >= 0 && j <= WF) T[j] = x.d[i];
    }
}

// exp(x) at grid L2 into z (the caller's need k > 0); s_out: the result's s (section 1)
fxr exp_run(limb *z, const fx &x, int64_t L2, int64_t k) noexcept {
    const bool neg = x.ns & fp::sign_bit;
    const int64_t WF = k + 2;   // section 1.2: W <= k + 1
    limb small[2 * 18 + 4];
    limb *T = WF <= 18 ? small : static_cast<limb *>(__builtin_alloca(size_t(2 * WF + 4) * 8)), *t = T + WF + 2;
    scaled(T, x, WF);
    const limb *LN = tab::ln2 + (tab::ln2_limbs - WF);
    // q1 = floor(T / LN2), T < 2^63 LN2 (one limb): the estimate from the top two limbs, then up
    limb q1 = 0;
    {
        // floor((T[WF] B + T[WF-1]) / (LN's top limb + 1)): LN's top limb is log 2's first, 0xb17217f7d1cf79ab
        constexpr limb d = 0xb17217f7d1cf79acull, v = 0x71547652b82fe177ull;   // v = floor((B^2 - 1) / d) - B
        static_assert(tab::ln2[tab::ln2_limbs - 1] + 1 == d && ~u128(0) - ((u128(1) << 64) + v) * d < u128(d));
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
    const int64_t s = q - 64 * L2;
    if (s < -1) return fxr{0, 0};   // Z < 1/2
    const int64_t W = (s + 12 + 63) / 64;
    limb ysmall[FIXED_W + 2];
    limb *y = W <= FIXED_W ? ysmall : static_cast<limb *>(__builtin_alloca(size_t(W + 2) * 8));
    const int64_t wsl = W <= FIXED_W ? 0 : W <= PARAM_W ? frac_ws(W, params.p[W].m) : notab_ws(W);
    limb *ws = wsl ? static_cast<limb *>(__builtin_alloca(size_t(wsl) * 8)) : nullptr;
    exp_frac(t + (WF - W), W, y, ws);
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
    if (nz <= 0) return fxr{0, 0};   // s = -1: Z < 1
    if (nz > k) {
        for (int64_t i = 0; i < k; ++i) z[i] = ~limb(0);
        return fxr{L2 + k, uint64_t(k)};
    }
    const unsigned bsh = unsigned(sh & 63);
    for (int64_t i = 0; i < nz; ++i) {
        const int64_t a = i + ql;
        const limb lo = a <= W ? y[a] : 0, hi = a + 1 <= W ? y[a + 1] : 0;
        z[i] = bsh ? (lo >> bsh) | (hi << (64 - bsh)) : lo;
    }
    return fxr{L2 + nz, uint64_t(nz)};
}

}  // namespace

extern "C" fxr sbn4_fp_exp(limb *z, const fx *xp, int64_t leps) noexcept {
    const fx x = *xp;
    const int64_t k = fp::exp_need(x, leps);
    if (k <= 0) return fxr{0, 0};
    return exp_run(z, x, (leps - 2) >> 6, k);
}

extern "C" fxr sbn4_fp_expm1(limb *z, const fx *xp, int64_t leps) noexcept {
    const fx x = *xp;
    const int64_t k = fp::expm1_need(x, leps);
    if (k <= 0) return fxr{0, 0};
    const int64_t L2 = (leps - 2) >> 6;
    if (fp::expm1_tiny(x, leps)) {   // x + x^2 / 2 + x^3 / 6 on grid G = L2 - 1, then cut to L2 (section 5)
        const int64_t G = L2 - 1, lg = 64 * G + 2;
        static const limb half = limb(1) << 63;
        const fx h{&half, 0, 1};
        const int64_t nx = fp::len(x.ns), cap = 3 * (nx + k) + 16;
        limb *buf = static_cast<limb *>(__builtin_alloca(size_t(6 * cap) * 8));
        limb *b2 = buf, *b2h = b2 + cap, *b3 = b2h + cap, *b3s = b3 + cap, *s1 = b3s + cap, *s2 = s1 + cap;
        fxr r = sbn4_fp_sqr(b2, &x, lg);
        const fx X2{b2, r.e, r.ns};
        fx X2h{b2h, 0, 0}, X3s{b3s, 0, 0};
        if (fp::len(X2.ns)) {
            r = sbn4_fp_mul(b2h, &X2, &h, lg);
            X2h = fx{b2h, r.e, r.ns};
            r = sbn4_fp_mul(b3, &X2, &x, lg);
            const fx X3{b3, r.e, r.ns};
            if (const int64_t n3 = fp::len(X3.ns)) {   // x^3 / 6: X3 extended down to grid G, divided (floor)
                const int64_t g3 = X3.e - n3, pad = g3 > G ? g3 - G : 0, nt = n3 + pad;
                for (int64_t i = 0; i < pad; ++i) b3s[i] = 0;
                std::memcpy(b3s + pad, X3.d, size_t(n3) * 8);
                div1(b3s, b3s, nt, 6);
                int64_t n6 = nt, e3 = X3.e;
                while (n6 && !b3s[n6 - 1]) --n6, --e3;
                if (n6) X3s = fx{b3s, e3, uint64_t(n6) | (X3.ns & fp::sign_bit)};
            }
        }
        fxr s = {x.e, x.ns};
        const limb *sd = x.d;
        if (fp::len(X2h.ns)) {
            s = sbn4_fp_add(s1, &x, &X2h, lg - 1);
            sd = s1;
        }
        if (fp::len(X3s.ns) && fp::len(s.ns)) {
            const fx S1{sd, s.e, s.ns};
            s = sbn4_fp_add(s2, &S1, &X3s, lg - 1);
            sd = s2;
        }
        // cut to grid L2 (the magnitude floored), at most k limbs
        const int64_t ns = fp::len(s.ns), gs = s.e - ns;
        int64_t n = s.e - L2;
        if (ns == 0 || n <= 0) return fxr{0, 0};
        if (n > k) n = k;   // (never: |x + x^2/2 + x^3/6| < B^(expm1_top))
        for (int64_t i = 0; i < n; ++i) {
            const int64_t at = L2 + i - gs;
            z[i] = at >= 0 && at < ns ? sd[at] : 0;
        }
        while (n && !z[n - 1]) --n;
        return n ? fxr{L2 + n, uint64_t(n) | (s.ns & fp::sign_bit)} : fxr{0, 0};
    }
    // exp(x) on grid L2, then minus 1 (exact): exp's need may exceed expm1's by the leading limbs of the 1
    const int64_t ke = fp::exp_need(x, leps);
    limb *w = static_cast<limb *>(__builtin_alloca(size_t(ke + 2) * 8));
    const fxr r = ke > 0 ? exp_run(w, x, L2, ke) : fxr{0, 0};
    // value = w B^L2 (r.ns limbs) - 1: as an integer on grid L2: W1 = w - B^(-L2) (two's complement over nb limbs)
    const int64_t nw = fp::len(r.ns), p1 = -L2;   // 1 = B^(-L2) units
    if (p1 < 0) {   // the 1 below the grid: |1| < B^L2 (one unit at most): exp's value stands
        std::memcpy(z, w, size_t(nw) * 8);
        return fxr{r.e, uint64_t(nw)};
    }
    const int64_t nb = (nw > p1 + 1 ? nw : p1 + 1) + 1;
    limb *v = static_cast<limb *>(__builtin_alloca(size_t(nb) * 8));
    for (int64_t i = 0; i < nb; ++i) v[i] = i < nw ? w[i] : 0;
    core::sub_1(v + p1, size_t(nb - p1), 1);
    const bool negv = v[nb - 1] >> 63;
    if (negv) {   // magnitude
        limb c = 1;
        for (int64_t i = 0; i < nb; ++i) {
            const u128 d = u128(~v[i]) + c;
            v[i] = limb(d);
            c = limb(d >> 64);
        }
    }
    int64_t n = nb;
    while (n && !v[n - 1]) --n;
    if (!n) return fxr{0, 0};
    if (n > k) {   // |value| >= B^(k + L2) > |expm1(x)| (exp(x) - 1 = -1 exactly below the grid): B^k - 1 units
        for (int64_t i = 0; i < k; ++i) z[i] = ~limb(0);
        return fxr{L2 + k, uint64_t(k) | (negv ? fp::sign_bit : 0)};
    }
    std::memcpy(z, v, size_t(n) * 8);
    return fxr{L2 + n, uint64_t(n) | (negv ? fp::sign_bit : 0)};
}
