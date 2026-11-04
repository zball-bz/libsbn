// SPDX-License-Identifier: LGPL-3.0-or-later
// fp kernels exp and expm1 (contract: src/core/fp/kernel.hpp; docs/proofs/fp-exp.md; docs/design/functions.md 4.2, 7
// step 3): z = exp(x), resp. exp(x) - 1, within 2^leps, at k = exp_need (expm1_need) result limbs on grid L2 =
// floor((leps - 2) / 64), the top one possibly zero (then stripped). Fixed point on the core products, the read-only
// tables of core/fp/gen/elem_tables.hpp, the machine stack only, never fails.
//
// exp (proof sections 1-4). x = q log 2 + t, q = floor(x / log 2) and t in [0, log 2) exactly from the integer quotient
// of |x| B^WF by floor(log 2 B^WF) (x < 0 folded: q = -q1 - 1, t = log 2 - rem); exp(x) = 2^q exp(t), the result Z =
// exp(x) / B^L2 = exp(t) 2^s, s = q - 64 L2, of s + 1 bits; exp(t) at W = ceil((s + 12) / 64) fraction limbs:
//   W <= 11 (the fixed kernels, section 4): two table levels t = a / 2^8 + b / 2^16 + u (exp8, exp16: (exp(.) - 1)
//     B^n), the greedy bitwise reduction of u by L_i = floor(log(1 + 2^-i) B^W), i = 16 .. R (branch-free), the series
//     1 + u + u^2 H_2 by a tapered Horner from floor(B^n / j!), the factors (1 + 2^-i) by shift-adds, the levels back;
//   above (the bitwise table: 520 limbs, R <= 320; sections 2, 3): the same with the table levels to W = 24, the greedy
//     from 16 (from 1 above 24; windowed from 23 limbs) to R (per W, measured), the series in rectangular splitting
//     (integer coefficients, a pending denominator, short products), the factors by shift-adds to 78 limbs, above in
//     product form (P exactly, then one product).
// Within E = 4 |S| + 35 (product form 2 |S| + 44) units of B^-W, |S| <= R + 2: Z = floor(y 2^(s - 64 W)) within 1.17.
//
// expm1 (section 5): exp(x) - 1 on the same grid (the subtraction exact: the absolute error is exp's); x tiny (|x| <
// 2^-z, 4 z >= -64 L2 + 8): x + x^2 / 2 + x^3 / 6 on grid L2 - 1 directly (exp's leading 1 not carried).
#include "core/fp/exp_parts.hpp"
#include "core/fp/kernel.hpp"
#include "core/fp/gen/elem_tables.hpp"
#include "core/div_word.hpp"
#include "core/word.hpp"
#include "core/u52/u52.hpp"
#include "core/x86_64/gen/mulhigh_l0.hpp"
#include <array>
#include <bit>
#include <cstring>
#include <utility>

namespace {

namespace fp = sbn4::fp;
namespace core = sbn4::core;
namespace tab = sbn4::core::fp::gen;
namespace xp = sbn4::core::fp::xp;
using fp::fx;
using fp::fxr;
using fp::limb;
using u128 = unsigned __int128;
using xp::div1;
using xp::terms_c;
// the S tier's series: core::mulhigh (floor - 0 or 1), exp's ratios j + 1
inline void series_rect(const limb *u, int64_t W, int R, int N, int m, limb *y, limb *ws) noexcept {
    xp::series_rect(u, W, R, N, m, y, ws, [](limb *r, const limb *a, const limb *b, int64_t n) {
        core::mulhigh(r, a, b, size_t(n)); }, [](int j) { return limb(j + 1); });
}

extern "C" {
// src/core/fp/x86_64/shift_add.s: rp = up + (vp << cnt) (returns the top bits plus the carry); rp += the window of up
// shifted right by cnt (in place for rp <= up; returns the carry). n >= 1, 1 <= cnt <= 63.
uint64_t sbn4_fp_addlsh_n(uint64_t *rp, const uint64_t *up, const uint64_t *vp, long n, unsigned cnt) noexcept;
uint64_t sbn4_fp_addrsh_n(uint64_t *rp, const uint64_t *up, long n, unsigned cnt) noexcept;
}

constexpr int RMAX = tab::log1p2_count;

// The top W limbs of log1p2[i - 1] (i <= RMAX, W <= log1p2_limbs). (A copy of the first 128 entries' top 72 limbs side
// by side, 74 KB, measured no faster at 11..71 limbs with 4096 inputs in turn, 2026-11-04: the rows' 4160-byte stride is
// not the cost; the number of rows R is)
inline const limb *lrow(int i, int64_t W) noexcept { return tab::log1p2[i - 1] + (tab::log1p2_limbs - W); }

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

// ---- the fixed sizes W <= FIXED_W (section 4): the same reduction and reconstruction unrolled, the series
// 1 + u + u^2 H_2, H_2 = sum_{j >= 2} u^(j-2) / j! by Horner from the table's floor(B^n / j!), step j on the top
// W - floor(j R / 64) limbs ----
#ifndef EXP_FIXED_W
#define EXP_FIXED_W 11
#endif
constexpr int FIXED_W = EXP_FIXED_W;   // (12: the rectangular splitting of exp_frac_rm is 6 % faster, 11: 2.5 % slower;
                                       // 4096 arguments in turn, measured 2026-11-04)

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
    return W <= 7 ? 16 : 24;   // (fpbench calls, 4096 arguments; with 8 in turn 16 / 24 / 32 at 4 / 7 / 12)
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
    for (int i = 16; i <= R; ++i) {
        const limb *L = lrow(i, W);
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
        const limb *L = lrow(R, W);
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
    bool prod;   // the factors in product form (factors_prod), else by the shift-add chain
};
constexpr frac_params params_c(int W) noexcept {
    // (W <= FIXED_W: the fixed kernels' r_fixed.) Measured 2026-11-04 (bench/runs/2026-11-04_exp section 6) as fpbench
    // calls: a fresh argument per call from 4096 (the tables and the code share the caches with the data). R by bands,
    // m 5..6, the product form from 79 limbs: within 0.6 % of the per-W best on average, 4.6 % at worst. (With 8
    // arguments in turn, everything in L1, larger R and the product form from 39 limbs win by 4 % on average to 15 %
    // at 58 limbs: the two conditions disagree below about 72 limbs; bh's is the standard)
    int R = W <= 15 ? 24 : W <= 18 ? 32 : W <= 22 ? 40 : W <= 28 ? 48 : W <= 60 ? 64 : W <= 72 ? 96 : W <= 88 ? 112
          : W <= 136 ? 128 : W <= 168 ? 160 : W <= 248 ? 192 : W <= 376 ? 256 : W <= 392 ? 288 : 320;
    if (R > 64 * (W - 1)) R = 64 * (W - 1);
    if (R > RMAX) R = RMAX;
    const int N = terms_c(W, R);
    int m = W <= 18 ? 6 : W <= 34 ? 5 : 6;
    if (m > N + 1) m = N + 1;
    if (m < 2) m = 2;
    return {R, N, m, W >= 79};
}
constexpr int PARAM_W = tab::log1p2_limbs;
static_assert(sbn4::core::fp::exp_max_limbs + 2 <= PARAM_W, "exp: W <= k + 2 within the bitwise table");
struct param_table {
    frac_params p[PARAM_W + 1];
    constexpr param_table() noexcept : p{} {
        for (int W = 1; W <= PARAM_W; ++W) p[W] = params_c(W);
    }
};
constexpr param_table params{};
constexpr bool params_ok() noexcept {   // reduce_window: R <= 64 (W - 1); the series' error bound: m >= 4; Tang: R >= 16
    for (int W = FIXED_W + 1; W <= PARAM_W; ++W)
        if (params.p[W].R > 64 * (W - 1) || params.p[W].R > RMAX || params.p[W].m < 4 ||
            (W <= tab::tang_limbs && params.p[W].R < 16))
            return false;
    return true;
}
static_assert(params_ok());

// The workspace of exp_frac at W fraction limbs (limbs)


// The greedy reduction (section 2.2) of u (W limbs, u < 2 L_i0) by L_i = the top W limbs of log1p2[i - 1], i = i0 ..
// R: after step i, u < L_i (< 2^-i: all limbs above W - 1 - floor((i - 1) / 64) zero); then L_R subtracted while u >=
// L_R. The used i into the bit set used (zeroed by the caller); returns the extra subtractions of L_R.
constexpr int USED_WORDS = (tab::log1p2_count + 63) / 64;
int reduce_greedy(limb *u, int64_t W, int i0, int R, uint64_t *used) noexcept {
    for (int i = i0; i <= R; ++i) {
        const limb *L = lrow(i, W);
        const int64_t top = W - 1 - (i - 1) / 64;
        int64_t j = top;
        while (j >= 0 && u[j] == L[j]) --j;
        if (j < 0 || u[j] > L[j]) {
            core::sub_n(u, u, L, size_t(top + 1));
            used[(i - 1) >> 6] |= uint64_t(1) << ((i - 1) & 63);
        }
    }
    int extra = 0;
    const limb *L = lrow(R, W);
    for (;;) {
        int64_t j = W - 1;
        while (j >= 0 && u[j] == L[j]) --j;
        if (!(j < 0 || u[j] > L[j])) break;
        core::sub_n(u, u, L, size_t(W));
        ++extra;
    }
    return extra;
}

// u[0 .. n) -= the sum of rows[0 .. J)[0 .. n) (u >= the sum): the rows summed column by column in blocks of 8 limbs
// (32-bit halves in 64-bit lanes: vectorized, no carries, J < 2^32), each block's columns folded with the running carry
// and subtracted from u in the same pass
void sub_rows(limb *u, int64_t n, const limb *const *rows, int J) noexcept {
    if (J == 0) return;
    if (J == 1) {
        core::sub_n(u, u, rows[0], size_t(n));
        return;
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
            u[l + k] = __builtin_subcll(u[l + k], limb(x), br, &br);
        }
    }
    for (; l < n; ++l) {
        u128 x = carry;
        for (int j = 0; j < J; ++j) x += rows[j][l];
        carry = x >> 64;
        u[l] = __builtin_subcll(u[l], limb(x), br, &br);
    }
}

// The greedy reduction of reduce_greedy with the same decisions, the full-width work deferred (section 2.2): in window c
// (i = 64 c + 1 .. 64 c + 64, u's leading limb p = W - 1 - c) the decisions on v = u's top two limbs at p, p - 1, exact
// at the window's start, minus the top two limbs L' of every L_i taken since; with J such subtractions pending u / B^(p-1)
// lies in (v - J, v + 1), so v - L' >= J + 1 proves u >= L_i and v < L' proves u < L_i; between them (rare) the pending
// rows are applied and the step decided exactly. The pending rows go into u by sub_rows at the window's end. R <= 64 (W -
// 2) (p - 1 >= 0).
int reduce_window(limb *u, int64_t W, int i0, int R, uint64_t *used) noexcept {
    const limb *pend[64];
    for (int c = (i0 - 1) >> 6; 64 * c + 1 <= R; ++c) {
        const int64_t p = W - 1 - c;
        const int ia = i0 > 64 * c + 1 ? i0 : 64 * c + 1, ib = R < 64 * c + 64 ? R : 64 * c + 64;
        u128 v = (u128(u[p]) << 64) | u[p - 1];
        int J = 0;
        for (int i = ia; i <= ib; ++i) {
            const limb *L = lrow(i, W);
            const u128 Lt = (u128(L[p]) << 64) | L[p - 1];
            if (v < Lt) continue;
            if (v - Lt <= u128(J)) {   // undecided: exact
                sub_rows(u, p + 1, pend, J);
                J = 0;
                int64_t j = p;
                while (j >= 0 && u[j] == L[j]) --j;
                if (j < 0 || u[j] > L[j]) {
                    core::sub_n(u, u, L, size_t(p + 1));
                    used[(i - 1) >> 6] |= uint64_t(1) << ((i - 1) & 63);
                }
                v = (u128(u[p]) << 64) | u[p - 1];
                continue;
            }
            v -= Lt;
            pend[J++] = L;
            used[(i - 1) >> 6] |= uint64_t(1) << ((i - 1) & 63);
        }
        sub_rows(u, p + 1, pend, J);
    }
    int extra = 0;
    const limb *L = lrow(R, W);
    for (;;) {
        int64_t j = W - 1;
        while (j >= 0 && u[j] == L[j]) --j;
        if (!(j < 0 || u[j] > L[j])) break;
        core::sub_n(u, u, L, size_t(W));
        ++extra;
    }
    return extra;
}

// The factors back (section 2.3): y (W + 1 limbs) times (1 + 2^-R)^extra and (1 + 2^-i) for the used i, by shift-adds,
// the largest i first
void factors_back(limb *y, int64_t W, int i0, int R, const uint64_t *used, int extra) noexcept {
    for (int e = 0; e < extra; ++e) shift_add(y, W + 1, R);
    for (int i = R; i >= i0; --i)
        if (used[(i - 1) >> 6] >> ((i - 1) & 63) & 1) shift_add(y, W + 1, i);
}

// The factors back in product form (section 2.4; FLINT's _mp_real_exp_recon_prod): P = (1 + 2^-R)^extra prod_{used i}
// (1 + 2^-i) = M / 2^Bm exactly, the factors in ascending i (M <- M 2^i + M: M's length grows with the sum of the
// indices, not with W), every whole limb deeper than 2^-cap dropped (cap = 64 (W + 2) bits: each drop < 2^-cap relative);
// then y <- floor(y P) by one product: P's L limbs top-aligned (M' = P / 4 B^L) times y, the full product while L is
// short (exact floor), else the high half of y times M' padded to W + 1 limbs (within 8 units). ws: prod_ws(W) limbs.
constexpr int64_t prod_ws(int64_t W) noexcept { return 2 * (W + 12) + 2 * (W + 2) + (W + 12) + 8; }
// The workspace of exp_frac_rm at W fraction limbs (limbs): u, the series' P .. P + (m + 3) S, one slot (the levels);
// the product form reuses it from the bottom after the series
constexpr int64_t frac_ws(int64_t W, int m) noexcept {
    const int64_t a = int64_t(m + 5) * (W + 3), b = prod_ws(W);
    return (a > b ? a : b) + 8;
}
#ifndef EXP_PROD_FULL_MAX
#define EXP_PROD_FULL_MAX 0.5
#endif
void factors_prod(limb *y, int64_t W, int i0, int R, const uint64_t *used, int extra, limb *ws) noexcept {
    const int64_t cap = 64 * (W + 2), mcap = W + 12;
    limb *buf[2] = {ws, ws + mcap}, *r = ws + 2 * mcap, *Q = r + 2 * (W + 2);
    int cur = 0;
    limb *m = buf[0];
    int64_t mlen = 1, Bm = 0;
    m[0] = 1;
    auto apply = [&](int i) {
        limb *t = buf[cur ^ 1];   // t = M (2^i + 1) (t, m disjoint)
        const int64_t q = i >> 6;
        const unsigned b = unsigned(i & 63);
        const int64_t lo = q < mlen ? q : mlen;
        std::memcpy(t, m, size_t(lo) * 8);
        for (int64_t k = lo; k < q; ++k) t[k] = 0;
        int64_t tl = q + mlen + 1;
        if (mlen > q) {   // t[q .. mlen) = m[q .. mlen) + (m << b)[0 .. mlen - q), the rest of the shifted m above
            unsigned long long c;
            const int64_t j0 = mlen - q;
            if (b) {
                c = sbn4_fp_addlsh_n(t + q, m + q, m, long(j0), b);   // (+ m[j0 - 1] >> (64 - b))
                for (int64_t j = j0; j < mlen; ++j) {
                    const limb v = (m[j] << b) | (j > j0 ? m[j - 1] >> (64 - b) : 0);
                    t[q + j] = __builtin_addcll(v, j > j0 ? 0 : c, j > j0 ? c : 0, &c);
                }
                t[q + mlen] = (q ? m[mlen - 1] >> (64 - b) : 0) + c;
            } else {
                c = core::add_n(t + q, m + q, m, size_t(j0));
                for (int64_t j = j0; j < mlen; ++j) t[q + j] = __builtin_addcll(m[j], 0, c, &c);
                t[q + mlen] = c;
            }
        } else {   // no overlap: t[q .. q + mlen] = m << b
            if (b) {
                t[q] = m[0] << b;
                for (int64_t k = 1; k < mlen; ++k) t[q + k] = (m[k] << b) | (m[k - 1] >> (64 - b));
                t[q + mlen] = m[mlen - 1] >> (64 - b);
            } else {
                std::memcpy(t + q, m, size_t(mlen) * 8);
                t[q + mlen] = 0;
            }
        }
        while (tl > 1 && t[tl - 1] == 0) --tl;
        Bm += i;
        int64_t d = (Bm - cap) >> 6;
        if (d > 0) {
            t += d;
            tl -= d;
            Bm -= 64 * d;
        }
        m = t;
        mlen = tl;
        cur ^= 1;
    };
    for (int i = i0; i <= R; ++i)
        if (used[(i - 1) >> 6] >> ((i - 1) & 63) & 1) apply(i);
    for (int e = 0; e < extra; ++e) apply(R);
    // M' = M 2^sh with P / 4 = M' / B^L (P < 4: M < 2^(Bm + 2))
    const int64_t L = (Bm + 2 + 63) / 64;
    const unsigned sh = unsigned(64 * L - 2 - Bm);   // < 64
    limb *Mp = buf[cur ^ 1];   // (free: the other buffer)
    {
        limb prev = 0;
        for (int64_t k = 0; k < L; ++k) {
            const limb mk = k < mlen ? m[k] : 0;
            Mp[k] = sh ? (mk << sh) | (prev >> (64 - sh)) : mk;
            prev = mk;
        }
    }
    const int64_t n = W + 1;
    if (L <= int64_t(EXP_PROD_FULL_MAX * double(n))) {   // r = y M' (n + L limbs), y P = 4 r / B^L
        if (L <= 8) core::mul_basecase(r, y, size_t(n), Mp, size_t(L));
        else core::mul_u52(r, y, size_t(n), Mp, size_t(L));
        for (int64_t k = 0; k < n; ++k) y[k] = (r[L + k] << 2) | (r[L + k - 1] >> 62);
    } else {   // Q = M' B^(n - L) (top-aligned; L > n: its top n limbs), r = mulhigh(y, Q) ~ y P / 4
        if (L <= n) {
            for (int64_t k = 0; k < n - L; ++k) Q[k] = 0;
            std::memcpy(Q + (n - L), Mp, size_t(L) * 8);
        } else {
            std::memcpy(Q, Mp + (L - n), size_t(n) * 8);
        }
        core::mulhigh(r, y, Q, size_t(n));
        for (int64_t k = n - 1; k > 0; --k) y[k] = (r[k] << 2) | (r[k - 1] >> 62);
        y[0] = r[0] << 2;
    }
}

// y (W + 1 limbs: the units limb on top) = exp(t) for t (W limbs, a fraction in [0, log 2)), W > FIXED_W, at reduction
// depth R, N series terms, blocks of m, within 4 |S| + 36 units of B^-W (sections 2, 3, 4): the table levels (W <=
// tang_limbs) and the greedy reduction from i = 16, or the greedy from i = 1; the series in rectangular splitting with
// a pending denominator; the factors; ws: frac_ws(W, m) limbs
#ifndef EXP_WINDOW_W
#define EXP_WINDOW_W 23   // (below: the plain greedy, 0..4 % faster with the table levels' few steps; above: up to
                          // 10 % slower; 4096 arguments in turn, measured 2026-11-04)
#endif
void exp_frac_rm(const limb *tin, int64_t W, const frac_params &pr, limb *y, limb *ws) noexcept {
    const int R = pr.R, N = pr.N, m = pr.m;
    const int64_t S = W + 3;   // a slot's stride
    limb *u = ws, *P = ws + S, *tmp = P + int64_t(m + 2) * S, *prod = tmp + S;   // (series_rect: P .. P + (m + 3) S)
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
    uint64_t used[USED_WORDS] = {};
    const int extra = W >= EXP_WINDOW_W ? reduce_window(u, W, i0, R, used) : reduce_greedy(u, W, i0, R, used);
    series_rect(u, W, R, N, m, y, P);
    if (pr.prod) factors_prod(y, W, i0, R, used, extra, ws);
    else factors_back(y, W, i0, R, used, extra);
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

// exp(t) as above for any W <= PARAM_W: the fixed kernels (W <= FIXED_W), else exp_frac_rm at the measured parameters
void exp_frac(const limb *tin, int64_t W, limb *y, limb *ws) noexcept {
    if (W <= FIXED_W) return fixed_fns[size_t(W - 1)](tin, y);
    exp_frac_rm(tin, W, params.p[W], y, ws);
}

// exp(x) at grid L2 into z (the caller's need k > 0); s_out: the result's s (section 1)
fxr exp_run(limb *z, const fx &x, int64_t L2, int64_t k) noexcept {
    const bool neg = x.ns & fp::sign_bit;
    const int64_t WF = k + 2;   // section 1.2: W <= k + 1
    limb small[2 * 18 + 4];
    limb *T = WF <= 18 ? small : static_cast<limb *>(__builtin_alloca(size_t(2 * WF + 4) * 8)), *t = T + WF + 2;
    xp::scaled(T, x, WF);
    const int64_t q = xp::reduce_log2(T, t, tab::ln2 + (tab::ln2_limbs - WF), WF, neg);
    const int64_t s = q - 64 * L2;
    if (s < -1) return fxr{0, 0};   // Z < 1/2
    const int64_t W = (s + 12 + 63) / 64;
    limb ysmall[FIXED_W + 2];
    limb *y = W <= FIXED_W ? ysmall : static_cast<limb *>(__builtin_alloca(size_t(W + 2) * 8));
    const int64_t wsl = W <= FIXED_W ? 0 : frac_ws(W, params.p[W].m);
    limb *ws = wsl ? static_cast<limb *>(__builtin_alloca(size_t(wsl) * 8)) : nullptr;
    exp_frac(t + (WF - W), W, y, ws);
    return xp::exp_cut(z, y, W, s, L2, k);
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
