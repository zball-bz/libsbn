// SPDX-License-Identifier: LGPL-3.0-or-later
// fp kernels log and log1p (contract: src/core/fp/kernel.hpp; docs/proofs/fp-log.md; docs/design/functions.md 4.3, 7
// step 4): z = log(x), x > 0, resp. log(1 + x), x > -1, within 2^leps at k = log_need (log1p_need) <= log_max_limbs
// result limbs on grid L2 = floor((leps - 2) / 64). Fixed point on grid G = L2 - 1 (W = -G fraction limbs: one guard
// limb), the core products, the read-only tables of core/fp/gen/elem_tables.hpp (log(1 + 2^-i), log 2), the S division,
// the machine stack only, never fails.
//
// log (proof sections 1-4). y = 2^E X, X in [1, 2) (y in [1/2, 1) within 2^-o of 1, o >= 2: X = y (1 + 2^(1 - o)), E =
// 0, the factor's log subtracted). The dual of exp's bitwise reduction (BKM's L mode; FLINT's log1p_bitwise_rs): the
// greedy P <- P (1 + 2^-i) while P (1 + 2^-i) <= X, i = i0 .. R, decided on the top limbs (exact to far below 2^-R),
// then P by shift-adds in ascending i on its significant limbs (they grow with the sum of the indices), D = X - P, S = X
// + P and t = D / S (one division; |t| < 2^-R); log X = sum L_i + 2 atanh(t), atanh(t) / t in t^2 by rectangular
// splitting (xp::series_odd) at t's own precision; log y = E log 2 + log X. y within 2^-R of 1: no reduction, t = (y -
// 1) / (y + 1) from the exact difference, at the result's precision (W may exceed the table there: no row is read).
//
// log1p (section 6): x tiny (log1p_tiny): x - x^2 / 2 + x^3 / 3 on grid L2 - 1; else log(1 + x), 1 + x formed on W + 4
// limbs from its top (relative), x itself the exact difference for |x| < 1/2.
#include "core/fp/exp_parts.hpp"
#include "core/fp/kernel.hpp"
#include "core/fp/gen/elem_tables.hpp"
#include "core/word.hpp"
#include "core/u52/u52.hpp"
#include "core/x86_64/gen/mulhigh_l0.hpp"
#include <array>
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
using xp::shift_add;

constexpr int RMAX = tab::log1p2_count;
static_assert(sbn4::core::fp::log_max_limbs + 8 <= tab::log1p2_limbs && sbn4::core::fp::log_max_limbs + 8 <= tab::ln2_limbs);

// The top W limbs of log1p2[i - 1] = floor(log(1 + 2^-i) B^W) (i <= RMAX, W <= log1p2_limbs)
inline const limb *lrow(int i, int64_t W) noexcept { return tab::log1p2[i - 1] + (tab::log1p2_limbs - W); }

// The reduction depth R by W and the series' block size by its terms (measured 2026-11-05 on the general path with the
// four table levels, 4096 inputs in turn below 33 limbs: R 32 / 48 / 64 / 96 / 128 / 160 / 192 / 256 / 320 at k 13 ..
// 511, m 3 .. 8; bench/runs/2026-11-05_log README 2)
constexpr int depth_of(int64_t W) noexcept {
    return W <= 25 ? 32 : W <= 80 ? 64 : W <= 112 ? 96 : W <= 224 ? 128 : W <= 320 ? 192 : W <= 448 ? 256 : 320;
}
constexpr int block_of(int N) noexcept {
    const int m = N < 30 ? 4 : 6;
    return m > N + 1 ? N + 1 : m;
}
// The terms N of atanh(t) / t for u = t^2 < 2^-Ru at W fraction limbs: (N + 1) Ru >= 64 (W - 1) + 16, the tail u^(N+1)
// / (1 - u) below 2^-(64 (W - 1) + 15): within the guard limb (2 t times it: below 2^49 units of B^G, section 3)
constexpr int terms_of(int64_t W, int64_t Ru) noexcept {
    const int64_t N = (64 * (W - 1) + 16 + Ru - 1) / Ru - 1;
    return int(N < 0 ? 0 : N);
}
constexpr int64_t series_ws(int64_t W, int m) noexcept { return int64_t(m + 3) * (W + 3) + 8; }

// ---- the signed accumulator (two's complement, n limbs, units B^G) ----
inline void acc_add(limb *a, int64_t n, const limb *v, int64_t nv, bool neg) noexcept {   // a += (-1)^neg v
    if (!nv) return;
    const limb c = neg ? core::sub_n(a, a, v, size_t(nv)) : core::add_n(a, a, v, size_t(nv));
    if (c && nv < n) {
        if (neg) core::sub_1(a + nv, size_t(n - nv), 1);
        else core::add_1(a + nv, size_t(n - nv), 1);
    }
}

// z on grid L2 from y (n limbs, two's complement, units B^(L2 - 1)): the magnitude floored by dropping the guard limb,
// at most k limbs (above: B^k - 1, the value then within one unit of B^(e_top)), normalized
fxr cut(limb *z, limb *y, int64_t n, int64_t L2, int64_t k) noexcept {
    const bool neg = y[n - 1] >> 63;
    if (neg) {
        limb c = 1;
        for (int64_t i = 0; i < n; ++i) {
            const u128 d = u128(~y[i]) + c;
            y[i] = limb(d);
            c = limb(d >> 64);
        }
    }
    int64_t m = n - 1;
    const limb *v = y + 1;
    while (m && !v[m - 1]) --m;
    if (!m) return fxr{0, 0};
    const uint64_t sg = neg ? fp::sign_bit : 0;
    if (m > k) {
        for (int64_t i = 0; i < k; ++i) z[i] = ~limb(0);
        return fxr{L2 + k, uint64_t(k) | sg};
    }
    std::memcpy(z, v, size_t(m) * 8);
    return fxr{L2 + m, uint64_t(m) | sg};
}

// r = floor(a b / B^n) - (0 or 1): core::mulhigh, the inline L0 kernels to 8 limbs
inline void mh(limb *r, const limb *a, const limb *b, int64_t n) noexcept {
    switch (n) {
    case 1: core::l0::mulhigh<1>(r, a, b); return;
    case 2: core::l0::mulhigh<2>(r, a, b); return;
    case 3: core::l0::mulhigh<3>(r, a, b); return;
    case 4: core::l0::mulhigh<4>(r, a, b); return;
    case 5: core::l0::mulhigh<5>(r, a, b); return;
    case 6: core::l0::mulhigh<6>(r, a, b); return;
    case 7: core::l0::mulhigh<7>(r, a, b); return;
    case 8: core::l0::mulhigh<8>(r, a, b); return;
    default: core::mulhigh(r, a, b, size_t(n));
    }
}
// H (W + 1 limbs, the units limb on top) = sum_(j <= N) u^j / (2j + 1) by Horner from inv_odd's floor(B^w / (2j + 1))
// (W <= loglev_limbs, N < inv_odd_count), step j on the top w_j = W - floor(j Ru / 64) limbs (section 3.1); q: W limbs
void atanh_horner(const limb *u, int64_t W, int64_t Ru, int N, limb *H, limb *q) noexcept {
    auto wj = [&](int j) { const int64_t w = W - (int64_t(j) * Ru) / 64; return w < 1 ? int64_t(1) : w; };
    int64_t w = wj(N);
    const limb *cN = tab::inv_odd[N] + (tab::loglev_limbs - w);
    for (int64_t i = 0; i < w; ++i) H[W - w + i] = cN[i];
    limb cy = 0;
    for (int j = N - 1; j >= 0; --j) {
        const int64_t wn = wj(j);
        for (int64_t i = W - wn; i < W - w; ++i) H[i] = 0;
        mh(q, u + (W - wn), H + (W - wn), wn);
        cy = core::add_n(H + (W - wn), q, tab::inv_odd[j] + (tab::loglev_limbs - wn), size_t(wn));
        w = wn;
    }
    if (N == 0) for (int64_t i = 0; i < W - w; ++i) H[i] = 0;
    H[W] = cy;   // (j = 0: c_0 = B^w - 1, the sum carries into the units unless u H_1 is below a unit)
}

// A = 2 atanh(t) in units of B^G into a (n_t + 2 limbs, the magnitude; t's sign returned through neg), t on grid G (the
// division's output: n_t = e_t - G limbs, |t| < 1/2): H = atanh(t) / t at n_t fraction limbs (u = t^2 from the high
// product, shifted by t's leading zero limbs), A = 2 (t + floor(t H_frac / B^n_t)) (section 3)
int64_t atanh2(limb *a, const limb *t, int64_t nt, int64_t et) noexcept {
    if (!nt) return 0;
    const int64_t Wr = nt;
    const int lzb = int(-64 * et) + __builtin_clzll(t[nt - 1]);   // |t| < 2^-lzb
    const int64_t Ru = 2 * int64_t(lzb);
    limb *H = static_cast<limb *>(__builtin_alloca(size_t(Wr + 2) * 8));
    const int N = terms_of(Wr, Ru);
    const int64_t sh = -2 * et;   // u = hi >> sh limbs
    if (N == 0 || sh >= Wr) {
        for (int64_t i = 0; i < Wr; ++i) H[i] = 0;
        H[Wr] = 1;
    } else {
        limb *hi = static_cast<limb *>(__builtin_alloca(size_t(Wr + 1) * 8));
        limb *u = static_cast<limb *>(__builtin_alloca(size_t(Wr + 1) * 8));
        core::mulhigh(hi, t, t, size_t(Wr));
        for (int64_t i = 0; i < Wr; ++i) u[i] = i + sh < Wr ? hi[i + sh] : 0;
        if (Wr <= tab::loglev_limbs && N < tab::inv_odd_count) {
            atanh_horner(u, Wr, Ru, N, H, hi);   // (hi: free once u is formed)
        } else {
            const int m = block_of(N);
            limb *ws = static_cast<limb *>(__builtin_alloca(size_t(series_ws(Wr, m)) * 8));
            xp::series_odd(u, Wr, int(Ru > 0x7fffffff ? 0x7fffffff : Ru), N, m, H, ws,
                           [](limb *r, const limb *x, const limb *y, int64_t n) { core::mulhigh(r, x, y, size_t(n)); });
        }
    }
    // a = H_units t + floor(t H_frac / B^Wr) (H in [1, 4/3): the units limb 1), then doubled
    limb *q = static_cast<limb *>(__builtin_alloca(size_t(Wr + 1) * 8));
    core::mulhigh(q, t, H, size_t(Wr));
    limb c = 0;
    if (H[Wr]) c = core::add_n(a, t, q, size_t(Wr));
    else std::memcpy(a, q, size_t(Wr) * 8);
    a[Wr] = c;
    a[Wr + 1] = 0;
    for (int64_t i = Wr + 1; i > 0; --i) a[i] = (a[i] << 1) | (a[i - 1] >> 63);
    a[0] <<= 1;
    int64_t na = Wr + 2;
    while (na && !a[na - 1]) --na;
    return na;
}

// t = D / S on grid G into tb (room: e_t - G limbs), D, S as fx (D possibly zero: t = 0); returns t's fx
fx divide(limb *tb, const fx &D, const fx &S, int64_t G) noexcept {
    if (!fp::len(D.ns)) return fx{tb, 0, 0};
    const fxr r = sbn4_fp_div(tb, &D, &S, 64 * G + 8);
    return fx{tb, r.e, r.ns};
}

// The table levels (section 2.1), W <= loglev_limbs: for l = l0 .. L (<= LEVELS) the digit d = floor(2^(8l) D / P) in [0, 255] (a
// binary64 estimate from the top limbs, then two exact checks: D >= v = floor(P d / 2^(8l)) and D - v < floor(P /
// 2^(8l))), P += v, D -= v on W + 1 limbs (index W: the units); before level l D < P 2^-8(l-1), after it D < P 2^-8l
// (the next digit at most 255). The digits into dg[l - 1] (zero below l0). P = prod (1 + d_l 2^-8l) has at most
// lev_bits(L) = 4 L (L + 1) fraction bits: the callers pass its top lev_limbs(L) fraction limbs and the units (exact; D's
// limbs below them stay X's).
#ifndef LOG_LEVELS
#define LOG_LEVELS 6
#endif
constexpr int LEVELS = LOG_LEVELS;
static_assert(LEVELS >= 1 && LEVELS <= tab::loglev_count && LEVELS <= 7);
// P's fraction bits after L levels (prod (1 + d_l 2^-8l): sum 8 l = 4 L (L + 1)) and their limbs
constexpr int lev_bits(int L) noexcept { return 4 * L * (L + 1); }
constexpr int lev_limbs(int L) noexcept { return (lev_bits(L) + 63) / 64; }
struct recip8_table {   // 1 / (1 + a / 2^8) in binary64 (level 1's P), correctly rounded
    double r[256];
    constexpr recip8_table() noexcept : r{} {
        for (int a = 0; a < 256; ++a) r[a] = 256.0 / double(256 + a);
    }
};
constexpr recip8_table recip8{};
[[gnu::always_inline]] inline void levels(limb *P, limb *D, int64_t W, int l0, int L, uint8_t *dg) noexcept {
    for (int l = 1; l <= LEVELS; ++l) dg[l - 1] = 0;
    // rp ~ 1 / P: 1 from P = 1, recip8 after level 1, then rp (1 - e + e^2) ~ rp / (1 + e), e = d 2^-8l < 2^-8 (within
    // e^3 relative: the digits' estimates, which the exact checks correct)
    double rp = 1.0;
    for (int l = l0; l <= L; ++l) {
        const unsigned s = unsigned(8 * l);
        int d;
        if (l == 1) {   // P = 1: the top 8 bits of X - 1
            d = int(D[W - 1] >> 56);
        } else {
            const double Dd = double(D[W - 1]) * 0x1p-64 + (W >= 2 ? double(D[W - 2]) * 0x1p-128 : 0.0);
            const double e = Dd * rp * double(uint64_t(1) << s);
            d = e >= 255.0 ? 255 : int(e);
        }
        limb v[tab::loglev_limbs + 2], h[tab::loglev_limbs + 1], r[tab::loglev_limbs + 1];
        auto vof = [&](int dd) {   // v = floor(P dd / 2^s) (inline: W is small)
            limb t[tab::loglev_limbs + 2], c = 0;
            for (int64_t j = 0; j <= W; ++j) {
                const u128 pr = u128(P[j]) * limb(dd) + c;
                t[j] = limb(pr);
                c = limb(pr >> 64);
            }
            t[W + 1] = c;
            for (int64_t j = 0; j <= W; ++j) v[j] = (t[j] >> s) | (t[j + 1] << (64 - s));
        };
        auto ge = [&](const limb *a, const limb *b) {   // a >= b on W + 1 limbs
            for (int64_t j = W; j >= 0; --j)
                if (a[j] != b[j]) return a[j] > b[j];
            return true;
        };
        auto rem = [&]() {   // r = D - v
            unsigned long long bw = 0;
            for (int64_t j = 0; j <= W; ++j) r[j] = __builtin_subcll(D[j], v[j], bw, &bw);
        };
        vof(d);
        while (d > 0 && !ge(D, v)) vof(--d);
        for (int64_t j = 0; j <= W; ++j) h[j] = (P[j] >> s) | (j < W ? P[j + 1] << (64 - s) : 0);
        rem();
        while (d < 255 && ge(r, h)) vof(++d), rem();   // (D - v >= P >> s: one more)
        unsigned long long cp = 0;
        for (int64_t j = 0; j <= W; ++j) {
            D[j] = r[j];
            P[j] = __builtin_addcll(P[j], v[j], cp, &cp);
        }
        if (l == 1) {
            rp = recip8.r[d];
        } else {
            const double e = double(d) * (1.0 / double(uint64_t(1) << s));
            rp *= 1.0 - e + e * e;
        }
        dg[l - 1] = uint8_t(d);
    }
}

// The decisions (section 2.2) on the top N limbs of P and D = X - P (P0, D0; index N - 1: the units):
// step i takes v = P_s >> i when D_s >= v, branch-free (the outcomes are random): D_s - v's borrow masks the updates of
// D_s and P_s (P_s padded with zeros above for the shift); i = i0 .. R into used, then R again while it fits (at most
// 8: the truncations' creep); returns those extra steps
template <int N>
int decide(const limb *P0, const limb *D0, int i0, int R, uint64_t *used) noexcept {
    static_assert(N >= 2 && N <= 8);
    limb Ps[2 * N + 1] = {}, Ds[N];
    for (int j = 0; j < N; ++j) Ds[j] = D0[j], Ps[j] = P0[j];
    auto step = [&](int i) -> limb {   // all ones when taken
        const int q = i >> 6;
        const unsigned b = unsigned(i & 63);
        limb v[N], dd[N];
        for (int j = 0; j < N; ++j) v[j] = limb(((u128(Ps[j + q + 1]) << 64) | Ps[j + q]) >> b);
        unsigned long long bd = 0;
        for (int j = 0; j < N; ++j) dd[j] = __builtin_subcll(Ds[j], v[j], bd, &bd);
        const limb m = limb(bd) - 1;
        unsigned long long cp = 0;
        for (int j = 0; j < N; ++j) {
            Ds[j] = (dd[j] & m) | (Ds[j] & ~m);
            Ps[j] = __builtin_addcll(Ps[j], v[j] & m, cp, &cp);
        }
        return m;
    };
    for (int i = i0; i <= R; ++i) used[(i - 1) >> 6] |= (step(i) & 1) << ((i - 1) & 63);
    int extra = 0;
    while (extra < 8 && step(R)) ++extra;
    return extra;
}

// ---- the fixed sizes W <= FIXED_W (section 4): everything on fixed arrays, the decisions exact on the full P and D ----
#ifndef LOG_FIXED_W
#define LOG_FIXED_W 12
#endif
constexpr int FIXED_W = LOG_FIXED_W;
static_assert(FIXED_W <= tab::loglev_limbs);
// The table levels' count of the fixed sizes (measured 2026-11-05 with 4096 inputs in turn, bench/runs/2026-11-05_log
// README 2: 4 levels to W 8, 6 above, 10-25 % faster at 10..20 limbs; the general path takes all LEVELS) and their depth
constexpr int levels_fixed(int W) noexcept {
#ifdef LOG_LEVELS_FIXED
    return W > 0 ? LOG_LEVELS_FIXED : 0;
#else
    return W <= 8 ? (LEVELS < 4 ? LEVELS : 4) : LEVELS;
#endif
}
constexpr int r_fixed(int W) noexcept { return 8 * levels_fixed(W); }   // (the levels alone: no BKM step)

// r = floor(a b / B^n) - (0 or 1) on n limbs (n <= 8: the inline L0 kernels; above: core::mulhigh)
template <int n>
inline void mhi(limb *r, const limb *a, const limb *b) noexcept {
    if constexpr (n <= 8) core::l0::mulhigh<n>(r, a, b);
    else core::mulhigh(r, a, b, size_t(n));
}
// Horner for H = sum_(j <= N) u^j / (2j + 1) from j = J down (u < 2^-Ru, W fraction limbs; step j on the top
// max(1, W - floor(j Ru / 64)) limbs, H_(j+1) on its top limbs and zeros below), section 3.1
template <int W, int Ru, int N, int J>
inline void ohorner(limb *H, const limb *u, limb &units) noexcept {
    if constexpr (J >= 0) {
        constexpr int w = W - (J * Ru) / 64 > 0 ? W - (J * Ru) / 64 : 1;
        const limb *c = tab::inv_odd[J] + (tab::loglev_limbs - w);
        if constexpr (J == N) {
            for (int i = 0; i < w; ++i) H[W - w + i] = c[i];
            for (int i = 0; i < W - w; ++i) H[i] = 0;
        } else {
            limb q[w];
            mhi<w>(q, u + (W - w), H + (W - w));
            unsigned long long cy = 0;
            for (int i = 0; i < w; ++i) H[W - w + i] = __builtin_addcll(q[i], c[i], cy, &cy);
            if constexpr (J == 0) units = cy;
        }
        ohorner<W, Ru, N, J - 1>(H, u, units);
    }
}
// a (W + 2 limbs) = 2 atanh(t) in units of B^-W, t (W limbs) < 2^-(Ru / 2): u = t^2 < 2^-Ru, the terms (N + 1) Ru >=
// 64 (W - 1) + 16 (terms_of), H by ohorner, a = 2 (H_units t + floor(t H_frac / B^W)) (section 3.1)
template <int W, int Ru>
inline void atanh_fixed(const limb *t, limb *a) noexcept {
    constexpr int N = terms_of(W, Ru);
    static_assert(N < tab::inv_odd_count && W <= tab::loglev_limbs);
    limb u[W], H[W], q[W];
    mhi<W>(u, t, t);
    limb units = 1;
    if constexpr (N == 0) {
        for (int i = 0; i < W; ++i) H[i] = 0;
    } else {
        ohorner<W, Ru, N, N>(H, u, units);
    }
    mhi<W>(q, t, H);
    unsigned long long cy = 0;
    if (units) {
        for (int i = 0; i < W; ++i) a[i] = __builtin_addcll(t[i], q[i], cy, &cy);
    } else {
        for (int i = 0; i < W; ++i) a[i] = q[i];
    }
    a[W] = cy;
    a[W + 1] = 0;
    for (int i = W + 1; i > 0; --i) a[i] = (a[i] << 1) | (a[i - 1] >> 63);
    a[0] <<= 1;
}

// y_G (W + 2 limbs, two's complement, units B^-W) = E log 2 + log X - L_pre for X (W fraction limbs and the units limb)
// from step i0: the table levels (i0 <= 16), the steps i0 .. R and one more at R branch-free on P, D = X - P and the
// rows' sum A (each exact: P truncated by the shifts), then t = D / (X + P) and 2 atanh(t)
template <int W>
void log_fixed(const limb *X, int i0, int64_t E, int pre, limb *acc) noexcept {
    constexpr int R = r_fixed(W);
    limb P[W + 2] = {}, D[W + 1], A[W + 1] = {};
    P[W] = 1;
    for (int j = 0; j < W; ++j) D[j] = X[j];
    D[W] = 0;
    constexpr int L = levels_fixed(W);
    if (i0 <= 8 * L) {   // the levels (section 2.1)
        uint8_t dg[LEVELS];
        constexpr int w = W < lev_limbs(L) ? W : lev_limbs(L);   // (P after the levels: exact on these limbs)
        levels(P + (W - w), D + (W - w), w, (i0 - 1) / 8 + 1, L, dg);
        for (int l = 0; l < LEVELS; ++l) {
            const limb *Lv = tab::loglev[l][dg[l]] + (tab::loglev_limbs - W);
            unsigned long long c = 0;
            for (int j = 0; j < W; ++j) A[j] = __builtin_addcll(A[j], Lv[j], c, &c);
            A[W] += c;
        }
        i0 = 8 * L + 1;
    }
    auto step = [&](int i) {   // i <= 32 < 64: v = P >> i on the fraction limbs (P < 2.4: no units)
        const unsigned b = unsigned(i);
        limb v[W], dd[W];
        for (int j = 0; j < W; ++j) v[j] = limb(((u128(P[j + 1]) << 64) | P[j]) >> b);
        unsigned long long bd = 0;
        for (int j = 0; j < W; ++j) dd[j] = __builtin_subcll(D[j], v[j], bd, &bd);
        const limb m = limb(bd) - 1;
        const limb *L = lrow(i, W);
        unsigned long long cp = 0, ca = 0;
        for (int j = 0; j < W; ++j) {
            D[j] = (dd[j] & m) | (D[j] & ~m);
            P[j] = __builtin_addcll(P[j], v[j] & m, cp, &cp);
            A[j] = __builtin_addcll(A[j], L[j] & m, ca, &ca);
        }
        P[W] += cp;
        A[W] += ca;
    };
    for (int i = i0; i <= R; ++i) step(i);
    if (i0 <= R) step(R);   // (the truncations' creep: below 2^-R after one more; none after the levels alone)
    // t = D / S, S = X + P (one division on grid B^-W)
    limb S[W + 1];
    {
        unsigned long long c = 0;
        for (int j = 0; j <= W; ++j) S[j] = __builtin_addcll(X[j], P[j], c, &c);
    }
    int nd = W;
    while (nd && !D[nd - 1]) --nd;
    limb tb[W + 4];
    const fx Dx{D, nd - W, uint64_t(nd)}, Sx{S, 1, uint64_t(W + 1)};
    const fx t = divide(tb, Dx, Sx, -W);
    // y_G = A + 2 atanh(t) - L_pre +- |E| floor(log 2 B^(W + 1)) / B on NA = W + 2 limbs (two's complement), inline
    constexpr int NA = W + 2;
    limb a[W + 2] = {};
    if (const int64_t nt = fp::len(t.ns)) {   // t on grid B^-W, below 2^-(R + 1) (D >= 0: t >= 0)
        limb T[W];
        for (int j = 0; j < W; ++j) T[j] = j < nt ? t.d[j] : 0;
        atanh_fixed<W, 2 * R>(T, a);
    }
    {
        unsigned long long c = 0;
        for (int j = 0; j < NA; ++j) acc[j] = __builtin_addcll(a[j], j <= W ? A[j] : 0, c, &c);
    }
    if (pre) {
        const limb *Lp = lrow(pre, W);
        unsigned long long bw = 0;
        for (int j = 0; j < NA; ++j) acc[j] = __builtin_subcll(acc[j], j < W ? Lp[j] : 0, bw, &bw);
    }
    if (E) {
        const limb ae = limb(E < 0 ? -E : E), *ln = tab::ln2 + (tab::ln2_limbs - (W + 1));
        limb tmp[W + 2], c = 0;
        for (int j = 0; j <= W; ++j) {
            const u128 pr = u128(ln[j]) * ae + c;
            tmp[j] = limb(pr);
            c = limb(pr >> 64);
        }
        tmp[W + 1] = c;
        unsigned long long cc = 0;
        if (E < 0)
            for (int j = 0; j < NA; ++j) acc[j] = __builtin_subcll(acc[j], j <= W ? tmp[j + 1] : 0, cc, &cc);
        else
            for (int j = 0; j < NA; ++j) acc[j] = __builtin_addcll(acc[j], j <= W ? tmp[j + 1] : 0, cc, &cc);
    }
}
using fixed_fn = void (*)(const limb *, int, int64_t, int, limb *) noexcept;
template <size_t... I>
constexpr std::array<fixed_fn, sizeof...(I)> fixed_table(std::index_sequence<I...>) noexcept {
    return {&log_fixed<int(I) + 1>...};
}
constexpr auto fixed_fns = fixed_table(std::make_index_sequence<FIXED_W>{});

// log y on grid L2 into z (k limbs at most: the caller's need), y > 0 normalized; d1: y - 1 exactly when the caller
// has it (log1p's x for |x| < 1/2), else null
fxr log_run(limb *z, const fx &y, int64_t L2, int64_t k, const fx *d1) noexcept {
    const int64_t G = L2 - 1, W = -G;   // W >= 1: k >= 1 and every top is at most 1
    const int64_t n = fp::len(y.ns);
    const limb top = y.d[n - 1];
    const int lz = __builtin_clzll(top);
    const int64_t Eb = 64 * (y.e - 1) + (63 - lz);   // y = 2^Eb X, X in [1, 2)
    const int R = depth_of(W);
    auto at = [&](int64_t p) -> limb {   // y's limb at position B^p (zero outside)
        const int64_t i = p - (y.e - n);
        return i >= 0 && i < n ? y.d[i] : 0;
    };
    // the closeness c (|y - 1| < 2^-c) for y in [1/2, 2)
    int64_t c = 0;
    if (Eb == 0) {   // y = 1 + f: the leading zero bits of f
        int64_t i = n - 2;
        while (i >= 0 && !y.d[i]) --i;
        if (i < 0) return fxr{0, 0};   // y = 1
        c = 64 * (n - 2 - i) + __builtin_clzll(y.d[i]);
    } else if (Eb == -1) {   // y = 1 - g: the leading one bits of y
        int64_t i = n - 1;
        while (i >= 0 && y.d[i] == ~limb(0)) --i;
        c = 64 * (n - 1 - i) + (i >= 0 ? __builtin_clzll(~y.d[i]) : 0);
    }
    if ((Eb == 0 || Eb == -1) && c >= R) {
        // ---- y within 2^-R of 1 (section 5): t = d / (1 + y), d = y - 1, at the result's precision ----
        // d to B^-(W + 1) (its top limbs below the units are zero up to c / 64); S = 1 + y on its top limbs (relative
        // B^-(W_r + 2), W_r <= e_d - G)
        const int64_t q = c / 64;   // d's (resp. g's) zero limbs below the units
        fx D;
        limb *gb = nullptr;
        if (d1) {
            D = *d1;
        } else if (Eb == 0) {
            int64_t i = n - 2;
            while (!y.d[i]) --i;   // (exists: y != 1)
            const int64_t lo = n - 2 - W > 0 ? n - 2 - W : 0;   // keep positions >= B^-(W + 1)
            const int64_t nd = i - lo + 1;
            if (nd <= 0) return fxr{0, 0};   // |y - 1| < B^-(W + 1): below a unit
            D = fx{y.d + lo, nd + 1 - n + lo, uint64_t(nd)};
        } else {   // g = 1 - y on positions B^-(q + 1) .. B^-(W + 1): ~y + 1 (y truncated there: g at most B^-(W+1) high)
            const int64_t ng = W + 1 - q;
            if (ng <= 0) return fxr{0, 0};
            gb = static_cast<limb *>(__builtin_alloca(size_t(ng + 1) * 8));
            limb cy = 1;
            for (int64_t j = 0; j < ng; ++j) {   // position B^-(W + 1 - j)
                const u128 v = u128(~at(-(W + 1 - j))) + cy;
                gb[j] = limb(v);
                cy = limb(v >> 64);
            }
            gb[ng] = cy;
            int64_t m = ng + 1;
            while (m && !gb[m - 1]) --m;
            D = fx{gb, m - (W + 1), uint64_t(m) | fp::sign_bit};
        }
        const int64_t nD = fp::len(D.ns);
        if (!nD) return fxr{0, 0};
        const int64_t ws = (D.e - G) + 2 > 1 ? (D.e - G) + 2 : 1;   // S's fraction limbs
        limb *sb = static_cast<limb *>(__builtin_alloca(size_t(ws + 1) * 8));
        for (int64_t j = 0; j < ws; ++j) sb[j] = at(-(ws - j));
        sb[ws] = Eb == 0 ? 2 : 1;
        const fx S{sb, 1, uint64_t(ws + 1)};
        const int64_t room = (D.e - G) + 4 > 2 ? (D.e - G) + 4 : 2;
        limb *tb = static_cast<limb *>(__builtin_alloca(size_t(room) * 8));
        const fx t = divide(tb, D, S, G);
        const int64_t nt = fp::len(t.ns);
        if (!nt) return fxr{0, 0};
        limb *a = static_cast<limb *>(__builtin_alloca(size_t(nt + 3) * 8));
        const int64_t na = atanh2(a, t.d, nt, t.e);
        if (t.ns & fp::sign_bit) {   // two's complement for cut (one more limb for the sign)
            for (int64_t i = na; i < nt + 3; ++i) a[i] = 0;
            limb cc = 1;
            for (int64_t i = 0; i < nt + 3; ++i) {
                const u128 v = u128(~a[i]) + cc;
                a[i] = limb(v);
                cc = limb(v >> 64);
            }
            return cut(z, a, nt + 3, L2, k);
        }
        for (int64_t i = na; i < nt + 3; ++i) a[i] = 0;
        return cut(z, a, nt + 3, L2, k);
    }
    // ---- the reduction (sections 2, 4): X on F = W fraction limbs and the units limb ----
    SBN4_INVARIANT(W <= tab::log1p2_limbs, "fp log: W within the table");
    const int64_t F = W;
    limb Xsmall[FIXED_W + 2];
    limb *X = W <= FIXED_W ? Xsmall : static_cast<limb *>(__builtin_alloca(size_t(F + 2) * 8));
    int64_t E = Eb;
    int i0 = 1, pre = 0;
    if (Eb == -1 && c >= 2) {   // X = y (1 + 2^(1 - c)) in [1, 1 + 1.5 2^-c): from i0 = c, minus L_(c - 1)
        for (int64_t j = 0; j < F; ++j) X[j] = at(-(F - j));
        X[F] = 0;
        shift_add(X, F + 1, c - 1);
        E = 0;
        pre = int(c - 1);
        i0 = int(c);
    } else {   // X = y 2^-Eb: the bits under the leading one, left-aligned below the units limb
        const unsigned s = unsigned(lz + 1);   // shift y's limbs left by s bits (s = 64: by one limb)
        const int64_t base = y.e - 1;          // the top limb's position
        for (int64_t j = 0; j < F; ++j) {      // X's fraction limb j: bits [64 (j - F), 64 (j - F + 1)) of X
            const int64_t p = base + (j - F) + 1;   // y's limb at the same place before the shift
            const limb hi = at(p), lo = at(p - 1);
            X[j] = s == 64 ? lo : (hi << s) | (lo >> (64 - s));
        }
        X[F] = 1;
        int64_t j = F - 1;
        while (j >= 0 && !X[j]) --j;
        const int64_t cz = j < 0 ? 64 * F : 64 * (F - 1 - j) + __builtin_clzll(X[j]);
        i0 = int(cz + 1 < R + 1 ? cz + 1 : R + 1);
    }
    if (W <= FIXED_W) {
        limb acc[FIXED_W + 2];
        fixed_fns[size_t(W - 1)](X, i0, E, pre, acc);
        return cut(z, acc, W + 2, L2, k);
    }
    // P = 1, D = X - 1 on F + 1 limbs, then the table levels (section 2.1; W <= loglev_limbs)
    limb *P = static_cast<limb *>(__builtin_alloca(size_t(F + 2) * 8));
    limb *Dm = static_cast<limb *>(__builtin_alloca(size_t(F + 2) * 8));
    for (int64_t j = 0; j < F; ++j) P[j] = 0, Dm[j] = X[j];
    P[F] = 1;
    Dm[F] = 0;
    uint8_t dg[LEVELS] = {};
    bool lev = false;
    if (W <= tab::loglev_limbs && i0 <= 8 * LEVELS) {
        constexpr int w = lev_limbs(LEVELS);   // (P after the levels: exact on these limbs; W > FIXED_W >= w)
        levels(P + (W - w), Dm + (W - w), w, (i0 - 1) / 8 + 1, LEVELS, dg);
        lev = true;
        i0 = 8 * LEVELS + 1;
    }
    // the decisions (section 2.2) on the top ws limbs (decide<ws>)
    uint64_t used[(RMAX + 63) / 64] = {};
    int ws = (R + 63) / 64 + 2;
    if (ws > F + 1) ws = int(F + 1);
    const limb *Pt = P + (F + 1 - ws), *Dt = Dm + (F + 1 - ws);
    int extra = 0;
    if (i0 <= R) switch (ws) {
    case 2: extra = decide<2>(Pt, Dt, i0, R, used); break;
    case 3: extra = decide<3>(Pt, Dt, i0, R, used); break;
    case 4: extra = decide<4>(Pt, Dt, i0, R, used); break;
    case 5: extra = decide<5>(Pt, Dt, i0, R, used); break;
    case 6: extra = decide<6>(Pt, Dt, i0, R, used); break;
    case 7: extra = decide<7>(Pt, Dt, i0, R, used); break;
    default: extra = decide<8>(Pt, Dt, i0, R, used); break;
    }
    // P exactly (to F fraction limbs) by shift-adds in ascending i on its significant limbs (section 2.3), from the levels'
    // (then on all of its limbs)
    int64_t bits = lev ? lev_bits(LEVELS) : 0;
    auto grow = [&](int i) {
        bits += i;
        int64_t w = (bits + 63) / 64 + 1;
        if (w > F + 1) w = F + 1;
        shift_add(P + (F + 1 - w), w, i);
    };
    int nrow = 0;
    const limb *rows[RMAX + 16];
    for (int i = i0; i <= R; ++i)
        if (used[(i - 1) >> 6] >> ((i - 1) & 63) & 1) grow(i), rows[nrow++] = lrow(i, W);
    for (int e = 0; e < extra; ++e) grow(R), rows[nrow++] = lrow(R, W);
    for (int l = 0; l < LEVELS; ++l)
        if (dg[l]) rows[nrow++] = tab::loglev[l][dg[l]] + (tab::loglev_limbs - W);
    // D = X - P (signed), S = X + P
    limb *Sm = static_cast<limb *>(__builtin_alloca(size_t(F + 2) * 8));
    const bool dneg = core::sub_n(Dm, X, P, size_t(F + 1)) != 0;
    if (dneg) {
        limb cc = 1;
        for (int64_t j = 0; j <= F; ++j) {
            const u128 v = u128(~Dm[j]) + cc;
            Dm[j] = limb(v);
            cc = limb(v >> 64);
        }
    }
    (void)core::add_n(Sm, X, P, size_t(F + 1));   // (S < 5: no carry out of the units limb)
    int64_t nd = F + 1;
    while (nd && !Dm[nd - 1]) --nd;
    const fx Dx{Dm, nd - F, uint64_t(nd) | (dneg ? fp::sign_bit : 0)}, Sx{Sm, 1, uint64_t(F + 1)};
    limb *tb = static_cast<limb *>(__builtin_alloca(size_t(W + 4) * 8));
    const fx t = divide(tb, Dx, Sx, G);
    // y_G = E log 2 + sum L_i (and the levels') - L_pre + 2 atanh(t) on W + 2 limbs (|y_G| < 2^62 B^W)
    const int64_t NA = W + 2;
    limb *acc = static_cast<limb *>(__builtin_alloca(size_t(NA + W + 4) * 8));
    for (int64_t j = 0; j < NA; ++j) acc[j] = 0;
    limb *tmp = acc + NA;
    if (E) {   // |E| floor(log 2 B^(W + 1)) / B: one limb dropped (|E| < 2^62: within 1/4 unit)
        const limb ae = limb(E < 0 ? -E : E);
        tmp[W + 1] = core::mul_1(tmp, tab::ln2 + (tab::ln2_limbs - (W + 1)), size_t(W + 1), ae);
        acc_add(acc, NA, tmp + 1, W + 1, E < 0);
    }
    {   // the rows' sum (columns in vector lanes: xp::fold_rows), its carry into the integer limbs
        const u128 cy = xp::fold_rows<true>(acc, W, rows, nrow);
        limb lo = limb(cy), hi = limb(cy >> 64);
        unsigned long long cc = 0;
        acc[W] = __builtin_addcll(acc[W], lo, 0, &cc);
        acc[W + 1] = __builtin_addcll(acc[W + 1], hi, cc, &cc);
    }
    if (pre) acc_add(acc, NA, lrow(pre, W), W, true);
    if (const int64_t nt = fp::len(t.ns)) {
        const int64_t na = atanh2(tmp, t.d, nt, t.e);
        acc_add(acc, NA, tmp, na, t.ns & fp::sign_bit);
    }
    return cut(z, acc, NA, L2, k);
}

}  // namespace

extern "C" fxr sbn4_fp_log(limb *z, const fx *xp, int64_t leps) noexcept {
    const fx x = *xp;
    const int64_t k = fp::log_need(x, leps);
    if (k <= 0) return fxr{0, 0};
    return log_run(z, x, (leps - 2) >> 6, k, nullptr);
}

extern "C" fxr sbn4_fp_log1p(limb *z, const fx *xp, int64_t leps) noexcept {
    const fx x = *xp;
    const int64_t k = fp::log1p_need(x, leps);
    if (k <= 0) return fxr{0, 0};
    const int64_t L2 = (leps - 2) >> 6;
    const int64_t nx = fp::len(x.ns);
    const bool neg = x.ns & fp::sign_bit;
    if (fp::log1p_tiny(x, leps)) {   // x - x^2 / 2 + x^3 / 3 on grid G = L2 - 1, then cut to L2 (section 6)
        const int64_t G = L2 - 1, lg = 64 * G + 2;
        static const limb half = limb(1) << 63;
        const fx h{&half, 0, 1};
        const int64_t cap = 3 * (nx + k) + 16;
        limb *buf = static_cast<limb *>(__builtin_alloca(size_t(6 * cap) * 8));
        limb *b2 = buf, *b2h = b2 + cap, *b3 = b2h + cap, *b3s = b3 + cap, *s1 = b3s + cap, *s2 = s1 + cap;
        fxr r = sbn4_fp_sqr(b2, &x, lg);
        const fx X2{b2, r.e, r.ns};
        fx X2h{b2h, 0, 0}, X3s{b3s, 0, 0};
        if (fp::len(X2.ns)) {
            r = sbn4_fp_mul(b2h, &X2, &h, lg);
            X2h = fx{b2h, r.e, r.ns | fp::sign_bit};   // - x^2 / 2
            r = sbn4_fp_mul(b3, &X2, &x, lg);
            const fx X3{b3, r.e, r.ns};
            if (const int64_t n3 = fp::len(X3.ns)) {   // x^3 / 3: X3 extended down to grid G, divided (floor)
                const int64_t g3 = X3.e - n3, pad = g3 > G ? g3 - G : 0, nt = n3 + pad;
                for (int64_t i = 0; i < pad; ++i) b3s[i] = 0;
                std::memcpy(b3s + pad, X3.d, size_t(n3) * 8);
                div1(b3s, b3s, nt, 3);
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
        const int64_t ns = fp::len(s.ns), gs = s.e - ns;
        int64_t n = s.e - L2;
        if (ns == 0 || n <= 0) return fxr{0, 0};
        if (n > k) n = k;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t at = L2 + i - gs;
            z[i] = at >= 0 && at < ns ? sd[at] : 0;
        }
        while (n && !z[n - 1]) --n;
        return n ? fxr{L2 + n, uint64_t(n) | (s.ns & fp::sign_bit)} : fxr{0, 0};
    }
    // y = 1 + x on L = W + 4 limbs from its top (section 6): x >= 0 from position max(x.e, 1); x < 0, |x| < 1: ~|x| + 1
    // below |x|'s leading all-ones limbs
    const int64_t W = -(L2 - 1), L = W + 4;
    limb *yb = static_cast<limb *>(__builtin_alloca(size_t(L + 2) * 8));
    auto xat = [&](int64_t p) -> limb {   // x's limb at position B^p
        const int64_t i = p - (x.e - nx);
        return i >= 0 && i < nx ? x.d[i] : 0;
    };
    fx y;
    if (!neg) {   // positions B^(T - L) .. B^(T - 1), T = max(x.e, 1), and a carry limb at B^T
        const int64_t T = x.e > 1 ? x.e : 1;
        for (int64_t j = 0; j < L; ++j) yb[j] = xat(T - L + j);
        yb[L] = 0;
        if (T - L <= 0) core::add_1(yb + (0 - (T - L)), size_t(L + 1 - (0 - (T - L))), 1);   // + 1 at B^0
        int64_t m = L + 1;
        while (!yb[m - 1]) --m;
        y = fx{yb, T + 1 - (L + 1) + m, uint64_t(m)};
    } else {   // |x| < 1 (x.e <= 0): q leading all-ones limbs (x.e = 0), then ~|x| + 1 on positions B^-(q + L) .. B^-(q + 1)
        int64_t q = 0;
        if (x.e == 0)
            while (q < nx && x.d[nx - 1 - q] == ~limb(0)) ++q;
        limb cy = 1;
        for (int64_t j = 0; j < L; ++j) {   // position B^-(q + L - j)
            const u128 v = u128(~xat(-(q + L - j))) + cy;
            yb[j] = limb(v);
            cy = limb(v >> 64);
        }
        yb[L] = cy;   // (at B^-q)
        int64_t m = L + 1;
        while (m && !yb[m - 1]) --m;
        y = fx{yb, -q + 1 - (L + 1) + m, uint64_t(m)};
    }
    const bool small = x.e < 0 || (x.e == 0 && !(x.d[nx - 1] >> 63));   // |x| < 1/2
    return log_run(z, y, L2, k, small ? &x : nullptr);
}
