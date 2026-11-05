// SPDX-License-Identifier: LGPL-3.0-or-later
// fp kernels sin, cos, atan (contract: src/core/fp/kernel.hpp; docs/proofs/fp-trig.md; docs/design/functions.md 4.4,
// 4.5, 7 step 5): z = f(x) within 2^leps at k = need(x, leps) result limbs on grid L2 = floor((leps - 2) / 64). Fixed
// point on grid G = L2 - 1 (W = -G fraction limbs: one guard limb), the core products, the read-only tables of
// core/fp/gen/trig_tables.hpp (pi / 4, 2 / pi, atan(2^-i)), the S division, the machine stack only, never fails.
//
// sin, cos (proof sections 1-4): x = q pi / 2 + t exactly (q from 2 / pi, t = |x| - q pi / 2 on pi's table), t in
// [0, pi / 2) folded to v in [0, pi / 4] (v = pi / 2 - t above pi / 4: the quadrant a and the sign s, FLINT's
// sin_cos.c); v below 2^-R: sin v = v S(v^2), cos v = 1 - g(v^2) by the alternating series; above: theta = v / 2, the
// greedy theta -= atan(2^-i) (i = 1 .. R) with the vector w = wx + i wy multiplied by 1 + i 2^-i (shifts and adds: |w|
// cancels), the rest r < 2^-R by sin r and g = 1 - cos r, TT = wy (1 - g) + wx sin r, DE = wx (1 - g) - wy sin r
// (tan theta = TT / DE), then the tangent half-angle sin v = 2 TT DE / S, cos v = (DE^2 - TT^2) / S, S = TT^2 + DE^2.
//
// atan (sections 5, 6): x in (0, 1]: the vector (1, x); x > 1: atan x = pi / 2 - atan(1 / x), the vector (x, 1)
// scaled; the greedy vectoring (X, Y) <- (X + Y 2^-i, Y - X 2^-i) while Y >= X 2^-i, the angle summed from the table,
// then t' = Y / X (one division) and atan t' by the alternating odd series.
#include "core/fp/exp_parts.hpp"
#include "core/fp/kernel.hpp"
#include "core/fp/gen/elem_tables.hpp"
#include "core/fp/gen/trig_tables.hpp"
#include "core/word.hpp"
#include "core/x86_64/gen/mulhigh_l0.hpp"
#include <array>
#include <cmath>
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

constexpr int RMAX = tab::atan2i_count;
static_assert(RMAX >= 320, "fp trig: the depth's table");
// The top W limbs of atan2i[i - 1] = floor(atan(2^-i) B^W) (i <= RMAX, W <= atan2i_limbs)
inline const limb *arow(int i, int64_t W) noexcept { return tab::atan2i[i - 1] + (tab::atan2i_limbs - W); }

// The reduction depth R by W (FLINT's trig r for n = W, impl.h; measured later) and the series' terms: the smallest
// N with (N + 1) Ru + lg((2N + 2)!) >= 64 W + 4 for u < 2^-Ru (sin r's terms below 2^-(64 W + 4); 1 - cos r's smaller)
constexpr int depth_of(int64_t W) noexcept {
    return W <= 12 ? 32 : W < 16 ? 36 : W < 24 ? 40 : W < 32 ? 48 : W < 48 ? 56 : W < 64 ? 72 : W < 80 ? 80 : W < 112 ? 96
         : W < 144 ? 128 : W < 176 ? 160 : W < 224 ? 192 : W < 480 ? 256 : 320;
}
int sc_terms(int64_t W, int64_t Ru) noexcept {
    double lf = 1;   // lg((2N + 2)!) for N = 0
    for (int N = 0;; ++N) {
        if (double(N + 1) * double(Ru) + lf >= 64.0 * double(W) + 4) return N;
        lf += std::log2(double(2 * N + 3)) + std::log2(double(2 * N + 4));
    }
}
// The alternating series' even block length (about sqrt(N / 1.5), within [2, 32])
int blocks_even(int N) noexcept {
    int m = 2;
    while ((m + 2) * (m + 2) * 3 <= 2 * N && m < 32) m += 2;
    return m;
}
constexpr int64_t series_ws(int64_t W, int m) noexcept { return int64_t(m + 3) * (W + 3) + 8; }

// ---- fixed point helpers (n limbs) ----
// the limb j of floor(b / 2^s) (b: n limbs)
inline limb shr_at(const limb *b, int64_t n, int64_t s, int64_t j) noexcept {
    const int64_t q = s >> 6, i = j + q;
    const unsigned r = unsigned(s & 63);
    const limb lo = i < n ? b[i] : 0;
    if (!r) return lo;
    const limb hi = i + 1 < n ? b[i + 1] : 0;
    return (lo >> r) | (hi << (64 - r));
}
inline void negate(limb *a, int64_t n) noexcept { xp::negate_window(a, n); }
// r = a 2 (n limbs, returns the bit out), r = floor(a / 2) (r may be a)
inline limb shl1(limb *r, const limb *a, int64_t n) noexcept {
    limb c = 0;
    for (int64_t i = 0; i < n; ++i) {
        const limb w = a[i];
        r[i] = (w << 1) | c;
        c = w >> 63;
    }
    return c;
}
inline void shr1(limb *r, const limb *a, int64_t n) noexcept {
    for (int64_t i = 0; i < n; ++i) r[i] = (a[i] >> 1) | (i + 1 < n ? a[i + 1] << 63 : 0);
}
int cmp_n(const limb *a, const limb *b, int64_t n) noexcept {
    for (int64_t i = n - 1; i >= 0; --i)
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}
// a value of n limbs as fx with its units at index W (two's complement when sg: the magnitude and sign)
fx fx_of(limb *a, int64_t n, int64_t W, bool sg) noexcept {
    bool neg = false;
    if (sg && (a[n - 1] >> 63)) negate(a, n), neg = true;
    int64_t m = n;
    while (m && !a[m - 1]) --m;
    if (!m) return fx{a, 0, 0};
    return fx{a, m - W, uint64_t(m) | (neg ? fp::sign_bit : 0)};
}

// ---- the series (section 3): S1 = sum_j (-u)^j / (2j + 1)!, G1 = sum_j (-u)^j 2 / (2j + 2)! over the same powers (u <
// 2^-Ru, W limbs; outputs W + 1 limbs, the units on top) ----
void sin_cos_series(const limb *u, int64_t W, int64_t Ru, limb *S1, limb *G1) noexcept {
    const int N = sc_terms(W, Ru), m = blocks_even(N);
    const int R = int(Ru > 0x7fffffff ? 0x7fffffff : Ru);
    limb *ws = static_cast<limb *>(__builtin_alloca(size_t(int64_t(m + 4) * (W + 3) + 8) * 8));
    xp::series_rect2<true>(u, W, R, N, N, m, S1, G1, ws,
                           [](limb *r, const limb *a, const limb *b, int64_t n) { core::mulhigh(r, a, b, size_t(n)); },
                           [](int j) { return limb(2 * j + 2) * limb(2 * j + 3); },
                           [](int j) { return limb(2 * j + 3) * limb(2 * j + 4); });
}

// ---- the greedy reduction of theta (section 2; exp.cpp's reduce_greedy / reduce_window on atan(2^-i): A_(i-1) < 2 A_i
// by concavity, so after step i, u < A_i; theta < pi / 8 < 2 A_1): the used i into the bit set, the extra
// subtractions of A_R returned ----
constexpr int USED_WORDS = (RMAX + 63) / 64;
inline bool used_at(const uint64_t *used, int i) noexcept { return used[(i - 1) >> 6] >> ((i - 1) & 63) & 1; }
int reduce_greedy(limb *u, int64_t W, int i0, int R, uint64_t *used) noexcept {
    for (int i = i0; i <= R; ++i) {
        const limb *A = arow(i, W);
        const int64_t top = W - 1 - (i - 1) / 64;
        int64_t j = top;
        while (j >= 0 && u[j] == A[j]) --j;
        if (j < 0 || u[j] > A[j]) {
            core::sub_n(u, u, A, size_t(top + 1));
            used[(i - 1) >> 6] |= uint64_t(1) << ((i - 1) & 63);
        }
    }
    int extra = 0;
    const limb *A = arow(R, W);
    for (;;) {
        int64_t j = W - 1;
        while (j >= 0 && u[j] == A[j]) --j;
        if (!(j < 0 || u[j] > A[j])) break;
        core::sub_n(u, u, A, size_t(W));
        ++extra;
    }
    return extra;
}
// (exp.cpp's reduce_window: the decisions on the top two limbs of each 64-step window, the taken rows summed by fold_rows
// at the window's end; R <= 64 (W - 2))
int reduce_window(limb *u, int64_t W, int i0, int R, uint64_t *used) noexcept {
    const limb *pend[64];
    for (int c = (i0 - 1) >> 6; 64 * c + 1 <= R; ++c) {
        const int64_t p = W - 1 - c;
        const int ia = i0 > 64 * c + 1 ? i0 : 64 * c + 1, ib = R < 64 * c + 64 ? R : 64 * c + 64;
        u128 v = (u128(u[p]) << 64) | u[p - 1];
        int J = 0;
        for (int i = ia; i <= ib; ++i) {
            const limb *A = arow(i, W);
            const u128 At = (u128(A[p]) << 64) | A[p - 1];
            if (v < At) continue;
            if (v - At <= u128(J)) {
                (void)xp::fold_rows<false>(u, p + 1, pend, J);
                J = 0;
                int64_t j = p;
                while (j >= 0 && u[j] == A[j]) --j;
                if (j < 0 || u[j] > A[j]) {
                    core::sub_n(u, u, A, size_t(p + 1));
                    used[(i - 1) >> 6] |= uint64_t(1) << ((i - 1) & 63);
                }
                v = (u128(u[p]) << 64) | u[p - 1];
                continue;
            }
            v -= At;
            pend[J++] = A;
            used[(i - 1) >> 6] |= uint64_t(1) << ((i - 1) & 63);
        }
        (void)xp::fold_rows<false>(u, p + 1, pend, J);
    }
    int extra = 0;
    const limb *A = arow(R, W);
    for (;;) {
        int64_t j = W - 1;
        while (j >= 0 && u[j] == A[j]) --j;
        if (!(j < 0 || u[j] > A[j])) break;
        core::sub_n(u, u, A, size_t(W));
        ++extra;
    }
    return extra;
}

// (x, y) <- (x - y 2^-s, y + x 2^-s) (n limbs each, x, y >= 0, the shifts floored): one pass, both from the old values
// (limb j reads the limbs j + q, j + q + 1 of the other, q = floor(s / 64): read before written)
void rotate(limb *x, limb *y, int64_t n, int64_t s) noexcept {
    const int64_t q = s >> 6;
    const unsigned r = unsigned(s & 63);
    unsigned long long bx = 0, cy = 0;
    for (int64_t j = 0; j < n; ++j) {
        const int64_t a = j + q;
        const limb x0 = a < n ? x[a] : 0, x1 = a + 1 < n ? x[a + 1] : 0;
        const limb y0 = a < n ? y[a] : 0, y1 = a + 1 < n ? y[a + 1] : 0;
        const limb xs = r ? (x0 >> r) | (x1 << (64 - r)) : x0, ys = r ? (y0 >> r) | (y1 << (64 - r)) : y0;
        x[j] = __builtin_subcll(x[j], ys, bx, &bx);
        y[j] = __builtin_addcll(y[j], xs, cy, &cy);
    }
}
// r (W + 2 limbs: the fraction, the units, a spare) ~ a b for a, b of W fraction limbs and a units limb (below 2):
// mulhigh of the fractions (floor - 0 or 1) plus the units' cross terms
void fmulh(limb *r, const limb *a, const limb *b, int64_t W) noexcept {
    core::mulhigh(r, a, b, size_t(W));
    r[W] = r[W + 1] = 0;
    u128 hi = u128(a[W]) * b[W];
    if (a[W]) hi += core::addmul_1(r, b, size_t(W), a[W]);
    if (b[W]) hi += core::addmul_1(r, a, size_t(W), b[W]);
    const u128 s = u128(r[W]) + limb(hi);
    r[W] = limb(s);
    r[W + 1] = limb(hi >> 64) + limb(s >> 64);
}

// ---- the reduction mod pi / 2 (section 1): |x| = q pi / 2 + t, t in [0, pi / 2) at WR = W + m + 2 fraction limbs
// (m = max(0, x.e) integer limbs; pi / 2 within 2 units of B^-WR, q < B^m: t within 2 B^-(W + 2)); folded to v in
// [0, pi / 4] (v = pi / 2 - t above pi / 4) with |x| = a pi / 2 + s v (a = q or q + 1 mod 4, s = +-1). v: W limbs. ----
struct reduced {
    int a;
    bool flip;   // s = -1
};
reduced reduce_pi2(const fx &x, int64_t W, limb *v) noexcept {
    const int64_t n = fp::len(x.ns), m = x.e > 0 ? x.e : 0, WR = W + m + 2;
    limb *X = static_cast<limb *>(__builtin_alloca(size_t(WR + m + 2) * 8));
    limb *PI2 = static_cast<limb *>(__builtin_alloca(size_t(WR + 2) * 8));
    for (int64_t i = 0; i < WR + m + 2; ++i) X[i] = 0;
    for (int64_t i = 0; i < n; ++i) {   // x's limb i at position x.e - n + i, X's limb j at j - WR
        const int64_t j = x.e - n + i + WR;
        if (j >= 0 && j < WR + m) X[j] = x.d[i];
    }
    // PI2 = 2 floor(pi / 4 B^WR) (WR + 1 limbs: the units 1 on top)
    const limb *p4 = tab::pi4 + (tab::pi_limbs - WR);
    PI2[WR] = shl1(PI2, p4, WR);
    PI2[WR + 1] = 0;
    uint64_t qlow = 0;
    if (m > 0) {
        // q estimate: (X's top m + 2 limbs) (2 / pi's top m + 2 limbs), the product's limbs from m + 2 + (m + 2) - m up
        const int64_t nt = m + 2;
        limb *Xt = X + (WR + m - nt);   // value Xt B^(m - nt)
        limb *TP = const_cast<limb *>(tab::twopi + (tab::pi_limbs - nt));   // value TP B^-nt
        limb *pr = static_cast<limb *>(__builtin_alloca(size_t(2 * nt) * 8));
        core::mul_basecase(pr, Xt, size_t(nt), TP, size_t(nt));
        // product value pr B^(m - 2 nt): q = its limbs from 2 nt - m up (m limbs, floor, at most 3 low)
        limb *q = pr + (2 * nt - m);
        // X -= q PI2 (q: m limbs, PI2: WR + 1 limbs)
        limb *qp = static_cast<limb *>(__builtin_alloca(size_t(WR + 1 + m) * 8));
        if (m >= WR + 1) core::mul_basecase(qp, q, size_t(m), PI2, size_t(WR + 1));
        else core::mul_basecase(qp, PI2, size_t(WR + 1), q, size_t(m));
        const limb br = core::sub_n(X, X, qp, size_t(WR + 1 + m));
        X[WR + m + 1] -= br;
        qlow = q[0];
        // (q is at most its true value: X stays nonnegative; checked builds verify)
        SBN4_CHECKED_INVARIANT(!(X[WR + m + 1] >> 63), "fp trig: the quotient's estimate not above q");
        // corrections: while X >= PI2 (X < B^(WR + 1) by then: q at most 3 low)
        for (int it = 0; it < 8; ++it) {
            bool ge = false;
            for (int64_t i = WR + m + 1; i > WR; --i)
                if (X[i]) ge = true;
            if (!ge) ge = cmp_n(X, PI2, WR + 1) >= 0;
            if (!ge) break;
            const limb b2 = core::sub_n(X, X, PI2, size_t(WR + 1));
            if (b2) core::sub_1(X + WR + 1, size_t(m + 1), 1);
            ++qlow;
        }
    }
    // t = X (WR fraction limbs, < pi / 2); fold at pi / 4
    reduced r{int(qlow & 3), false};
    limb *t = X;
    if (cmp_n(t, p4, WR) > 0 || t[WR]) {   // t > pi / 4: v = pi / 2 - t
        core::sub_n(t, PI2, t, size_t(WR + 1));
        r.a = int((qlow + 1) & 3);
        r.flip = true;
    }
    std::memcpy(v, t + (WR - W), size_t(W) * 8);
    return r;
}

// ---- the fixed sizes W <= FIXED_W (section 4): fixed arrays, the greedy branch-free and exact on W limbs, tan r by a
// tapered Horner from tanc, the vector (1, tan r) at half scale rotated back by masked shift-adds ----
constexpr int FIXED_W = 32;
static_assert(FIXED_W <= tab::tanc_limbs);
// the depth: FLINT's trig r (impl.h:980, 560-570) from W = 4; W = 2, 3: 12, 16 (measured 2026-11-05, fpbench k = 1, 2:
// 555 / 744 cycles against 721 / 782 at FLINT's 5, 9; deeper from W = 4 slower)
constexpr int r_fixed(int W) noexcept {
    constexpr int t[] = {12, 12, 16, 14, 15, 18, 16, 16, 16, 19, 23, 25};
    return W <= 12 ? t[W - 1] : W < 16 ? 36 : W < 24 ? 40 : W < 32 ? 48 : 56;
}
// r = floor(a b / B^n) - (0 or 1) (n limbs): the L0 kernels to 8 limbs
template <int n>
inline void mhi(limb *r, const limb *a, const limb *b) noexcept {
    if constexpr (n <= 8) core::l0::mulhigh<n>(r, a, b);
    else core::mulhigh(r, a, b, size_t(n));
}
// out (W + 1 limbs, the units on top) = sin v (want_sin) or cos v, v in [0, pi / 4] (W limbs)
// tan r = r + r z H, z = r^2 < 2^-Rz, H = sum_(j >= 1) T_j z^(j - 1): the tapered Horner at compile time (step j on the
// top w(j) = W - floor((j - 1) Rz / 64) limbs), the tail below r^(2N + 3) <= 2^-(64 W + 4) for r < 2^-(R - 1)
template <int W, int R>
struct tan_ser {
    static constexpr int Rz = 2 * (R - 1);
    static constexpr int N = [] {
        int n = 1;
        while ((2 * n + 3) * (R - 1) < 64 * W + 4) ++n;
        return n;
    }();
    static_assert(N <= tab::tanc_count, "fp trig: tan's coefficients within the table");
    static constexpr int w(int j) {
        const int v = W - ((j - 1) * Rz) / 64;
        return v < 1 ? 1 : v;
    }
    template <int j>
    static inline void step(limb *H, const limb *z) noexcept {   // H_j = T_j + z H_(j+1)
        constexpr int wj = w(j), wp = w(j + 1);
        for (int i = W - wj; i < W - wp; ++i) H[i] = 0;
        limb q[W];
        mhi<wj>(q, z + (W - wj), H + (W - wj));
        (void)core::add_n(H + (W - wj), q, tab::tanc[j - 1] + (tab::tanc_limbs - wj), size_t(wj));
        if constexpr (j > 1) step<j - 1>(H, z);
    }
    static inline void run(limb *H, const limb *z) noexcept {
        constexpr int wN = w(N);
        for (int i = 0; i < W - wN; ++i) H[i] = 0;
        for (int i = 0; i < wN; ++i) H[W - wN + i] = tab::tanc[N - 1][tab::tanc_limbs - wN + i];
        if constexpr (N > 1) step<N - 1>(H, z);
    }
};
// The fixed kernel's numerator and denominator (W + 2 limbs each, pure fractions at half scale: (X, Y) = |w| (cos, sin)
// / 2): mode 0 sin v = 2 X Y / S, 1 cos v = (X^2 - Y^2) / S (S = X^2 + Y^2; the half angle theta = v / 2), 2 tan v = Y /
// X, 3 cot v = X / Y (the full angle v)
template <int W>
void trig_fixed(const limb *v, int mode, limb *Nm, limb *Dn) noexcept {
    constexpr int R = r_fixed(W);
    static_assert(R + 0 < 64, "fp trig: the fixed depth within a limb (one funnel shift)");
    limb th[W];
    if (mode < 2) for (int j = 0; j < W; ++j) th[j] = (v[j] >> 1) | (j + 1 < W ? v[j + 1] << 63 : 0);
    else for (int j = 0; j < W; ++j) th[j] = v[j];
    uint64_t used = 0;
    int extra = 0;
    auto step = [&](const limb *A) {   // th -= A where th >= A, branch-free; returns the mask
        limb d[W];
        unsigned long long b = 0;
        for (int j = 0; j < W; ++j) d[j] = __builtin_subcll(th[j], A[j], b, &b);
        const limb msk = limb(b) - 1;
        for (int j = 0; j < W; ++j) th[j] = (d[j] & msk) | (th[j] & ~msk);
        return msk;
    };
    for (int i = 1; i <= R; ++i) used |= (step(arow(i, W)) & 1) << (i - 1);
    for (int e = 0; e < 2; ++e) extra += int(step(arow(R, W)) & 1);   // (the floored entries' creep)
    SBN4_CHECKED_INVARIANT(W * 64 < 64 || !(th[W - 1] >> (64 - (R - 1))), "fp trig: the rest below 2^-(R - 1)");
    limb u[W + 1];
    {
        limb z[W], H[W], q[W];
        mhi<W>(z, th, th);
        tan_ser<W, R>::run(H, z);
        mhi<W>(q, z, H);   // z H
        mhi<W>(u, th, q);  // r z H
        u[W] = core::add_n(u, u, th, W);
    }
    // half scale: X = 1/2, Y = u / 2 (W + 1 fraction limbs), rotated back by the used steps
    limb X[W + 2], Y[W + 2];   // (index W + 1: zero padding for the shifts)
    X[W + 1] = Y[W + 1] = 0;
    for (int j = 0; j < W; ++j) X[j] = 0;
    X[W] = limb(1) << 63;
    Y[0] = u[0] << 63;
    for (int j = 0; j < W; ++j) Y[j + 1] = (u[j] >> 1) | (j + 1 <= W ? u[j + 1] << 63 : 0);
    auto rot = [&](int s) {   // 1 <= s < 64
        unsigned long long bx = 0, cy = 0;
        for (int j = 0; j <= W; ++j) {
            const limb xs = (X[j] >> s) | (X[j + 1] << (64 - s)), ys = (Y[j] >> s) | (Y[j + 1] << (64 - s));
            X[j] = __builtin_subcll(X[j], ys, bx, &bx);
            Y[j] = __builtin_addcll(Y[j], xs, cy, &cy);
        }
    };
    for (int e = 0; e < extra; ++e) rot(R);
    for (uint64_t m = used; m; m &= m - 1) rot(__builtin_ctzll(m) + 1);   // (any order: the factors commute)
    if (mode >= 2) {
        for (int j = 0; j <= W; ++j) Nm[j] = mode == 2 ? Y[j] : X[j], Dn[j] = mode == 2 ? X[j] : Y[j];
        Nm[W + 1] = Dn[W + 1] = 0;
        return;
    }
    limb X2[W + 1], Y2[W + 1];
    mhi<W + 1>(X2, X, X);
    mhi<W + 1>(Y2, Y, Y);
    Dn[W + 1] = core::add_n(Dn, X2, Y2, W + 1);
    if (mode == 0) {
        mhi<W + 1>(Nm, X, Y);
        Nm[W + 1] = shl1(Nm, Nm, W + 1);
    } else {
        Nm[W + 1] = 0;
        (void)core::sub_n(Nm, X2, Y2, W + 1);
    }
}
// out (W + 1 limbs, the units on top) = sin v (want_sin) or cos v by trig_fixed and one division
template <int W>
void sincos_fixed(const limb *v, limb *out, bool want_sin) noexcept {
    limb Nm[W + 2], Dn[W + 2];
    trig_fixed<W>(v, want_sin ? 0 : 1, Nm, Dn);
    const fx Sf = fx_of(Dn, W + 2, W + 1, false), Nf = fx_of(Nm, W + 2, W + 1, false);
    for (int j = 0; j <= W; ++j) out[j] = 0;
    if (fp::len(Nf.ns)) {
        limb qq[W + 4];
        const fxr rq = sbn4_fp_div(qq, &Nf, &Sf, -64 * (W + 1) + 2);
        const int64_t nq = fp::len(rq.ns), g = rq.e - nq;
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t jj = g + i + W;
            if (jj >= 0 && jj <= W) out[jj] = qq[i];
        }
    }
}
using fixed_fn = void (*)(const limb *, limb *, bool) noexcept;
template <size_t... I>
constexpr std::array<fixed_fn, sizeof...(I)> fixed_table(std::index_sequence<I...>) noexcept {
    return {sincos_fixed<int(I) + 1>...};
}
constexpr auto fixed_fns = fixed_table(std::make_index_sequence<FIXED_W>{});
using tfixed_fn = void (*)(const limb *, int, limb *, limb *) noexcept;
template <size_t... I>
constexpr std::array<tfixed_fn, sizeof...(I)> tfixed_table(std::index_sequence<I...>) noexcept {
    return {trig_fixed<int(I) + 1>...};
}
constexpr auto tfixed_fns = tfixed_table(std::make_index_sequence<FIXED_W>{});

// ---- sin v, cos v for v in [0, pi / 4] (W limbs): into sv, cv (W + 1 limbs each, the units on top; either null) ----
void sin_cos_v(const limb *v, int64_t W, limb *sv, limb *cv) noexcept {
    const int R = depth_of(W);
    limb *u = static_cast<limb *>(__builtin_alloca(size_t(6 * (W + 3)) * 8));
    limb *S1 = u + (W + 3), *G1 = S1 + (W + 3), *t1 = G1 + (W + 3), *t2 = t1 + (W + 3), *t3 = t2 + (W + 3);
    int64_t lz = 0;
    {
        int64_t i = W - 1;
        while (i >= 0 && !v[i]) --i, lz += 64;
        lz += i >= 0 ? __builtin_clzll(v[i]) : 0;
        if (i < 0) {   // v = 0
            if (sv) for (int64_t j = 0; j <= W; ++j) sv[j] = 0;
            if (cv) { for (int64_t j = 0; j < W; ++j) cv[j] = 0; cv[W] = 1; }
            return;
        }
    }
    if (W <= FIXED_W && lz < r_fixed(int(W))) {
        fixed_fns[size_t(W - 1)](v, sv ? sv : cv, sv != nullptr);
        return;
    }
    if (lz >= (W <= FIXED_W ? r_fixed(int(W)) : R)) {   // ---- direct: sin v = v S1(v^2), cos v = 1 - v^2 G1 / 2 ----
        core::mulhigh(u, v, v, size_t(W));
        sin_cos_series(u, W, 2 * lz, S1, G1);
        if (sv) {   // v S1 (S1 in [1 - 1/6, 1])
            core::mulhigh(sv, v, S1, size_t(W));
            sv[W] = 0;
            if (S1[W]) (void)core::add_n(sv, sv, v, size_t(W));
        }
        if (cv) {   // 1 - u G1 / 2
            core::mulhigh(t1, u, G1, size_t(W));
            if (G1[W]) (void)core::add_n(t1, t1, u, size_t(W));
            shr1(t1, t1, W);
            for (int64_t j = 0; j < W; ++j) cv[j] = 0;
            cv[W] = 1;
            const limb b = core::sub_n(cv, cv, t1, size_t(W));
            cv[W] -= b;
        }
        return;
    }
    // ---- theta = v / 2 reduced by the atan(2^-i) (section 2), then (x, y) = (cos r, sin r) rotated back ----
    const int64_t n = W + 1;
    limb *th = static_cast<limb *>(__builtin_alloca(size_t(W + 1) * 8));
    shr1(th, v, W);   // (floor: the half's last bit dropped, < 1 unit)
    uint64_t used[USED_WORDS] = {};
    const int extra = R <= 64 * (W - 2) ? reduce_window(th, W, 1, R, used) : reduce_greedy(th, W, 1, R, used);
    int64_t lr = 0;
    {
        int64_t i = W - 1;
        while (i >= 0 && !th[i]) --i, lr += 64;
        lr += i >= 0 ? __builtin_clzll(th[i]) : 0;
    }
    limb *x = t1, *y = t2;   // (W + 1 limbs: the units on top; t1, t2 have W + 3)
    if (lr >= 64 * W) {   // r = 0: (1, 0)
        for (int64_t j = 0; j <= W; ++j) x[j] = y[j] = 0;
        x[W] = 1;
    } else {
        core::mulhigh(u, th, th, size_t(W));
        sin_cos_series(u, W, 2 * lr, S1, G1);
        core::mulhigh(y, th, S1, size_t(W));   // sin r = r S1
        y[W] = 0;
        if (S1[W]) (void)core::add_n(y, y, th, size_t(W));
        core::mulhigh(t3, u, G1, size_t(W));   // 1 - cos r = u G1 / 2
        if (G1[W]) (void)core::add_n(t3, t3, u, size_t(W));
        shr1(t3, t3, W);
        for (int64_t j = 0; j < W; ++j) x[j] = 0;
        x[W] = 1;
        { const limb b = core::sub_n(x, x, t3, size_t(W)); x[W] -= b; }
    }
    for (int e = 0; e < extra; ++e) rotate(x, y, n, R);
    for (int i = R; i >= 1; --i)
        if (used_at(used, i)) rotate(x, y, n, i);
    // (x, y) = |w| (cos theta, sin theta): sin v = 2 x y / S, cos v = (x^2 - y^2) / S, S = x^2 + y^2 (section 4)
    limb *X2 = static_cast<limb *>(__builtin_alloca(size_t(W + 3) * 8)), *Y2 = static_cast<limb *>(__builtin_alloca(size_t(W + 3) * 8));
    limb *S = static_cast<limb *>(__builtin_alloca(size_t(W + 3) * 8)), *Nm = static_cast<limb *>(__builtin_alloca(size_t(W + 3) * 8));
    fmulh(X2, x, x, W);
    fmulh(Y2, y, y, W);
    S[W + 2] = core::add_n(S, X2, Y2, size_t(W + 2));
    const fx Sf = fx_of(S, W + 3, W, false);
    if (sv) {
        fmulh(Nm, x, y, W);
        Nm[W + 2] = shl1(Nm, Nm, W + 2);
    } else {
        Nm[W + 2] = 0;
        (void)core::sub_n(Nm, X2, Y2, size_t(W + 2));   // (theta <= pi / 8: x > y)
    }
    limb *out = sv ? sv : cv;
    const fx Nf = fx_of(Nm, W + 3, W, false);
    for (int64_t j = 0; j <= W; ++j) out[j] = 0;
    if (fp::len(Nf.ns)) {
        limb *q = static_cast<limb *>(__builtin_alloca(size_t(W + 4) * 8));
        const fxr rq = sbn4_fp_div(q, &Nf, &Sf, -64 * (W + 1) + 2);
        const int64_t nq = fp::len(rq.ns), g = rq.e - nq;   // q's limb i at position g + i; out's limb j at j - W
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t jj = g + i + W;
            if (jj >= 0 && jj <= W) out[jj] = q[i];
        }
    }
}

// z on grid L2 from y (W + 1 limbs: units on top, magnitude, units B^-W = B^(L2 - 1)), sign neg: the guard limb dropped,
// at most k limbs (above: B^k - 1), normalized
fxr cut(limb *z, const limb *y, int64_t W, int64_t L2, int64_t k, bool neg) noexcept {
    int64_t m = W;   // limbs 1 .. W of y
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

// sin (want_sin) or cos of x on grid L2 at k limbs
fxr sin_cos_run(limb *z, const fx &x, int64_t L2, int64_t k, bool want_sin) noexcept {
    const int64_t W = 1 - L2;
    limb *v = static_cast<limb *>(__builtin_alloca(size_t(W + 1) * 8));
    limb *y = static_cast<limb *>(__builtin_alloca(size_t(W + 1) * 8));
    const reduced rd = reduce_pi2(x, W, v);
    const bool xneg = x.ns & fp::sign_bit, s = rd.flip;
    // sin x: [s sin v, cos v, -s sin v, -cos v][a]; cos x: [cos v, -s sin v, -cos v, s sin v][a]; x < 0: sin flips
    const int a = rd.a;
    bool use_sin, neg;
    if (want_sin) {
        use_sin = !(a & 1);
        neg = a == 0 ? s : a == 1 ? false : a == 2 ? !s : true;
        neg ^= xneg;
    } else {
        use_sin = a & 1;
        neg = a == 0 ? false : a == 1 ? !s : a == 2 ? true : s;
    }
    sin_cos_v(v, W, use_sin ? y : nullptr, use_sin ? nullptr : y);
    return cut(z, y, W, L2, k, neg);
}

// ---- atan's fixed sizes W <= FIXED_W (section 5): X in [1/4, 1/2), 0 <= Y <= X (W fraction limbs), the vectoring
// branch-free and exact on fixed arrays (FLINT's atan depths), t' = Y / X (one division), atan t' by the alternating
// tapered Horner on inv_odd; out (W + 1 limbs, the units on top) = atan(Y / X) ----
constexpr int AFIXED_W = 12;   // (to 32 the generic vectoring's series is faster: measured 2026-11-05, k 12 .. 31)
constexpr int ra_fixed(int W) noexcept {
    constexpr int t[] = {12, 12, 16, 20, 18, 20, 19};   // (FLINT impl.h:979 from W = 4; W = 2, 3 deeper as sin's)
    return W <= 7 ? t[W - 1] : 32;
}
// atan t' / t' = sum_(j <= N) (-u)^j / (2j + 1), u = t'^2 < 2^-Ru: the alternating tapered Horner at compile time (step j
// on the top W - floor(j Ru / 64) limbs), the tail below t'^(2N + 3) <= 2^-(64 W + 4) for t' < 2^-(R - 1)
template <int W, int R>
struct atan_ser {
    static constexpr int Ru = 2 * (R - 1);
    static constexpr int N = [] {
        int n = 0;
        while ((2 * n + 3) * (R - 1) < 64 * W + 4) ++n;
        return n;
    }();
    static_assert(N < tab::inv_odd_count, "fp trig: atan's odd reciprocals within the table");
    static constexpr int w(int j) {
        const int v = W - (j * Ru) / 64;
        return v < 1 ? 1 : v;
    }
    template <int j>
    static inline void step(limb *H, const limb *u) noexcept {   // H_j = c_j - u H_(j+1)
        constexpr int wj = w(j), wp = w(j + 1);
        for (int i = W - wj; i < W - wp; ++i) H[i] = 0;
        limb q[W];
        mhi<wj>(q, u + (W - wj), H + (W - wj));
        (void)core::sub_n(H + (W - wj), tab::inv_odd[j] + (tab::loglev_limbs - wj), q, size_t(wj));
        if constexpr (j > 0) step<j - 1>(H, u);
    }
    static inline void run(limb *H, const limb *u) noexcept {
        constexpr int wN = w(N);
        for (int i = 0; i < W - wN; ++i) H[i] = 0;
        for (int i = 0; i < wN; ++i) H[W - wN + i] = tab::inv_odd[N][tab::loglev_limbs - wN + i];
        if constexpr (N > 0) step<N - 1>(H, u);
    }
};
template <int W>
void atan_fixed(const limb *Xi, const limb *Yi, limb *out) noexcept {
    constexpr int R = ra_fixed(W);
    static_assert(R < 64);
    limb X[W + 1], Y[W + 1];
    for (int j = 0; j < W; ++j) X[j] = Xi[j], Y[j] = Yi[j];
    X[W] = Y[W] = 0;
    uint64_t used = 0;
    int extra = 0;
    auto step = [&](int s) {   // Y >= X 2^-s: (X, Y) <- (X + Y 2^-s, Y - X 2^-s), branch-free; returns the mask
        limb Xs[W], Ys[W], d[W];
        for (int j = 0; j < W; ++j) Xs[j] = (X[j] >> s) | (X[j + 1] << (64 - s)), Ys[j] = (Y[j] >> s) | (Y[j + 1] << (64 - s));
        unsigned long long b = 0;
        for (int j = 0; j < W; ++j) d[j] = __builtin_subcll(Y[j], Xs[j], b, &b);
        const limb m = limb(b) - 1;
        unsigned long long c = 0;
        for (int j = 0; j < W; ++j) {
            Y[j] = (d[j] & m) | (Y[j] & ~m);
            X[j] = __builtin_addcll(X[j], Ys[j] & m, c, &c);
        }
        return m;
    };
    for (int i = 1; i <= R; ++i) used |= (step(i) & 1) << (i - 1);
    for (int e = 0; e < 2; ++e) extra += int(step(R) & 1);
    // the angle's sum
    limb acc[W + 1];
    for (int j = 0; j <= W; ++j) acc[j] = 0;
    auto add_row = [&](int i) {
        const limb *A = arow(i, W);
        unsigned long long c = 0;
        for (int j = 0; j < W; ++j) acc[j] = __builtin_addcll(acc[j], A[j], c, &c);
        acc[W] += c;
    };
    for (uint64_t m = used; m; m &= m - 1) add_row(__builtin_ctzll(m) + 1);
    for (int e = 0; e < extra; ++e) add_row(R);
    // t' = Y / X at W fraction limbs
    int64_t ny = W;
    while (ny && !Y[ny - 1]) --ny;
    if (ny) {
        int64_t nx = W;
        while (!X[nx - 1]) --nx;
        const fx Yf{Y, ny - W, uint64_t(ny)}, Xf{X, nx - W, uint64_t(nx)};
        limb q[W + 4], t[W];
        const fxr r = sbn4_fp_div(q, &Yf, &Xf, -64 * W + 2);
        for (int j = 0; j < W; ++j) t[j] = 0;
        const int64_t nq = fp::len(r.ns), g = r.e - nq;
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t jj = g + i + W;
            if (jj >= 0 && jj < W) t[jj] = q[i];
        }
        int lt = 0;
        {
            int i = W - 1;
            while (i >= 0 && !t[i]) --i, lt += 64;
            lt += i >= 0 ? __builtin_clzll(t[i]) : 0;
        }
        if (lt < 64 * W) {
            SBN4_CHECKED_INVARIANT(lt >= R - 1, "fp trig: atan's rest below 2^-(R - 1)");
            limb u[W], H[W], p[W];
            mhi<W>(u, t, t);
            atan_ser<W, R>::run(H, u);
            mhi<W>(p, t, H);   // t' H
            unsigned long long c = 0;
            for (int j = 0; j < W; ++j) acc[j] = __builtin_addcll(acc[j], p[j], c, &c);
            acc[W] += c;
        }
    }
    for (int j = 0; j <= W; ++j) out[j] = acc[j];
}
using afixed_fn = void (*)(const limb *, const limb *, limb *) noexcept;
template <size_t... I>
constexpr std::array<afixed_fn, sizeof...(I)> afixed_table(std::index_sequence<I...>) noexcept {
    return {atan_fixed<int(I) + 1>...};
}
constexpr auto afixed_fns = afixed_table(std::make_index_sequence<AFIXED_W>{});
static_assert(AFIXED_W <= tab::loglev_limbs);

// ---- atan (sections 5, 6): atan(Y / X) for 0 <= Y <= X (W + 2 limbs each, the units at index W; X >= 1/B) into
// out (W + 1 limbs, the units on top) ----
void vector_angle(limb *X, limb *Y, int64_t W, limb *out) noexcept {
    const int R = depth_of(W);
    const int64_t n = W + 2;
    limb *sx = static_cast<limb *>(__builtin_alloca(size_t(n) * 8)), *sy = static_cast<limb *>(__builtin_alloca(size_t(n) * 8));
    limb *acc = static_cast<limb *>(__builtin_alloca(size_t(W + 2) * 8));
    for (int64_t j = 0; j < W + 2; ++j) acc[j] = 0;
    for (int i = 1; i <= R; ++i) {
        // Y >= X 2^-i ?
        for (int64_t j = 0; j < n; ++j) sx[j] = shr_at(X, n, i, j);
        if (cmp_n(Y, sx, n) < 0) continue;
        for (int64_t j = 0; j < n; ++j) sy[j] = shr_at(Y, n, i, j);
        (void)core::add_n(X, X, sy, size_t(n));
        (void)core::sub_n(Y, Y, sx, size_t(n));
        const limb c = core::add_n(acc, acc, arow(i, W), size_t(W));
        if (c) core::add_1(acc + W, 2, 1);
    }
    // t' = Y / X at grid -W - 1 (X = 1 exactly: Y itself), atan t' = t' A(t'^2)
    bool one = X[W] == 1 && !X[W + 1];
    for (int64_t j = 0; one && j < W; ++j) one = !X[j];
    const fx Xf = fx_of(X, n, W, false), Yf = fx_of(Y, n, W, false);
    if (fp::len(Yf.ns)) {
        limb *t = static_cast<limb *>(__builtin_alloca(size_t(W + 1) * 8));
        for (int64_t j = 0; j <= W; ++j) t[j] = 0;
        if (one) {
            std::memcpy(t, Y, size_t(W) * 8);
        } else {
            limb *q = static_cast<limb *>(__builtin_alloca(size_t(W + 4) * 8));
            const fxr r = sbn4_fp_div(q, &Yf, &Xf, -64 * (W + 1) + 2);
            const int64_t nq = fp::len(r.ns), g = r.e - nq;
            for (int64_t i = 0; i < nq; ++i) {
                const int64_t j = g + i + W;
                if (j >= 0 && j < W) t[j] = q[i];
            }
        }
        int64_t lz = 0;
        {
            int64_t i = W - 1;
            while (i >= 0 && !t[i]) --i, lz += 64;
            lz += i >= 0 ? __builtin_clzll(t[i]) : 0;
        }
        if (lz < 64 * W) {
            limb *u = static_cast<limb *>(__builtin_alloca(size_t(W + 1) * 8));
            limb *H = static_cast<limb *>(__builtin_alloca(size_t(W + 2) * 8));
            limb *p = static_cast<limb *>(__builtin_alloca(size_t(W + 2) * 8));
            core::mulhigh(u, t, t, size_t(W));
            const int64_t Ru = 2 * lz;
            const int64_t N0 = (64 * (W - 1) + 16 + Ru - 1) / Ru - 1;
            const int N = int(N0 < 0 ? 0 : N0), m = blocks_even(N);
            limb *ws = static_cast<limb *>(__builtin_alloca(size_t(series_ws(W, m)) * 8));
            xp::series_odd<true>(u, W, int(Ru > 0x7fffffff ? 0x7fffffff : Ru), N, m, H, ws,
                                 [](limb *r2, const limb *a, const limb *b, int64_t nn) { core::mulhigh(r2, a, b, size_t(nn)); });
            core::mulhigh(p, t, H, size_t(W));
            p[W] = 0;
            if (H[W]) (void)core::add_n(p, p, t, size_t(W));
            const limb c = core::add_n(acc, acc, p, size_t(W));
            acc[W] += c;
        }
    }
    std::memcpy(out, acc, size_t(W + 1) * 8);
}

// pi / 2 (c = 2) or pi (c = 4) at W fraction limbs and the units on top (W + 1 limbs; c floor(pi / 4 B^W), within c units)
void pi_mul(limb *o, int64_t W, int c) noexcept {
    const limb *p4 = tab::pi4 + (tab::pi_limbs - W);
    o[W] = core::mul_1(o, p4, size_t(W), limb(c));
}
// a >= b for nonnegative fx (zero: len 0)
bool fx_ge(const fx &a, const fx &b) noexcept {
    const int64_t na = fp::len(a.ns), nb = fp::len(b.ns);
    if (!nb) return true;
    if (!na) return false;
    if (a.e != b.e) return a.e > b.e;
    for (int64_t i = 1; i <= na || i <= nb; ++i) {
        const limb x = i <= na ? a.d[na - i] : 0, y = i <= nb ? b.d[nb - i] : 0;
        if (x != y) return x > y;
    }
    return true;
}
// out (W + 1 limbs, the units on top) = atan2(b, a) in [0, pi / 2] for a, b >= 0 (the magnitudes of a, b; not both
// zero): the larger scaled to its top limb at the units, the smaller with it (its limbs below B^-W dropped: relative
// B^-W of the larger), the vectoring of (larger, smaller), pi / 2 minus it when b > a (section 6)
void angle(const fx &a, const fx &b, int64_t W, limb *out) noexcept {
    for (int64_t j = 0; j <= W; ++j) out[j] = 0;
    if (!fp::len(b.ns)) return;
    if (!fp::len(a.ns)) {
        pi_mul(out, W, 2);
        return;
    }
    const bool swap = !fx_ge(a, b);
    const fx &A = swap ? b : a, &Bv = swap ? a : b;
    // both scaled by 2^s with A 2^s in [1/4, 1/2) as W fraction limbs (its top bit at bit 64 W - 2; the smaller's bits
    // below 2^-64W dropped: relative 2^-(64 W - 2) of the larger)
    const int64_t na = fp::len(A.ns), pa = 64 * (A.e - 1) + 63 - __builtin_clzll(A.d[na - 1]);
    const int64_t s = 64 * W - 2 - pa;
    const int64_t n = W + 2;
    limb *X = static_cast<limb *>(__builtin_alloca(size_t(n) * 8)), *Y = static_cast<limb *>(__builtin_alloca(size_t(n) * 8));
    auto fill = [&](limb *V, const fx &v) {   // V's limb j = bits [64 j, 64 j + 64) of floor(v 2^s B^... ) (V's units at W)
        const int64_t nv = fp::len(v.ns), off = s + 64 * (v.e - nv);   // v's bit 0 at V's bit off (V's bit 0 = 2^-64W)
        for (int64_t j = 0; j < n; ++j) {
            const int64_t b0 = 64 * j - off;   // v's bit at V's bit 64 j
            const int64_t li = b0 >= 0 ? b0 >> 6 : -((-b0 + 63) >> 6);
            const unsigned r = unsigned(b0 - 64 * li);
            const limb lo = li >= 0 && li < nv ? v.d[li] : 0, hi = li + 1 >= 0 && li + 1 < nv ? v.d[li + 1] : 0;
            V[j] = r ? (lo >> r) | (hi << (64 - r)) : lo;
        }
    };
    fill(X, A), fill(Y, Bv);
    if (W <= AFIXED_W) afixed_fns[size_t(W - 1)](X, Y, out);
    else vector_angle(X, Y, W, out);
    if (swap) {
        limb *P2 = static_cast<limb *>(__builtin_alloca(size_t(W + 1) * 8));
        pi_mul(P2, W, 2);
        (void)core::sub_n(out, P2, out, size_t(W + 1));
    }
}
fx abs_of(const fx &x) noexcept { return fx{x.d, x.e, x.ns & ~fp::sign_bit}; }

fxr atan_run(limb *z, const fx &x, int64_t L2, int64_t k) noexcept {
    const int64_t W = 1 - L2;
    limb *y = static_cast<limb *>(__builtin_alloca(size_t(W + 1) * 8));
    static const limb one_l = 1;
    angle(fx{&one_l, 1, 1}, abs_of(x), W, y);
    return cut(z, y, W, L2, k, x.ns & fp::sign_bit);
}
// atan2(y, x) (section 6): phi = atan2(|y|, |x|); x < 0: pi - phi; the sign of y
fxr atan2_run(limb *z, const fx &y, const fx &x, int64_t L2, int64_t k) noexcept {
    const int64_t W = 1 - L2;
    limb *o = static_cast<limb *>(__builtin_alloca(size_t(W + 1) * 8));
    angle(abs_of(x), abs_of(y), W, o);
    if (fp::len(x.ns) && (x.ns & fp::sign_bit)) {
        limb *P = static_cast<limb *>(__builtin_alloca(size_t(W + 1) * 8));
        pi_mul(P, W, 4);
        (void)core::sub_n(o, P, o, size_t(W + 1));
    }
    return cut(z, o, W, L2, k, fp::len(y.ns) && (y.ns & fp::sign_bit));
}
// c = sqrt(1 - x^2) for |x| < 1 into cb (relative B^-(W + 2): 1 - |x| exact, the product and the root relative, so the
// angles stay absolute B^-W near |x| = 1, section 7)
fx sqrt_one_minus(const fx &x, int64_t W, limb *cb) noexcept {
    const int64_t nx = fp::len(x.ns), lo = x.e - nx < 0 ? x.e - nx : 0;   // the exact difference's grid
    const int64_t nd = 1 - lo + 1;
    limb *d1 = static_cast<limb *>(__builtin_alloca(size_t(nd + 2) * 8)), *d2 = static_cast<limb *>(__builtin_alloca(size_t(nd + 2) * 8));
    static const limb one_l = 1;
    const fx one{&one_l, 1, 1}, ax = abs_of(x);
    const fxr a = sbn4_fp_sub(d1, &one, &ax, 64 * lo);   // 1 - |x| exact (grid lo)
    const fxr b = sbn4_fp_add(d2, &one, &ax, 64 * lo);   // 1 + |x| exact
    const fx A{d1, a.e, a.ns}, Bp{d2, b.e, b.ns};
    const int64_t gtop = A.e + Bp.e, lg = 64 * (gtop - (W + 4)) + 2;
    // (the product's room: mul_need, the full ka + kb limbs where the shape is the full product)
    limb *g = static_cast<limb *>(__builtin_alloca(size_t(fp::mul_need(A, Bp, lg) + 2) * 8));
    const fxr r = sbn4_fp_mul(g, &A, &Bp, lg);
    const fx G{g, r.e, r.ns};
    const fxr c = sbn4_fp_sqrt(cb, &G, 64 * (((G.e + 1) >> 1) - (W + 3)) + 2);
    return fx{cb, c.e, c.ns};
}
fxr asin_acos_run(limb *z, const fx &x, int64_t L2, int64_t k, bool acos_) noexcept {
    const int64_t W = 1 - L2;
    limb *o = static_cast<limb *>(__builtin_alloca(size_t(W + 1) * 8));
    limb *cb = static_cast<limb *>(__builtin_alloca(size_t(W + 8) * 8));
    const fx ax = abs_of(x);
    bool unit = ax.e == 1 && ax.d[fp::len(ax.ns) - 1] == 1;   // |x| = 1 (|x| <= 1: then exactly)
    fx c{cb, 0, 0};
    if (!unit) c = sqrt_one_minus(x, W, cb);
    const bool neg = x.ns & fp::sign_bit;
    if (!acos_) {   // asin: atan2(|x|, c), the sign of x
        angle(c, ax, W, o);
        return cut(z, o, W, L2, k, neg);
    }
    angle(ax, c, W, o);   // acos |x| = atan2(c, |x|); x < 0: pi - it
    if (neg) {
        limb *P = static_cast<limb *>(__builtin_alloca(size_t(W + 1) * 8));
        pi_mul(P, W, 4);
        (void)core::sub_n(o, P, o, size_t(W + 1));
    }
    return cut(z, o, W, L2, k, false);
}

// ---- tan (section 8): v reduced; the full angle v greedily by atan(2^-i), (1, tan r) rotated back: tan v = y / x,
// cot v = x / y (one division); tan |x| = s tan v (a even), -s cot v (a odd) ----
// the top of |tan x|'s limb exponent (kernel.hpp's tan_need): |x| < 1: x.e, + 1 when tan(1) |x| may reach B^x.e; else
// by the reduction at P limbs (doubling until v's leading limb is resolved): a even 0 (tan v < 1), a odd lz + 1 (cot v
// < 1 / v < B^(lz + 1), v's top nonzero limb at least 2 B^-(lz + 1)), else lz + 2; lz_out: v's zero limbs (a odd)
int64_t tan_top_lz(const fx &x, int64_t *lz_out) noexcept {
    if (lz_out) *lz_out = 0;
    if (x.e <= 0) {
        const double t = double(x.d[fp::len(x.ns) - 1]);
        return x.e + (t * 1.5574077246549023 * (1 + 0x1p-40) >= 0x1p64 ? 1 : 0);
    }
    for (int64_t P = 4;; P *= 2) {
        limb *v = static_cast<limb *>(__builtin_alloca(size_t(P) * 8));
        const reduced rd = reduce_pi2(x, P, v);
        if (!(rd.a & 1)) return 0;
        int64_t i = P - 1;
        while (i >= 0 && !v[i]) --i;
        const int64_t lz = P - 1 - i;
        if (i >= 0 && lz + 3 <= P) {
            if (lz_out) *lz_out = lz;
            return v[i] >= 2 ? lz + 1 : lz + 2;
        }
        if (P > (int64_t(1) << 20)) {   // (v below B^-2^20: out of any S tier's reach)
            if (lz_out) *lz_out = P;
            return P;
        }
    }
}
fxr tan_run(limb *z, const fx &x, int64_t L2, int64_t k, int64_t lz) noexcept {
    // working limbs: tan v (a even) absolute B^(L2 - 1); cot v (a odd) needs v relative: W = 1 - L2 + 2 lz + 2
    // (cot v = 1 / v nearly: v relative B^-(k + 2), so W = lz + k + 2 = 2 lz + 3 - L2 or one more; near a pole L2 > 0
    // and 1 - L2 alone would not be a width: the parity from 2 limbs at least)
    const int64_t W0 = 1 - L2 > 2 ? 1 - L2 : 2;
    limb *v = static_cast<limb *>(__builtin_alloca(size_t(W0 + 2 * lz + 4) * 8));
    reduced rd = reduce_pi2(x, W0, v);
    int64_t W = W0;
    if (rd.a & 1) {
        W = (1 - L2) + 2 * lz + 2;
        if (W < W0) W = W0;
        rd = reduce_pi2(x, W, v);
    }
    const bool odd = rd.a & 1, s = rd.flip;
    const bool neg = (odd ? !s : s) != bool(x.ns & fp::sign_bit);   // tan|x| = s tan v or -s cot v; x < 0 flips
    int64_t lzv = 0;
    {
        int64_t i = W - 1;
        while (i >= 0 && !v[i]) --i, lzv += 64;
        lzv += i >= 0 ? __builtin_clzll(v[i]) : 0;
    }
    limb *q = static_cast<limb *>(__builtin_alloca(size_t(k + 4) * 8));
    auto finish = [&](const fx &num, const fx &den) -> fxr {   // num / den at grid L2 - 1, cut to L2 (at most k limbs)
        if (!fp::len(num.ns)) return fxr{0, 0};
        const fxr r = sbn4_fp_div(q, &num, &den, 64 * (L2 - 1) + 2);
        const int64_t nq = fp::len(r.ns), g = r.e - nq;
        int64_t m = r.e - L2;
        if (!nq || m <= 0) return fxr{0, 0};
        if (m > k) {
            for (int64_t i = 0; i < k; ++i) z[i] = ~limb(0);
            return fxr{L2 + k, uint64_t(k) | (neg ? fp::sign_bit : 0)};
        }
        for (int64_t i = 0; i < m; ++i) {
            const int64_t at = L2 + i - g;
            z[i] = at >= 0 && at < nq ? q[at] : 0;
        }
        while (m && !z[m - 1]) --m;
        return m ? fxr{L2 + m, uint64_t(m) | (neg ? fp::sign_bit : 0)} : fxr{0, 0};
    };
    if (W <= FIXED_W && lzv < r_fixed(int(W))) {
        limb *Nm = static_cast<limb *>(__builtin_alloca(size_t(W + 2) * 8)), *Dn = static_cast<limb *>(__builtin_alloca(size_t(W + 2) * 8));
        tfixed_fns[size_t(W - 1)](v, odd ? 3 : 2, Nm, Dn);
        return finish(fx_of(Nm, W + 2, W + 1, false), fx_of(Dn, W + 2, W + 1, false));
    }
    // the full-angle greedy on v (v <= pi / 4 < 2 A_1)
    const int R = depth_of(W);
    uint64_t used[USED_WORDS] = {};
    limb *th = static_cast<limb *>(__builtin_alloca(size_t(W + 1) * 8));
    std::memcpy(th, v, size_t(W) * 8);
    const int extra = R <= 64 * (W - 2) ? reduce_window(th, W, 1, R, used) : reduce_greedy(th, W, 1, R, used);
    // u = tan r = sin r / cos r by the series (r < 2^-R): one division here, the rotation's later
    int64_t lr = 0;
    {
        int64_t i = W - 1;
        while (i >= 0 && !th[i]) --i, lr += 64;
        lr += i >= 0 ? __builtin_clzll(th[i]) : 0;
    }
    const int64_t n = W + 1;
    limb *u = static_cast<limb *>(__builtin_alloca(size_t(6 * (W + 3)) * 8));
    limb *S1 = u + (W + 3), *G1 = S1 + (W + 3), *xv = G1 + (W + 3), *yv = xv + (W + 3), *t3 = yv + (W + 3);
    for (int64_t j = 0; j <= W; ++j) xv[j] = yv[j] = 0;
    xv[W] = 1;
    if (lr < 64 * W) {   // (x, y) = (cos r, sin r)
        core::mulhigh(u, th, th, size_t(W));
        sin_cos_series(u, W, 2 * lr, S1, G1);
        core::mulhigh(yv, th, S1, size_t(W));
        if (S1[W]) (void)core::add_n(yv, yv, th, size_t(W));
        core::mulhigh(t3, u, G1, size_t(W));
        if (G1[W]) (void)core::add_n(t3, t3, u, size_t(W));
        shr1(t3, t3, W);
        { const limb b = core::sub_n(xv, xv, t3, size_t(W)); xv[W] -= b; }
    }
    for (int e = 0; e < extra; ++e) rotate(xv, yv, n, R);
    for (int i = R; i >= 1; --i)
        if (used_at(used, i)) rotate(xv, yv, n, i);
    // tan v = y / x, cot v = x / y at grid L2 - 1
    const fx Xf = fx_of(xv, n, W, false), Yf = fx_of(yv, n, W, false);
    return odd ? finish(Xf, Yf) : finish(Yf, Xf);
}

// x -+ x^3 / d3 on grid L2 - 1 (|x| < 2^-z, 5 z >= -64 L2 + 8: the next term below 2^(64 L2 - 8) / 2), then cut to L2
// (log.cpp's log1p tiny path on fp products: x^3 extended down to grid G before the division)
fxr tiny3(limb *z, const fx &x, int64_t L2, int64_t k, limb d3, bool plus = false) noexcept {
    const int64_t G = L2 - 1, lg = 64 * G + 2, nx = fp::len(x.ns);
    const int64_t cap = 3 * (nx + k) + 16;
    limb *buf = static_cast<limb *>(__builtin_alloca(size_t(4 * cap) * 8));
    limb *b2 = buf, *b3 = b2 + cap, *b3s = b3 + cap, *s1 = b3s + cap;
    fxr r = sbn4_fp_sqr(b2, &x, lg);
    const fx X2{b2, r.e, r.ns};
    fx X3s{b3s, 0, 0};
    if (fp::len(X2.ns)) {
        r = sbn4_fp_mul(b3, &X2, &x, lg);
        const fx X3{b3, r.e, r.ns};
        if (const int64_t n3 = fp::len(X3.ns)) {
            const int64_t g3 = X3.e - n3, pad = g3 > G ? g3 - G : 0, nt = n3 + pad;
            for (int64_t i = 0; i < pad; ++i) b3s[i] = 0;
            std::memcpy(b3s + pad, X3.d, size_t(n3) * 8);
            xp::div1(b3s, b3s, nt, d3);
            int64_t n6 = nt, e3 = X3.e;
            while (n6 && !b3s[n6 - 1]) --n6, --e3;
            if (n6) X3s = fx{b3s, e3, uint64_t(n6) | ((plus ? X3.ns : X3.ns ^ fp::sign_bit) & fp::sign_bit)};   // -+ x^3 / d3
        }
    }
    fxr s = {x.e, x.ns};
    const limb *sd = x.d;
    if (fp::len(X3s.ns)) {
        s = sbn4_fp_add(s1, &x, &X3s, lg - 1);
        sd = s1;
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

}  // namespace

extern "C" fxr sbn4_fp_sin(limb *z, const fx *xp, int64_t leps) noexcept {
    const fx x = *xp;
    const int64_t k = fp::sin_need(x, leps);
    if (k <= 0) return fxr{0, 0};
    if (fp::trig_tiny(x, leps)) return tiny3(z, x, (leps - 2) >> 6, k, 6);
    return sin_cos_run(z, x, (leps - 2) >> 6, k, true);
}
extern "C" fxr sbn4_fp_cos(limb *z, const fx *xp, int64_t leps) noexcept {
    const fx x = *xp;
    const int64_t k = fp::cos_need(x, leps);
    if (k <= 0) return fxr{0, 0};
    return sin_cos_run(z, x, (leps - 2) >> 6, k, false);
}
extern "C" fxr sbn4_fp_atan(limb *z, const fx *xp, int64_t leps) noexcept {
    const fx x = *xp;
    const int64_t k = fp::atan_need(x, leps);
    if (k <= 0) return fxr{0, 0};
    if (fp::trig_tiny(x, leps)) return tiny3(z, x, (leps - 2) >> 6, k, 3);
    return atan_run(z, x, (leps - 2) >> 6, k);
}
extern "C" fxr sbn4_fp_atan2(limb *z, const fx *yp, const fx *xp, int64_t leps) noexcept {
    const fx y = *yp, x = *xp;
    const int64_t k = fp::atan2_need(y, x, leps);
    if (k <= 0) return fxr{0, 0};
    return atan2_run(z, y, x, (leps - 2) >> 6, k);
}
extern "C" fxr sbn4_fp_asin(limb *z, const fx *xp, int64_t leps) noexcept {
    const fx x = *xp;
    const int64_t k = fp::asin_need(x, leps);
    if (k <= 0) return fxr{0, 0};
    if (fp::trig_tiny(x, leps)) return tiny3(z, x, (leps - 2) >> 6, k, 6, true);
    return asin_acos_run(z, x, (leps - 2) >> 6, k, false);
}
extern "C" fxr sbn4_fp_acos(limb *z, const fx *xp, int64_t leps) noexcept {
    const fx x = *xp;
    const int64_t k = fp::acos_need(x, leps);
    if (k <= 0) return fxr{0, 0};
    return asin_acos_run(z, x, (leps - 2) >> 6, k, true);
}
extern "C" int64_t sbn4_fp_tan_top(const fx *xp, int64_t *lz) noexcept { return tan_top_lz(*xp, lz); }
extern "C" fxr sbn4_fp_tan(limb *z, const fx *xp, int64_t leps) noexcept {
    const fx x = *xp;
    int64_t lz = 0;
    const int64_t top = tan_top_lz(x, &lz), L2 = (leps - 2) >> 6, k = top - L2;
    if (k <= 0) return fxr{0, 0};
    if (fp::trig_tiny(x, leps)) return tiny3(z, x, L2, k, 3, true);
    return tan_run(z, x, L2, k, lz);
}
