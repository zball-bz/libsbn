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
#include <cstring>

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

// The reduction depth R by W (FLINT's ladder for its bitwise log, _mp_real_log1p_bitwise_rs_r_tab: a start, to be
// measured) and the series' block size by its terms
constexpr int depth_of(int64_t W) noexcept {
    return W < 19 ? 32 : W < 58 ? 64 : W < 120 ? 128 : W < 300 ? 192 : W < 520 ? 256 : 320;
}
constexpr int block_of(int N) noexcept {
    int m = 2;
    while ((m + 1) * (m + 1) <= N + 1 && m < 8) ++m;
    return m > N + 1 ? N + 1 : m;
}
// The terms N of atanh(t) / t for u = t^2 < 2^-Ru at W fraction limbs: (N + 1) Ru >= 64 W + 4 (the tail below 2^-(64 W +
// 3): u^(N+1) / (1 - u))
constexpr int terms_of(int64_t W, int64_t Ru) noexcept {
    const int64_t N = (64 * W + 4 + Ru - 1) / Ru - 1;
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
        const int m = block_of(N);
        limb *ws = static_cast<limb *>(__builtin_alloca(size_t(series_ws(Wr, m)) * 8));
        xp::series_odd(u, Wr, int(Ru > 0x7fffffff ? 0x7fffffff : Ru), N, m, H, ws,
                       [](limb *r, const limb *x, const limb *y, int64_t n) { core::mulhigh(r, x, y, size_t(n)); });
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
    // ---- the reduction (sections 2, 4): X on F = W + 2 fraction limbs and the units limb ----
    SBN4_INVARIANT(W + 2 <= tab::log1p2_limbs, "fp log: W within the table");
    const int64_t F = W + 2;
    limb *X = static_cast<limb *>(__builtin_alloca(size_t(F + 2) * 8));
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
    // the decisions (section 2.1) on the top ws limbs: D_s = X_s - P_s, accept i when D_s >= P_s >> i
    uint64_t used[(RMAX + 63) / 64] = {};
    int extra = 0;
    {
        constexpr int WS = (RMAX + 64) / 64 + 2;
        int ws = (R + 64) / 64 + 2;
        if (ws > F + 1) ws = int(F + 1);
        limb Ps[WS] = {}, Ds[WS], Q[WS];
        Ps[ws - 1] = 1;
        for (int j = 0; j < ws; ++j) Ds[j] = X[F + 1 - ws + j];
        Ds[ws - 1] -= 1;
        auto shr = [&](int i) {   // Q = Ps >> i
            const int qq = i >> 6;
            const unsigned b = unsigned(i & 63);
            for (int j = 0; j < ws; ++j) {
                const int s0 = j + qq;
                const limb l0 = s0 < ws ? Ps[s0] : 0, l1 = s0 + 1 < ws ? Ps[s0 + 1] : 0;
                Q[j] = b ? (l0 >> b) | (l1 << (64 - b)) : l0;
            }
        };
        auto ge = [&]() {   // Ds >= Q
            for (int j = ws - 1; j >= 0; --j)
                if (Ds[j] != Q[j]) return Ds[j] > Q[j];
            return true;
        };
        auto take = [&]() {
            core::sub_n(Ds, Ds, Q, size_t(ws));
            core::add_n(Ps, Ps, Q, size_t(ws));
        };
        for (int i = i0; i <= R; ++i) {
            shr(i);
            if (ge()) {
                take();
                used[(i - 1) >> 6] |= uint64_t(1) << ((i - 1) & 63);
            }
        }
        for (;;) {
            shr(R);
            if (!ge() || extra >= 8) break;
            take();
            ++extra;
        }
    }
    // P exactly (to F fraction limbs) by shift-adds in ascending i on its significant limbs (section 2.2)
    limb *P = static_cast<limb *>(__builtin_alloca(size_t(F + 2) * 8));
    for (int64_t j = 0; j < F; ++j) P[j] = 0;
    P[F] = 1;
    int64_t bits = 0;
    auto grow = [&](int i) {
        bits += i;
        int64_t w = (bits + 63) / 64 + 1;
        if (w > F + 1) w = F + 1;
        shift_add(P + (F + 1 - w), w, i);
    };
    for (int i = i0; i <= R; ++i)
        if (used[(i - 1) >> 6] >> ((i - 1) & 63) & 1) grow(i);
    for (int e = 0; e < extra; ++e) grow(R);
    // D = X - P (signed), S = X + P
    limb *Dm = static_cast<limb *>(__builtin_alloca(size_t(F + 2) * 8));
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
    // y_G = E log 2 + sum L_i - L_pre + 2 atanh(t) on W + 2 limbs (|y_G| < 2^62 B^W)
    const int64_t NA = W + 2;
    limb *acc = static_cast<limb *>(__builtin_alloca(size_t(NA + W + 4) * 8));
    for (int64_t j = 0; j < NA; ++j) acc[j] = 0;
    limb *tmp = acc + NA;
    if (E) {   // |E| floor(log 2 B^(W + 1)) / B: one limb dropped (|E| < 2^62: within 1/4 unit)
        const limb ae = limb(E < 0 ? -E : E);
        tmp[W + 1] = core::mul_1(tmp, tab::ln2 + (tab::ln2_limbs - (W + 1)), size_t(W + 1), ae);
        acc_add(acc, NA, tmp + 1, W + 1, E < 0);
    }
    for (int i = i0; i <= R; ++i)
        if (used[(i - 1) >> 6] >> ((i - 1) & 63) & 1) acc_add(acc, NA, lrow(i, W), W, false);
    for (int e = 0; e < extra; ++e) acc_add(acc, NA, lrow(R, W), W, false);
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
