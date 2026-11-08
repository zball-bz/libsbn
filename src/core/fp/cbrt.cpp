// SPDX-License-Identifier: LGPL-3.0-or-later
// fp kernel cube root (contract: src/core/fp/kernel.hpp; docs/proofs/fp-cbrt.md; docs/design/functions.md 4.1, 7 step 2):
// z = cbrt(x) within 2^leps, x of either sign (cbrt(-x) = -cbrt(x)), k = cbrt_need(x, leps) <= cbrt_max_limbs result
// limbs at grid L2 = floor((leps - 2) / 64), the top one nonzero. Fixed point on the core products (core::mulhigh, the
// S-tier full product sbn4_fp_full), the machine stack only, never fails.
//
// Scaling (proof section 1). x = (-1)^s a', a' = D B^(e' - n) in [1, B^3) after m = floor((e - 1) / 3) limbs of exponent
// (e' = e - 3m in {1, 2, 3}), a' in [2^(bt-1), 2^bt). u = ceil(bt / 3) in [1, 64]: a = a' 2^(-3u) in [1/8, 1), c = cbrt(a)
// in [1/2, 1), and the result Z = cbrt(a') B^(k-1) = c 2^P with P = 64 k - s, s = 64 - u: P is the result's bit
// length. A = floor(a B^NA), NA = ceil((P + 8) / 64) limbs (2 at least).
//
// Inverse cube root (section 2). v = y / 2 in (1/2, 1], y = a^(-1/3) (1 + eps), as a fraction of L limbs. Step at L
// limbs: E = 1 - 8 a v^3 (= 1 - a y^3), v' = v + (v / 3) E, the products exact or high: |eps'| <= 2.0001 eps^2 +
// 2^-(64 L - 4.34) for |eps| <= 2^-40. The levels: Ry = ceil((P + 5) / 2) bits, then c_(j+1) = ceil((c_j + 1.05) / 2),
// each at L = ceil((c_j + 10) / 64) limbs. The seed (a table's cubic and a Halley step in binary64, about 52 bits) is not
// trusted: its first step's residual certifies it (|eps0| <= (|E0| + 40 B^-L) / 2.99), a seed it does not certify steps
// again, and one off by more than 1/8 is replaced by a per-octave constant.
//
// The root (section 3, Karp-Markstein): U = v^2, c0 = 4 a U at H limbs, r = a - c0^3 (c0^2 exact; c0^3 exact or its
// window by the middle product from H = 12), c = c0 + 4 r (U / 3) at NA limbs: |c - cbrt(a)| < 0.322 units of Z;
// Z = floor(c 2^P) within 1.322 units, inside the contract's 4. c is clamped into [1/2, 1 - B^-NA] (cbrt(a) lies there).
//
// Paths: P <= 386 (k <= 6) the fixed sizes (sections 2.5, 3: one or two steps, l0 kernels, the entry's frame 920 B); above,
// the general path (its buffers one alloca sized by k). Above 512 limbs: plan/fp.cpp (section 7).
#include "core/fp/kernel.hpp"
#include "core/word.hpp"
#include "core/x86_64/gen/mulfull.hpp"
#include "core/x86_64/gen/mulhigh_l0.hpp"
#include <cmath>
#include <cstring>

// CBRT_FORCE builds (tests/gate/fp_cbrt_forced_gate.cpp, ahead of the archive's copy) skew the seed by the relative
// sbn4_fp_cbrt_skew and count the paths: [0] a fixed path refused (the seed not certified), [1] the general path's
// uncertified step, [2] its per-octave seed, [3] a certificate short of its target, [4] c0 = 1 - B^-H, [5] c over,
// [6] c under 1/2, [7] the middle-product residual, [8 + i] the fixed path i (fixed_any's order). Normal builds compile
// both away.
#ifdef CBRT_FORCE
extern "C" {
double sbn4_fp_cbrt_skew = 0;
long sbn4_fp_cbrt_cnt[24];
}
#define CB_CNT(i) (++sbn4_fp_cbrt_cnt[i])
#define CB_SKEW(v) ((v) * (1.0 + sbn4_fp_cbrt_skew))
#else
#define CB_CNT(i) ((void)0)
#define CB_SKEW(v) (v)
#endif

extern "C" void sbn4_fp_full(sbn4::fp::limb *z, const sbn4::fp::limb *a, int64_t an, const sbn4::fp::limb *b,
                             int64_t bn) noexcept;

namespace {

namespace fp = sbn4::fp;
namespace core = sbn4::core;
using fp::fx;
using fp::fxr;
using fp::limb;
using u128 = unsigned __int128;


// r = floor(a / 3) (n limbs; r may equal a): rem B + a_i = 3 (rem M + a_i / 3) + rem + a_i mod 3, M = (B - 1) / 3
inline void div3(limb *r, const limb *a, int64_t n) noexcept {
    constexpr limb M = 0x5555555555555555ull;
    limb rem = 0;
    for (int64_t i = n - 1; i >= 0; --i) {
        const limb ai = a[i], q0 = ai / 3, t = rem + (ai - 3 * q0), c = t >= 3;
        r[i] = rem * M + q0 + c;
        rem = t - 3 * c;
    }
}

// z (k limbs) = floor(Cf / 2^sh), Cf of NA limbs, 0 <= sh < 128, k + floor(sh / 64) <= NA
inline void emit(limb *z, int64_t k, const limb *Cf, int64_t NA, int64_t sh) noexcept {
    const int64_t q = sh >> 6;
    const unsigned b = unsigned(sh & 63);
    for (int64_t i = 0; i < k; ++i) {
        const limb hi = i + q + 1 < NA ? Cf[i + q + 1] : 0;
        z[i] = b ? (Cf[i + q] >> b) | (hi << (64 - b)) : Cf[i + q];
    }
}

// 2^e in binary64, -1022 <= e <= 1023
inline double pow2(int64_t e) noexcept { return __builtin_bit_cast(double, uint64_t(e + 1023) << 52); }

// the leading zero bits of the fraction (S, n limbs): S < B^n 2^-z; 64 n for zero
inline int64_t lead_zeros(const limb *S, int64_t n) noexcept {
    for (int64_t i = n - 1; i >= 0; --i)
        if (S[i]) return 64 * (n - 1 - i) + int64_t(__builtin_clzll(S[i]));
    return 64 * n;
}

// One step at L limbs (section 2.2): v (lv limbs) to vn (L limbs). Returns the leading zero bits zE of |E| (|E| < 2^-zE),
// or -1 for 8 a v^3 >= 2 or 0 (vn = v then: a seed far off).
// ws: 8 L + 2 limbs.
int64_t step(const limb *A, int64_t NA, const limb *v, int64_t lv, int64_t L, limb *vn, limb *ws) noexcept {
    if (lv > L) {
        v += lv - L;
        lv = L;
    }
    limb *w2 = ws, *w3 = w2 + 2 * L, *T = w3 + 2 * L, *S = T + L, *vt = S + L, *dd = vt + L + 1, *v3 = dd + L;
    // v3 = floor(v B / 3) (lv + 1 limbs: v / 3 within B^-(lv+1); off the chain to E)
    v3[0] = 0;
    for (int64_t i = 0; i < lv; ++i) v3[i + 1] = v[i];
    div3(v3, v3, lv + 1);
    // w2 = v^2 exact (2 lv limbs), its top L limbs (zeros below when 2 lv < L)
    const int64_t n2 = 2 * lv, p2 = n2 < L ? L - n2 : 0;
    for (int64_t i = 0; i < p2; ++i) w2[i] = 0;
    sbn4_fp_full(w2 + p2, v, lv, v, lv);
    const limb *w2L = w2 + p2 + n2 - L;
    // w3 = w2L v exact (L + lv limbs), its top L; T = mulhigh(a, w3)
    sbn4_fp_full(w3, w2L, L, v, lv);
    core::mulhigh(T, A + (NA - L), w3 + lv, size_t(L));
    // E = 1 - 8T: S = 8T mod B^L; 8T >= 1 (top bits 1): E = -S, else E = B^L - S
    const limb t3 = T[L - 1] >> 61;
    for (int64_t i = L - 1; i > 0; --i) S[i] = (T[i] << 3) | (T[i - 1] >> 61);
    S[0] = T[0] << 3;
    const bool eneg = t3 == 1;
    bool zero_s = true;
    for (int64_t i = 0; i < L; ++i) zero_s &= S[i] == 0;
    if (t3 >= 2 || (t3 == 0 && zero_s)) {
        for (int64_t i = 0; i < L - lv; ++i) vn[i] = 0;
        std::memcpy(vn + (L - lv), v, size_t(lv) * 8);
        return -1;
    }
    if (!eneg) {   // B^L - S (S != 0)
        int64_t i = 0;
        while (S[i] == 0) ++i;
        S[i] = -S[i];
        for (++i; i < L; ++i) S[i] = ~S[i];
    }
    // vn = v (padded to L) +- mulhigh(v3_top, |E|) on |E|'s nE significant limbs
    for (int64_t i = 0; i < L - lv; ++i) vn[i] = 0;
    for (int64_t i = 0; i < lv; ++i) vn[L - lv + i] = v[i];
    const int64_t zE = lead_zeros(S, L), nE = L - zE / 64;
    if (nE == 0) return zE;
    const limb *vtop = v3 + (lv + 1 - nE);
    if (nE > lv + 1) {
        for (int64_t i = 0; i < nE - lv - 1; ++i) vt[i] = 0;
        for (int64_t i = 0; i <= lv; ++i) vt[nE - lv - 1 + i] = v3[i];
        vtop = vt;
    }
    core::mulhigh(dd, vtop, S, size_t(nE));
    if (!eneg) {
        limb c = core::add_n(vn, vn, dd, size_t(nE));
        if (c) c = core::add_1(vn + nE, size_t(L - nE), 1);
        if (c)
            for (int64_t i = 0; i < L; ++i) vn[i] = ~limb(0);   // v < 1: clamped below 1 (v_true <= 1)
    } else {
        limb b = core::sub_n(vn, vn, dd, size_t(nE));
        if (b) core::sub_1(vn + nE, size_t(L - nE), 1);         // (no borrow out: dd < v)
    }
    return zE;
}

// The root (section 3): Cf (NA limbs) = c B^NA from v (H limbs at Ry bits)
// ws: 9 H + 3 NA + 13 limbs.
void root(const limb *A, int64_t NA, const limb *v, int64_t H, int64_t Ry, limb *Cf, limb *ws) noexcept {
    limb *U = ws, *U3 = U + H, *W = U3 + H + 1, *c0 = W + H, *Q2 = c0 + H, *Q3 = Q2 + 2 * H + 8, *R = Q3 + 3 * H,
         *Ut = R + NA + 2, *X = Ut + NA;
    core::mulhigh(U, v, v, size_t(H));
    // U3 = floor(U B / 3) (H + 1 limbs; off the chain to r)
    U3[0] = 0;
    for (int64_t i = 0; i < H; ++i) U3[i + 1] = U[i];
    div3(U3, U3, H + 1);
    core::mulhigh(W, A + (NA - H), U, size_t(H));
    if (W[H - 1] >> 62) {   // 4W >= 1: c0 = 1 - B^-H (c < 1)
        CB_CNT(4);
        for (int64_t i = 0; i < H; ++i) c0[i] = ~limb(0);
    } else {
        for (int64_t i = H - 1; i > 0; --i) c0[i] = (W[i] << 2) | (W[i - 1] >> 62);
        c0[0] = W[0] << 2;
    }
    sbn4_fp_full(Q2, c0, H, c0, H);
    // R = A - c0^3 (its top NA limbs, floor) mod B^nw, |r| its magnitude. |R| < 2^(64 NA - Ry + 2.63) + 2 (section
    // 3.2): w = ceil((64 NA - Ry + 4) / 64) + 1 limbs of it decide it (signed), the window [lo, lo + w) of c0^3,
    // lo = 3H - NA >= H - 1: from H = 12 the middle product of c0^2 (zero-padded to lo + w limbs) and c0 (its window
    // [H - 1, lo + w), the low limb's -1 within one unit of R), below it the whole product
    const int64_t n3 = 3 * H, lo = n3 - NA;
    int64_t nw = NA;
    bool rneg;
    {
        const int64_t w0 = (64 * NA - Ry + 4 + 63) / 64 + 1, w = w0 < NA ? w0 : NA, an = lo + w;
        if (H >= 12 && lo >= H - 1 && core::mulmid_u52_supported(size_t(an), size_t(H))) {
            for (int64_t i = 2 * H; i < an; ++i) Q2[i] = 0;
            CB_CNT(7);
            core::mulmid_u52(Q3, Q2, size_t(an), c0, size_t(H));
            core::sub_n(R, A, Q3 + (lo - (H - 1)), size_t(w));
            nw = w;
            rneg = R[w - 1] >> 63;
        } else {
            sbn4_fp_full(Q3, Q2, 2 * H, c0, H);
            limb rb;
            if (n3 >= NA) {
                rb = core::sub_n(R, A, Q3 + (n3 - NA), size_t(NA));
            } else {
                std::memcpy(R, A, size_t(NA - n3) * 8);
                rb = core::sub_n(R + (NA - n3), A + (NA - n3), Q3, size_t(n3));
            }
            rneg = rb != 0;
        }
    }
    if (rneg) {
        int64_t i = 0;
        while (i < nw && R[i] == 0) ++i;
        if (i < nw) {
            R[i] = -R[i];
            for (++i; i < nw; ++i) R[i] = ~R[i];
        }
    }
    // Cf = c0 at the top, zeros below
    for (int64_t i = 0; i < NA - H; ++i) Cf[i] = 0;
    std::memcpy(Cf + (NA - H), c0, size_t(H) * 8);
    const int64_t nr = nw - lead_zeros(R, nw) / 64;
    if (nr == 0) {
        if (!(Cf[NA - 1] >> 63)) {   // below 1/2
            CB_CNT(6);
            for (int64_t i = 0; i < NA; ++i) Cf[i] = 0;
            Cf[NA - 1] = limb(1) << 63;
        }
        return;
    }
    // corr = 4 mulhigh(|r|, U3_top), nr + 1 limbs
    const limb *Utop = U3 + (H + 1 - nr);
    if (nr > H + 1) {
        for (int64_t i = 0; i < nr - H - 1; ++i) Ut[i] = 0;
        for (int64_t i = 0; i <= H; ++i) Ut[nr - H - 1 + i] = U3[i];
        Utop = Ut;
    }
    core::mulhigh(X, R, Utop, size_t(nr));
    X[nr] = X[nr - 1] >> 62;
    for (int64_t i = nr - 1; i > 0; --i) X[i] = (X[i] << 2) | (X[i - 1] >> 62);
    X[0] <<= 2;
    int64_t nc = nr + 1;
    while (nc > NA) {   // (the excess limbs are zero: |corr| < 1)
        if (X[nc - 1]) break;
        --nc;
    }
    bool over = nc > NA, under = false;
    if (!over) {
        if (!rneg) {
            limb c = core::add_n(Cf, Cf, X, size_t(nc));
            if (c) c = core::add_1(Cf + nc, size_t(NA - nc), 1);
            over = c != 0;
        } else {
            limb b = core::sub_n(Cf, Cf, X, size_t(nc));
            if (b) b = core::sub_1(Cf + nc, size_t(NA - nc), 1);
            under = b != 0;
        }
        under |= !over && !(Cf[NA - 1] >> 63);   // below 1/2 (either sign of r)
    } else {
        under = rneg;
        over = !rneg;
    }
    if (over) {
        CB_CNT(5);
        for (int64_t i = 0; i < NA; ++i) Cf[i] = ~limb(0);   // 1 - B^-NA
    }
    if (under) {
        CB_CNT(6);
        for (int64_t i = 0; i < NA; ++i) Cf[i] = 0;
        Cf[NA - 1] = limb(1) << 63;   // 1/2
    }
}

// The seed's table (section 2.1): (2^(o-3) f)^(-1/3) for f near c_j = 1 + (j + 1/2) / 16 (o = 0, 1, 2: a's octave) by
// its Taylor cubic in t = f - c_j, K c^(-1/3) (1 - x / 3 + 2 x^2 / 9 - 14 x^3 / 81) for x = t / c, K = 2^((3 - o) / 3),
// |x| <= 1/32: the next term 35 x^4 / 243 < 2^-22.8
struct seed_table {
    double p[3][16][4];
    constexpr seed_table() noexcept : p{} {
        const double K[3] = {2.0, 1.5874010519681994, 1.2599210498948732};
        for (int o = 0; o < 3; ++o)
            for (int j = 0; j < 16; ++j) {
                const double c = 1.0 + (j + 0.5) / 16.0, ic = 1.0 / c;
                double r = 0.8;   // c^(-1/3): r' = r (4 - c r^3) / 3
                for (int it = 0; it < 60; ++it) r = r * (4.0 - c * r * r * r) / 3.0;
                r *= K[o];
                p[o][j][0] = r;
                p[o][j][1] = -r * ic / 3.0;
                p[o][j][2] = r * ic * ic * 2.0 / 9.0;
                p[o][j][3] = -r * ic * ic * ic * 14.0 / 81.0;
            }
    }
};
constexpr seed_table seeds{};

// The seed v0 = 1 / (2 cbrt(a)) in binary64 from a's top two limbs (a in [1/8, 1)): the table's cubic at a's top
// mantissa bits, then one Halley step y' = y (1 + e / 3 + 2 e^2 / 9), e = 1 - a y^3 (error 14 e^3 / 81 + roundings):
// some 52 bits; the first step's residual certifies whatever it is (section 2.3)
inline limb seed(limb hi, limb lo) noexcept {
    double ad = (double(hi) + double(lo) * 0x1p-64) * 0x1p-64;
    ad = ad < 1.0 ? ad : 0x1.fffffffffffffp-1;
    const uint64_t bits = __builtin_bit_cast(uint64_t, ad);
    const int o = int(bits >> 52) - 1020;   // ad in [2^(o-3), 2^(o-2)), o in {0, 1, 2}
    const double f = __builtin_bit_cast(double, (bits & 0x000fffffffffffffull) | 0x3ff0000000000000ull);
    const unsigned j = unsigned(bits >> 48) & 15;
    const double t = f - (1.0 + (double(j) + 0.5) * 0x1p-4);
    const double *c = seeds.p[o][j];
    const double t2 = t * t, y = std::fma(t2, std::fma(t, c[3], c[2]), std::fma(t, c[1], c[0]));   // (Estrin)
    const double e = std::fma(-(ad * y), y * y, 1.0), hy = 0.5 * y;
    const double vd = CB_SKEW(std::fma(hy, e * std::fma(e, 2.0 / 9.0, 1.0 / 3.0), hy));
    return vd < 1.0 ? limb(vd * 0x1p64) : ~limb(0);
}

// The first step's certificate (section 2.3): |eps_in| <= (|E| + 40 B^-L) / 2.99, |eps_out| <= 2.0001 eps_in^2 +
// 2^-(64 L - 5); p = t when that is at most 2^-t, else its bits (L <= 2: no underflow). False: |E| >= 2^-41 (none).
inline bool certify(int64_t zE, int64_t L, int64_t t, int64_t &p) noexcept {
    if (zE < 41) return false;
    const double eb = (pow2(-zE) + 40.0 * pow2(-64 * L)) / 2.99 * (1 + 0x1p-40);
    const double eo = 2.0001 * eb * eb + pow2(5 - 64 * L);
    if (t > 0 && eo <= pow2(-t)) {
        p = t;
    } else {
        CB_CNT(3);
        p = -int64_t(std::ilogb(eo)) - 1;
    }
    return true;
}

// r = a - b - borrow over N limbs (fixed); returns the borrow out
template <int N>
inline limb fsub(limb *r, const limb *a, const limb *b) noexcept {
    limb c = 0;
    for (int i = 0; i < N; ++i) {
        const u128 d = u128(a[i]) - b[i] - c;
        r[i] = limb(d);
        c = limb(d >> 64) & 1;
    }
    return c;
}
// r = -r mod B^N (fixed)
template <int N>
inline void fneg(limb *r) noexcept {
    limb c = 1;
    for (int i = 0; i < N; ++i) {
        const u128 d = u128(~r[i]) + c;
        r[i] = limb(d);
        c = limb(d >> 64);
    }
}

// E = 1 - 8T for T of L limbs (section 2.2): S = |E| (L limbs), eneg its sign; false for 8T >= 2 or 0
template <int L>
inline bool fresidual(const limb *T, limb *S, bool &eneg) noexcept {
    const limb t3 = T[L - 1] >> 61;
    for (int i = L - 1; i > 0; --i) S[i] = (T[i] << 3) | (T[i - 1] >> 61);
    S[0] = T[0] << 3;
    limb any = 0;
    for (int i = 0; i < L; ++i) any |= S[i];
    if (t3 >= 2 || (t3 == 0 && !any)) return false;
    eneg = t3 == 1;
    if (!eneg) fneg<L>(S);
    return true;
}

// vn (L limbs) = v (V limbs, padded) +- d (L limbs), clamped below 1 (v_true <= 1)
template <int L, int V>
inline void fupdate(limb *vn, const limb *v, const limb *d, bool eneg) noexcept {
    for (int i = 0; i < L - V; ++i) vn[i] = 0;
    for (int i = 0; i < V; ++i) vn[L - V + i] = v[i];
    limb c = 0;
    for (int i = 0; i < L; ++i) {
        const u128 t = eneg ? u128(vn[i]) - d[i] - c : u128(vn[i]) + d[i] + c;
        vn[i] = limb(t);
        c = limb(t >> 64) & 1;
    }
    if (c && !eneg)
        for (int i = 0; i < L; ++i) vn[i] = ~limb(0);
}

// The fixed-size paths (sections 2.4, 3.3: the general algorithm at fixed sizes): the seed's step at L = 2 to t1 bits,
// for L2 > 0 a second step at L2 limbs to Ry, the root at H = L2 (2 for L2 = 0) and NA limbs; z (k <= NA limbs).
// False (z untouched) when the seed's step does not certify t1 bits: the general path then.
template <int L2, int NA>
bool fixed(const limb *A, int64_t Ry, int64_t P, int64_t k, limb *z) noexcept {
    namespace l0 = sbn4::core::l0;
    constexpr int H = L2 ? L2 : 2;
    const limb v0 = seed(A[NA - 1], A[NA - 2]);
    limb v03[2] = {0, v0};   // floor(v0 B / 3): v / 3 within B^-2
    div3(v03, v03, 2);
    // the step at L = 2 from v0 (one limb): T = floor((a_2 v0) v0^2) on 2 limbs (a_2: a's top two), E = 1 - 8T
    limb v1[2];
    {
        limb aw[3], w2[2], P5[5], S[2], d4[4];
        l0::mul<2, 1>(aw, A + NA - 2, &v0);
        l0::mul<1, 1>(w2, &v0, &v0);
        l0::mul<3, 2>(P5, aw, w2);
        bool eneg;
        if (!fresidual<2>(P5 + 3, S, eneg)) {
            CB_CNT(0);
            return false;
        }
        const int64_t zE = S[1] ? __builtin_clzll(S[1]) : S[0] ? 64 + __builtin_clzll(S[0]) : 128;
        const int64_t t1 = L2 ? (Ry + 3) / 2 : Ry;
        int64_t p;
        if (!certify(zE, 2, t1, p) || p < t1) {
            CB_CNT(0);
            return false;
        }
        l0::mul<2, 2>(d4, v03, S);   // floor(v03 S / B^2): v |E| / 3 in units of B^-2
        fupdate<2, 1>(v1, &v0, d4 + 2, eneg);
    }
    // the second step at L2 from v1 (two limbs): T = floor((a_L2 v1) v1^2) on L2 limbs, d = floor(v13 S / B^3)
    limb v[H];
    if constexpr (L2 > 0) {
        limb aw[L2 + 2], w2[4], PT[L2 + 6], S[L2], v13[3] = {0, v1[0], v1[1]}, D[L2 + 3];
        div3(v13, v13, 3);
        l0::mul<L2, 2>(aw, A + NA - L2, v1);
        l0::mul<2, 2>(w2, v1, v1);
        l0::mul<L2 + 2, 4>(PT, aw, w2);
        bool eneg;
        if (!fresidual<L2>(PT + 6, S, eneg)) return false;   // (never: v1 is certified)
        l0::mul<3, L2>(D, v13, S);
        fupdate<L2, 2>(v, v1, D + 3, eneg);
    } else {
        v[0] = v1[0];
        v[1] = v1[1];
    }
    // the root at H: U = v^2, c0 = 4 a U, r = a - c0^3, corr = 4 floor(|r| U3 / B^(H+1)), U3 = floor(U B / 3)
    limb U[H], U3[H + 1], W[H], c0[H], Q2[2 * H], Q3[3 * H];
    l0::sqrhigh<H>(U, v);
    U3[0] = 0;
    for (int i = 0; i < H; ++i) U3[i + 1] = U[i];
    div3(U3, U3, H + 1);
    l0::mulhigh<H>(W, A + NA - H, U);
    if (W[H - 1] >> 62) {
        CB_CNT(4);
        for (int i = 0; i < H; ++i) c0[i] = ~limb(0);
    } else {
        for (int i = H - 1; i > 0; --i) c0[i] = (W[i] << 2) | (W[i - 1] >> 62);
        c0[0] = W[0] << 2;
    }
    l0::mul<H, H>(Q2, c0, c0);
    l0::mul<2 * H, H>(Q3, Q2, c0);
    static_assert(3 * H >= NA);
    limb R[NA];
    const bool rneg = fsub<NA>(R, A, Q3 + (3 * H - NA)) != 0;
    if (rneg) fneg<NA>(R);
    limb RU[NA + H + 1], C[NA + 1];
    l0::mul<NA, H + 1>(RU, R, U3);
    C[NA] = RU[NA + H] >> 62;
    for (int i = NA - 1; i >= 0; --i) C[i] = (RU[i + H + 1] << 2) | (RU[i + H] >> 62);
    // Cf = c0 B^(NA-H) +- corr (NA + 1 limbs: the top one the overflow), clamped into [1/2, 1 - B^-NA]
    limb Cf[NA + 1] = {};
    for (int i = 0; i < H; ++i) Cf[NA - H + i] = c0[i];
    limb cy = 0;
    for (int i = 0; i <= NA; ++i) {
        const u128 d = rneg ? u128(Cf[i]) - C[i] - cy : u128(Cf[i]) + C[i] + cy;
        Cf[i] = limb(d);
        cy = limb(d >> 64) & 1;
    }
    if (!rneg && (cy || Cf[NA])) {
        CB_CNT(5);
        for (int i = 0; i < NA; ++i) Cf[i] = ~limb(0);
    } else if ((rneg && cy) || !(Cf[NA - 1] >> 63)) {
        CB_CNT(6);
        for (int i = 0; i < NA; ++i) Cf[i] = 0;
        Cf[NA - 1] = limb(1) << 63;
    }
    emit(z, k, Cf, NA, 64 * NA - P);
    return true;
}

// The fixed paths by (L2, NA) (Ry <= 196: P <= 386, k <= 6); false: none (or the seed not certified)
bool fixed_any(const limb *A, int64_t NA, int64_t Ry, int64_t P, int64_t k, limb *z) noexcept {
    if (Ry <= 100) {
        switch (NA) {
        case 2: return CB_CNT(8), fixed<0, 2>(A, Ry, P, k, z);
        case 3: return CB_CNT(9), fixed<0, 3>(A, Ry, P, k, z);
        case 4: return CB_CNT(10), fixed<0, 4>(A, Ry, P, k, z);
        default: return false;
        }
    }
    if (Ry > 196) return false;
    switch ((Ry + 73) / 64 * 8 + NA) {
    case 2 * 8 + 4: return CB_CNT(11), fixed<2, 4>(A, Ry, P, k, z);
    case 3 * 8 + 4: return CB_CNT(12), fixed<3, 4>(A, Ry, P, k, z);
    case 3 * 8 + 5: return CB_CNT(13), fixed<3, 5>(A, Ry, P, k, z);
    case 3 * 8 + 6: return CB_CNT(14), fixed<3, 6>(A, Ry, P, k, z);
    case 4 * 8 + 6: return CB_CNT(15), fixed<4, 6>(A, Ry, P, k, z);
    case 4 * 8 + 7: return CB_CNT(16), fixed<4, 7>(A, Ry, P, k, z);
    default: return false;
    }
}

// A = floor(a B^NA) = floor(D 2^-off) (section 1): A[j] = bits [64 j + off, + 64) of D = x's limbs
void extract(limb *A, int64_t NA, const fx &x, int64_t ep, int64_t u) noexcept {
    const int64_t n = fp::len(x.ns), off = 3 * u - 64 * (ep - n + NA), q = off >> 6;
    const unsigned b = unsigned(off & 63);
    for (int64_t j = 0; j < NA; ++j) A[j] = 0;
    const int64_t i0 = q > 0 ? q : 0, i1 = n < q + NA + 1 ? n : q + NA + 1;
    for (int64_t i = i0; i < i1; ++i) {   // d[i] feeds A[i - q] (>> b) and A[i - q - 1] (<< 64 - b)
        const int64_t j = i - q;
        if (j < NA) A[j] |= x.d[i] >> b;
        if (b && j >= 1) A[j - 1] |= x.d[i] << (64 - b);
    }
}

// The general path (sections 2.2-2.4, 3): its buffers from one alloca sized by Ry and NA (the stack grows with k; the
// fixed paths keep the entry's frame small).
__attribute__((noinline)) void general(limb *z, const fx &x, int64_t k, int64_t ep, int64_t u, int64_t P, int64_t Ry,
                                       int64_t NA) noexcept {
    const int64_t LX = (Ry + 73) / 64 + 1;   // every level's L and H are at most (Ry + 73) / 64 (section 2.4)
    const int64_t ws_limbs = 9 * LX + 3 * NA + 13;
    limb *const A = static_cast<limb *>(__builtin_alloca(size_t(2 * NA + 2 * LX + 2 + ws_limbs) * 8));
    limb *const V[2] = {A + NA, A + NA + LX}, *const Cf = V[1] + LX, *const ws = Cf + NA + 2;
    extract(A, NA, x, ep, u);

    // the levels: chain[0] = Ry, chain[j+1] = ceil((chain[j] + 1.05) / 2), down to 60 bits
    int64_t chain[24];
    int nchain = 0;
    for (int64_t c = Ry;; c = (c + 3) / 2) {
        chain[nchain++] = c;
        if (c <= 60) break;
    }
    auto target = [&](int64_t reach) noexcept {
        for (int i = 0; i < nchain; ++i)
            if (chain[i] <= reach) return chain[i];
        return chain[nchain - 1];
    };

    int cur = 0;
    int64_t lv = 1;
    V[0][0] = seed(A[NA - 1], A[NA - 2]);
    int64_t p = 0;               // certified bits of v (cert)
    bool cert = false, octave = false;
    for (int guard = 0; guard < 256; ++guard) {
        if (cert && p >= Ry) break;
        int64_t t, L;
        if (cert || !octave) {
            t = target(cert ? 2 * p - 2 : 100);   // (uncertified: the seed taken at 51 bits)
            L = (t + 73) / 64;
        } else {
            t = 0;
            L = 1;
        }
        const int64_t zE = step(A, NA, V[cur], lv, L, V[cur ^ 1], ws);
        if (cert) {
            cur ^= 1;
            lv = L;
            p = t;
            continue;
        }
        if (!octave && zE < 3) {   // the seed off by more than 1/8: a constant per octave of a, |eps| <= 2^(1/6) - 1
            CB_CNT(2);
            static constexpr limb oct[3] = {0xe411f03a76094a35ull, 0xb504f333f9de6484ull, 0x8facd61e3eb5feb5ull};
            V[cur][0] = oct[63 - __builtin_clzll(A[NA - 1]) - 61];
            lv = 1;
            octave = true;
            continue;
        }
        cur ^= 1;
        lv = L;
        cert = certify(zE, L, t, p);
        if (!cert) CB_CNT(1);
    }
    // v at H = ceil((Ry + 10) / 64) limbs at least (zeros below)
    const int64_t H = (Ry + 73) / 64 > lv ? (Ry + 73) / 64 : lv;
    if (H > lv) {
        limb *w = V[cur ^ 1];
        for (int64_t i = 0; i < H - lv; ++i) w[i] = 0;
        for (int64_t i = 0; i < lv; ++i) w[H - lv + i] = V[cur][i];
        cur ^= 1;
        lv = H;
    }
    root(A, NA, V[cur], H, Ry, Cf, ws);
    // Z = floor(c 2^P) = Cf >> (64 NA - P), k limbs (Cf in [B^NA / 2, B^NA): the top limb nonzero)
    emit(z, k, Cf, NA, 64 * NA - P);
}

}  // namespace

extern "C" fxr sbn4_fp_cbrt(limb *z, const fx *xp, int64_t leps) noexcept {
    const fx x = *xp;
    const int64_t k = fp::cbrt_need(x, leps);
    if (k <= 0) return fxr{0, 0};
    const bool neg = x.ns & fp::sign_bit;
    const int64_t n = fp::len(x.ns);
    const int64_t m = (x.e - 1 >= 0 ? x.e - 1 : x.e - 3) / 3;           // floor((e - 1) / 3)
    const int64_t ep = x.e - 3 * m;                                      // 1, 2, 3
    const int64_t bt = 64 * ep - int64_t(__builtin_clzll(x.d[n - 1]));   // a' in [2^(bt-1), 2^bt)
    const int64_t u = (bt + 2) / 3, s = 64 - u;
    const int64_t P = 64 * k - s, Ry = (P + 6) / 2, NA = P > 56 ? (P + 71) / 64 : 2;   // ceil((P + 8) / 64), 2 at least
    const fxr out{1 + m, uint64_t(k) | (neg ? fp::sign_bit : 0)};
    if (Ry <= 196) {   // the fixed sizes (P <= 386: NA <= 7, k <= 6)
        limb A[8];
        extract(A, NA, x, ep, u);
        if (fixed_any(A, NA, Ry, P, k, z)) return out;
    }
    general(z, x, k, ep, u, P, Ry, NA);
    return out;
}
