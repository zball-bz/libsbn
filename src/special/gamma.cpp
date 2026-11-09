// SPDX-License-Identifier: LGPL-3.0-or-later
// The Gamma family by Stirling's series (special/gamma.hpp; docs/proofs/gamma-fn.md).
#include "special/gamma.hpp"
#include "special/bernoulli.hpp"
#include "api/fp.hpp"
#include "api/mul.hpp"
#include "common/check.hpp"
#include "common/frame.hpp"
#include "core/word.hpp"
#include "plan/fexp.hpp"
#include "plan/flog.hpp"
#include "plan/fp.hpp"
#include "plan/ftrig.hpp"
#include "plan/slot.hpp"
#include "nt/prime_sieve.hpp"
#include "series/constant.hpp"
#include "series/gen/constant_tables.hpp"
#include "special/gen/rgamma_taylor.hpp"
#include "core/u52/u52.hpp"
#include "core/x86_64/gen/mulhigh_l0.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

namespace sbn4::special {

namespace {

using core::limb;
constexpr double ln2 = 0.69314718055994530942, ln2pi = 1.83787706640934548356;
constexpr size_t slack = 8;   // limbs after every take (the kernels' tail loads)

// ---------------------------------------------------------------------------------------------------------------
// Numbers of the plan (doubles; every bound rounded outward with a margin, docs/proofs/gamma-fn.md 2)

// the shift target zmin = ceil(beta p), measured (bench/runs/2026-11-09_lowmem gb.cpp, 2400 .. 2^18 bits): a context the
// caller holds (its calls the fastest, alternating runs) 0.16 to 16384 bits, 0.2 above (0.12, the old small-p choice, lost
// on both the context and the call); a context a call builds for itself (the context plus the call the fastest) 0.35 to
// 65536 bits, 0.6 above. Probes override it (-DSBN4_GAMMA_BETA).
#ifdef SBN4_GAMMA_BETA
double beta_of(int64_t, bool) noexcept { return SBN4_GAMMA_BETA; }
#else
double beta_of(int64_t p, bool once) noexcept { return once ? (p <= 65536 ? 0.35 : 0.6) : p <= 16384 ? 0.16 : 0.2; }
#endif
uint64_t zmin_of(int64_t p, bool once) noexcept {
    return std::max<uint64_t>(16, uint64_t(std::ceil(beta_of(p, once) * double(p))));
}
// log2 of an upper bound of |c_k| = |B_2k| / (2k (2k - 1)) = 2 (2k - 2)! zeta(2k) / (2 pi)^2k (zeta(2k) <= 1.65)
double lc(uint64_t k) noexcept {
    int s = 0;
    const double z2k = k == 1 ? 1.6449340668482264 : 1.0 + 1.5 * std::exp2(-2.0 * double(k));
    return 1.0 + (::lgamma_r(2.0 * double(k) - 1, &s) - 2.0 * double(k) * ln2pi) / ln2 + std::log2(z2k) + 1e-6 * double(k) + 0.01;
}
// the terms to sum at precision p (bits, absolute on S) and z: the least N with |c_N| z^(1 - 2N) <= 2^-(p + 8)
uint64_t n_for(int64_t p, double lz) noexcept {
    uint64_t N = 1;
    while (lc(N) - (2.0 * double(N) - 1) * lz > -double(p) - 8) ++N;
    return std::max<uint64_t>(N, 2);
}
// Horner's grid for step k (the error of acc_k, absolute): 2^(lk) = 2^-(p + 8) z^(2k - 1) / (4 N)
double lk_of(uint64_t k, int64_t p, double lz, uint64_t N) noexcept {
    return -double(p) - 10 - std::log2(double(N)) + (2.0 * double(k) - 1) * lz;
}
int64_t ifloor(double v) noexcept { return int64_t(std::floor(v)); }
// limbs of a value below 2^top on the grid 2^leps (plus two)
size_t limbs_of(double top, double leps) noexcept { return top <= leps ? 2 : size_t((top - leps) / 64) + 3; }

// x's value as a double (x > 0, below 2^60)
double xval(const fx &x) noexcept {
    const int64_t n = fp::len(x.ns);
    double v = 0;
    for (int64_t i = n - 1, j = 0; i >= 0 && j < 2; --i, ++j) v += std::ldexp(double(x.d[i]), int(64 * (x.e - n + i)));
    return v;
}
// log2 |Gamma(x)|, rounded up by a margin (x > 0)
double lgam2(double x) noexcept {
    int s = 0;
    return ::lgamma_r(x, &s) / ln2;
}
// log2 |v| (v != 0) from its top two limbs and its exponent (no underflow)
double l2fx(const fx &v) noexcept {
    const int64_t n = fp::len(v.ns);
    const double t = double(v.d[n - 1]) + (n > 1 ? std::ldexp(double(v.d[n - 2]), -64) : 0.0);
    return 64.0 * double(v.e - 1) + std::log2(t);
}

// x = r + u, r = round(x), |u| <= 1/2 (u = f or f - 1 for x > 0, -f or 1 - f for x < 0; f the fraction limbs)
struct tsplit {
    int64_t r = 0;
    bool upper = false;   // |u| = 1 - f
    bool uneg = false;    // u < 0
    bool uzero = true;    // u = 0
    int64_t nf = 0, ef = 0;   // f = x.d[0 .. nf) with its top at limb position ef (leading zero limbs dropped)
    int64_t lgu = 0;      // floor(log2 |u|)
    double l2u = 0;       // log2 |u|
    double ud = 0;        // u as a double (0 when below a double's range)
};
tsplit tsplit_of(const fx &x) noexcept {
    tsplit s;
    const int64_t n = fp::len(x.ns);
    const bool neg = (x.ns & fp::sign_bit) != 0;
    const uint64_t ip = x.e == 1 ? x.d[n - 1] : 0;   // |x| < 2^60: x.e <= 1
    int64_t nf = x.e == 1 ? n - 1 : n, ef = x.e == 1 ? 0 : x.e;
    while (nf && !x.d[nf - 1]) --nf, --ef;
    s.nf = nf, s.ef = ef;
    const bool half = nf && ef == 0 && (x.d[nf - 1] >> 63);
    s.upper = half;
    s.r = neg ? -(int64_t(ip) + (half ? 1 : 0)) : int64_t(ip) + (half ? 1 : 0);
    s.uzero = nf == 0;
    if (s.uzero) return s;
    s.uneg = neg ? !half : half;
    // |u|'s top two limbs and the top's position
    limb t1 = 0, t0 = 0;
    int64_t top = 0;
    if (!half) {
        t1 = x.d[nf - 1], t0 = nf > 1 ? x.d[nf - 2] : 0, top = ef - 1;
    } else {   // 1 - f = (B^nf - F) / B^nf (ef = 0): limbs below the lowest nonzero one of F stay 0, it becomes -F[z]
        int64_t z = 0;
        while (!x.d[z]) ++z;
        int64_t k = nf - 1;
        while (k > z && x.d[k] == ~limb(0)) --k;
        auto neg_limb = [&](int64_t i) -> limb { return i > z ? ~x.d[i] : i == z ? limb(0) - x.d[z] : 0; };
        t1 = neg_limb(k), t0 = k > 0 ? neg_limb(k - 1) : 0, top = k - nf;
    }
    const int lz = __builtin_clzll(t1);
    s.lgu = 64 * top + 63 - lz;
    s.l2u = 64.0 * double(top) + std::log2(double(t1) + std::ldexp(double(t0), -64));
    s.ud = s.l2u > -1000 ? std::exp2(s.l2u) * (s.uneg ? -1 : 1) : 0.0;
    return s;
}
// log2 |Gamma(x)| for x = r + u (r <= 0: u != 0): Gamma(x) = Gamma(1 + u) prod_{k=1}^{r-1} (u + k) (r >= 1), Gamma(1 + u)
// / (u prod_{k=1}^{-r} (u - k)) (r <= 0)
double lg_split(const tsplit &s) noexcept {
    int sg = 0;
    if (s.r >= 1) return ::lgamma_r(double(s.r) + s.ud, &sg) / ln2;
    return (::lgamma_r(1 + s.ud, &sg) + ::lgamma_r(1 - s.ud, &sg) - ::lgamma_r(double(-s.r) + 1 - s.ud, &sg)) / ln2 - s.l2u;
}
// log2 of an upper bound of |psi(x)| for x = r + u: |psi(x)| <= ln(|r| + 2) + 2 (x >= 1/2), + 1/|u| (r <= 0: psi(x) =
// psi(1 + u) - sum_{j=r}^{0} 1/(u + j))
double lres_psi_split(const tsplit &s) noexcept {
    const double lb = std::log2(std::log(double(s.r >= 0 ? s.r : -s.r) + 2) + 2);
    if (s.r > 0 || s.uzero) return lb + 0.01;
    // log2(b + 1/|u|) <= max(lb, -log2|u|) + 1 (no double overflow for tiny u)
    return std::max(lb, -s.l2u) + 1.01;
}
double lres_psi_fx(const fx &x) noexcept {
    if (x.e <= 1) return lres_psi_split(tsplit_of(x));
    return std::log2(64.0 * double(x.e) * 0.6931471805599453 + 3);   // |x| >= 2^64: ln|x| + 2 (beyond the calls' range)
}
// log2 Gamma(x) for x > 0 from x's top two limbs (x below 2^-64 by the split: a double's x underflows)
double lg_pos(const fx &x) noexcept { return x.e <= -1 ? lg_split(tsplit_of(x)) : lgam2(xval(x)); }

// log2 |f(x)| from lg ~ log2 |Gamma(x)| (a double estimate): for log|Gamma| an upper bound with margins (|log Gamma|
// within 2^-30 of the estimate's, relative and absolute: the zeros at 1, 2 and near -2.46, -2.75, x past a double's bits)
double lres_of(gamma_fn fn, double lg) noexcept {
    return fn == gamma_fn::gamma ? lg : fn == gamma_fn::rgamma ? -lg : std::log2(std::fabs(lg * ln2) * (1 + 0x1p-30) + 0x1p-30);
}

// ---------------------------------------------------------------------------------------------------------------
// The run and its sizing: the same takes in the same order (sizing counts n + slack limbs and 63 bytes each)
template <bool M> struct mem;
template <> struct mem<false> {
    frame &f;
    limb *take(size_t n) noexcept { return f.take<limb>(n + slack); }
};
template <> struct mem<true> {
    uint64_t used = 0;
    limb *take(size_t n) noexcept {
        used += uint64_t(n + slack) * 8 + 63;
        return nullptr;
    }
};

// fresh fp calls (each plans within the frame's room). The sizing reserves sub_frame(kq) above the takes: the plans of
// the padded shapes at exactly kq limbs. The routes' frames are not monotone in the size (fp log at 4100 limbs takes
// 3.83 MB, at 4114 2.61 MB), so a call whose own plan does not fit the room reruns at kq: the result's grid moved down
// to kq limbs, the operands zero-padded below to kq limbs where shorter (the same values; more precision only), as
// plan/fexp.cpp does. pa, pb: kq + 2 limbs each (in the takes). A failure left is an insufficient frame.
struct ops {
    const exec &e;
    bool ok = true;
    int64_t kq = 0;
    limb *pa = nullptr, *pb = nullptr;
    // v on n limbs: its limbs on top of zeros (n >= its length)
    static fx pad(limb *w, const fx &v, int64_t n) noexcept {
        const int64_t len = fp::len(v.ns);
        if (len >= n) return v;
        std::memset(w, 0, size_t(n - len) * 8);
        std::memcpy(w + (n - len), v.d, size_t(len) * 8);
        return fx{w, v.e, uint64_t(n) | (v.ns & fp::sign_bit)};
    }
    bool rerun(const status &s, int64_t k) const noexcept { return s.c == code::insufficient && kq > 0 && k > 0 && k < kq && pa && pb; }
    fx mul(limb *z, const fx &a, const fx &b, int64_t leps) noexcept {
        if (!fp::len(a.ns) || !fp::len(b.ns)) return fx{z, 0, 0};   // (the kernels take nonzero values: cos(pi / 2) on a grid)
        fxr r{0, 0};
        status s = fp::mul(e, r, z, a, b, leps);
        if (const int64_t k = fp::mul_need(a, b, leps); rerun(s, k))
            s = fp::mul(e, r, z, pad(pa, a, kq), pad(pb, b, kq), leps - 64 * (kq - k));
        if (!s.ok()) ok = false;
        return fx{z, r.e, r.ns};
    }
    fx div(limb *z, const fx &a, const fx &b, int64_t leps) noexcept {
        if (!fp::len(a.ns)) return fx{z, 0, 0};
        fxr r{0, 0};
        status s = fp::div(e, r, z, a, b, leps);
        if (const int64_t k = fp::div_need(a, b, leps); rerun(s, k))
            s = fp::div(e, r, z, pad(pa, a, kq), pad(pb, b, kq), leps - 64 * (kq - k));
        if (!s.ok()) ok = false;
        return fx{z, r.e, r.ns};
    }
    fx log(limb *z, const fx &a, int64_t leps) noexcept {
        fxr r{0, 0};
        status s = fp::log(e, r, z, a, leps);
        if (const int64_t k = fp::log_need(a, leps); rerun(s, k)) s = fp::log(e, r, z, a, leps - 64 * (kq - k));
        if (!s.ok()) ok = false;
        return fx{z, r.e, r.ns};
    }
    fx exp(limb *z, const fx &a, int64_t leps) noexcept {
        fxr r{0, 0};
        status s = fp::exp(e, r, z, a, leps);
        if (const int64_t k = fp::exp_need(a, leps); rerun(s, k)) s = fp::exp(e, r, z, a, leps - 64 * (kq - k));
        if (!s.ok()) ok = false;
        return fx{z, r.e, r.ns};
    }
    fx sin(limb *z, const fx &a, int64_t leps) noexcept {
        fxr r{0, 0};
        status s = fp::sin(e, r, z, a, leps);
        if (const int64_t k = fp::sin_need(a, leps); rerun(s, k)) s = fp::sin(e, r, z, a, leps - 64 * (kq - k));
        if (!s.ok()) ok = false;
        return fx{z, r.e, r.ns};
    }
    fx cos(limb *z, const fx &a, int64_t leps) noexcept {
        fxr r{0, 0};
        status s = fp::cos(e, r, z, a, leps);
        if (const int64_t k = fp::cos_need(a, leps); rerun(s, k)) s = fp::cos(e, r, z, a, leps - 64 * (kq - k));
        if (!s.ok()) ok = false;
        return fx{z, r.e, r.ns};
    }
    static fx add(limb *z, const fx &a, const fx &b, int64_t leps, bool sub = false) noexcept {
        if (!fp::len(b.ns)) return sub ? a : a;
        if (!fp::len(a.ns)) return sub ? fx{b.d, b.e, b.ns ^ fp::sign_bit} : b;
        const fxr r = sub ? core::fp::sub(z, a, b, leps) : core::fp::add(z, a, b, leps);
        return fx{z, r.e, r.ns};
    }
};
// the largest frame of a sub-call on k-limb values at exactly k (mul, div, log, exp; sin with trig; none to
// fp_inline_max): what a call rerun at kq = k takes (ops)
// the frame of one division (log: one log) at exactly k, for a route that runs only that
uint64_t sub_frame_one(int64_t k, bool log) noexcept {
    if (k <= plan::fp_inline_max) return 0;
    plan::mul_limits ml;
    if (log) {
        plan::fp_log_plan pl;
        return plan::fp_log_query(k, false, ml, pl).ok() ? pl.frame_bytes : 0;
    }
    plan::fp_plan pd;
    return plan::fp_div_query(k, k, ml, pd).ok() ? pd.frame_bytes : 0;
}
uint64_t sub_frame(int64_t k, unsigned threads, bool trig = false) noexcept {
    if (k <= plan::fp_inline_max) return 0;
    plan::mul_limits ml;
    ml.threads = threads;
    uint64_t m = 0;
    if (trig) {
        plan::fp_trig_plan pt;
        if (plan::fp_trig_query(k, plan::fp_trig_fn::sin, ml, pt).ok()) m = std::max(m, pt.frame_bytes);
        plan::fp_trig_plan pc;
        if (plan::fp_trig_query(k, plan::fp_trig_fn::cos, ml, pc).ok()) m = std::max(m, pc.frame_bytes);
    }
    plan::fp_plan pm;
    if (plan::fp_mul_query(fp::mulshape{k, k, k, false}, false, ml, pm).ok()) m = std::max(m, pm.frame_bytes);
    plan::fp_plan pd;
    if (plan::fp_div_query(k, k, ml, pd).ok()) m = std::max(m, pd.frame_bytes);
    plan::fp_log_plan pl;
    if (plan::fp_log_query(k, false, ml, pl).ok()) m = std::max(m, pl.frame_bytes);
    plan::fp_exp_plan pe;
    if (plan::fp_exp_query(k, false, ml, pe).ok()) m = std::max(m, pe.frame_bytes);
    return m;
}

fx word_fx(limb *w, uint64_t v) noexcept {
    w[0] = v;
    return fx{w, 1, v ? 1u : 0u};
}
// an integer of n limbs as an fx
fx int_fx(const limb *d, size_t n, bool neg = false) noexcept {
    while (n && !d[n - 1]) --n;
    return fx{d, int64_t(n), uint64_t(n) | (neg && n ? fp::sign_bit : 0)};
}
// x truncated to the grid 2^leps (a view of its top limbs)
fx trunc_view(const fx &x, int64_t leps) noexcept {
    const int64_t n = fp::len(x.ns), g = (leps >> 6), keep = x.e - g;
    if (keep >= n) return x;
    if (keep <= 0) return fx{x.d, 0, 0};
    return fx{x.d + (n - keep), x.e, (x.ns & fp::sign_bit) | uint64_t(keep)};
}
fx copy_to(limb *z, const fx &x) noexcept {
    const int64_t n = fp::len(x.ns);
    std::memcpy(z, x.d, size_t(n) * 8);
    return fx{z, x.e, x.ns};
}
gamma_coef store(limb *base, uint64_t &at, const fx &v) noexcept {
    const int64_t n = fp::len(v.ns);
    if (base) std::memcpy(base + at, v.d, size_t(n) * 8);
    gamma_coef c{at, uint32_t(n), uint32_t((v.ns & fp::sign_bit) ? 1 : 0), v.e};
    at += uint64_t(n);
    return c;
}
fx coef_fx(const gamma_ctx &c, const gamma_coef &k) noexcept {
    return fx{c.limbs + k.off, k.e, uint64_t(k.len) | (k.neg ? fp::sign_bit : 0)};
}

// ---------------------------------------------------------------------------------------------------------------
// The context

struct ctx_shape {
    int64_t p;
    uint64_t zmin, N, K0;
    double lz;
    int64_t Q;           // the float stream's relative bits
    size_t Lq;           // limbs of a Q-bit value (with headroom)
    size_t Lp;           // limbs of a (p + 128)-bit value
    uint64_t coef_limbs; // the storage's limbs (coefficients, log sqrt(2 pi), pi and Euler's constant)
    bool once;           // a context for one call (no Euler's constant)
    uint64_t bern_table, bern_frame;   // the exact part's table and frame
    double jmax;         // the float stream's largest power base
};
// relative bits c_k needs: log2 |c_k| over its grid lk - 2
double qbits(const ctx_shape &s, uint64_t k) noexcept { return std::max(64.0, lc(k) - (lk_of(k, s.p, s.lz, s.N) - 2)); }
// the exact value's bits (numerator and denominator, about log2 |B_2k| + 64)
double ebits(uint64_t k) noexcept { return lc(k) + std::log2(2.0 * double(k) * (2.0 * double(k) - 1)) + 64; }
// a coefficient's limbs on its grid (|c_k| < 2^lc(k))
size_t coef_limbs(const ctx_shape &s, uint64_t k) noexcept { return limbs_of(lc(k), lk_of(k, s.p, s.lz, s.N) - 2); }

ctx_shape ctx_shape_of(int64_t p, unsigned threads, bool once) noexcept {
    ctx_shape s{};
    s.p = p;
    s.zmin = zmin_of(p, once);
    s.lz = std::log2(double(s.zmin));
    s.N = n_for(p, s.lz);
    s.K0 = 1;
    while (s.K0 < s.N && ebits(s.K0) < qbits(s, s.K0)) ++s.K0;
    s.K0 = std::max<uint64_t>(s.K0, 2);
    s.Q = s.K0 < s.N ? int64_t(qbits(s, s.K0)) + 64 : 64;
    s.Lq = size_t(s.Q / 64) + 4;
    s.Lp = size_t((p + 128) / 64) + 4;
    s.coef_limbs = 0;
    for (uint64_t k = 1; k < s.N; ++k) s.coef_limbs += coef_limbs(s, k);
    s.coef_limbs += (once ? 2 : 3) * s.Lp;   // log sqrt(2 pi), pi (and Euler's constant)
    s.once = once;
    s.jmax = 1;
    for (uint64_t k = s.K0; k < s.N; ++k) s.jmax = std::max(s.jmax, std::exp2((qbits(s, k) + 32) / (2.0 * double(k))));
    if (s.K0 > 2) {
        special::bernoulli_limits bl;
        bl.threads = threads;
        special::bernoulli_plan bp;
        if (special::bernoulli_query(2, 2 * (s.K0 - 1), bl, bp).ok()) s.bern_table = bp.table_bytes, s.bern_frame = bp.frame_bytes;
    }
    return s;
}

// The float stream's power j^-2k: a mantissa of Rl limbs (value m 2^e)
struct zpow {
    uint64_t j;
    limb *m;
    size_t n, Rl;
    int64_t e;
};

// log2 m! in double: a table below 16, above Stirling's series to 1 / (1260 m^5) (its error below 1 / (1680 m^7), with
// the double's rounding far below the bit the bounds spare)
double lf2(uint64_t m) noexcept {
    static constexpr double T[16] = {0, 0.0, 1.0, 2.584962500721156, 4.584962500721156, 6.906890595608518,
                                     9.491853096329674, 12.29920801838728, 15.29920801838728, 18.46913301982959,
                                     21.791061114716953, 25.25049273335425, 28.835455234075408, 32.535894952216495,
                                     36.3432498742741, 40.25014046988262};
    if (m < 16) return T[m];
    const double x = double(m), r = 1 / x, r2 = r * r;
    const double l = std::log(x);
    return (x * l - x + 0.5 * (l + 1.8378770664093453) + r * (1.0 / 12 - r2 * (1.0 / 360 - r2 / 1260))) / ln2;
}

// The harmonic tree over the integers (lo, hi] (docs/proofs/gamma-fn.md 15.1): Q = prod k and P with P / Q = sum 1 / k.
// A node splits at its middle down to leaves of at most `leaf` terms, at most 768 bits: there runs of terms go into a
// word first, one single-limb product a word. A node of more than K limbs keeps its top K (ex counts the limbs dropped, P
// on Q's exponent; K from the relative bits the caller needs). The nodes of a depth have lengths within one of each
// other and the rightmost holds the most bits, so its bounds are the level's: the level's rooms, and its products run at
// the level's slots (plan/slot.hpp: the quote is exact; a product past its slot's need runs padded in its operands'
// rooms).
inline constexpr unsigned tree_depths = 44;   // (hi - lo < 2^42: depth at most 38)
struct ptree {
    uint64_t leaf = 16;                                // a leaf's terms at most
    unsigned D = 0;                                    // the depths 0 .. D (D: leaves only)
    size_t K = SIZE_MAX;                               // the limbs a node keeps
    size_t LQ[tree_depths], LP[tree_depths];           // a node's Q and P at most (limbs, after the cut)
    size_t RQ[tree_depths], RP[tree_depths];           // their rooms (a product before the cut)
    union slots {   // (left uninitialized: set for the depths 0 .. D - 1 only)
        plan::slot s[tree_depths];
        slots() noexcept {}
    } sQ, sP;                                          // depth d's products: Q_l Q_r; P_l Q_r and P_r Q_l
    uint64_t frame = 0;                                // the run's value-stack bytes beyond the root's rooms
};
inline plan::mul_rule tree_rule() noexcept { return plan::mul_rule{&plan::default_tuning(), 1, false}; }
constexpr uint64_t take_b(size_t n) noexcept { return uint64_t(n + slack) * 8 + 63; }   // (mem's take)
// pw: the relative bits the root's Q (and P / Q) holds, 0: exact
void tree_shape(ptree &t, uint64_t lo, uint64_t hi, int64_t pw) noexcept {
    const double N = double(hi - lo);
    t.K = pw > 0 ? std::max<size_t>(size_t((double(pw) + 8 + std::log2(N + 1)) / 64) + 3, 12) : SIZE_MAX;
    t.leaf = std::clamp<uint64_t>(768 / uint64_t(std::bit_width(hi | 1)), 16, 64);   // (a leaf below 2^768: 12 limbs)
    const double lh = hi - lo > 64 ? lf2(hi) : 0, l2h = std::log2(double(hi) + 1);
    uint64_t len = hi - lo;
    unsigned d = 0;
    for (;; ++d) {   // the rightmost node (hi - len, hi]: B bits
        const double B = len <= 64 ? double(len) * l2h : std::max(0.0, lh - lf2(hi - len));
        t.LQ[d] = std::min(size_t((B + 1) / 64) + 2, t.K);
        t.LP[d] = std::min(size_t((B + 6) / 64) + 2, t.K + 1);   // (P / Q <= 1 + ln hi < 2^5)
        if (len <= t.leaf) break;
        len -= len / 2;
    }
    t.D = d;
    const plan::mul_rule r = tree_rule();
    uint64_t f = 0;
    for (unsigned i = d + 1; i-- > 0;) {
        t.RQ[i] = t.LQ[i], t.RP[i] = t.LP[i];
        if (i == d) continue;
        t.RQ[i] = std::max(t.RQ[i], 2 * t.LQ[i + 1]);
        t.sQ.s[i] = plan::slot_of(t.LQ[i + 1], t.LQ[i + 1], r);
        t.RP[i] = std::max(t.RP[i], t.LP[i + 1] + t.LQ[i + 1] + 1);
        t.sP.s[i] = plan::slot_of(t.LP[i + 1], t.LQ[i + 1], r);
        const uint64_t S = std::max(plan::slot_room_bytes(t.sQ.s[i]), plan::slot_room_bytes(t.sP.s[i]));
        f = 2 * take_b(t.RQ[i + 1]) + 2 * take_b(t.RP[i + 1]) + take_b(t.RP[i]) + std::max(f, S);
    }
    t.frame = f;
}
size_t trim(const limb *x, size_t n) noexcept {
    while (n > 1 && !x[n - 1]) --n;
    return n;
}
// the node (lo, hi] at depth d into Q (room RQ[d]) and P (room RP[d]): Q 2^(64 ex), P 2^(64 ex)
void tree_run(const ptree &t, frame &st, unsigned d, uint64_t lo, uint64_t hi, limb *Q, size_t &qn, limb *P, size_t &pn,
              int64_t &ex) noexcept {
    if (hi - lo <= t.leaf) {
        size_t n = 1, m = 1;
        Q[0] = 1;
        // words W = k_1 ... k_j < 2^60 (j <= 16) with S = sum W / k_i < 2^64: P W + Q S over Q W
        P[0] = 0;
        for (uint64_t k = lo + 1; k <= hi;) {
            limb W = k++, S = 1, W2;
            for (unsigned j = 1; k <= hi && j < 16 && !__builtin_mul_overflow(W, k, &W2) && W2 < (limb(1) << 60); ++j, ++k)
                S = S * k + W, W = W2;
            limb c = core::mul_1(P, P, m, W);
            if (c) P[m++] = c;
            while (m < n) P[m++] = 0;
            c = core::addmul_1(P, Q, n, S);
            if (c) c = core::add_1(P + n, m - n, c);
            if (c) P[m++] = c;
            c = core::mul_1(Q, Q, n, W);
            if (c) Q[n++] = c;
        }
        qn = n, pn = trim(P, m), ex = 0;
        return;
    }
    const uint64_t mid = lo + (hi - lo) / 2;
    const plan::mul_rule r = tree_rule();
    const exec e{st};
    frame_scope sc(st);
    mem<false> m{st};
    limb *Ql = m.take(t.RQ[d + 1]), *Qr = m.take(t.RQ[d + 1]);
    limb *Pl = m.take(t.RP[d + 1]), *Pr = m.take(t.RP[d + 1]), *T = m.take(t.RP[d]);
    size_t ql = 0, qr = 0, pl = 0, pr = 0;
    int64_t el = 0, er = 0;
    tree_run(t, st, d + 1, lo, mid, Ql, ql, Pl, pl, el);
    tree_run(t, st, d + 1, mid, hi, Qr, qr, Pr, pr, er);
    {   // P = P_l Q_r + P_r Q_l (before Q's product pads Q_l, Q_r: the same values)
        plan::slot_product_in_rooms(e, P, Pl, pl, Qr, qr, t.sP.s[d], r);
        plan::slot_product_in_rooms(e, T, Pr, pr, Ql, ql, t.sP.s[d], r);
        size_t a = pl + qr;
        const size_t b = pr + ql;
        if (b > a) std::memset(P + a, 0, (b - a) * 8), a = b;
        limb c = core::add_n(P, P, T, b);
        if (c) c = core::add_1(P + b, a - b, c);
        if (c) P[a++] = c;
        pn = trim(P, a);
    }
    plan::slot_product_in_rooms(e, Q, Ql, ql, Qr, qr, t.sQ.s[d], r);
    qn = trim(Q, ql + qr);
    ex = el + er;
    if (qn > t.K) {   // the cut: the top K limbs of Q, P by as many
        const size_t c = qn - t.K;
        std::memmove(Q, Q + c, t.K * 8);
        qn = t.K, ex += int64_t(c);
        std::memmove(P, P + c, (pn - c) * 8);
        pn -= c;
    }
}
// ---------------------------------------------------------------------------------------------------------------
// m! by prime swing (docs/proofs/gamma-fn.md 15.2; the idea of GMP's mpz_oddfac_1): m! = odd(m!) 2^(m - popcount m),
// odd(m!) = odd(floor(m/2)!)^2 odd(swing(m)), swing(m) = m! / floor(m/2)!^2 = prod_(p <= m) p^e_p with e_p = sum_i
// (floor(m / p^i) mod 2): the primes of (m/2, m], (m/4, m/3], ... (floor(m/p) odd) once, those up to sqrt(m) to the power
// e_p (p^e_p <= m); odd(m!) for m <= 25 from a table. A swing's factors go into words, words into leaves of at least
// fact_leaf limbs (single-limb products), leaves into a binary counter (level i: the product of 2^i leaves), so every
// product has a shape known before the run: each operand zero-padded to its bound, the quote exact (mul_need_of at those
// shapes). A value longer than K limbs keeps its top K (ex: the limbs dropped; a square doubles it). The odd primes below
// 2^16 come from a 4 KiB table, above from the prime sieve (nt/prime_sieve.hpp) into a bitmap of the odd numbers.

inline constexpr unsigned fact_table_max = 25;
constexpr std::array<limb, fact_table_max + 1> oddfac_table = [] {
    std::array<limb, fact_table_max + 1> t{};
    limb v = 1;
    t[0] = 1;
    for (unsigned k = 1; k <= fact_table_max; ++k) t[k] = v *= limb(k >> std::countr_zero(k));
    return t;
}();
inline constexpr uint64_t fact_table_primes = uint64_t(1) << 16;
constexpr std::array<uint64_t, fact_table_primes / 128> odd_prime_bits = [] {   // bit i: 2 i + 1 is prime
    std::array<uint64_t, fact_table_primes / 128> b{};
    for (auto &w : b) w = ~uint64_t(0);
    b[0] &= ~uint64_t(1);   // (1)
    for (uint64_t i = 1; (2 * i + 1) * (2 * i + 1) < fact_table_primes; ++i)
        if ((b[i >> 6] >> (i & 63)) & 1)
            for (uint64_t j = ((2 * i + 1) * (2 * i + 1)) / 2; j < fact_table_primes / 2; j += 2 * i + 1) b[j >> 6] &= ~(uint64_t(1) << (j & 63));
    return b;
}();
inline constexpr size_t fact_leaf = 8;          // a leaf's limbs at least (single-limb products below)
// up to this N the odd parts of 1 .. N go into words, the words into the product by single-limb steps (no swing: its
// ranges and the small primes' exponents cost more there; measured, bench/runs/2026-11-10_exact fs.cpp); probes set it
#ifndef SBN4_FACT_DIRECT
inline constexpr uint64_t fact_direct_max = 380;
#else
inline constexpr uint64_t fact_direct_max = SBN4_FACT_DIRECT;
#endif
inline constexpr unsigned fact_levels = 48;
inline constexpr size_t fact_stack_limbs = 2048;   // the stack mode: every buffer within this many limbs, no frame

struct fshape {
    uint64_t N = 0;
    size_t K = SIZE_MAX;
    unsigned J = 0;                            // the levels m_j = N >> j, j = 0 .. J (m_J <= 25)
    unsigned A = 0;                            // the counter's levels (the largest swing's)
    size_t LR[fact_levels], LS[fact_levels];   // odd(m_j!), odd(swing(m_j)) at most (limbs, after the cut)
    size_t cap[fact_levels];                   // the counter's level i at most (after the cut)
    size_t room_r, room_s, room_t, leaf_room;  // R's two buffers, S's, the counter's two temporaries, the leaf's
    uint64_t bitmap_words = 0;                 // 0: the table
    uint64_t chunk = 0, pcap = 0;              // the sieve's chunk (numbers) and its primes' buffer
    size_t total = 0;                          // every buffer's limbs (aligned), the result's first
    size_t out_room = 0;                       // the result's
    uint64_t need = 0;                         // the products' and the sieve's frames at most
    bool stack = false;                        // all on the machine stack, no frame
    bool direct = false;                       // N <= fact_direct_max: single-limb steps
};
uint64_t isqrt_u64(uint64_t m) noexcept {   // floor(sqrt(m)), m < 2^52 here
    uint64_t q = uint64_t(std::sqrt(double(m)));
    while (q * q > m) --q;
    while ((q + 1) * (q + 1) <= m) ++q;
    return q;
}
constexpr size_t al8(size_t n) noexcept { return (n + slack + 7) & ~size_t(7); }   // (a buffer's limbs, 64-byte steps)
// the primes of (x, x + y] through the sieve: 2y / ln y bounds their count (Montgomery and Vaughan 1973, x >= 1, y > 1)
uint64_t fact_chunk(uint64_t pcap) noexcept { return uint64_t(double(pcap) * (std::log(double(pcap)) - 1) / 2); }

// pw: the relative bits N! needs, 0: exact; frame_only: no stack mode (a caller that quotes on its frame)
void fact_shape(fshape &s, uint64_t N, int64_t pw, bool frame_only = false) noexcept {
    s.N = N;
    if (N <= fact_direct_max) {   // odd(N!) < 2^(N bit_width(N)), the shift's limb
        s.direct = true, s.stack = !frame_only;
        s.out_room = size_t(N * uint64_t(std::bit_width(N | 1)) / 64) + 3;
        s.total = al8(s.out_room);
        return;
    }
    s.K = pw > 0 ? std::max<size_t>(size_t((double(pw) + 8 + std::log2(double(N) + 1)) / 64) + 3, 12) : SIZE_MAX;
    unsigned J = 0;
    while ((N >> J) > fact_table_max) ++J;
    s.J = J;
    const plan::mul_rule r = tree_rule();
    uint64_t need = 0;
    s.LR[J] = 1;
    size_t room_r = 2;
    for (unsigned j = J; j-- > 0;) {   // swing(m) <= m 2^(m - 1): m + log2 m bits
        const uint64_t m = N >> j;
        s.LS[j] = std::min(size_t((double(m) + std::log2(double(m)) + 2) / 64) + 2, s.K);
        const size_t a = std::min(2 * s.LR[j + 1], s.K);
        s.LR[j] = std::min(a + s.LS[j], s.K);
        room_r = std::max({room_r, 2 * s.LR[j + 1] + 1, a + s.LS[j] + 1});
        need = std::max({need, plan::mul_need_of(s.LR[j + 1], s.LR[j + 1], true, r).frame,
                         plan::mul_need_of(std::max(a, s.LS[j]), std::min(a, s.LS[j]), false, r).frame});
    }
    s.room_r = room_r + 1;   // (the final shift's spare limb)
    // the counter: leaves of fact_leaf .. fact_leaf + 1 limbs, at most (bits(swing) / (64 (fact_leaf - 1)) + 1) of them
    const uint64_t nl = (N + 48) / (64 * (fact_leaf - 1)) + 1;
    s.A = unsigned(std::bit_width(nl));
    for (unsigned i = 0; i <= s.A; ++i) {
        s.cap[i] = std::min(std::min<size_t>(size_t(1) << std::min(i, 40u), size_t(1) << 40) * (fact_leaf + 1), s.K);
        if (i < s.A) need = std::max(need, plan::mul_need_of(s.cap[i], s.cap[i], false, r).frame);
    }
    s.room_t = 2 * s.cap[s.A] + 2;
    s.room_s = (J ? s.LS[0] : 1) + 1;
    s.leaf_room = std::max(fact_leaf + 2, s.cap[0]) + 1;
    // the primes: the table, else the sieve's chunks into a bitmap
    if (N >= fact_table_primes) {
        s.bitmap_words = N / 128 + 1;
        s.pcap = N < (uint64_t(1) << 26) ? uint64_t(1) << 14 : uint64_t(1) << 16;
        s.chunk = fact_chunk(s.pcap);
        nt::prime_limits pl;
        for (uint64_t x = 0; x < N; x += s.chunk) {
            nt::prime_sieve_plan pp;
            if (nt::prime_sieve_query(x + 1, std::min(x + s.chunk, N) + 1, pl, pp).ok()) need = std::max(need, pp.frame_bytes);
        }
    }
    s.out_room = s.room_r;
    size_t t = al8(s.out_room) + 2 * al8(s.room_r) + al8(s.room_s) + 2 * al8(s.room_t) + al8(s.leaf_room);
    for (unsigned i = 0; i < s.A; ++i) t += al8(s.cap[i] + 1);
    if (s.bitmap_words) t += al8(s.bitmap_words) + al8(s.pcap);
    s.total = t;
    s.need = need;
    s.stack = !frame_only && !need && !s.bitmap_words && t <= fact_stack_limbs;
}
// a value's top K limbs (ex: the limbs dropped)
void fact_cut(limb *x, size_t &n, int64_t &ex, size_t K) noexcept {
    if (n <= K) return;
    std::memmove(x, x + (n - K), K * 8);
    ex += int64_t(n - K), n = K;
}
void fact_pad(limb *x, size_t n, size_t to) noexcept {
    if (to > n) std::memset(x + n, 0, (to - n) * 8);
}
// the odd primes p in (lo, hi] of a bitmap of the odd numbers (bit i: 2 i + 1)
template <class F> void fact_primes(const uint64_t *bits, uint64_t lo, uint64_t hi, F &&f) noexcept {
    if (hi < 3 || hi <= lo) return;
    const uint64_t ia = std::max<uint64_t>(lo + 1, 3) / 2, ib = (hi - 1) / 2;
    if (ia > ib) return;
    for (uint64_t w = ia >> 6; w <= ib >> 6; ++w) {
        uint64_t v = bits[w];
        if (w == ia >> 6) v &= ~uint64_t(0) << (ia & 63);
        if (w == ib >> 6 && (ib & 63) != 63) v &= (uint64_t(2) << (ib & 63)) - 1;
        for (; v; v &= v - 1) f(2 * (64 * w + uint64_t(std::countr_zero(v))) + 1);
    }
}

struct fact_counter {
    const fshape &s;
    const exec e;
    plan::mul_rule r;
    limb *B[fact_levels];
    size_t n[fact_levels];
    int64_t ex[fact_levels];
    bool full[fact_levels];
    limb *T[2];
    limb *L;   // the leaf
    size_t ln = 1;
    limb W = 1;   // the word
    bool any = false;
    void push(limb *x, size_t xn, int64_t xe) noexcept {   // a leaf (or a partial) at level 0
        unsigned i = 0, t = 0;
        for (; full[i]; ++i, t ^= 1) {   // B[i] x at the shape (cap i, cap i) into a temporary
            fact_pad(B[i], n[i], s.cap[i]), fact_pad(x, xn, s.cap[i]);
            plan::mul_by_rule(e, T[t], B[i], s.cap[i], x, s.cap[i], false, r);
            xn = trim(T[t], 2 * s.cap[i]), xe += ex[i], x = T[t], full[i] = false;
            fact_cut(x, xn, xe, s.K);
        }
        std::memcpy(B[i], x, xn * 8);
        n[i] = xn, ex[i] = xe, full[i] = true, any = true;
    }
    void word(limb w) noexcept {
        if (const limb c = core::mul_1(L, L, ln, w)) L[ln++] = c;
        if (ln >= fact_leaf) push(L, ln, 0), L[0] = 1, ln = 1;
    }
    void factor(limb f) noexcept {
        limb t;
        if (__builtin_mul_overflow(W, f, &t)) word(W), W = f;
        else W = t;
    }
    // the product of everything into S (room s.room_s): its length, *se its exponent
    size_t finish(limb *S, int64_t &se) noexcept {
        if (W > 1) word(W);
        if (ln > 1 || L[0] > 1) push(L, ln, 0);
        W = 1, L[0] = 1, ln = 1;
        se = 0;
        if (!any) return S[0] = 1, size_t(1);
        limb *acc = nullptr;   // (in a temporary: padded to the next level's shape, past its own level's room)
        size_t an = 0;
        unsigned t = 0;
        for (unsigned i = 0; i <= s.A; ++i) {
            if (!full[i]) continue;
            full[i] = false;
            if (!acc) {
                acc = T[t], an = n[i], se = ex[i], t ^= 1;
                std::memcpy(acc, B[i], an * 8);
                continue;
            }
            fact_pad(B[i], n[i], s.cap[i]), fact_pad(acc, an, s.cap[i]);
            plan::mul_by_rule(e, T[t], B[i], s.cap[i], acc, s.cap[i], false, r);
            an = trim(T[t], 2 * s.cap[i]), se += ex[i], acc = T[t], t ^= 1;
            fact_cut(acc, an, se, s.K);
        }
        any = false;
        std::memcpy(S, acc, an * 8);
        return an;
    }
};

// N! on the buffer buf (s.total limbs; its first s.out_room limbs the result's), the frame st (s.need above it):
// its value, the twos put back
fx fact_run(const fshape &s, frame &st, limb *buf) noexcept {
    const int64_t e2 = int64_t(s.N - uint64_t(std::popcount(s.N)));   // N! = odd(N!) 2^e2
    if (s.direct) {   // odd(min(N, 25)!) from the table, then the odd parts into words (by pairs: their product off the
                      // word's chain), words by single-limb steps
        limb *R = buf;
        size_t rn = 1;
        R[0] = oddfac_table[std::min<uint64_t>(s.N, fact_table_max)];   // (odd(25!) from the table)
        auto odd = [](uint64_t k) { return k >> std::countr_zero(k); };
        for (uint64_t k = fact_table_max + 1; k <= s.N;) {
            limb W = odd(k++), W2;
            for (; k < s.N && !__builtin_mul_overflow(W, odd(k) * odd(k + 1), &W2); k += 2) W = W2;
            for (; k <= s.N && !__builtin_mul_overflow(W, odd(k), &W2); ++k) W = W2;
            if (const limb c = core::mul_1(R, R, rn, W)) R[rn++] = c;
        }
        const unsigned sh = unsigned(e2 & 63);
        if (sh) {
            limb cy = 0;
            for (size_t i = 0; i < rn; ++i) {
                const limb w = R[i];
                R[i] = (w << sh) | cy, cy = w >> (64 - sh);
            }
            if (cy) R[rn++] = cy;
        }
        return fx{R, int64_t(rn) + (e2 >> 6), uint64_t(rn)};
    }
    limb *at = buf;
    auto take = [&](size_t n) { limb *p = at; at += al8(n); return p; };
    limb *out = take(s.out_room), *Ra = take(s.room_r), *Rb = take(s.room_r), *S = take(s.room_s);
    fact_counter c{s, exec{st}, tree_rule(), {}, {}, {}, {}, {take(s.room_t), take(s.room_t)}, take(s.leaf_room)};
    for (unsigned i = 0; i < s.A; ++i) c.B[i] = take(s.cap[i] + 1), c.full[i] = false;
    c.full[s.A] = false;
    c.L[0] = 1;
    const uint64_t *bits = odd_prime_bits.data();
    if (s.bitmap_words) {   // the odd primes up to N into a bitmap, chunk by chunk
        uint64_t *bm = take(s.bitmap_words), *pb = take(s.pcap);
        std::memset(bm, 0, s.bitmap_words * 8);
        nt::prime_limits pl;
        for (uint64_t x = 0; x < s.N; x += s.chunk) {
            nt::prime_sieve_plan pp;
            if (!nt::prime_sieve_query(x + 1, std::min(x + s.chunk, s.N) + 1, pl, pp).ok()) continue;   // (never: quoted)
            const uint64_t k = std::min(nt::prime_sieve_generate(pp, exec{st}, pb, s.pcap), s.pcap);
            for (uint64_t i = 0; i < k; ++i)
                if (pb[i] & 1) bm[pb[i] >> 7] |= uint64_t(1) << ((pb[i] >> 1) & 63);
        }
        bits = bm;
    }
    limb *R = Ra, *X = Rb;
    R[0] = oddfac_table[s.N >> s.J];
    size_t rn = 1;
    int64_t er = 0;
    for (unsigned j = s.J; j-- > 0;) {
        const uint64_t m = s.N >> j, q = isqrt_u64(m);
        // odd(swing(m)): the primes with floor(m / p) odd above sqrt(m), then p^e_p
        for (uint64_t k = 1; m / k > q; k += 2) fact_primes(bits, std::max(m / (k + 1), q), m / k, [&](uint64_t p) { c.factor(p); });
        fact_primes(bits, 2, q, [&](uint64_t p) {
            unsigned e = 0;
            for (uint64_t t = m / p; t; t /= p) e += unsigned(t & 1);
            if (e) {
                limb f = 1;
                for (unsigned i = 0; i < e; ++i) f *= p;
                c.factor(f);
            }
        });
        int64_t es = 0;
        const size_t sn = c.finish(S, es);
        // R^2 (at LR[j + 1]), cut; times S (at min(2 LR[j + 1], K) x LS[j]), cut
        fact_pad(R, rn, s.LR[j + 1]);
        plan::mul_by_rule(exec{st}, X, R, s.LR[j + 1], R, s.LR[j + 1], true, c.r);
        size_t xn = trim(X, 2 * s.LR[j + 1]);
        int64_t ex = 2 * er;
        fact_cut(X, xn, ex, s.K);
        const size_t a = std::min(2 * s.LR[j + 1], s.K);
        fact_pad(X, xn, a), fact_pad(S, sn, s.LS[j]);
        plan::mul_by_rule(exec{st}, R, X, a, S, s.LS[j], false, c.r);
        rn = trim(R, a + s.LS[j]), er = ex + es;
        fact_cut(R, rn, er, s.K);
    }
    // N! = odd(N!) 2^(64 er) 2^e2
    const unsigned sh = unsigned(e2 & 63);
    limb cy = 0;
    for (size_t i = 0; i < rn; ++i) {
        const limb w = R[i];
        out[i] = sh ? (w << sh) | cy : w;
        cy = sh ? w >> (64 - sh) : 0;
    }
    if (cy) out[rn++] = cy;
    return fx{out, int64_t(rn) + er + (e2 >> 6), uint64_t(rn)};
}

template <bool M> bool build_ctx(mem<M> &m, const exec &e, const ctx_shape &s, unsigned threads, limb *store_limbs,
                                 gamma_coef *coef, gamma_coef &ls, gamma_coef &pis, gamma_coef &egs) noexcept {
    ops o{e};
    uint64_t at = 0;
    // pi, 2 pi, (2 pi)^2 at max(p, Q) + 128 bits
    const int64_t P = std::max<int64_t>(s.p, s.Q) + 160;
    series::series_limits sl;
    series::constant_plan cp;
    if (!series::constant_query(series::constant_id::pi, -P, sl, series::series_switches{}, cp).ok()) return false;
    limb *pz = m.take(size_t(cp.limbs) + 2);
    fx pi{pz, 1, 0}, two_pi{nullptr, 0, 0}, t2{nullptr, 0, 0};
    // (a product's room: up to the sum of its operands' windows, each at most the shape's k)
    limb *tpz = m.take(size_t(cp.limbs) + 6), *t2z = m.take(2 * size_t(cp.limbs) + 12), *wz = m.take(1);
    if constexpr (!M) {
        const fxr rp = series::constant_execute(cp, e, pz);
        pi = fx{pz, rp.e, rp.ns};
        const fx two = word_fx(wz, 2);
        two_pi = o.mul(tpz, pi, two, -P + 4);
        t2 = o.mul(t2z, two_pi, two_pi, -P + 8);
    }
    // log sqrt(2 pi) on the grid 2^-(p + 16)
    {
        limb *lz = m.take(s.Lp), *hz = m.take(s.Lp + 4);
        if constexpr (!M) {
            const fx l = o.log(lz, two_pi, -s.p - 24);
            limb hw = limb(1) << 63;
            const fx half{&hw, 0, 1};
            const fx h = o.mul(hz, l, half, -s.p - 20);
            ls = store(store_limbs, at, h);
        }
    }
    // pi on the grid 2^-(p + 24)
    if constexpr (!M) pis = store(store_limbs, at, trunc_view(pi, -s.p - 24));
    // Euler's constant within 2^-(p + 24) (psi's integer points, docs/proofs/gamma-fn.md 15; its plan's frame above the
    // takes: ctx_query)
    if (!s.once) {
        series::constant_plan gp;
        if (!series::constant_query(series::constant_id::gamma, -s.p - 24, sl, series::series_switches{}, gp).ok()) return false;
        limb *gz = m.take(size_t(gp.limbs));
        if constexpr (!M) {
            const fxr rg = series::constant_execute(gp, e, gz);
            egs = store(store_limbs, at, trunc_view(fx{gz, rg.e, rg.ns}, -s.p - 24));
        }
    }
    // k < K0: exact Bernoulli numbers, c_k = (-1)^(k+1) N_2k / (D_2k 2k (2k - 1))
    if (s.K0 > 2) {
        special::bernoulli_limits bl;
        bl.threads = threads;
        special::bernoulli_plan bp;
        if (!special::bernoulli_query(2, 2 * (s.K0 - 1), bl, bp).ok()) return false;
        limb *bt = m.take(size_t(bp.table_bytes / 8) + 1);
        limb *den = m.take(64), *cz = m.take(s.Lp + 4);
        if constexpr (!M) {
            special::bernoulli_table tab;
            {
                frame_scope sc(e.stack);
                if (!special::bernoulli_execute(bp, e, bt, tab).ok()) return false;
            }
            for (uint64_t k = 1; k < s.K0; ++k) {
                const special::bernoulli_entry &en = tab.entry[(2 * k - tab.lo) / 2];
                const fx num = int_fx(tab.limbs + en.num_off, en.num_len, k % 2 == 0);
                SBN4_REQUIRE(en.den_len + 1 <= 64, "gamma: a denominator within its room");
                std::memcpy(den, tab.limbs + en.num_off + en.num_len, en.den_len * 8);
                const limb c = core::mul_1(den, den, en.den_len, limb(2 * k) * limb(2 * k - 1));
                size_t dn = en.den_len;
                if (c) den[dn++] = c;
                const fx ck = o.div(cz, num, int_fx(den, dn), ifloor(lk_of(k, s.p, s.lz, s.N)) - 2);
                coef[k] = store(store_limbs, at, ck);
            }
        }
    }
    // k >= K0: the float stream (docs/proofs/gamma-fn.md 3)
    if (s.K0 < s.N) {
        const uint64_t k1 = s.N - 1;
        auto lF = [&](uint64_t k) {   // log2 F_k, F_k = 2 (2k - 2)! / (2 pi)^2k
            int sg = 0;
            return 1.0 + (::lgamma_r(2.0 * double(k) - 1, &sg) - 2.0 * double(k) * ln2pi) / ln2;
        };
        const size_t Lq = s.Lq;
        // F_k1 = 2 (2k1 - 2)! / (2 pi)^(2 k1)
        limb *Fa = m.take(Lq), *Fb = m.take(Lq), *pa = m.take(2 * Lq), *pb = m.take(2 * Lq), *pt = m.take(2 * Lq + 4);
        fshape ft;   // (2 k1 - 2)! to relative Q + 64 bits by prime swing (proof 15), its frame above the takes
        fact_shape(ft, 2 * k1 - 2, s.Q + 64, true);
        limb *fz = m.take(ft.total), *w2 = m.take(1);
        fx F{Fa, 0, 0};
        {
            if constexpr (M) {
                m.used += ft.need;
            } else {
                frame_scope sc(e.stack);
                const fx f0 = fact_run(ft, e.stack, fz);
                const fx fac = trunc_view(f0, f0.e * 64 - s.Q - 64);
                // (2 pi)^(2 k1) = t2^k1, left to right, relative Q + 32
                fx R = copy_to(pa, trunc_view(t2, -s.Q - 64));
                const int hb = 63 - __builtin_clzll(k1);
                double lr = std::log2(39.47841760435743);
                limb *bufs[2] = {pa, pb};
                int cur = 0;
                for (int b = hb - 1; b >= 0; --b) {
                    lr *= 2;
                    R = o.mul(bufs[cur ^ 1], R, R, ifloor(lr) - s.Q - 32);
                    cur ^= 1;
                    if ((k1 >> b) & 1) {
                        lr += std::log2(39.47841760435743);
                        R = o.mul(bufs[cur ^ 1], R, t2, ifloor(lr) - s.Q - 32);
                        cur ^= 1;
                    }
                }
                const fx two = word_fx(w2, 2);
                const fx f2 = o.mul(pt, fac, two, ifloor(lF(k1) + std::log2(39.47841760435743) * double(k1)) - s.Q - 24);
                F = o.div(Fa, f2, R, ifloor(lF(k1)) - s.Q - 16);
            }
        }
        // the powers j^-2k (2 <= j <= jmax): mantissas of Rl limbs, entering where they first matter
        const uint64_t J = uint64_t(s.jmax) + 1;
        zpow *zp = reinterpret_cast<zpow *>(m.take((J + 2) * sizeof(zpow) / 8 + 1));
        size_t zroom = 0;
        for (uint64_t j = 2; j <= J; ++j) zroom += size_t(std::max(64.0, double(s.Q) - 2.0 * double(s.K0) * std::log2(double(j)) + 64) / 64) + 4;
        limb *zl = m.take(zroom);
        limb *pw1 = m.take(Lq + 2), *pw2 = m.take(Lq + 2), *pw3 = m.take(Lq + 4), *zs1 = m.take(Lq + 4), *zs2 = m.take(Lq + 4),
             *fzp = m.take(2 * Lq + 8), *ckz = m.take(Lq + 4), *dvz = m.take(1);
        if constexpr (!M) {
            size_t zat = 0, na = 0;
            uint64_t jn = 2;
            limb *Fbuf[2] = {Fa, Fb};
            int fc = 0;
            for (uint64_t k = k1;; --k) {
                // entering powers: 2k log2 j <= qbits(k) + 32
                while (jn <= J && 2.0 * double(k) * std::log2(double(jn)) <= qbits(s, k) + 32) {
                    const double Rb = std::max(64.0, double(s.Q) - 2.0 * double(s.K0) * std::log2(double(jn)) + 64);
                    const size_t Rl = size_t(Rb / 64) + 1;
                    // j^2k exactly (below 2^(Q + 32)), then its inverse on Rl limbs
                    limb *pw = pw1, *tmp = pw2;
                    size_t pn = 1;
                    pw[0] = 1;
                    {   // left to right: pw = j^(2k)
                        const uint64_t ex = 2 * k;
                        const int hb = 63 - __builtin_clzll(ex);
                        pw[0] = jn;
                        pn = 1;
                        for (int b = hb - 1; b >= 0; --b) {
                            (void)sbn4::mul(exec{e.stack}, pw3, pw, pn, pw, pn);
                            pn *= 2;
                            while (pn && !pw3[pn - 1]) --pn;
                            std::memcpy(pw, pw3, pn * 8);
                            if ((ex >> b) & 1) {
                                const limb c = core::mul_1(pw, pw, pn, jn);
                                if (c) pw[pn++] = c;
                            }
                        }
                        (void)tmp;
                    }
                    const fx pwf = int_fx(pw, pn);
                    limb ow = 1;
                    const fx one{&ow, 1, 1};
                    const int64_t top = -int64_t(std::floor(2.0 * double(k) * std::log2(double(jn))));   // 2^top >= j^-2k
                    const fx inv = o.div(pw3, one, pwf, top - int64_t(64 * Rl) - 8);
                    zpow &z = zp[na++];
                    z.j = jn, z.m = zl + zat, z.Rl = Rl;
                    z.n = size_t(fp::len(inv.ns));
                    std::memcpy(z.m, inv.d, z.n * 8);
                    z.e = 64 * (inv.e - int64_t(z.n));
                    if (z.n > Rl) {
                        const size_t d = z.n - Rl;
                        std::memmove(z.m, z.m + d, Rl * 8);
                        z.n = Rl, z.e += 64 * int64_t(d);
                    }
                    zat += Rl + 3;
                    ++jn;
                }
                // c_k = (-1)^(k+1) (F + F (zeta(2k) - 1)) on its grid
                const int64_t gk = ifloor(lk_of(k, s.p, s.lz, s.N)) - 2;
                fx ck = F;
                if (na) {
                    fx Z{nullptr, 0, 0};
                    limb *zb[2] = {zs1, zs2};
                    int zc = 0;
                    for (size_t i = 0; i < na; ++i) {
                        const zpow &z = zp[i];
                        const fx v{z.m, z.e / 64 + int64_t(z.n), uint64_t(z.n)};
                        if (!i) Z = v;
                        else {
                            Z = ops::add(zb[zc], Z, v, -int64_t(qbits(s, k)) - 24);
                            zc ^= 1;
                        }
                    }
                    const fx FZ = o.mul(fzp, F, Z, gk - 2);
                    ck = ops::add(ckz, F, FZ, gk - 1);
                }
                if (k % 2 == 0) ck.ns ^= fp::sign_bit;
                // (F itself rounded to the grid: the stored value)
                const fx cks = trunc_view(ck, gk);
                coef[k] = store(store_limbs, at, cks);
                if (k == s.K0) break;
                // next k: powers times j^2 (back to Rl limbs); F times (2 pi)^2 / ((2k - 2)(2k - 3))
                for (size_t i = 0; i < na; ++i) {
                    zpow &z = zp[i];
                    const limb c = core::mul_1(z.m, z.m, z.n, z.j * z.j);
                    if (c) z.m[z.n++] = c;
                    if (z.n > z.Rl) {
                        const size_t d = z.n - z.Rl;
                        std::memmove(z.m, z.m + d, z.Rl * 8);
                        z.n = z.Rl, z.e += 64 * int64_t(d);
                    }
                }
                const fx FT = o.mul(pt, F, t2, ifloor(lF(k) + 5.3) - s.Q - 8);
                const fx dv = word_fx(dvz, (2 * k - 2) * (2 * k - 3));
                F = o.div(Fbuf[fc ^ 1], FT, dv, ifloor(lF(k - 1)) - s.Q - 8);
                fc ^= 1;
            }
        }
    }
    (void)at;
    return o.ok;
}

// ---------------------------------------------------------------------------------------------------------------
// A call

struct call_shape {
    gamma_fn fn;
    double xv, lx, lres;   // x, log2 x, log2 |f(x)| (an estimate; the bound below adds a margin)
    int64_t pw;         // S's absolute bits (and rf's relative)
    uint64_t r, m, N;   // the shift, the block length, the terms
    double lz;
    size_t Lw;          // a working value's limbs
    bool zero;          // |f(x)| below 2^leps: z = 0
};

call_shape call_shape_of(const fx &x, int64_t leps, gamma_fn fn, uint64_t zmin) noexcept {
    call_shape c{};
    c.fn = fn;
    c.xv = xval(x);
    c.lx = l2fx(x);
    c.lres = fn == gamma_fn::digamma ? lres_psi_fx(x) : lres_of(fn, lg_pos(x));
    if (c.lres + 2 < double(leps)) {
        c.zero = true;
        return c;
    }
    c.pw = fn == gamma_fn::lgamma || fn == gamma_fn::digamma ? -leps + 12 : int64_t(std::ceil(c.lres - double(leps))) + 12;
    c.pw = std::max<int64_t>(c.pw, 16);
    c.r = c.xv < double(zmin) ? uint64_t(std::ceil(double(zmin) - c.xv)) : 0;
    const double zv = c.xv + double(c.r);
    c.lz = std::log2(zv);
    c.N = n_for(c.pw, c.lz);
    c.m = c.r ? std::max<uint64_t>(1, std::min<uint64_t>(48, uint64_t(std::sqrt(double(c.r))))) : 0;
    // (a working value's limbs: its relative bits plus the integer bits of S ~ log Gamma, not Gamma's exponent)
    c.Lw = size_t((double(c.pw) + 64 + std::max(0.0, c.lz) + std::log2(std::fabs(c.lres) * ln2 + c.lz + 2)) / 64) + 6;
    return c;
}

// rf block coefficients: prod_{t < mm} (x + c0 + t) = sum a_i x^i, a_i of cl limbs
size_t block_limbs(uint64_t mm, uint64_t c0) noexcept { return size_t(double(mm) * std::log2(double(c0 + mm + 1)) / 64) + 2; }

// rf(x~, r) = x~ (x~ + 1) ... (x~ + r - 1) by rectangular splitting (docs/proofs/gamma-fn.md 7): relative error below
// 2^-(pw + 15.2); blocks of mm = min(48, floor(sqrt r)) factors, each block's integer polynomial against x^0 .. x^mm (the
// powers on relative rb = pw + 16 + log2(blocks + 1) bits), every term positive; lrf: log2 of the product's upper bound.
// xv, lx: x~ as a double and log2 x~ (x~ > 0); Lw: a working value's limbs (the products' outputs take 2 Lw + 8)
template <bool M> fx rf_rect(mem<M> &m, ops &o, const fx &xt, double xv, double lx, uint64_t r, int64_t pw, size_t Lw0,
                             double &lrf) noexcept {
    fx RF{nullptr, 0, 0};
    lrf = 0;
    const size_t Lw = 2 * Lw0 + 8;
    const uint64_t mm = std::max<uint64_t>(1, std::min<uint64_t>(48, uint64_t(std::sqrt(double(r))))), nb = (r + mm - 1) / mm;
    const double rb = double(pw) + 16 + std::log2(double(nb) + 1);   // relative bits of every value here
    limb *pows = m.take(size_t(mm + 1) * Lw);
    const size_t cl = block_limbs(mm, r);
    limb *ac = m.take(size_t(mm + 1) * (cl + 1)), *tmpc = m.take(cl + 1);
    const size_t Lb = Lw + cl + 8;   // (a term a_i x^i: the short operand exact, cl + Lw limbs)
    limb *bs1 = m.take(Lb), *bs2 = m.take(Lb), *bt = m.take(Lb), *rf1 = m.take(Lb), *rf2 = m.take(Lb);
    if constexpr (!M) {
        fx P[49];
        limb ow = 1;
        P[0] = fx{&ow, 1, 1};
        P[1] = trunc_view(xt, ifloor(lx - rb) - 8);
        for (uint64_t i = 2; i <= mm; ++i) P[i] = o.mul(pows + i * Lw, P[i - 1], P[1], ifloor(double(i) * lx - rb) - 8);
        limb *rb2[2] = {rf1, rf2};
        int rc = 0;
        bool first = true;
        for (uint64_t j0 = 0; j0 < r; j0 += mm) {
            const uint64_t mb = std::min<uint64_t>(mm, r - j0);
            std::memset(ac, 0, size_t(mm + 1) * (cl + 1) * 8);
            ac[0] = 1;
            for (uint64_t t = 0; t < mb; ++t) {   // a(x) *= (x + j0 + t)
                const limb cc = j0 + t;
                for (uint64_t i = t + 1; i >= 1; --i) {
                    limb *ai = ac + i * (cl + 1), *aj = ac + (i - 1) * (cl + 1);
                    core::mul_1(tmpc, ai, cl + 1, cc);
                    core::add_n(ai, tmpc, aj, cl + 1);
                }
                core::mul_1(ac, ac, cl + 1, cc);
            }
            // the block's value: sum a_i x^i (every term positive), relative rb
            double lb = 0;   // log2 of the block's value (its grid's reference: a lower estimate would cost bits)
            for (uint64_t t = 0; t < mb; ++t) lb += j0 + t ? std::log2(xv + double(j0 + t)) : lx;
            lb += 1e-9 * double(mb) + 1e-6;   // (an upper bound: the per-block margins add up in lrf)
            fx sum{nullptr, 0, 0};
            limb *sb[2] = {bs1, bs2};
            int sc = 0;
            for (uint64_t i = 0; i <= mb; ++i) {
                const fx ai = int_fx(ac + i * (cl + 1), cl + 1);
                if (!fp::len(ai.ns)) continue;
                const fx tv = o.mul(bt, ai, P[i], ifloor(lb - rb) - 8);
                if (!fp::len(sum.ns)) sum = copy_to(sb[sc], tv), sc ^= 1;
                else {
                    sum = ops::add(sb[sc], sum, tv, ifloor(lb - rb) - 6);
                    sc ^= 1;
                }
            }
            lrf += lb;
            if (first) RF = copy_to(rb2[rc], sum), rc ^= 1, first = false;
            else {
                RF = o.mul(rb2[rc], RF, sum, ifloor(lrf - rb) - 4);
                rc ^= 1;
            }
        }
    }
    return RF;
}

// rf(x~, r) and its derivative by rectangular splitting (psi's shift, proof 14.3): each block B = sum a_i x^i and B' = sum
// i a_i x^(i-1) (every term positive) against the same powers; RF' <- RF' B + RF B', RF <- RF B. Relative bits rb = pw +
// 16 + log2(blocks + 1) + log2 H (H = RF' / RF = sum 1/(x + k) <= 2^lh). RF, RFd into the caller's names.
template <bool M> void rf_rect_jet(mem<M> &m, ops &o, const fx &xt, double xv, double lx, uint64_t r, int64_t pw, size_t Lw0,
                                   double lh, fx &RF, fx &RFd) noexcept {
    RF = RFd = fx{nullptr, 0, 0};
    const size_t Lw = 2 * Lw0 + 8;
    const uint64_t mm = std::max<uint64_t>(1, std::min<uint64_t>(48, uint64_t(std::sqrt(double(r))))), nb = (r + mm - 1) / mm;
    const double rb = double(pw) + 16 + std::log2(double(nb) + 1) + std::max(0.0, lh);
    limb *pows = m.take(size_t(mm + 1) * Lw);
    const size_t cl = block_limbs(mm, r);
    limb *ac = m.take(size_t(mm + 1) * (cl + 1)), *tmpc = m.take(cl + 1), *ic = m.take(cl + 2);
    const size_t Lb = Lw + cl + 8;
    limb *bs1 = m.take(Lb), *bs2 = m.take(Lb), *bt = m.take(Lb), *ds1 = m.take(Lb), *ds2 = m.take(Lb);
    limb *rf1 = m.take(Lb), *rf2 = m.take(Lb), *rd1 = m.take(Lb), *rd2 = m.take(Lb), *t1 = m.take(Lb), *t2 = m.take(Lb);
    if constexpr (!M) {
        fx P[49];
        limb ow = 1;
        P[0] = fx{&ow, 1, 1};
        P[1] = trunc_view(xt, ifloor(lx - rb) - 8);
        for (uint64_t i = 2; i <= mm; ++i) P[i] = o.mul(pows + i * Lw, P[i - 1], P[1], ifloor(double(i) * lx - rb) - 8);
        limb *rb2[2] = {rf1, rf2}, *rd2b[2] = {rd1, rd2};
        int rc = 0;
        bool first = true;
        double lrf = 0, lrfd = 0;
        for (uint64_t j0 = 0; j0 < r; j0 += mm) {
            const uint64_t mb = std::min<uint64_t>(mm, r - j0);
            std::memset(ac, 0, size_t(mm + 1) * (cl + 1) * 8);
            ac[0] = 1;
            for (uint64_t t = 0; t < mb; ++t) {
                const limb cc = j0 + t;
                for (uint64_t i = t + 1; i >= 1; --i) {
                    limb *ai = ac + i * (cl + 1), *aj = ac + (i - 1) * (cl + 1);
                    core::mul_1(tmpc, ai, cl + 1, cc);
                    core::add_n(ai, tmpc, aj, cl + 1);
                }
                core::mul_1(ac, ac, cl + 1, cc);
            }
            double lb = 0, hb = 0;   // log2 B (upper), B' / B = sum 1/(x + j0 + t)
            for (uint64_t t = 0; t < mb; ++t) {
                lb += j0 + t ? std::log2(xv + double(j0 + t)) : lx;
                hb += j0 + t ? 1.0 / (xv + double(j0 + t)) : std::exp2(std::min(-lx, 1000.0));
            }
            lb += 1e-9 * double(mb) + 1e-6;
            const double lbd = lb + std::log2(hb) + 1e-6;
            fx sum{nullptr, 0, 0}, sumd{nullptr, 0, 0};
            limb *sb[2] = {bs1, bs2}, *sd[2] = {ds1, ds2};
            int sc = 0, scd = 0;
            for (uint64_t i = 0; i <= mb; ++i) {
                const fx ai = int_fx(ac + i * (cl + 1), cl + 1);
                if (!fp::len(ai.ns)) continue;
                const fx tv = o.mul(bt, ai, P[i], ifloor(lb - rb) - 8);
                sum = fp::len(sum.ns) ? ops::add(sb[sc], sum, tv, ifloor(lb - rb) - 6) : copy_to(sb[sc], tv);
                sc ^= 1;
                if (i) {   // i a_i x^(i-1)
                    ic[cl + 1] = core::mul_1(ic, ac + i * (cl + 1), cl + 1, limb(i));
                    const fx tvd = o.mul(bt, int_fx(ic, cl + 2), P[i - 1], ifloor(lbd - rb) - 8);
                    sumd = fp::len(sumd.ns) ? ops::add(sd[scd], sumd, tvd, ifloor(lbd - rb) - 6) : copy_to(sd[scd], tvd);
                    scd ^= 1;
                }
            }
            if (first) {
                RF = copy_to(rb2[rc], sum), RFd = copy_to(rd2b[rc], sumd), rc ^= 1, first = false;
                lrf = lb, lrfd = lbd;
                continue;
            }
            const double lnew = lrf + lb, ldnew = std::log2(std::exp2(lrfd + lb - lnew) + std::exp2(lrf + lbd - lnew)) + lnew + 1e-6;
            const fx a1 = o.mul(t1, RFd, sum, ifloor(lrfd + lb - rb) - 6);
            const fx a2 = o.mul(t2, RF, sumd, ifloor(lrf + lbd - rb) - 6);
            RFd = ops::add(rd2b[rc], a1, a2, ifloor(ldnew - rb) - 4);
            RF = o.mul(rb2[rc], RF, sum, ifloor(lnew - rb) - 4);
            rc ^= 1;
            lrf = lnew, lrfd = ldnew;
        }
    }
}

// psi by Stirling (proof 14.3): z = x~ + r, psi(z) = log z - 1/(2z) - sum_{k=1}^{N-1} (2k - 1) c_k z^(-2k) (the remainder
// below (2N - 1) |c_N| z^-2N <= (2N / z) 2^-(pw + 8)), the sum by Horner in w = 1/z^2 on the coefficients (2k - 1) c_k
// (each step's grid lk + log2 z: its term's), psi(x) = psi(z) - sum_{k<r} 1/(x~ + k) (rf_rect_jet). Absolute: pw = -leps + 12.
template <bool M> bool run_psi(mem<M> &m, const exec &e, const call_shape &c, const gamma_ctx &g, const fx &x, int64_t leps,
                               fxr &out, limb *z) noexcept {
    ops o{e};
    o.kq = int64_t(c.Lw) + 4, o.pa = m.take(size_t(o.kq) + 2), o.pb = m.take(size_t(o.kq) + 2);
    const int64_t pw = c.pw;
    // x~: |psi'(x)| <= 1/x^2 + 2 (x > 0), so |x - x~| <= x 2^-keep with keep = pw + 8 + log2(1/x + 2x + 2)
    const double lt = c.lx < -500 ? -c.lx : std::log2(std::exp2(-c.lx) + 2 * std::exp2(std::min(c.lx, 500.0)) + 2);
    const int64_t xl = ifloor(c.lx - (double(pw) + 8 + lt));
    fx xt = M ? fx{nullptr, 0, 0} : trunc_view(x, xl);
    const size_t Lw = 2 * c.Lw + 8;
    limb *zz = m.take(Lw + 2), *rw = m.take(1), *wv = m.take(Lw), *z2 = m.take(Lw);
    limb *acc1 = m.take(Lw), *acc2 = m.take(Lw), *tm = m.take(Lw), *dk = m.take(Lw + 2), *tl = m.take(Lw);
    limb *lzv = m.take(Lw), *hz = m.take(Lw), *s1 = m.take(Lw + 2), *s2 = m.take(Lw + 2);
    fx Z{nullptr, 0, 0}, PZ{nullptr, 0, 0};
    if constexpr (!M) {
        Z = c.r ? ops::add(zz, xt, word_fx(rw, c.r), xl - 64) : xt;
        const uint64_t N = c.N;
        const fx Z2 = o.mul(z2, Z, Z, ifloor(2 * c.lz - double(pw)) - 16);
        limb ow = 1;
        const fx one{&ow, 1, 1};
        const fx W = o.div(wv, one, Z2, ifloor(lk_of(1, pw, c.lz, N) - 2 * c.lz) - 8);
        SBN4_REQUIRE(N <= g.n, "gamma: the context's terms cover the call");
        auto dcoef = [&](uint64_t k, int64_t grid) {   // (2k - 1) c_k on the grid (c_k cut 2 + log2(2k) bits finer)
            const fx ck = trunc_view(coef_fx(g, g.coef[k]), grid - 2 - int64_t(std::bit_width(2 * k)));
            const int64_t n = fp::len(ck.ns);
            dk[n] = core::mul_1(dk, ck.d, size_t(n), limb(2 * k - 1));
            int64_t nn = n + 1, ee = ck.e + 1;
            while (nn && !dk[nn - 1]) --nn, --ee;
            return fx{dk, ee, uint64_t(nn) | (ck.ns & fp::sign_bit)};
        };
        limb *ab[2] = {acc1, acc2};
        int ac = 0;
        fx acc = dcoef(N - 1, ifloor(lk_of(N - 1, pw, c.lz, N) + c.lz));
        acc = copy_to(ab[ac], acc), ac ^= 1;
        for (uint64_t k = N - 2; k >= 1; --k) {
            const int64_t lk = ifloor(lk_of(k, pw, c.lz, N) + c.lz);
            const fx t = o.mul(tm, W, acc, lk - 2);
            acc = ops::add(ab[ac], dcoef(k, lk), t, lk - 1);
            ac ^= 1;
            if (k == 1) break;
        }
        const fx T = o.mul(tl, W, acc, -pw - 10);
        const fx LZ = o.log(lzv, Z, -pw - 10);
        limb hw = limb(1) << 63;
        const fx half{&hw, 0, 1};
        const fx h = o.div(hz, half, Z, -pw - 10);
        PZ = ops::add(s1, LZ, h, -pw - 8, true);
        PZ = ops::add(s2, PZ, T, -pw - 8, true);
    }
    fx RF{nullptr, 0, 0}, RFd{nullptr, 0, 0};
    if (c.r) {
        const double hx = std::log(std::max(1.0, (c.xv + double(c.r)) / std::max(c.xv, 1e-300))) + std::exp2(std::min(-c.lx, 1000.0)) + 1;
        rf_rect_jet(m, o, xt, c.xv, c.lx, c.r, pw, c.Lw, std::log2(hx) + 1, RF, RFd);
    }
    limb *hk = m.take(2 * Lw + 8), *ez = m.take(2 * Lw + 8);
    if constexpr (!M) {
        fx res = PZ;
        if (c.r) {
            const fx H = o.div(hk, RFd, RF, -pw - 8);
            res = ops::add(ez, PZ, H, leps - 2, true);
        }
        const fx tr = trunc_view(res, leps - 1);
        if (fp::len(tr.ns)) std::memcpy(z, tr.d, size_t(fp::len(tr.ns)) * 8);
        out = fxr{tr.e, tr.ns};
    }
    return o.ok;
}

template <bool M> bool run_call(mem<M> &m, const exec &e, const call_shape &c, const gamma_ctx &g, const fx &x, int64_t leps,
                                fxr &out, limb *z) noexcept {
    ops o{e};
    o.kq = int64_t(c.Lw) + 4, o.pa = m.take(size_t(o.kq) + 2), o.pb = m.take(size_t(o.kq) + 2);
    const int64_t pw = c.pw;
    // x~ = x on the grid that keeps psi(x) dx within 2^-(pw + 6): relative pw + log2(x (1 + log2 x)) + 8
    const double keep = double(pw) + 8 + std::max(0.0, std::log2(std::max(c.xv, 1.0) * (1 + std::log2(std::max(c.xv, 2.0)))));
    const int64_t xl = ifloor(c.lx - keep);
    fx xt = M ? fx{nullptr, 0, 0} : trunc_view(x, xl);
    const size_t Lw = 2 * c.Lw + 8;   // (a product of two working values: up to the sum of their limbs)
    limb *zz = m.take(Lw + 2), *rw = m.take(1), *wv = m.take(Lw), *z2 = m.take(Lw);
    fx Z{nullptr, 0, 0};
    if constexpr (!M) {
        Z = c.r ? ops::add(zz, xt, word_fx(rw, c.r), xl - 64) : xt;   // exact (x~'s grid is above xl)
    }
    // the tail: Horner in w = 1/z^2, acc_k on 2^lk(k)
    limb *acc1 = m.take(Lw), *acc2 = m.take(Lw), *tm = m.take(Lw), *tl = m.take(Lw);
    fx tail{nullptr, 0, 0};
    if constexpr (!M) {
        const uint64_t N = c.N;
        const fx Z2 = o.mul(z2, Z, Z, ifloor(2 * c.lz - double(pw)) - 16);
        limb ow = 1;
        const fx one{&ow, 1, 1};
        const fx W = o.div(wv, one, Z2, ifloor(lk_of(1, pw, c.lz, N) - 2 * c.lz) - 8);
        SBN4_REQUIRE(N <= g.n, "gamma: the context's terms cover the call");
        limb *ab[2] = {acc1, acc2};
        int ac = 0;
        fx acc = coef_fx(g, g.coef[N - 1]);
        for (uint64_t k = N - 2; k >= 1; --k) {
            const int64_t lk = ifloor(lk_of(k, pw, c.lz, N));
            const fx t = o.mul(tm, W, acc, lk - 2);
            acc = ops::add(ab[ac], trunc_view(coef_fx(g, g.coef[k]), lk - 2), t, lk - 1);
            ac ^= 1;
            if (k == 1) break;
        }
        tail = o.div(tl, acc, Z, -pw - 10);
    }
    // S = (z - 1/2) log z - z + log sqrt(2 pi) + tail
    limb *lzv = m.take(Lw), *zh = m.take(Lw + 2), *t1 = m.take(Lw + 2), *s1 = m.take(Lw + 2), *s2 = m.take(Lw + 2), *s3 = m.take(Lw + 2);
    fx S{nullptr, 0, 0};
    if constexpr (!M) {
        const fx LZ = o.log(lzv, Z, ifloor(-double(pw) - c.lz) - 10);
        limb hw = limb(1) << 63;
        const fx half{&hw, 0, 1};
        const fx ZH = ops::add(zh, Z, half, xl - 64, true);
        const fx T1 = o.mul(t1, ZH, LZ, -pw - 8);
        S = ops::add(s1, T1, Z, -pw - 8, true);
        S = ops::add(s2, S, trunc_view(coef_fx(g, g.ls), -pw - 12), -pw - 8);
        S = ops::add(s3, S, tail, -pw - 8);
    }
    // rf(x~, r) by rectangular splitting
    fx RF{nullptr, 0, 0};
    double lrf = 0;
    if (c.r) RF = rf_rect(m, o, xt, c.xv, c.lx, c.r, pw, c.Lw, lrf);
    // the result
    limb *ez = m.take(2 * Lw + 8), *lrz = m.take(2 * Lw + 8);
    if constexpr (!M) {
        fx res{nullptr, 0, 0};
        if (c.fn == gamma_fn::lgamma) {
            if (c.r) {
                const fx LR = o.log(lrz, RF, leps - 4);
                res = ops::add(ez, S, LR, leps - 2, true);
            } else {
                res = trunc_view(S, leps - 1);
            }
            const fx t = trunc_view(res, leps - 1);
            std::memcpy(z, t.d, size_t(fp::len(t.ns)) * 8);
            out = fxr{t.e, t.ns};
        } else {   // Gamma = exp(S) / rf, 1 / Gamma = rf exp(-S): into ez on leps - 2, then cut to the grid of leps - 1
            fx Sx = trunc_view(S, -pw - 6);
            const bool inv = c.fn == gamma_fn::rgamma;
            if (inv) Sx.ns ^= fp::sign_bit;
            fx res2{nullptr, 0, 0};
            if (c.r) {
                const fx Y = o.exp(lrz, Sx, ifloor(c.lres + (inv ? -lrf : lrf)) - pw - 6);
                res2 = inv ? o.mul(ez, Y, RF, leps - 2) : o.div(ez, Y, RF, leps - 2);
            } else {
                res2 = o.exp(ez, Sx, leps - 2);
            }
            const fx t = trunc_view(res2, leps - 1);
            std::memcpy(z, t.d, size_t(fp::len(t.ns)) * 8);
            out = fxr{t.e, t.ns};
        }
    }
    (void)lrz;
    return o.ok;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------

namespace {
// the context's plan; once: for one call (its own shift, plan.reserved bit 0)
status ctx_query(int64_t p, const gamma_limits &lim, gamma_ctx_plan &pl, bool once) noexcept {
    std::memset(&pl, 0, sizeof pl);
    if (p < 1 || p > gamma_max_p) return status{code::unsupported, subject::size_limit, gamma_limit_p, 0};
    const unsigned threads = std::max(1u, lim.threads);
    const ctx_shape s = ctx_shape_of(p, threads, once);
    pl.p = p, pl.zmin = s.zmin, pl.n = s.N, pl.k0 = s.K0, pl.threads = threads, pl.reserved = once ? 1 : 0;
    pl.limbs = s.coef_limbs;
    pl.storage_bytes = (s.N + 1) * sizeof(gamma_coef) + pl.limbs * 8;
    mem<true> m;
    frame df;
    exec dummy{df};
    gamma_coef ls{}, pis{}, egs{};
    build_ctx(m, dummy, s, threads, nullptr, nullptr, ls, pis, egs);
    pl.frame_bytes = m.used + std::max<uint64_t>(sub_frame(int64_t(s.Lq) + 4, threads), s.bern_frame) +
                     sub_frame(int64_t(s.Lp) + 4, threads);
    {   // pi's plan frame (taken before the rest)
        series::series_limits sl;
        series::constant_plan cp;
        const int64_t P = std::max<int64_t>(s.p, s.Q) + 160;
        if (series::constant_query(series::constant_id::pi, -P, sl, series::series_switches{}, cp).ok()) pl.frame_bytes += cp.frame_bytes;
        if (!once && series::constant_query(series::constant_id::gamma, -p - 24, sl, series::series_switches{}, cp).ok())
            pl.frame_bytes += cp.frame_bytes;   // (Euler's constant's)
    }
    if (lim.memory_bytes && pl.frame_bytes > lim.memory_bytes) return status{code::insufficient, subject::memory_bytes, 0, pl.frame_bytes};
    return status{};
}
}  // namespace

status gamma_ctx_query(int64_t p, const gamma_limits &lim, gamma_ctx_plan &pl) noexcept { return ctx_query(p, lim, pl, false); }

status gamma_ctx_execute(const gamma_ctx_plan &pl, const exec &e, void *storage, gamma_ctx &out) noexcept {
    gamma_coef *coef = static_cast<gamma_coef *>(storage);
    limb *limbs = reinterpret_cast<limb *>(coef + pl.n + 1);
    const ctx_shape s = ctx_shape_of(pl.p, pl.threads, (pl.reserved & 1) != 0);
    std::memset(coef, 0, (pl.n + 1) * sizeof(gamma_coef));
    frame_scope sc(e.stack);
    mem<false> m{e.stack};
    gamma_coef ls{}, pis{}, egs{};
    if (!build_ctx(m, e, s, pl.threads, limbs, coef, ls, pis, egs)) return status{code::insufficient, subject::memory_bytes, 0, pl.frame_bytes};
    out = gamma_ctx{pl.p, pl.zmin, pl.n, coef, limbs, ls, pis, egs};
    return status{};
}

namespace {

// x < 0: |x| = n + f (n integer, f the exact fraction); the reflection's numbers
struct refl {
    bool pole = false, odd = false;   // f = 0; n odd (Gamma(x) > 0 then)
    fx f{nullptr, 0, 0};              // f (a view of x's fraction limbs)
    double lf = 0;                    // log2 f' (f' = min(f, 1 - f)), from its top limb
    bool upper = false;               // f > 1/2 (f' = 1 - f)
    double ay = 0;                    // 1 + |x| as a double
    double ly = 0, ls = 0;            // log2 Gamma(1 + |x|), log2 sin(pi f')
};
refl refl_of(const fx &x) noexcept {
    refl r;
    const int64_t n = fp::len(x.ns);
    int64_t nf = x.e >= 1 ? n - x.e : n;   // fraction limbs d[0 .. nf)
    if (nf <= 0) {
        r.pole = true;
        return r;
    }
    r.odd = x.e >= 1 ? (x.d[nf] & 1) != 0 : false;
    int64_t ef = x.e >= 1 ? 0 : x.e;
    while (nf && !x.d[nf - 1]) --nf, --ef;
    if (!nf) {
        r.pole = true;
        return r;
    }
    r.f = fx{x.d, ef, uint64_t(nf)};
    r.upper = ef == 0 && (x.d[nf - 1] >> 63) && !(x.d[nf - 1] == (limb(1) << 63) && [&] {
                  for (int64_t i = 0; i < nf - 1; ++i)
                      if (x.d[i]) return false;
                  return true;
              }());
    // log2 f' from f' = min(f, 1 - f)'s own top limbs (1 - f exactly: f close to 1 leaves nothing in a double's 1 - f)
    if (x.e <= 1) {
        r.lf = tsplit_of(x).l2u;
    } else {
        const double fd = std::ldexp(double(x.d[nf - 1]), int(64 * (ef - 1))) + (nf > 1 ? std::ldexp(double(x.d[nf - 2]), int(64 * (ef - 2))) : 0);
        const double fpd = r.upper ? 1.0 - fd : fd;
        r.lf = fpd > 1e-300 ? std::log2(fpd) : 64.0 * double(ef - 1) + std::log2(double(x.d[nf - 1]));
    }
    double av = 0;
    for (int64_t i = n - 1, k = 0; i >= 0 && k < 2; --i, ++k) av += std::ldexp(double(x.d[i]), int(64 * (x.e - n + i)));
    r.ay = 1 + av;
    r.ly = lgam2(r.ay);
    r.ls = r.lf > -30 ? std::log2(std::sin(3.14159265358979323846 * std::min(std::exp2(r.lf), 0.5))) : std::log2(3.14159265358979323846) + r.lf;
    return r;
}
// the reflection's working bits and the inner call's leps (Gamma(1 + |x|), or its log for lgamma)
struct refl_plan {
    int64_t pw, leps_y;
    gamma_fn fy;
    size_t L;   // a working value's limbs
};
refl_plan refl_plan_of(const refl &r, int64_t leps, gamma_fn fn) noexcept {
    refl_plan q{};
    const double lg = std::log2(3.14159265358979323846) - r.ls - r.ly;   // log2 |Gamma(x)|
    const double lres = lres_of(fn, lg);
    if (fn == gamma_fn::digamma) {   // psi(x) = psi(1 + |x|) + s pi cot(pi f'): cot within 2^(leps - 4), |pi cot| <= 1/f'
        q.pw = std::max<int64_t>(16, int64_t(std::ceil(std::max(0.0, -r.lf) - double(leps))) + 12);
        q.fy = gamma_fn::digamma;
        q.leps_y = leps - 4;
        q.L = size_t((double(q.pw) + 192 + std::fabs(r.ls) + std::log2(std::fabs(r.ly) + 2)) / 64) + 8;
        return q;
    }
    q.pw = fn == gamma_fn::lgamma ? -leps + 12 : int64_t(std::ceil(lres - double(leps))) + 12;
    q.pw = std::max<int64_t>(q.pw, 16);
    q.fy = fn == gamma_fn::lgamma ? gamma_fn::lgamma : gamma_fn::gamma;
    q.leps_y = fn == gamma_fn::lgamma ? leps - 4 : int64_t(std::floor(r.ly)) - q.pw - 6;
    // (relative values; x~'s fraction to |ls| bits below its top; log Gamma(y) has log2(ly) integer bits)
    q.L = size_t((double(q.pw) + 192 + std::fabs(r.ls) + std::log2(std::fabs(r.ly) + 2)) / 64) + 8;
    return q;
}

// ---------------------------------------------------------------------------------------------------------------
// Small precisions (docs/proofs/gamma-fn.md 11): 1/Gamma(1 + u) = R(u) = 1 + t(u), t = sum_{i>=1} c_i u^i from the
// generated table (special/gen/rgamma_taylor.hpp), x = r + u: Gamma(x) = rf(1 + u, r - 1) / R (r >= 1), (-1)^|r| / (R u
// rf(1 - u, |r|)) (r <= 0); log|Gamma(x)| = log rf - log1p(t) (r = 2: log1p(u) - log1p(t)), -log1p(t) - log|u| - log rf.

namespace tg = special::gen;

// the terms at a bits for |u| <= 2^-lu: the least n with te_n - n lu <= -a - 2 (te_i - i lu does not increase), 0 past
// the table
int tab_terms(int64_t a, int64_t lu) noexcept {
    auto ok = [&](int i) { return int64_t(tg::rgamma_coefs[i].te) - int64_t(i) * lu <= -a - 2; };
    if (!ok(tg::rgamma_count)) return 0;
    int lo = 1, hi = tg::rgamma_count;   // ok(hi)
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (ok(mid)) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}
int64_t tab_guard(int n) noexcept { return int64_t(std::bit_width(unsigned(4 * n))) + 3; }   // 2^g >= 32 n

// out = (-1)^an A + (-1)^bn B (magnitudes from the same lowest limb; out apart from both, room max(na, nb) + 1): out's
// length (its top limb nonzero; 0 for zero), its sign in *on
int64_t fix_add(limb *out, const limb *A, int64_t na, bool an, const limb *Bv, int64_t nb, bool bn, bool *on) noexcept {
    while (na && !A[na - 1]) --na;
    while (nb && !Bv[nb - 1]) --nb;
    if (an != bn) {
        int c = na != nb ? (na > nb ? 1 : -1) : 0;
        for (int64_t i = na - 1; !c && i >= 0; --i) c = A[i] != Bv[i] ? (A[i] > Bv[i] ? 1 : -1) : 0;
        if (!c) return *on = false, 0;
        if (c < 0) std::swap(A, Bv), std::swap(na, nb), std::swap(an, bn);
        limb b = core::sub_n(out, A, Bv, size_t(nb));
        for (int64_t i = nb; i < na; ++i) {
            const limb ai = A[i];
            out[i] = ai - b, b = ai < b;
        }
        while (na && !out[na - 1]) --na;
        *on = an;
        return na;
    }
    if (na < nb) std::swap(A, Bv), std::swap(na, nb);
    limb c = core::add_n(out, A, Bv, size_t(nb));
    for (int64_t i = nb; i < na; ++i) {
        const limb v = A[i] + c;
        c = v < c, out[i] = v;
    }
    out[na] = c;
    *on = an;
    return na + int64_t(c);
}

// t = sum_{i<n} c_i u^i (n >= 2) on the grid B^-L0 within 2^-(a + 1) of R(u) - 1 (11.2): Horner from c_(n-1), s_i = c_i +
// u s_(i+1) on the grid B^-L_i, L_i = ceil((a + g - i lu) / 64), each product the high part of s's and u's top limbs
// (core::mulhigh; s's limbs below its grid and u's below its last are zeros), every step < 4 units of its grid. |u| <=
// 2^-lu (u.e <= 0); S: L1 + 3 limbs (positions -L1 - 1 .. 1), U: L0 + 2, P: L1 + 2, tz: L0 + 2.
fx tab_t(const fx &u, int64_t lu, int64_t a, int n, limb *S, limb *U, limb *P, limb *tz) noexcept {
    const int64_t g = tab_guard(n);
    auto Lof = [&](int64_t i) { return (a + g - i * lu + 63) >> 6; };
    const int64_t L0 = Lof(0), L1 = Lof(1), SLO = -L1 - 1, NU = L0 + 2;
    std::memset(S, 0, size_t(L1 + 3) * 8);
    const int64_t hu = u.e, nu = fp::len(u.ns);
    const bool uneg = (u.ns & fp::sign_bit) != 0;
    {
        const int64_t k = std::min(nu, NU);
        std::memset(U, 0, size_t(NU - k) * 8);
        std::memcpy(U + (NU - k), u.d + (nu - k), size_t(k) * 8);
    }
    auto spos = [&](int64_t pos) { return S + (pos - SLO); };
    auto upos = [&](int64_t pos) { return U + (pos - hu + NU); };
    auto coef = [&](int i, int64_t lo, const limb *&cd) {   // c_i's limbs at positions >= lo
        const tg::rgamma_coef &ce = tg::rgamma_coefs[i];
        const int64_t clo = int64_t(ce.hi) - int64_t(ce.len), cnt = int64_t(ce.hi) - lo;
        cd = tg::rgamma_limbs + ce.off + (lo - clo);
        return cnt > 0 ? cnt : int64_t(0);
    };
    int64_t lo = -Lof(n - 1);
    const limb *cd = nullptr;
    int64_t cnt = coef(n - 1, lo, cd);
    while (cnt && !cd[cnt - 1]) --cnt;
    if (cnt) std::memcpy(spos(lo), cd, size_t(cnt) * 8);
    int64_t hi = lo + cnt;
    bool sneg = tg::rgamma_coefs[n - 1].neg != 0;
    for (int i = n - 2; i >= 1; --i) {
        const int64_t ln = -Lof(i), np = hi > lo ? hi + hu - ln : 0;
        if (np > 0) core::mulhigh(P, spos(hi - np), upos(hu - np), size_t(np));
        cnt = coef(i, ln, cd);
        bool on = false;
        const int64_t k = fix_add(spos(ln), cd, cnt, tg::rgamma_coefs[i].neg != 0, P, np > 0 ? np : 0, sneg != uneg, &on);
        lo = ln, hi = ln + k, sneg = on;
    }
    const int64_t ln = -L0, np = hi > lo ? hi + hu - ln : 0;
    if (np <= 0) return fx{tz, 0, 0};
    core::mulhigh(tz, spos(hi - np), upos(hu - np), size_t(np));
    int64_t tn = np;
    while (tn && !tz[tn - 1]) --tn;
    if (!tn) return fx{tz, 0, 0};
    return fx{tz, ln + tn, uint64_t(tn) | (sneg != uneg ? fp::sign_bit : 0)};
}

// The same for a <= 64 K - 9 (K = 2, 3, 4) in fixed point: every value K limbs in units of 2^-(64 K - 4) with its sign,
// u's top K limbs U = floor(|u| B^K), C_i = floor(|c_i| 2^(64 K - 4)) (the stored floor's limbs at positions -K .. -1,
// shifted), each product l0::mulhigh_u128<K> (within 2 units of |s| u), each step < 3.125 units: t within 5.25 units <
// 2^-(a + 2) (11.2). tz: K limbs.
template <int K> fx tab_t_fixed(const fx &u, int n, limb *tz) noexcept {
    limb U[K];
    const int64_t nu = fp::len(u.ns);
    for (int k = 0; k < K; ++k) {   // position k - K
        const int64_t j = int64_t(k - K) - u.e + nu;
        U[k] = j >= 0 && j < nu ? u.d[j] : 0;
    }
    const bool uneg = (u.ns & fp::sign_bit) != 0;
    auto coef = [&](int i, limb *c) {
        const tg::rgamma_coef &ce = tg::rgamma_coefs[i];
        const int64_t lo = int64_t(ce.hi) - int64_t(ce.len);
        limb t[K];
        for (int k = 0; k < K; ++k) {
            const int64_t pos = k - K;
            t[k] = pos >= lo && pos < ce.hi ? tg::rgamma_limbs[ce.off + (pos - lo)] : 0;
        }
        for (int k = 0; k < K; ++k) c[k] = (t[k] >> 4) | (k + 1 < K ? t[k + 1] << 60 : 0);
        return ce.neg != 0;
    };
    limb S[K];
    bool sn = coef(n - 1, S);
    for (int i = n - 2; i >= 1; --i) {
        limb P[K], C[K];
        core::l0::mulhigh_u128<K>(P, S, U);
        const bool pn = sn != uneg, cn = coef(i, C);
        if (pn == cn) {
            unsigned long long cy = 0;
            for (int k = 0; k < K; ++k) S[k] = __builtin_addcll(C[k], P[k], cy, &cy);
            sn = cn;
        } else {   // the larger magnitude minus the smaller
            int cmp = 0;
            for (int k = K - 1; k >= 0 && !cmp; --k) cmp = C[k] != P[k] ? (C[k] > P[k] ? 1 : -1) : 0;
            const limb *A = cmp >= 0 ? C : P, *B = cmp >= 0 ? P : C;
            unsigned long long bw = 0;
            for (int k = 0; k < K; ++k) S[k] = __builtin_subcll(A[k], B[k], bw, &bw);
            sn = cmp > 0 ? cn : cmp < 0 ? pn : false;
        }
    }
    limb T[K];
    core::l0::mulhigh_u128<K>(T, S, U);
    for (int k = K - 1; k >= 0; --k) tz[k] = (T[k] << 4) | (k ? T[k - 1] >> 60 : 0);   // |t| < 1: T < 2^(64 K - 4)
    int64_t tn = K, e = 0;
    while (tn && !tz[tn - 1]) --tn, --e;
    if (!tn) return fx{tz, 0, 0};
    return fx{tz, e, uint64_t(tn) | (sn != uneg ? fp::sign_bit : 0)};
}

// psi's table part (proof 14.1): R'(u) = D = sum_{i>=1} i c_i u^(i-1). The terms: the least n with te_n - (n - 1) lu +
// bit_width(n) <= -a - 2 (te_i bounds the weighted tail: sum_{j>=n} j |c_j| |u|^(j-1) <= n |u|^(n-1) 2^te_n); 0 past the
// table (a scan: the bit_width term is not monotone)
int tab_terms_d(int64_t a, int64_t lu) noexcept {
    for (int i = 2; i <= tg::rgamma_count; ++i)
        if (int64_t(tg::rgamma_coefs[i].te) - int64_t(i - 1) * lu + int64_t(std::bit_width(unsigned(i))) <= -a - 2) return i;
    return 0;
}
int64_t tab_guard_d(int n) noexcept { return 2 * int64_t(std::bit_width(unsigned(n))) + 4; }   // 2^g >= 8 n (n + 3)

// D within 2^-(a + 1) (n >= 2): Horner on the coefficients i c_i (the stored floor on the step's grid times i: < i
// units), s_i = i c_i + u s_(i+1) on B^-L_i, L_i = ceil((a + g - (i - 1) lu) / 64), each step < (3 + i) units; D = s_1.
// S: L1 + 4 limbs (positions -L1 - 1 .. 2), U: L1 + 2, P: L1 + 2, C: L1 + 4, dz: L1 + 4.
fx tab_d(const fx &u, int64_t lu, int64_t a, int n, limb *S, limb *U, limb *P, limb *C, limb *dz) noexcept {
    const int64_t g = tab_guard_d(n);
    auto Lof = [&](int64_t i) { return (a + g - (i - 1) * lu + 63) >> 6; };
    const int64_t L1 = Lof(1), SLO = -L1 - 1, NU = L1 + 2;
    std::memset(S, 0, size_t(L1 + 4) * 8);
    const int64_t hu = u.e, nu = fp::len(u.ns);
    const bool uneg = (u.ns & fp::sign_bit) != 0;
    {
        const int64_t k = std::min(nu, NU);
        std::memset(U, 0, size_t(NU - k) * 8);
        std::memcpy(U + (NU - k), u.d + (nu - k), size_t(k) * 8);
    }
    auto spos = [&](int64_t pos) { return S + (pos - SLO); };
    auto upos = [&](int64_t pos) { return U + (pos - hu + NU); };
    auto coef = [&](int i, int64_t lo) {   // i c_i's limbs at positions >= lo into C: their count
        const tg::rgamma_coef &ce = tg::rgamma_coefs[i];
        const int64_t clo = int64_t(ce.hi) - int64_t(ce.len), cnt = int64_t(ce.hi) - lo;
        if (cnt <= 0) return int64_t(0);
        C[cnt] = core::mul_1(C, tg::rgamma_limbs + ce.off + (lo - clo), size_t(cnt), limb(i));
        int64_t k = cnt + 1;
        while (k && !C[k - 1]) --k;
        return k;
    };
    int64_t lo = -Lof(n - 1);
    int64_t cnt = coef(n - 1, lo);
    if (cnt) std::memcpy(spos(lo), C, size_t(cnt) * 8);
    int64_t hi = lo + cnt;
    bool sneg = tg::rgamma_coefs[n - 1].neg != 0;
    for (int i = n - 2; i >= 1; --i) {
        const int64_t ln = -Lof(i), np = hi > lo ? hi + hu - ln : 0;
        if (np > 0) core::mulhigh(P, spos(hi - np), upos(hu - np), size_t(np));
        cnt = coef(i, ln);
        bool on = false;
        const int64_t k = fix_add(spos(ln), C, cnt, tg::rgamma_coefs[i].neg != 0, P, np > 0 ? np : 0, sneg != uneg, &on);
        lo = ln, hi = ln + k, sneg = on;
    }
    const int64_t dn = hi - lo;
    if (dn <= 0) return fx{dz, 0, 0};
    std::memcpy(dz, spos(lo), size_t(dn) * 8);
    return fx{dz, hi, uint64_t(dn) | (sneg ? fp::sign_bit : 0)};
}

// The same in fixed point for a <= 64 K - 10 (K = 2, 3, 4; tab_t_fixed's units): i C_i (< 1.32 2^(64 K - 4): K limbs),
// each step < 2.125 + i units, D within 8.25 units < 2^-(a + 2). dz: K + 1 limbs.
template <int K> fx tab_d_fixed(const fx &u, int n, limb *dz) noexcept {
    limb U[K];
    const int64_t nu = fp::len(u.ns);
    for (int k = 0; k < K; ++k) {
        const int64_t j = int64_t(k - K) - u.e + nu;
        U[k] = j >= 0 && j < nu ? u.d[j] : 0;
    }
    const bool uneg = (u.ns & fp::sign_bit) != 0;
    auto coef = [&](int i, limb *c) {
        const tg::rgamma_coef &ce = tg::rgamma_coefs[i];
        const int64_t lo = int64_t(ce.hi) - int64_t(ce.len);
        limb t[K];
        for (int k = 0; k < K; ++k) {
            const int64_t pos = k - K;
            t[k] = pos >= lo && pos < ce.hi ? tg::rgamma_limbs[ce.off + (pos - lo)] : 0;
        }
        unsigned __int128 cy = 0;
        for (int k = 0; k < K; ++k) {
            const limb w = (t[k] >> 4) | (k + 1 < K ? t[k + 1] << 60 : 0);
            cy += (unsigned __int128)w * limb(i);
            c[k] = limb(cy), cy >>= 64;
        }
        return ce.neg != 0;
    };
    limb S[K];
    bool sn = coef(n - 1, S);
    for (int i = n - 2; i >= 1; --i) {
        limb P[K], C[K];
        core::l0::mulhigh_u128<K>(P, S, U);
        const bool pn = sn != uneg, cn = coef(i, C);
        if (pn == cn) {
            unsigned long long cy = 0;
            for (int k = 0; k < K; ++k) S[k] = __builtin_addcll(C[k], P[k], cy, &cy);
            sn = cn;
        } else {
            int cmp = 0;
            for (int k = K - 1; k >= 0 && !cmp; --k) cmp = C[k] != P[k] ? (C[k] > P[k] ? 1 : -1) : 0;
            const limb *A = cmp >= 0 ? C : P, *B = cmp >= 0 ? P : C;
            unsigned long long bw = 0;
            for (int k = 0; k < K; ++k) S[k] = __builtin_subcll(A[k], B[k], bw, &bw);
            sn = cmp > 0 ? cn : cmp < 0 ? pn : false;
        }
    }
    // D = S 2^-(64 K - 4) = (16 S) B^-K: K + 1 limbs at positions -K .. 0
    dz[K] = S[K - 1] >> 60;
    for (int k = K - 1; k >= 0; --k) dz[k] = (S[k] << 4) | (k ? S[k - 1] >> 60 : 0);
    int64_t dn = K + 1, e = 1;
    while (dn && !dz[dn - 1]) --dn, --e;
    if (!dn) return fx{dz, 0, 0};
    return fx{dz, e, uint64_t(dn) | (sn ? fp::sign_bit : 0)};
}

// rf(v, m) and its derivative (rf_fix's numbers, proof 14.2): A = rf, A1 = rf' in fixed point with A's exponent (A1 / A
// = sum 1 / (v + k) < 16: one more limb), each block's B = sum a_i V_i and B' = sum i a_i V_(i-1); A1 <- A1 B + A B', A <-
// A B, both cut by A's normalization. K <= rf_jet_max. ws: 16 (K + 2) + 16 limbs; az: K + 3, adz: K + 4.
inline constexpr int rf_jet_max = 48;
int rf_jet_limbs(int64_t bits, uint64_t m) noexcept {   // the relative bits wanted on H = A1 / A
    return int((bits + 24 + int64_t(std::ceil(std::log2(50.0 * double(m) + 300))) + 63) / 64);
}
void rf_jet(const fx &v, uint64_t r, int K, limb *ws, limb *az, limb *adz, fx &A_out, fx &D_out) noexcept {
    const int M = K + 1;
    limb *V = ws, *pr = V + 5 * M, *Bv = pr + 2 * M + 4, *Bd = Bv + M + 2, *A = Bd + M + 2, *A1 = A + M + 1;
    limb *P1 = A1 + M + 2, *P2 = P1 + 2 * M + 4, *P3 = P2 + 2 * M + 4;
    std::memset(V, 0, size_t(5 * M) * 8);
    V[K] = 1;
    const int64_t nv = fp::len(v.ns);
    for (int k = 0; k < M; ++k) {
        const int64_t j = int64_t(k - K) - v.e + nv;
        V[M + k] = j >= 0 && j < nv ? v.d[j] : 0;
    }
    for (int i = 2; i <= 4; ++i) {
        core::mul_basecase(pr, V + (i - 1) * M, size_t(M), V + M, size_t(M));
        std::memcpy(V + i * M, pr + K, size_t(M) * 8);
    }
    // x[0 .. n) (top limb nonzero) and y (ny limbs, same scale): A = the top M limbs of x << lz, A1 = y the same way (M + 1)
    auto norm = [&](const limb *x, int n, const limb *y, int ny) {
        const int top = n - 1, lz = __builtin_clzll(x[top]);
        for (int k = M - 1, src = top; k >= 0; --k, --src) {
            const limb hi = src >= 0 ? x[src] : 0, lo = src >= 1 ? x[src - 1] : 0;
            A[k] = lz ? (hi << lz) | (lo >> (64 - lz)) : hi;
        }
        for (int k = M, src = top + 1; k >= 0; --k, --src) {
            const limb hi = src >= 0 && src < ny ? y[src] : 0, lo = src >= 1 && src - 1 < ny ? y[src - 1] : 0;
            A1[k] = lz ? (hi << lz) | (lo >> (64 - lz)) : hi;
        }
        return 64 * (int64_t(top) + 1 - M - K) - lz;
    };
    int64_t ea = 0;
    bool first = true;
    for (uint64_t j0 = 0; j0 < r; j0 += 4) {
        const int mb = int(std::min<uint64_t>(4, r - j0));
        limb a[5] = {1, 0, 0, 0, 0};
        for (int t = 0; t < mb; ++t) {
            const limb ct = j0 + limb(t);
            for (int i = t + 1; i >= 1; --i) a[i] = a[i - 1] + ct * a[i];
            a[0] *= ct;
        }
        std::memset(Bv, 0, size_t(M + 2) * 8), std::memset(Bd, 0, size_t(M + 2) * 8);
        Bv[K] = a[0];
        for (int i = 1; i <= mb; ++i) {
            Bv[M] += core::addmul_1(Bv, V + i * M, size_t(M), a[i]);
            for (int t = 0; t < i; ++t) Bd[M] += core::addmul_1(Bd, V + (i - 1) * M, size_t(M), a[i]);   // i a_i V_(i-1)
        }
        int nb = M + 1;
        while (!Bv[nb - 1]) --nb;
        int nd = M + 1;
        while (nd && !Bd[nd - 1]) --nd;
        if (first) {
            ea = norm(Bv, nb, Bd, M + 1);
            first = false;
            continue;
        }
        // P1 = A1 Bv + A Bd (2 M + 3 limbs), P3 = A Bv
        std::memset(P1, 0, size_t(2 * M + 4) * 8), std::memset(P2, 0, size_t(2 * M + 4) * 8);
        core::mul_basecase(P1, A1, size_t(M + 1), Bv, size_t(nb));
        if (nd) {
            core::mul_basecase(P2, A, size_t(M), Bd, size_t(nd));
            const limb cy = core::add_n(P1, P1, P2, size_t(M + nd));
            core::add_1(P1 + M + nd, size_t(2 * M + 3 - (M + nd)), cy);
        }
        std::memset(P3, 0, size_t(2 * M + 4) * 8);
        core::mul_basecase(P3, A, size_t(M), Bv, size_t(nb));
        int np = M + nb;
        while (!P3[np - 1]) --np;
        ea += norm(P3, np, P1, 2 * M + 3);
    }
    // A 2^ea and A1 2^ea as fx: ea = 64 q + sh
    const int64_t q = ea >= 0 ? ea / 64 : -((-ea + 63) / 64), sh = ea - 64 * q;
    auto emit = [&](limb *dst, const limb *x, int n) {   // x << sh on n + 1 limbs at positions q ..
        dst[n] = sh ? x[n - 1] >> (64 - sh) : 0;
        for (int k = n - 1; k >= 0; --k) dst[k] = sh ? (x[k] << sh) | (k ? x[k - 1] >> (64 - sh) : 0) : x[k];
        int64_t len = n + 1, e = q + n + 1;
        while (len && !dst[len - 1]) --len, --e;
        return fx{dst, e, uint64_t(len)};
    };
    A_out = emit(az, A, M);
    D_out = emit(adz, A1, M + 1);
}

// rf(v, r) = v (v + 1) ... (v + r - 1) for v in [1/2, 3/2] (exact, v.e <= 1) on K <= 8 fraction limbs (11.4): M = K + 1
// limb fixed point (one integer limb), V_i = v^i (i <= 4) truncated (V_i within i units of B^-K); blocks of 4 factors,
// each block's integer polynomial prod (y + j0 + t) = sum a_i y^i (a_i < 2^64 for r < 2^14) against the V_i (every term
// positive and v^i >= 2^-4: the block's relative error below 4 2^4 B^-K); the running product's mantissa M limbs
// (normalized, truncated: 2 B^-K relative each), its exponent apart; v cut to K fraction limbs (2 B^-K relative per
// factor). Relative error below (66 nb + 2 r) B^-K < (19 r + 70) B^-K: K from rf_small_limbs keeps it below
// 2^-(pw + 16). bz: M + 2 limbs.
int rf_small_limbs(int64_t pw, uint64_t r) noexcept {
    return int((pw + 16 + int64_t(std::ceil(std::log2(19.0 * double(r) + 70))) + 63) / 64);
}
template <int K> fx rf_small(const fx &v, uint64_t r, limb *bz) noexcept {
    constexpr int M = K + 1;
    limb V[5][M] = {};
    V[0][K] = 1;
    const int64_t nv = fp::len(v.ns);
    for (int k = 0; k < M; ++k) {   // position k - K
        const int64_t j = int64_t(k - K) - v.e + nv;
        V[1][k] = j >= 0 && j < nv ? v.d[j] : 0;
    }
    auto mulfix = [&](limb *out, const limb *a, const limb *b) {   // floor-ish(a b / B^K), M limbs (values below 2^64 B^0)
        limb p[2 * M] = {};
        for (int i = 0; i < M; ++i) {
            unsigned __int128 c = 0;
            for (int j = 0; j < M; ++j) {
                c += (unsigned __int128)a[i] * b[j] + p[i + j];
                p[i + j] = limb(c), c >>= 64;
            }
            p[i + M] = limb(c);
        }
        for (int k = 0; k < M; ++k) out[k] = p[K + k];
    };
    for (int i = 2; i <= 4; ++i) mulfix(V[i], V[i - 1], V[1]);
    limb A[M] = {};
    int64_t ea = 0;   // the product = A 2^ea (A's top limb normalized)
    bool first = true;
    for (uint64_t j0 = 0; j0 < r; j0 += 4) {
        const int mb = int(std::min<uint64_t>(4, r - j0));
        limb a[5] = {1, 0, 0, 0, 0};
        for (int t = 0; t < mb; ++t) {   // a(y) *= (y + j0 + t)
            const limb ct = j0 + limb(t);
            for (int i = t + 1; i >= 1; --i) a[i] = a[i - 1] + ct * a[i];
            a[0] *= ct;
        }
        limb Bv[M + 1] = {};   // sum a_i V_i, in units of B^-K
        for (int i = 0; i <= mb; ++i) {
            unsigned __int128 c = 0;
            for (int k = 0; k < M; ++k) {
                c += (unsigned __int128)a[i] * V[i][k] + Bv[k];
                Bv[k] = limb(c), c >>= 64;
            }
            Bv[M] += limb(c);
        }
        if (first) {   // A = Bv normalized to M limbs
            int top = M;
            while (!Bv[top]) --top;
            const int lz = __builtin_clzll(Bv[top]);
            // the top M limbs of Bv << lz, from limb top down
            for (int k = M - 1, src = top; k >= 0; --k, --src) {
                const limb hi = src >= 0 ? Bv[src] : 0, lo = src >= 1 ? Bv[src - 1] : 0;
                A[k] = lz ? (hi << lz) | (lo >> (64 - lz)) : hi;
            }
            ea = 64 * (int64_t(top) + 1 - M - K) - lz;
            first = false;
            continue;
        }
        limb p[2 * M + 1] = {};
        for (int i = 0; i < M; ++i) {
            unsigned __int128 c = 0;
            for (int j = 0; j < M + 1; ++j) {
                c += (unsigned __int128)A[i] * Bv[j] + p[i + j];
                p[i + j] = limb(c), c >>= 64;
            }
            p[i + M + 1] = limb(c);
        }
        int top = 2 * M;
        while (!p[top]) --top;
        const int lz = __builtin_clzll(p[top]);
        for (int k = M - 1, src = top; k >= 0; --k, --src) {
            const limb hi = src >= 0 ? p[src] : 0, lo = src >= 1 ? p[src - 1] : 0;
            A[k] = lz ? (hi << lz) | (lo >> (64 - lz)) : hi;
        }
        ea += 64 * (int64_t(top) + 1 - M - K) - lz;
    }
    // A 2^ea as an fx: ea = 64 q + sh, A << sh on M + 1 limbs at positions q ..
    const int64_t q = ea >= 0 ? ea / 64 : -((-ea + 63) / 64), sh = ea - 64 * q;
    bz[M] = sh ? A[M - 1] >> (64 - sh) : 0;
    for (int k = M - 1; k >= 0; --k) bz[k] = sh ? (A[k] << sh) | (k ? A[k - 1] >> (64 - sh) : 0) : A[k];
    int64_t n = M + 1, e = q + M + 1;
    while (!bz[n - 1]) --n, --e;
    return fx{bz, e, uint64_t(n)};
}

// rf_small for 8 < K <= rf_fix_max fraction limbs (the same numbers and bound; the products by core::mul_basecase, the
// block sums by core::addmul_1). ws: 9 (K + 1) + 8 limbs; bz: K + 3.
inline constexpr int rf_fix_max = 20;   // (above it rf_rect: bench/runs/2026-11-09_gamma gr.cpp)
fx rf_fix(const fx &v, uint64_t r, int K, limb *ws, limb *bz) noexcept {
    const int M = K + 1;
    limb *V = ws, *pr = V + 5 * M, *Bv = pr + 2 * M + 2, *A = Bv + M + 2;
    std::memset(V, 0, size_t(5 * M) * 8);
    V[K] = 1;
    const int64_t nv = fp::len(v.ns);
    for (int k = 0; k < M; ++k) {
        const int64_t j = int64_t(k - K) - v.e + nv;
        V[M + k] = j >= 0 && j < nv ? v.d[j] : 0;
    }
    for (int i = 2; i <= 4; ++i) {
        core::mul_basecase(pr, V + (i - 1) * M, size_t(M), V + M, size_t(M));
        std::memcpy(V + i * M, pr + K, size_t(M) * 8);
    }
    // the top M limbs of x[0 .. n) (its top limb nonzero) shifted to a normalized mantissa into A; its exponent shift
    auto norm = [&](const limb *x, int n) {
        const int top = n - 1, lz = __builtin_clzll(x[top]);
        for (int k = M - 1, src = top; k >= 0; --k, --src) {
            const limb hi = src >= 0 ? x[src] : 0, lo = src >= 1 ? x[src - 1] : 0;
            A[k] = lz ? (hi << lz) | (lo >> (64 - lz)) : hi;
        }
        return 64 * (int64_t(top) + 1 - M - K) - lz;
    };
    int64_t ea = 0;
    bool first = true;
    for (uint64_t j0 = 0; j0 < r; j0 += 4) {
        const int mb = int(std::min<uint64_t>(4, r - j0));
        limb a[5] = {1, 0, 0, 0, 0};
        for (int t = 0; t < mb; ++t) {
            const limb ct = j0 + limb(t);
            for (int i = t + 1; i >= 1; --i) a[i] = a[i - 1] + ct * a[i];
            a[0] *= ct;
        }
        std::memset(Bv, 0, size_t(M + 1) * 8);
        Bv[K] = a[0];
        for (int i = 1; i <= mb; ++i) Bv[M] += core::addmul_1(Bv, V + i * M, size_t(M), a[i]);
        int nb = M + 1;
        while (!Bv[nb - 1]) --nb;
        if (first) {
            ea = norm(Bv, nb);
            first = false;
            continue;
        }
        core::mul_basecase(pr, A, size_t(M), Bv, size_t(nb));
        int np = M + nb;
        while (!pr[np - 1]) --np;
        ea += norm(pr, np);   // (pr = A Bv in units of 2^ea B^-K: norm counts the B^-K)
    }
    const int64_t q = ea >= 0 ? ea / 64 : -((-ea + 63) / 64), sh = ea - 64 * q;
    bz[M] = sh ? A[M - 1] >> (64 - sh) : 0;
    for (int k = M - 1; k >= 0; --k) bz[k] = sh ? (A[k] << sh) | (k ? A[k - 1] >> (64 - sh) : 0) : A[k];
    int64_t n = M + 1, e = q + M + 1;
    while (!bz[n - 1]) --n, --e;
    return fx{bz, e, uint64_t(n)};
}

// the table route's numbers
struct tab_shape {
    bool use = false, zero = false, pole = false;
    tsplit sp;
    double lres = 0;          // log2 |f| (an upper bound)
    int64_t pw = 0;           // relative bits (Gamma, 1/Gamma), -leps + 8 (log|Gamma|)
    int64_t a = 0, lu = 1;    // t's absolute bits; |u| <= 2^-lu
    int64_t ug = 0;           // u~'s grid (bits): |u - u~| < 2^ug
    int n = 0;                // terms (n < 2: t = 0)
    int nd = 0;               // psi: D's terms
    uint64_t m = 0;           // rf's factors
    size_t Lw = 0, Lu = 0;    // a working value's limbs; u~'s
    int Kj = 0;               // psi: rf_jet's limbs
};
// |r| up to this: the table route, above it Stirling (the measured crossover, bench/runs/2026-11-09_gamma gr.cpp: with
// a context covering the call X = 66 (pw / 64)^0.45, 67 .. 331 measured at 64 .. 2240 bits, interpolated between powers
// of two; without one, Stirling building its own, 2500); probes override it
inline constexpr int64_t tab_rmax_limit = int64_t(1) << 14;   // (rf_small's coefficients)
// psi's (its jet makes the table route dearer, Stirling cheap for large x): with a context X = 31 (pw / 64)^0.35 (31 ..
// 100 measured at 64 .. 2240 bits), without one 800 (700 .. 1300 measured)
#ifdef SBN4_GAMMA_TAB_RMAX
int64_t tab_rmax(int64_t, bool, bool) noexcept { return std::min<int64_t>(SBN4_GAMMA_TAB_RMAX, tab_rmax_limit - 1); }
#else
int64_t tab_rmax(int64_t pw, bool ctx, bool psi) noexcept {
    if (!ctx) return psi ? 800 : 2500;
    static constexpr int64_t T[] = {48, 66, 90, 124, 169, 231, 316, 432};   // 66 (2^k / 64)^0.45, k = 5 .. 12
    static constexpr int64_t TP[] = {25, 31, 40, 50, 64, 82, 104, 132};     // 31 (2^k / 64)^0.35
    const int64_t *t = psi ? TP : T;
    const int64_t q = std::clamp<int64_t>(pw, 32, 4095), k = int64_t(std::bit_width(uint64_t(q))) - 1;
    return t[k - 5] + (t[k - 4] - t[k - 5]) * (q - (int64_t(1) << k)) / (int64_t(1) << k);
}
#endif

tab_shape tab_shape_of(const fx &x, int64_t leps, gamma_fn fn, const gamma_ctx *ctx) noexcept {
    tab_shape c;
    if (!fp::len(x.ns)) return c.pole = true, c;
    if (x.e >= 2) return c;
    c.sp = tsplit_of(x);
    const tsplit &sp = c.sp;
    if (sp.uzero && sp.r <= 0) return c.pole = true, c;
    if (sp.r >= tab_rmax_limit || sp.r <= -tab_rmax_limit) return c;
    const bool psi = fn == gamma_fn::digamma, absl = psi || fn == gamma_fn::lgamma;   // (absolute targets)
    c.lres = psi ? lres_psi_split(sp) : lres_of(fn, sp.uzero ? lgam2(double(sp.r)) : lg_split(sp));
    if (c.lres + 2 < double(leps)) return c.use = true, c.zero = true, c;
    c.pw = std::max<int64_t>(16, absl ? -leps + 8 : int64_t(std::ceil(c.lres - double(leps))) + 8);
    {   // (Stirling's working bits are pw + 4; psi's context needs pw + 8)
        const int64_t X = tab_rmax(c.pw, ctx && ctx->p >= c.pw + (psi ? 8 : 4), psi);
        if (sp.r > X || sp.r < -X) return c;
    }
    c.a = psi ? -leps + 7 : fn == gamma_fn::lgamma ? -leps + 6 : c.pw;
    c.m = sp.r >= 2 ? uint64_t(sp.r - 1) : sp.r <= -1 ? uint64_t(-sp.r) : 0;
    if (psi) {   // the jet's limbs (H = sum 1/(v + k) < 16, wanted on 2^(leps - 5)); c_1 alone for an integer x
        c.Kj = rf_jet_limbs(-leps + 9, c.m);
        if (c.m >= 2 && c.Kj > rf_jet_max) return c;
        if (sp.uzero && c.a + 8 > tg::rgamma_prec + tg::rgamma_guard - 1) return c;
    }
    const double mag = 16 + (sp.uzero ? 0.0 : std::log2(double(std::abs(sp.lgu)) + 2));   // log|u|, log rf below 2^mag
    c.Lw = size_t((double(c.pw) + 64 + mag + std::max(0.0, c.lres)) / 64) + 6;
    if (sp.uzero) return c.use = true, c;   // x = r >= 1: R = 1, rf exact
    c.lu = std::max<int64_t>(1, -sp.lgu - 1);
    c.n = tab_terms(c.a, c.lu);
    if (!c.n) return c;
    if (c.n >= 2 && c.a + tab_guard(c.n) - c.lu > tg::rgamma_prec + tg::rgamma_guard - 1) return c;
    if (psi) {   // D's terms and coverage (f_1 = a + g_d)
        c.nd = tab_terms_d(c.a, c.lu);
        if (!c.nd || c.a + tab_guard_d(c.nd) > tg::rgamma_prec + tg::rgamma_guard - 1) return c;
    }
    // u~: |psi(x)| <= 1/|u| + 1.97 + 2.7 + ln|r| = Psi (|psi(1 + u)| <= 1.97, sum 1/(k -+ u) <= 2.7 + ln|r|); |u - u~| Psi
    // within 2^-(pw + 2) (relative) or 2^(leps - 5) (log2 Psi <= max(-lgu, 5) + 1: ln|r| + 4.7 < 2^5 for |r| < 2^14)
    static_assert(tab_rmax_limit <= (int64_t(1) << 14));
    const int64_t lpsi = std::max<int64_t>(-sp.lgu, 5) + 1;
    c.ug = (fn == gamma_fn::lgamma ? leps - 5 : -c.pw - 2) - lpsi;
    // psi: |psi'(x)| <= 1/u^2 + 1.65 + 4.9 (the reflection's sum 1/(k -+ u)^2 <= 2 zeta(2) + 4 for |u| <= 1/2) <=
    // 2^(max(-2 lgu, 3) + 1); |u - u~| psi' within 2^(leps - 6)
    if (psi) c.ug = leps - 6 - (std::max<int64_t>(-2 * sp.lgu, 3) + 1);
    c.Lu = size_t(std::max<int64_t>(0, (sp.lgu - c.ug) / 64)) + 3;
    c.use = true;
    return c;
}

template <bool M> bool run_tab(mem<M> &m, const exec &e, const tab_shape &c, const fx &x, int64_t leps, gamma_fn fn,
                               fxr &out, limb *z) noexcept {
    ops o{e};
    const tsplit &sp = c.sp;
    const size_t Lw = 2 * c.Lw + 8;
    limb ow = 1;
    const fx one{&ow, 1, 1};
    // u~ (exact on its grid): f, or 1 - f
    limb *ub = m.take(size_t(sp.nf) + 2);
    fx u{nullptr, 0, 0};
    if constexpr (!M) {
        if (!sp.uzero) {
            fx mag{x.d, sp.ef, uint64_t(sp.nf)};
            if (sp.upper) {   // B^nf - F (ef = 0)
                limb cy = 1;
                for (int64_t i = 0; i < sp.nf; ++i) {
                    const limb v = ~x.d[i] + cy;
                    cy = cy && !x.d[i], ub[i] = v;
                }
                int64_t nn = sp.nf, ee = 0;
                while (!ub[nn - 1]) --nn, --ee;
                mag = fx{ub, ee, uint64_t(nn)};
            }
            mag = trunc_view(mag, c.ug);
            u = fx{mag.d, mag.e, mag.ns | (sp.uneg ? fp::sign_bit : 0)};
        }
    }
    // t = R(u~) - 1
    const int64_t g = c.n >= 2 ? tab_guard(c.n) : 0;
    const int64_t L0 = std::max<int64_t>(1, (c.a + g + 63) >> 6), L1 = std::max<int64_t>(1, (c.a + g - c.lu + 63) >> 6);
    limb *S = m.take(size_t(L1) + 3), *U = m.take(size_t(L0) + 2), *P = m.take(size_t(L1) + 2), *tz = m.take(size_t(L0) + 2);
    fx t{nullptr, 0, 0};
    if constexpr (!M) {
        if (c.n >= 2) {
            if (c.a <= 64 * 2 - 9) t = tab_t_fixed<2>(u, c.n, tz);
            else if (c.a <= 64 * 3 - 9) t = tab_t_fixed<3>(u, c.n, tz);
            else if (c.a <= 64 * 4 - 9) t = tab_t_fixed<4>(u, c.n, tz);
            else t = tab_t(u, c.lu, c.a, c.n, S, U, P, tz);
        }
    }
    // R = 1 + t (exact), v = 1 + u~ (r >= 2) or 1 - u~ (r <= -1) on the grid max(u~'s, -pw - 40) (psi: leps - 24; proof
    // 11.3): within vz's room (1 - u~ exactly for a tiny u~ is longer: 1 - 2^-3906 wrote 61 limbs past a 24-limb room)
    limb *rz = m.take(size_t(L0) + 3), *vz = m.take(c.Lu + 3);
    fx R{nullptr, 0, 0}, v{nullptr, 0, 0};
    if constexpr (!M) {
        R = ops::add(rz, one, t, -64 * L0 - 64);
        if (c.m) {
            const int64_t gv = std::max<int64_t>(64 * (u.e - int64_t(fp::len(u.ns))) - 64, fn == gamma_fn::digamma ? leps - 24 : -c.pw - 40);
            v = sp.uzero ? one : ops::add(vz, one, u, gv, sp.r <= -1);
        }
    }
    if (fn == gamma_fn::digamma) {   // psi(x) = -D / R + H (r >= 1), -D / R - 1/u + H (r <= 0) (proof 14.1)
        const int64_t gd = tab_guard_d(std::max(c.nd, 2));
        const int64_t Ld = std::max<int64_t>(1, (c.a + gd + 63) >> 6);
        limb *Sd = m.take(size_t(Ld) + 4), *Ud = m.take(size_t(Ld) + 2), *Pd = m.take(size_t(Ld) + 2), *Cd = m.take(size_t(Ld) + 4),
             *dz = m.take(size_t(Ld) + 4);
        limb *ws = c.m >= 2 ? m.take(size_t(16 * (c.Kj + 2) + 16)) : nullptr, *az = m.take(size_t(c.Kj) + 3), *adz = m.take(size_t(c.Kj) + 4);
        limb *k1 = m.take(Lw), *k2 = m.take(Lw), *k3 = m.take(Lw), *k4 = m.take(Lw), *k5 = m.take(Lw);
        if constexpr (!M) {
            fx D{nullptr, 0, 0};
            if (sp.uzero) {   // D = c_1 on the grid -(a + 8)
                const tg::rgamma_coef &ce = tg::rgamma_coefs[1];
                const int64_t clo = int64_t(ce.hi) - int64_t(ce.len), lo = -((c.a + 8 + 63) >> 6);
                D = fx{tg::rgamma_limbs + ce.off + (lo - clo), ce.hi, uint64_t(ce.hi - lo) | (ce.neg ? fp::sign_bit : 0)};
            } else if (c.a <= 64 * 2 - 10) D = tab_d_fixed<2>(u, c.nd, dz);
            else if (c.a <= 64 * 3 - 10) D = tab_d_fixed<3>(u, c.nd, dz);
            else if (c.a <= 64 * 4 - 10) D = tab_d_fixed<4>(u, c.nd, dz);
            else D = tab_d(u, c.lu, c.a, c.nd, Sd, Ud, Pd, Cd, dz);
            fx res = o.div(k1, D, R, leps - 5);   // psi(1 + u) = -D / R
            if (fp::len(res.ns)) res.ns ^= fp::sign_bit;
            if (c.m >= 2) {   // H = rf'(v, m) / rf(v, m)
                fx A{nullptr, 0, 0}, A1{nullptr, 0, 0};
                rf_jet(v, c.m, c.Kj, ws, az, adz, A, A1);
                const fx H = o.div(k2, A1, A, leps - 5);
                res = ops::add(k3, res, H, leps - 4);
            } else if (c.m == 1) {
                const fx H = o.div(k2, one, v, leps - 5);
                res = ops::add(k3, res, H, leps - 4);
            }
            if (sp.r <= 0) {   // - 1/u
                const fx iu = o.div(k4, one, u, leps - 5);
                res = ops::add(k5, res, iu, leps - 4, true);
            }
            const fx tr = trunc_view(res, leps - 1);
            if (fp::len(tr.ns)) std::memcpy(z, tr.d, size_t(fp::len(tr.ns)) * 8);
            out = fxr{tr.e, tr.ns};
        }
        return o.ok;
    }
    // rf(v, m) relative 2^-(pw + 15.2)
    fx RF = v;
    double lrf = 0;
    const int Kr = rf_small_limbs(c.pw, c.m);
    limb *bz = m.take(12);
    if (c.m >= 2 && Kr <= 8) {
        if constexpr (!M) {
            switch (Kr) {
            case 0: case 1: case 2: RF = rf_small<2>(v, c.m, bz); break;
            case 3: RF = rf_small<3>(v, c.m, bz); break;
            case 4: RF = rf_small<4>(v, c.m, bz); break;
            case 5: RF = rf_small<5>(v, c.m, bz); break;
            case 6: RF = rf_small<6>(v, c.m, bz); break;
            case 7: RF = rf_small<7>(v, c.m, bz); break;
            default: RF = rf_small<8>(v, c.m, bz); break;
            }
            lrf = l2fx(RF) + 1e-9;
        }
    } else if (c.m >= 2 && Kr <= rf_fix_max) {
        limb *ws = m.take(size_t(9 * (Kr + 1) + 8)), *fz = m.take(size_t(Kr) + 3);
        if constexpr (!M) {
            RF = rf_fix(v, c.m, Kr, ws, fz);
            lrf = l2fx(RF) + 1e-9;
        }
    } else if (c.m >= 2) {
        const double vd = sp.r >= 2 ? 1 + sp.ud : 1 - sp.ud;
        RF = rf_rect(m, o, v, vd, std::log2(vd), c.m, c.pw, c.Lw, lrf);
    } else if (c.m == 1) {
        lrf = std::log2(sp.r >= 2 ? 1 + sp.ud : 1 - sp.ud) + 1e-9;
    }
    limb *k1 = m.take(Lw), *k2 = m.take(Lw), *k3 = m.take(Lw), *k4 = m.take(Lw);
    if constexpr (!M) {
        const int64_t pw = c.pw;
        fx res{nullptr, 0, 0};
        const bool flip = sp.r <= 0 && (-sp.r) % 2 == 1;   // (-1)^|r|
        if (fn == gamma_fn::lgamma) {
            fx L1p{nullptr, 0, 0};
            if (fp::len(t.ns)) {
                fxr lr{0, 0};
                if (!fp::log1p(e, lr, k1, t, leps - 5).ok()) o.ok = false;
                L1p = fx{k1, lr.e, lr.ns};
            }
            fx A{nullptr, 0, 0};   // the other terms: log rf, log1p(u), -log|u| - log rf
            if (sp.r == 2) {
                if (fp::len(u.ns)) {   // (x = 2: 0)
                    fxr lr{0, 0};
                    if (!fp::log1p(e, lr, k2, u, leps - 5).ok()) o.ok = false;
                    A = fx{k2, lr.e, lr.ns};
                }
            } else if (sp.r >= 3) {
                A = o.log(k2, RF, leps - 5);
            } else if (sp.r <= 0) {
                const fx au{u.d, u.e, uint64_t(fp::len(u.ns))};
                A = o.log(k2, au, leps - 5);
                A.ns ^= fp::len(A.ns) ? fp::sign_bit : 0;
                if (c.m) A = ops::add(k3, A, o.log(k4, RF, leps - 5), leps - 4, true);
            }
            res = ops::add(k4, A, L1p, leps - 4, true);
        } else {
            // magnitudes: R in [0.56, 1.13], u~ in [2^lgu, 2^(lgu + 1)), RF <= 2^lrf
            const bool inv = fn == gamma_fn::rgamma;
            if (sp.r >= 1) {
                if (inv) res = c.m ? o.div(k1, R, RF, leps - 2) : R;
                else res = c.m ? o.div(k1, RF, R, leps - 2) : o.div(k1, one, R, leps - 2);
            } else {
                fx D = o.mul(k2, R, u, sp.lgu - pw - 6);
                if (inv) {
                    res = c.m ? o.mul(k1, D, RF, leps - 2) : o.mul(k1, R, u, leps - 2);
                } else {
                    if (c.m) D = o.mul(k3, D, RF, ifloor(double(sp.lgu) + lrf) - pw - 6);
                    res = o.div(k1, one, D, leps - 2);
                }
                if (flip && fp::len(res.ns)) res.ns ^= fp::sign_bit;
            }
        }
        const fx tr = trunc_view(res, leps - 1);
        if (fp::len(tr.ns)) std::memcpy(z, tr.d, size_t(fp::len(tr.ns)) * 8);
        out = fxr{tr.e, tr.ns};
    }
    return o.ok;
}

uint64_t tab_frame(const tab_shape &c, const fx &x, int64_t leps, gamma_fn fn) noexcept {
    if (c.zero) return 0;
    mem<true> m;
    frame df;
    exec dummy{df};
    fxr o{0, 0};
    run_tab(m, dummy, c, x, leps, fn, o, nullptr);
    return m.used + sub_frame(int64_t(c.Lw) + 4, 1);
}

// ---------------------------------------------------------------------------------------------------------------
// The low-memory route (docs/proofs/gamma-fn.md 12; bench/runs/2026-11-09_lowmem): no Bernoulli numbers, O(m p) bits.
// Gamma(x) = gamma(x, N) + Gamma(x, N) with Gamma(x, N) below 2^-(pw + 6) Gamma(x); gamma(x, N) = N^x e^-N S, S = sum_{k<K}
// N^k / (x (x + 1) ... (x + k)) = U_1 / x, U_j = 1 + N U_(j+1) / (x + j) as P_j / Q_j, m steps a block: (P, Q) <- [[N^m,
// A(x)], [0, B(x)]] (P, Q), B = prod (x + j0 + i), A = sum_i N^i prod_{l >= i} (x + j0 + l) (exact integers, every term
// positive), evaluated against fixed-point powers of x.

inline constexpr int ig_m = 8;   // the block length (the probe: 4 .. 8 best; the block polynomials cost O(m^2) a block)

struct ig_shape {
    bool use = false, zero = false;
    double xv = 0, lx = 0, lres = 0;
    int64_t pw = 0, wp = 0;   // the result's relative bits; P's and Q's
    uint64_t N = 0, K = 0;
    int64_t F = 0;            // the powers' fraction bits (a multiple of 64)
    size_t lv = 0, cl = 0;    // a power's limbs (fraction and integer); a coefficient's
    size_t Lw = 0;            // a working value's limbs
    int64_t xl = 0;           // x~'s grid
};

// x > 0 within the route's range (x <= max(4 pw, 4096): N >= 2x + 2 sets the cost)
ig_shape ig_shape_of(const fx &x, int64_t leps, gamma_fn fn) noexcept {
    ig_shape c;
    if (fn == gamma_fn::digamma) return c;   // (no low-memory route for psi yet)
    c.xv = xval(x);
    c.lx = l2fx(x);
    c.lres = lres_of(fn, lg_pos(x));
    if (c.lres + 2 < double(leps)) return c.use = true, c.zero = true, c;
    c.pw = std::max<int64_t>(16, fn == gamma_fn::lgamma ? -leps + 12 : int64_t(std::ceil(c.lres - double(leps))) + 12);
    if (c.xv > std::max(4.0 * double(c.pw), 4096.0)) return c;
    const double xv = c.xv, lgx = (c.lx < -60 ? -c.lx * ln2 : ::lgamma(std::max(xv, 1e-300))) - 0.01;   // ln Gamma(x), lower
    // N: Gamma(x, N) <= N^(x-1) e^-N max(1, 1 / (1 - (x-1)/N)) below 2^-(pw + 6) Gamma(x)
    auto tail_n = [&](double N) {
        const double t = (xv - 1) * std::log(N) - N - (xv > 1 ? std::log1p(-(xv - 1) / N) : 0.0);
        return t - lgx <= -(double(c.pw) + 6) * ln2 - 1.0;
    };
    double N = std::max(std::ceil(2 * xv) + 2, std::floor(double(c.pw) * ln2));
    while (!tail_n(N)) N += 1 + std::floor(N / 64);
    c.N = uint64_t(N);
    // K: sum_{k >= K} t_k <= t_K / (1 - N / (x + K + 1)) below 2^-(pw + 6) S, S >= Gamma(x) e^N N^-x / 2, ln t_K = K ln N -
    // ln Gamma(x + K + 1) + ln Gamma(x)
    const double lS = lgx + N - xv * std::log(N) - ln2;
    auto tail_k = [&](double K) {
        const double lt = K * std::log(N) - ::lgamma(xv + K + 1) + (lgx + 0.02) - std::log1p(-N / (xv + K + 1));
        return lt <= lS - (double(c.pw) + 6) * ln2 - 1.0;
    };
    double lo = N + 1, hi = 2 * N + 64;
    while (!tail_k(hi)) hi *= 2;
    while (hi - lo > 1) {
        const double mid = std::floor((lo + hi) / 2);
        (tail_k(mid) ? hi : lo) = mid;
    }
    c.K = uint64_t(hi);
    c.wp = c.pw + int64_t(std::ceil(std::log2(double(c.K) / ig_m + 2))) + 16;
    c.F = 64 * ((c.wp + 64 + 63) / 64);
    c.lv = size_t(c.F / 64) + size_t(std::max(0.0, double(ig_m) * std::log2(xv + 1)) / 64) + 2;
    c.cl = size_t((double(ig_m) * std::log2(2.0 * (N + double(c.K) + ig_m)) + 8) / 64) + 2;
    c.Lw = size_t((double(c.wp) + 64 + std::log2(N + 2) + 32) / 64) + 6;
    // x~ = x on the grid keeping psi(x) dx within 2^-(pw + 8) (relative): keep = pw + 8 + log2(max(x, 1) (1 + log2 max(x, 2)))
    const double keep = double(c.pw) + 8 + std::max(0.0, std::log2(std::max(xv, 1.0) * (1 + std::log2(std::max(xv, 2.0)))));
    c.xl = ifloor(c.lx - keep);
    c.use = true;
    return c;
}

template <bool M> bool run_ig(mem<M> &m, const exec &e, const ig_shape &c, const fx &x, int64_t leps, gamma_fn fn,
                              fxr &out, limb *z) noexcept {
    ops o{e};
    o.kq = int64_t(c.Lw) + 4, o.pa = m.take(size_t(o.kq) + 2), o.pb = m.take(size_t(o.kq) + 2);
    const size_t Lw = 2 * c.Lw + 8, lv = c.lv, cl = c.cl, FL = size_t(c.F / 64);
    const fx xt = M ? fx{nullptr, 0, 0} : trunc_view(x, c.xl);
    // the powers V_i = floor(x~^i 2^F), i <= m (lv limbs each), the block's integers, the sums
    limb *V = m.take(size_t(ig_m + 1) * lv), *pr = m.take(2 * lv + 2);
    limb *ca = m.take(cl), *cA = m.take(size_t(ig_m + 2) * cl), *cB = m.take(size_t(ig_m + 2) * cl), *ct = m.take(cl + 1);
    limb *acc = m.take(lv + cl + 2), *tp = m.take(lv + cl + 2);
    limb *Ab = m.take(lv + cl + 2), *Bb = m.take(lv + cl + 2);
    limb *P1 = m.take(Lw), *P2 = m.take(Lw), *Q1 = m.take(Lw), *Q2 = m.take(Lw), *T1 = m.take(Lw), *T2 = m.take(Lw);
    limb *aw = m.take(cl + 1);
    if constexpr (!M) {
        std::memset(V, 0, size_t(ig_m + 1) * lv * 8);
        V[FL] = 1;   // 2^F
        {   // floor(x~ 2^F): x~'s limbs at positions >= -FL
            const int64_t n = fp::len(xt.ns), lo = xt.e - n;   // its lowest limb's position
            for (int64_t i = 0; i < n; ++i) {
                const int64_t pos = lo + i;
                if (pos >= -int64_t(FL) && pos < int64_t(lv) - int64_t(FL)) V[lv + size_t(pos + int64_t(FL))] = xt.d[i];
            }
        }
        for (int i = 2; i <= ig_m; ++i) {   // V_i = floor(V_(i-1) V_1 / 2^F)
            core::mul_basecase(pr, V + size_t(i - 1) * lv, lv, V + lv, lv);
            std::memcpy(V + size_t(i) * lv, pr + FL, lv * 8);
        }
    }
    fx P{nullptr, 0, 0}, Q{nullptr, 0, 0};
    limb one_l = 1;
    if constexpr (!M) P = fx{&one_l, 1, 1}, Q = fx{&one_l, 1, 1};
    // a coefficient vector's value against the powers: sum c_i V_i (on 2^-F) as an fx in dst
    auto eval = [&](limb *dst, const limb *cv, int deg) -> fx {
        std::memset(acc, 0, (lv + cl + 2) * 8);
        for (int i = 0; i <= deg; ++i) {
            const limb *ci = cv + size_t(i) * cl;
            size_t n = cl;
            while (n && !ci[n - 1]) --n;
            if (!n) continue;
            core::mul_basecase(tp, V + size_t(i) * lv, lv, ci, n);
            const limb cy = core::add_n(acc, acc, tp, lv + n);
            core::add_1(acc + lv + n, cl + 2 - n, cy);
        }
        size_t n = lv + cl + 2;
        while (n && !acc[n - 1]) --n;
        std::memcpy(dst, acc, n * 8);
        return fx{dst, int64_t(n) - int64_t(FL), uint64_t(n)};
    };
    if constexpr (!M) {
        limb *pb[2] = {P1, P2}, *qb[2] = {Q1, Q2};
        int pc = 0;
        const int64_t wp = c.wp;
        auto top = [](const fx &v) { const int64_t n = fp::len(v.ns); return 64 * v.e - __builtin_clzll(v.d[n - 1]); };
        for (uint64_t jtop = c.K - 1; jtop >= 1;) {
            const uint64_t j0 = jtop >= uint64_t(ig_m) ? jtop - ig_m + 1 : 1;
            const int mb = int(jtop - j0 + 1);
            std::memset(ca, 0, cl * 8), std::memset(cA, 0, size_t(ig_m + 2) * cl * 8), std::memset(cB, 0, size_t(ig_m + 2) * cl * 8);
            ca[0] = 1, cB[0] = 1;
            for (int t = 0; t < mb; ++t) {   // A <- (a + A) (y + j), B <- B (y + j), a <- a N
                const limb j = limb(j0) + limb(t);
                core::add_n(cA, cA, ca, cl);
                for (int i = t + 1; i >= 1; --i) {
                    limb *ai = cA + size_t(i) * cl, *aj = cA + size_t(i - 1) * cl;
                    core::mul_1(ct, ai, cl, j);
                    core::add_n(ai, ct, aj, cl);
                    limb *bi = cB + size_t(i) * cl, *bj = cB + size_t(i - 1) * cl;
                    core::mul_1(ct, bi, cl, j);
                    core::add_n(bi, ct, bj, cl);
                }
                core::mul_1(cA, cA, cl, j);
                core::mul_1(cB, cB, cl, j);
                core::mul_1(ca, ca, cl, limb(c.N));
            }
            const fx Av = eval(Ab, cA, mb), Bv = eval(Bb, cB, mb);
            std::memcpy(aw, ca, cl * 8);
            const fx af = int_fx(aw, cl);
            const fx t1 = o.mul(T1, Av, Q, top(Av) + top(Q) - wp);
            const fx t2 = o.mul(T2, af, P, top(af) + top(P) - wp);
            P = ops::add(pb[pc], t1, t2, std::max(top(t1), top(t2)) - wp);
            Q = o.mul(qb[pc], Bv, Q, top(Bv) + top(Q) - wp);
            pc ^= 1;
            jtop = j0 - 1;
            if (!jtop) break;
        }
    }
    // U = P / Q, S = U / x~, E = x~ ln N - N; Gamma = exp(E) S, 1/Gamma = exp(-E) / S, log Gamma = E + log S
    limb *Ub = m.take(Lw), *Sb = m.take(Lw), *Lb = m.take(Lw), *Xb = m.take(Lw), *Eb = m.take(Lw + 2), *Yb = m.take(Lw), *nw = m.take(1);
    limb *ez = m.take(2 * Lw + 8);
    if constexpr (!M) {
        const int64_t wp = c.wp;
        auto top = [](const fx &v) { const int64_t n = fp::len(v.ns); return 64 * v.e - __builtin_clzll(v.d[n - 1]); };
        const fx U = o.div(Ub, P, Q, top(P) - top(Q) + 1 - wp);
        const fx S = o.div(Sb, U, xt, top(U) - top(xt) + 1 - wp);
        const fx Nf = word_fx(nw, c.N);
        const int64_t lgrid = -wp - 8 - int64_t(std::ceil(std::log2(c.xv + 2)));
        const fx lnN = o.log(Lb, Nf, lgrid);
        const fx xln = o.mul(Xb, xt, lnN, -wp - 8);
        const fx E = ops::add(Eb, xln, Nf, -wp - 8, true);
        const double le = (c.xv * std::log(double(c.N)) - double(c.N)) / ln2;   // E / ln 2 (an estimate)
        fx res{nullptr, 0, 0};
        if (fn == gamma_fn::lgamma) {
            const fx LS = o.log(Yb, S, leps - 4);
            res = ops::add(ez, trunc_view(E, leps - 4), LS, leps - 2);
        } else if (fn == gamma_fn::gamma) {
            const fx Y = o.exp(Yb, E, ifloor(le) - wp - 4);
            res = o.mul(ez, Y, S, leps - 2);
        } else {
            fx En = E;
            if (fp::len(En.ns)) En.ns ^= fp::sign_bit;
            const fx Y = o.exp(Yb, En, ifloor(-le) - wp - 4);
            res = o.div(ez, Y, S, leps - 2);
        }
        const fx tr = trunc_view(res, leps - 1);
        if (fp::len(tr.ns)) std::memcpy(z, tr.d, size_t(fp::len(tr.ns)) * 8);
        out = fxr{tr.e, tr.ns};
    }
    return o.ok;
}

uint64_t ig_frame(const ig_shape &c, const fx &x, int64_t leps, gamma_fn fn) noexcept {
    if (!c.use) return UINT64_MAX / 4;
    if (c.zero) return 0;
    mem<true> m;
    frame df;
    exec dummy{df};
    fxr o{0, 0};
    run_ig(m, dummy, c, x, leps, fn, o, nullptr);
    return m.used + sub_frame(int64_t(c.Lw) + 4, 1);
}

// ---------------------------------------------------------------------------------------------------------------
// Integer points (proof 15): x = n >= 1. Gamma(n) = (n - 1)! exact by a product tree, then rounded; 1/Gamma and log
// Gamma from it; psi(n) = H_(n-1) - gamma (H by binary splitting, a finite sum of 1/k; Euler's constant from the catalog).
// Taken where it is cheaper than the other routes (measured: int_rule).

struct int_shape {
    bool use = false;
    uint64_t n = 0;
    double lb = 0;       // log2 (n - 1)!
    int64_t pw = 0;      // the bits the rounding keeps: relative (Gamma, 1/Gamma), of log's argument, psi's absolute
    size_t Lw = 0;
    const gamma_ctx *eg = nullptr;   // psi: a covering context holding Euler's constant
};
// n up to this: the integer route (bench/runs/2026-11-10_exact gx.cpp: the measured crossovers against the other
// routes, with a context covering the call and without); probes set it (-DSBN4_GAMMA_INT_PROBE)
#ifdef SBN4_GAMMA_INT_PROBE
}  // namespace
uint64_t gamma_int_nmax_probe = 0;
namespace {
bool int_take(uint64_t n, int64_t, bool, gamma_fn) noexcept { return n <= gamma_int_nmax_probe; }
#else
// The crossovers at p = 64 2^(k / 2), k = 0 .. 20 (pw = p + 8): Gamma's (the factorial by prime swing; 1/Gamma's alike;
// log|Gamma|'s alike without a context, 0.65 - 0.95 of Gamma's with one: its other route ends in the same log) and psi's,
// with a covering context and without. Without a context psi's Euler constant comes from the catalog's table up to 8192 bits and is computed above
// (0.5 ms at 8192 bits): that row's points from k = 14 on are past the table. Between the points log n is interpolated
// linearly in log p; beyond 65536 bits along the last half-octave's slope, psi without a context below the table's end
// along the table's last slope.
constexpr uint32_t int_cross[5][21] = {
    {480, 650, 880, 1614, 2004, 3371, 5198, 8016, 11839, 16033, 26964, 39821, 64132, 98905, 173701, 332674, 610127,
     1220254, 2337038, 4104429, 7860829},
    {61413, 66971, 39821, 38133, 39821, 103283, 139872, 206567, 279744, 413134, 559489, 826268, 1071537, 1652536, 2661393,
     4475911, 7208412, 12659789, 23218155, 39048127, 60220444},
    {386, 459, 740, 1002, 1300, 2004, 3371, 5198, 8016, 13482, 19911, 30706, 51642, 79642, 152532, 305063, 513054,
     1118978, 2052214, 3930414, 7208412},
    {202, 251, 262, 354, 501, 622, 919, 1141, 1614, 2282, 3228, 4371, 6741, 10396, 17484, 29405, 51642, 98905, 173701,
     318570, 559489},
    {4978, 5668, 3838, 3520, 3838, 9129, 12363, 16743, 23678, 32066, 41584, 58809, 76266, 117618, 128263, 215712, 347403,
     637140, 1118978, 1881889, 2779223}};
// (n at or below both ends of its half-octave: taken, above both: not, without the logs; between them interpolated)
bool int_take(uint64_t n, int64_t pw, bool ctx, gamma_fn fn) noexcept {
    const bool psi = fn == gamma_fn::digamma;
    const uint32_t *t = int_cross[psi ? (ctx ? 3 : 4) : !ctx ? 1 : fn == gamma_fn::lgamma ? 2 : 0];
    const uint64_t p = uint64_t(std::max<int64_t>(64, pw - 8));
    const unsigned b = unsigned(std::bit_width(p)) - 1;   // k = floor(2 log2(p / 64)): 2 (b - 6), + 1 past 2^b sqrt 2
    const int kf = int(2 * (b - 6)) + ((unsigned __int128)p * p >= ((unsigned __int128)1 << (2 * b + 1)) ? 1 : 0);
    int lo = 0, hi = 20;   // the rows' span
    if (psi && !ctx) {   // (a covering context holds Euler's constant)
        if (pw <= 64 * int64_t(series::gen::constant_table_limbs) + 3) hi = 13;   // (Euler's constant on 2^(-pw + 4))
        else lo = 14;
    }
    const int a = std::max(lo, std::min(kf, hi - 1));
    if (n <= std::min(t[a], t[a + 1])) return true;
    if (n > std::max(t[a], t[a + 1]) && kf < hi) return false;   // (beyond the rows: extrapolated)
    const double kk = std::max(2 * std::log2(double(p) / 64), double(lo));
    const double l = std::log2(double(t[a])) + (kk - a) * (std::log2(double(t[a + 1])) - std::log2(double(t[a])));
    return double(n) <= std::exp2(std::min(l, 40.0));
}
#endif
int_shape int_shape_of(const fx &x, int64_t leps, gamma_fn fn, const gamma_ctx *ctx) noexcept {
    int_shape c;
    const int64_t n = fp::len(x.ns);
    if (!n || (x.ns & fp::sign_bit) || x.e != 1) return c;
    for (int64_t i = 0; i < n - 1; ++i)
        if (x.d[i]) return c;   // a fraction
    const uint64_t v = x.d[n - 1];
    if (v < 1 || v >= (uint64_t(1) << 40)) return c;
    c.n = v;
    c.lb = lf2(v - 1);
    if (fn == gamma_fn::digamma) {
        c.pw = std::max<int64_t>(16, -leps + 8);
        if (ctx && ctx->p >= c.pw + 8 && ctx->eg.len) c.eg = ctx;   // (its constant within 2^-(p + 23) <= 2^(leps - 4))
        if (!int_take(v, c.pw, ctx && ctx->p >= c.pw + 8, fn)) return c;
    } else {
        const double lres = lres_of(fn, c.lb);
        if (lres + 2 < double(leps)) return c.use = true, c;   // (a zero result: the call answers 0)
        c.pw = std::max<int64_t>(16, fn == gamma_fn::lgamma ? -leps + 8 : int64_t(std::ceil(lres - double(leps))) + 8);
        if (!int_take(v, c.pw, ctx && ctx->p >= c.pw + 4, fn)) return c;
    }
    c.Lw = size_t((double(c.pw) + 128 + std::log2(c.lb + 2)) / 64) + 6;
    c.use = true;
    return c;
}

// the route's shape: psi's tree of (0, n - 1] with P (H_(n-1) on 2^(leps - 4), H < 2^5); (n - 1)! to relative pw + 64
// bits by prime swing
struct int_plan {
    ptree t;
    fshape f;
};
void int_shape_run(int_plan &q, const int_shape &c, int64_t leps, gamma_fn fn) noexcept {
    if (fn == gamma_fn::digamma) tree_shape(q.t, 0, c.n - 1, std::max<int64_t>(16, -leps + 12));
    else fact_shape(q.f, c.n - 1, c.pw + 64);
}
// Euler's constant within 2^lh from the catalog's table (its error below 2^-8192, the cut's below 2^(-64 k)), for
// 1 - lh <= 8192
inline constexpr int64_t gamma_table_bits = 64 * int64_t(series::gen::constant_table_limbs);
fx euler_table(int64_t lh) noexcept {
    const int64_t k = std::min<int64_t>((1 - lh + 63) / 64, series::gen::constant_table_limbs);
    return fx{series::gen::table_gamma.frac + (series::gen::constant_table_limbs - k), 0, uint64_t(k)};
}

template <bool M> bool run_int(mem<M> &m, const exec &e, const int_shape &c, const int_plan &q, int64_t leps, gamma_fn fn,
                               fxr &out, limb *z) noexcept {
    ops o{e};
    const bool fo = fn != gamma_fn::gamma;   // (fp ops: none for Gamma itself)
    o.kq = int64_t(c.Lw) + 4;
    if (fo) o.pa = m.take(size_t(o.kq) + 2), o.pb = m.take(size_t(o.kq) + 2);
    const size_t Lw = 2 * c.Lw + 8;
    limb ow = 1;
    const fx one{&ow, 1, 1};
    limb *k1 = fo ? m.take(Lw) : nullptr, *k2 = fo ? m.take(Lw) : nullptr;
    fx res{nullptr, 0, 0};
    if (fn == gamma_fn::digamma) {   // H_(n-1) - gamma on 2^(leps - 2); Euler's constant from the context, the table, else
                                     // the catalog
        const ptree &t = q.t;
        limb *Q = m.take(t.RQ[0]), *P = m.take(t.RP[0]);
        const int64_t lh = leps - 4;
        fx g{nullptr, 0, 0};
        if (c.eg) {
            if constexpr (!M) g = trunc_view(coef_fx(*c.eg, c.eg->eg), lh);
        } else if (1 - lh <= gamma_table_bits) {
            g = euler_table(lh);
        } else {   // (its plan's frame above the takes: int_frame)
            series::constant_plan gp;
            if (!series::constant_query(series::constant_id::gamma, lh, series::series_limits{}, series::series_switches{}, gp).ok())
                return false;
            limb *gz = m.take(size_t(gp.limbs));
            if constexpr (!M) {
                const fxr gr = series::constant_execute(gp, exec{e.stack, e.team}, gz);
                g = fx{gz, gr.e, gr.ns};
            }
        }
        if constexpr (!M) {
            size_t qn = 0, pn = 0;
            int64_t ex = 0;
            tree_run(t, e.stack, 0, 0, c.n - 1, Q, qn, P, pn, ex);
            const fx H = c.n >= 2 ? o.div(k1, fx{P, int64_t(pn) + ex, uint64_t(pn)}, fx{Q, int64_t(qn) + ex, uint64_t(qn)}, lh)
                                  : fx{nullptr, 0, 0};
            res = ops::add(k2, H, g, leps - 2, true);
        }
    } else {   // (n - 1)! by prime swing: on the machine stack in the stack mode, else on the frame (its products' and the
               // sieve's frames above the takes: int_frame)
        alignas(64) limb sb[fact_stack_limbs];
        limb *buf = q.f.stack ? sb : m.take(q.f.total);
        if constexpr (!M) {
            const fx F = fact_run(q.f, e.stack, buf);
            if (fn == gamma_fn::gamma) res = F;
            else if (fn == gamma_fn::rgamma) res = o.div(k1, one, F, leps - 2);
            else res = o.log(k1, F, leps - 2);
            const fx tr = trunc_view(res, leps - 1);
            if (fp::len(tr.ns)) std::memcpy(z, tr.d, size_t(fp::len(tr.ns)) * 8);
            out = fxr{tr.e, tr.ns};
        } else {
            (void)buf, (void)sb;
        }
        return o.ok;
    }
    if constexpr (!M) {
        const fx tr = trunc_view(res, leps - 1);
        if (fp::len(tr.ns)) std::memcpy(z, tr.d, size_t(fp::len(tr.ns)) * 8);
        out = fxr{tr.e, tr.ns};
    }
    return o.ok;
}

uint64_t int_frame(const int_shape &c, const int_plan &q, int64_t leps, gamma_fn fn) noexcept {
    if (!c.use) return UINT64_MAX / 4;
    if (!c.pw) return 0;   // (a zero result)
    mem<true> m;
    frame df;
    exec dummy{df};
    fxr o{0, 0};
    if (!run_int(m, dummy, c, q, leps, fn, o, nullptr)) return UINT64_MAX / 4;
    // the tree or the factorial, the fp op (a division, log Gamma's log; none for Gamma itself), the constant: in turn
    const bool psi = fn == gamma_fn::digamma;
    uint64_t extra = std::max(fn == gamma_fn::gamma ? 0 : sub_frame_one(int64_t(c.Lw) + 4, fn == gamma_fn::lgamma),
                              psi ? q.t.frame : q.f.need);
    if (psi && !c.eg && 1 - (leps - 4) > gamma_table_bits) {
        series::constant_plan gp;
        if (series::constant_query(series::constant_id::gamma, leps - 4, series::series_limits{}, series::series_switches{}, gp).ok())
            extra = std::max(extra, gp.frame_bytes);
    }
    return m.used ? m.used + extra : extra;
}
uint64_t int_frame(const int_shape &c, int64_t leps, gamma_fn fn) noexcept {
    if (!c.use || !c.pw) return c.use ? 0 : UINT64_MAX / 4;
    int_plan q;
    int_shape_run(q, c, leps, fn);
    return int_frame(c, q, leps, fn);
}

}  // namespace

int64_t gamma_need(const fx &x, int64_t leps, gamma_fn fn) noexcept {
    double lres;
    if (fn == gamma_fn::digamma) {
        lres = lres_psi_fx(x);
    } else if (x.ns & fp::sign_bit) {
        const refl r = refl_of(x);
        if (r.pole) return 0;
        lres = lres_of(fn, std::log2(3.14159265358979323846) - r.ls - r.ly);
    } else {
        lres = lres_of(fn, lg_pos(x));
    }
    const int64_t top = int64_t(std::floor((lres + 2) / 64)) + 1;   // |f| < B^top
    const int64_t k = top - ((leps - 2) >> 6);
    return k > 0 ? k + 2 : 0;
}

namespace {
// the working bits a call needs of a context (psi: 4 more, proof 14.3)
int64_t ctx_bits(const fx &x, int64_t leps, gamma_fn fn, double *lres) noexcept {
    if (fn == gamma_fn::digamma) return *lres = lres_psi_fx(x), -leps + 16;
    *lres = lres_of(fn, lg_pos(x));
    return fn == gamma_fn::lgamma ? -leps + 12 : int64_t(std::ceil(*lres - double(leps))) + 12;
}
uint64_t positive_frame(const fx &x, int64_t leps, gamma_fn fn, const gamma_ctx *ctx) noexcept {
    double lres = 0;
    const int64_t pw0 = ctx_bits(x, leps, fn, &lres);
    uint64_t extra = 0, zmin = 0;
    gamma_ctx_plan cp{};
    if (!ctx || ctx->p < pw0) {
        if (!ctx_query(std::max<int64_t>(pw0, 16), gamma_limits{}, cp, true).ok()) return UINT64_MAX / 4;
        extra = cp.storage_bytes + 64 + cp.frame_bytes;
        zmin = cp.zmin;
    } else {
        zmin = ctx->zmin;
    }
    const call_shape c = call_shape_of(x, leps, fn, zmin);
    if (c.zero) return 0;
    mem<true> m;
    frame df;
    exec dummy{df};
    gamma_ctx g{};
    fxr o{0, 0};
    if (fn == gamma_fn::digamma) run_psi(m, dummy, c, g, x, leps, o, nullptr);
    else run_call(m, dummy, c, g, x, leps, o, nullptr);
    return extra + m.used + sub_frame(int64_t(c.Lw) + 4, 1);
}
// the reflection's own takes (1 + |x|, 1 - f, pi f', sin, the inner result, products, logs) and pi's plan when the
// context does not hold pi to the bits needed
uint64_t refl_takes(const refl &r, const refl_plan &q, const gamma_ctx *ctx, uint64_t *pi_frame) noexcept {
    const size_t nx = size_t(std::max<int64_t>(1, int64_t(q.L))) + 4;
    uint64_t t = 0;
    for (size_t k : {nx + 4, nx + 4, 2 * q.L + 8, 2 * q.L + 8, 2 * q.L + 8, 2 * q.L + 8, 2 * q.L + 8, 2 * q.L + 8, size_t(1),
                     q.L + 6, q.L + 6, 2 * q.L + 8, 2 * q.L + 8}) t += uint64_t(k + slack) * 8 + 63;
    *pi_frame = 0;
    if (!ctx || ctx->p < q.pw + 16) {
        series::series_limits sl;
        series::constant_plan cp;
        if (series::constant_query(series::constant_id::pi, -q.pw - 24, sl, series::series_switches{}, cp).ok()) {
            t += uint64_t(cp.limbs + int64_t(slack)) * 8 + 63;
            *pi_frame = cp.frame_bytes;
        }
    }
    (void)r;
    return t;
}
}  // namespace

namespace {
inline constexpr uint64_t no_route = UINT64_MAX / 4;
uint64_t low_frame(const fx &x, int64_t leps, gamma_fn fn) noexcept { return ig_frame(ig_shape_of(x, leps, fn), x, leps, fn); }
// x < 0: the reflection's frame with the inner call by Stirling (low = false) or the low-memory route
struct refl_frames {
    bool pole = false;
    uint64_t fast = no_route, low = no_route;
};
refl_frames refl_frames_of(const fx &x, int64_t leps, gamma_fn fn, const gamma_ctx *ctx, bool want_low) noexcept {
    refl_frames f;
    const refl r = refl_of(x);
    if (r.pole) return f.pole = true, f;
    const refl_plan q = refl_plan_of(r, leps, fn);
    uint64_t pif = 0;
    const uint64_t t = refl_takes(r, q, ctx, &pif);
    // the inner call's argument 1 + |x|: its top two limbs (all the shapes read: xval's two limbs)
    const int64_t n = fp::len(x.ns);
    limb ad[2] = {0, 1};
    if (x.e >= 1) ad[1] = x.d[n - 1] + 1, ad[0] = n >= 2 ? x.d[n - 2] : 0;
    else ad[0] = x.e == 0 ? x.d[n - 1] : 0;
    const fx y{ad, 1, 2};
    const uint64_t sf = sub_frame(int64_t(q.L) + 4, 1, true);
    const uint64_t pf = positive_frame(y, q.leps_y, q.fy, ctx);
    if (pf < no_route) f.fast = t + std::max<uint64_t>(pif, std::max<uint64_t>(pf, sf));
    if (want_low) {
        const uint64_t lf = low_frame(y, q.leps_y, q.fy);
        if (lf < no_route) f.low = t + std::max<uint64_t>(pif, std::max<uint64_t>(lf, sf));
    }
    return f;
}
}  // namespace

uint64_t gamma_frame(const fx &x, int64_t leps, gamma_fn fn, const gamma_ctx *ctx) noexcept {
    if (const int_shape is = int_shape_of(x, leps, fn, ctx); is.use) return int_frame(is, leps, fn);
    const tab_shape ts = tab_shape_of(x, leps, fn, ctx);
    if (ts.pole) return 0;
    if (ts.use) return tab_frame(ts, x, leps, fn);
    if (!(x.ns & fp::sign_bit)) {
        const uint64_t f = positive_frame(x, leps, fn, ctx);
        return f < no_route ? f : low_frame(x, leps, fn);
    }
    const refl_frames f = refl_frames_of(x, leps, fn, ctx, false);
    if (f.pole) return 0;
    return f.fast < no_route ? f.fast : refl_frames_of(x, leps, fn, ctx, true).low;
}

uint64_t gamma_frame_least(const fx &x, int64_t leps, gamma_fn fn, const gamma_ctx *ctx) noexcept {
    uint64_t fi = UINT64_MAX;   // an integer's route, or the others' least (a call falls back to them, gamma_call)
    if (const int_shape is = int_shape_of(x, leps, fn, ctx); is.use) {
        if (!is.pw) return 0;
        fi = int_frame(is, leps, fn);
    }
    const tab_shape ts = tab_shape_of(x, leps, fn, ctx);
    if (ts.pole) return 0;
    if (ts.use) return std::min(fi, tab_frame(ts, x, leps, fn));
    if (!(x.ns & fp::sign_bit)) return std::min({fi, positive_frame(x, leps, fn, ctx), low_frame(x, leps, fn)});
    const refl_frames f = refl_frames_of(x, leps, fn, ctx, true);
    return f.pole ? 0 : std::min({fi, f.fast, f.low});
}

namespace {
status positive_call(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps, gamma_fn fn, const gamma_ctx *ctx) noexcept {
    frame_scope sc(e.stack);
    double lres = 0;
    const int64_t pw0 = ctx_bits(x, leps, fn, &lres);
    if (lres + 2 < double(leps)) {
        out = fxr{0, 0};
        return status{};
    }
    gamma_ctx own{};
    if (!ctx || ctx->p < pw0) {   // a context for this precision on the frame
        gamma_ctx_plan cp;
        gamma_limits gl;
        gl.threads = e.team.width ? e.team.width : 1;
        const status s = ctx_query(std::max<int64_t>(pw0, 16), gl, cp, true);
        if (!s.ok()) return s;
        void *st = e.stack.take<uint8_t>(size_t(cp.storage_bytes) + 64);
        const status s2 = gamma_ctx_execute(cp, e, st, own);
        if (!s2.ok()) return s2;
        ctx = &own;
    }
    const call_shape c = call_shape_of(x, leps, fn, ctx->zmin);
    mem<false> m{e.stack};
    const bool ok = fn == gamma_fn::digamma ? run_psi(m, e, c, *ctx, x, leps, out, z) : run_call(m, e, c, *ctx, x, leps, out, z);
    if (!ok) return status{code::insufficient, subject::memory_bytes, 0, 0};
    return status{};
}
status low_call(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps, gamma_fn fn) noexcept {
    frame_scope sc(e.stack);
    const ig_shape c = ig_shape_of(x, leps, fn);
    if (c.zero) return out = fxr{0, 0}, status{};
    mem<false> m{e.stack};
    if (!run_ig(m, e, c, x, leps, fn, out, z)) return status{code::insufficient, subject::memory_bytes, 0, 0};
    return status{};
}
}  // namespace

status gamma_call(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps, gamma_fn fn, const gamma_ctx *ctx, int *sign) noexcept {
    const int64_t n = fp::len(x.ns);
    if (!n) {   // x = 0: a pole
        if (sign) *sign = 1;
        if (fn == gamma_fn::rgamma) return out = fxr{0, 0}, status{};
        return status{code::unsupported, subject::domain, 0, 0};
    }
    if (x.e >= 2 || (x.e == 1 && (x.d[n - 1] >> 60))) return status{code::unsupported, subject::size_limit, gamma_limit_x, 0};
    if ((fn == gamma_fn::gamma || fn == gamma_fn::rgamma) && x.e == 1 && (x.d[n - 1] >> 54))
        return status{code::unsupported, subject::size_limit, gamma_limit_xv, 0};
    if (const int_shape is = int_shape_of(x, leps, fn, ctx); is.use) {   // an integer (15)
        if (sign) *sign = 1;
        if (!is.pw) return out = fxr{0, 0}, status{};
        int_plan q;
        int_shape_run(q, is, leps, fn);
        // (a frame short of it: the other routes below, gamma_frame_least's)
        if (const uint64_t need = int_frame(is, q, leps, fn); !need || need <= e.stack.room(1)) {
            frame_scope sc(e.stack);
            mem<false> m{e.stack};
            if (!run_int(m, e, is, q, leps, fn, out, z)) return status{code::insufficient, subject::memory_bytes, 0, need};
            return status{};
        }
    }
    const tab_shape ts = tab_shape_of(x, leps, fn, ctx);
    if (ts.pole) {
        if (sign) *sign = 1;
        if (fn == gamma_fn::rgamma) return out = fxr{0, 0}, status{};
        return status{code::unsupported, subject::domain, 0, 0};
    }
    if (ts.use) {   // the table route (11)
        if (sign) *sign = ts.sp.r >= 1 || (ts.sp.uneg == ((-ts.sp.r) % 2 == 1)) ? 1 : -1;
        if (ts.zero) return out = fxr{0, 0}, status{};
        const uint64_t need = tab_frame(ts, x, leps, fn);
        if (need > e.stack.room(1)) return status{code::insufficient, subject::memory_bytes, 0, need};
        frame_scope sc(e.stack);
        mem<false> m{e.stack};
        if (!run_tab(m, e, ts, x, leps, fn, out, z)) return status{code::insufficient, subject::memory_bytes, 0, need};
        return status{};
    }
    // the fastest route the frame's room takes (12): Stirling, else the low-memory route; insufficient: the least frame
    // (the frames count 63 bytes of alignment per take)
    const uint64_t room = e.stack.room(1);
    if (!(x.ns & fp::sign_bit)) {
        if (sign) *sign = 1;
        const uint64_t fast = positive_frame(x, leps, fn, ctx);
        if (fast <= room) return positive_call(e, out, z, x, leps, fn, ctx);
        const uint64_t low = low_frame(x, leps, fn);
        if (low <= room) return low_call(e, out, z, x, leps, fn);
        return status{code::insufficient, subject::memory_bytes, 0, std::min(fast, low)};
    }
    bool inner_low = false;
    uint64_t need = 0;
    {
        const refl_frames f = refl_frames_of(x, leps, fn, ctx, false);
        need = f.fast;
        if (!f.pole && f.fast > room) {
            const refl_frames g = refl_frames_of(x, leps, fn, ctx, true);
            if (g.low > room) return status{code::insufficient, subject::memory_bytes, 0, std::min(f.fast, g.low)};
            inner_low = true, need = g.low;
        }
    }
    // x < 0: Gamma(x) = pi / (sin(pi x) Gamma(1 - x)), sin(pi x) = (-1)^(n+1) sin(pi f), sin(pi f) = sin(pi f') (docs/proofs/
    // gamma-fn.md 9)
    const refl r = refl_of(x);
    if (sign) *sign = r.odd ? 1 : -1;
    if (r.pole) {
        if (fn == gamma_fn::rgamma) return out = fxr{0, 0}, status{};
        return status{code::unsupported, subject::domain, 0, 0};
    }
    const refl_plan q = refl_plan_of(r, leps, fn);
    const double lres = fn == gamma_fn::digamma ? lres_psi_fx(x) : lres_of(fn, std::log2(3.14159265358979323846) - r.ls - r.ly);
    if (lres + 2 < double(leps)) return out = fxr{0, 0}, status{};
    frame_scope sc(e.stack);
    mem<false> m{e.stack};
    ops o{e};
    const size_t nx = q.L + 4, L2 = 2 * q.L + 8;
    limb *yz = m.take(nx + 4), *fz = m.take(nx + 4), *thz = m.take(L2), *sz = m.take(L2), *gz = m.take(L2), *pz = m.take(L2),
         *lz = m.take(L2), *rz = m.take(L2), *wz = m.take(1);
    o.kq = int64_t(q.L) + 4, o.pa = m.take(q.L + 6), o.pb = m.take(q.L + 6);
    limb *cz = m.take(L2), *kz = m.take(L2);   // (psi: cos, cot)
    // x~ = x on the grid that keeps psi(x) dx within 2^-(pw + 8), relative (|psi(x)| <= 1/f' + ln(1 + |x|) + 2: pi cot(pi
    // f') <= 1/f'), or 2^(leps - 6) for log|Gamma|; its fraction rt.f within a relative 2^-(pw + 8) of f (the sizes and
    // the doubles stay x's)
    const double lpsi = std::max(-r.lf, std::log2(std::log(r.ay) + 2)) + 1;
    const fx xt = trunc_view(x, (fn == gamma_fn::lgamma ? leps - 6 : -q.pw - 8) - int64_t(std::ceil(lpsi)) - 1);
    const refl rt = refl_of(xt);
    const int64_t nt = fp::len(xt.ns);
    // 1 + |x~| exactly (the grid of its lowest limb)
    limb ow = 1;
    const fx one{&ow, 1, 1};
    const fx ax{xt.d, xt.e, uint64_t(nt)};
    const fx y = ops::add(yz, one, ax, 64 * (xt.e - nt) - 64);
    // pi: the context's, or the constant engine's on the frame
    fx pi{nullptr, 0, 0};
    if (ctx && ctx->p >= q.pw + 16) {
        pi = coef_fx(*ctx, ctx->pi);
    } else {
        series::series_limits sl;
        series::constant_plan cp;
        if (!series::constant_query(series::constant_id::pi, -q.pw - 24, sl, series::series_switches{}, cp).ok())
            return status{code::insufficient, subject::memory_bytes, 0, need};
        limb *pc = m.take(size_t(cp.limbs));
        const fxr rp = series::constant_execute(cp, exec{e.stack, e.team}, pc);
        pi = fx{pc, rp.e, rp.ns};
    }
    (void)wz;
    // f' and sin(pi f') at relative pw + 8
    const fx fp1 = rt.upper ? ops::add(fz, one, rt.f, 64 * (rt.f.e - int64_t(fp::len(rt.f.ns))) - 64, true) : rt.f;
    const fx th = o.mul(thz, trunc_view(pi, -q.pw - 24), fp1, int64_t(std::floor(r.lf + 1.66)) - q.pw - 12);
    const fx s = o.sin(sz, th, int64_t(std::floor(r.ls)) - q.pw - 10);
    if (!o.ok) return status{code::insufficient, subject::memory_bytes, 0, need};
    // the inner value: Gamma(1 + |x|) (relative pw + 6), or log Gamma(1 + |x|) on leps - 4
    fxr gr{0, 0};
    const status gs = inner_low ? low_call(e, gr, gz, y, q.leps_y, q.fy) : positive_call(e, gr, gz, y, q.leps_y, q.fy, ctx);
    if (!gs.ok()) return gs;
    const fx g{gz, gr.e, gr.ns};
    fx res{nullptr, 0, 0};
    if (fn == gamma_fn::digamma) {   // psi(1 + |x|) + s pi cot(pi f') (s = -1 for f > 1/2; proof 14.4)
        const fx cth = o.cos(cz, th, leps - 10 + int64_t(std::floor(r.lf)));
        const fx pc = o.mul(pz, trunc_view(pi, leps - 16 + int64_t(std::floor(r.lf))), cth, leps - 10 + int64_t(std::floor(r.lf)));
        const fx cot = o.div(kz, pc, s, leps - 4);
        res = ops::add(rz, g, cot, leps - 2, rt.upper);
    } else if (fn == gamma_fn::lgamma) {   // log pi - log sin(pi f') - log Gamma(1 + |x|)
        const fx lp = o.log(lz, trunc_view(pi, leps - 16), leps - 4);
        const fx lsn = o.log(pz, s, leps - 4);
        const fx t = ops::add(thz, lp, lsn, leps - 3, true);
        res = ops::add(rz, t, g, leps - 2, true);
    } else {
        const fx sg = o.mul(pz, s, g, int64_t(std::floor(r.ls + r.ly)) - q.pw - 4);
        res = fn == gamma_fn::gamma ? o.div(rz, trunc_view(pi, -q.pw - 20), sg, leps - 2) : o.div(rz, sg, trunc_view(pi, -q.pw - 20), leps - 2);
    }
    if (!o.ok) return status{code::insufficient, subject::memory_bytes, 0, need};
    const fx t = trunc_view(res, leps - 1);
    std::memcpy(z, t.d, size_t(fp::len(t.ns)) * 8);
    out = fxr{t.e, t.ns};
    // the sign of the result: Gamma and 1/Gamma carry Gamma's sign; log|Gamma| is a log of a magnitude
    if ((fn == gamma_fn::gamma || fn == gamma_fn::rgamma) && !r.odd && fp::len(out.ns)) out.ns ^= fp::sign_bit;
    return status{};
}

}  // namespace sbn4::special
