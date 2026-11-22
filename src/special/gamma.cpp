// SPDX-License-Identifier: LGPL-3.0-or-later
// The Gamma family by Stirling's series (special/gamma.hpp; docs/proofs/gamma-fn.md). One translation unit in parts,
// included in this order at their places: special/gamma_context.inc (the context's shape, the product tree),
// gamma_factorial.inc (m! by prime swing), gamma_stirling.inc (the context's build, a call, the context's plan),
// gamma_table.inc (small precisions), gamma_low.inc (the low-memory route), gamma_int.inc (the integer points); here
// the plan's numbers, the run and its sizing, the reflection and the dispatch.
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
#include "common/algo.hpp"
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
    return sbn4::algo::max<uint64_t>(16, uint64_t(std::ceil(beta_of(p, once) * double(p))));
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
    return sbn4::algo::max<uint64_t>(N, 2);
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
    return sbn4::algo::max(lb, -s.l2u) + 1.01;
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
    uint64_t const_frame = 0;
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
        if (!fp::len(b.ns)) return a;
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
        if (plan::fp_trig_query(k, plan::fp_trig_fn::sin, ml, pt).ok()) m = sbn4::algo::max(m, pt.frame_bytes);
        plan::fp_trig_plan pc;
        if (plan::fp_trig_query(k, plan::fp_trig_fn::cos, ml, pc).ok()) m = sbn4::algo::max(m, pc.frame_bytes);
    }
    plan::fp_plan pm;
    if (plan::fp_mul_query(fp::mulshape{k, k, k, false}, false, ml, pm).ok()) m = sbn4::algo::max(m, pm.frame_bytes);
    plan::fp_plan pd;
    if (plan::fp_div_query(k, k, ml, pd).ok()) m = sbn4::algo::max(m, pd.frame_bytes);
    plan::fp_log_plan pl;
    if (plan::fp_log_query(k, false, ml, pl).ok()) m = sbn4::algo::max(m, pl.frame_bytes);
    plan::fp_exp_plan pe;
    if (plan::fp_exp_query(k, false, ml, pe).ok()) m = sbn4::algo::max(m, pe.frame_bytes);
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

#include "special/gamma_context.inc"   // the context's shape, the product tree
#include "special/gamma_factorial.inc"   // m! by prime swing

#include "special/gamma_stirling.inc"   // Stirling: the context, a call; it ends outside this namespace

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
    r.ls = r.lf > -30 ? std::log2(std::sin(3.14159265358979323846 * sbn4::algo::min(std::exp2(r.lf), 0.5))) : std::log2(3.14159265358979323846) + r.lf;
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
        q.pw = sbn4::algo::max<int64_t>(16, int64_t(std::ceil(sbn4::algo::max(0.0, -r.lf) - double(leps))) + 12);
        q.fy = gamma_fn::digamma;
        q.leps_y = leps - 4;
        q.L = size_t((double(q.pw) + 192 + std::fabs(r.ls) + std::log2(std::fabs(r.ly) + 2)) / 64) + 8;
        return q;
    }
    q.pw = fn == gamma_fn::lgamma ? -leps + 12 : int64_t(std::ceil(lres - double(leps))) + 12;
    q.pw = sbn4::algo::max<int64_t>(q.pw, 16);
    q.fy = fn == gamma_fn::lgamma ? gamma_fn::lgamma : gamma_fn::gamma;
    q.leps_y = fn == gamma_fn::lgamma ? leps - 4 : int64_t(std::floor(r.ly)) - q.pw - 6;
    // (relative values; x~'s fraction to |ls| bits below its top; log Gamma(y) has log2(ly) integer bits)
    q.L = size_t((double(q.pw) + 192 + std::fabs(r.ls) + std::log2(std::fabs(r.ly) + 2)) / 64) + 8;
    return q;
}

#include "special/gamma_table.inc"   // small precisions: the table route

#include "special/gamma_low.inc"   // the low-memory route

#include "special/gamma_int.inc"   // the integer points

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
        if (!ctx_query(sbn4::algo::max<int64_t>(pw0, 16), gamma_limits{}, cp, true).ok()) return UINT64_MAX / 4;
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
    const size_t nx = size_t(sbn4::algo::max<int64_t>(1, int64_t(q.L))) + 4;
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
    if (pf < no_route) f.fast = t + sbn4::algo::max<uint64_t>(pif, sbn4::algo::max<uint64_t>(pf, sf));
    if (want_low) {
        const uint64_t lf = low_frame(y, q.leps_y, q.fy);
        if (lf < no_route) f.low = t + sbn4::algo::max<uint64_t>(pif, sbn4::algo::max<uint64_t>(lf, sf));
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
    if (ts.use) return sbn4::algo::min(fi, tab_frame(ts, x, leps, fn));
    if (!(x.ns & fp::sign_bit)) return sbn4::algo::min({fi, positive_frame(x, leps, fn, ctx), low_frame(x, leps, fn)});
    const refl_frames f = refl_frames_of(x, leps, fn, ctx, true);
    return f.pole ? 0 : sbn4::algo::min({fi, f.fast, f.low});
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
        const status s = ctx_query(sbn4::algo::max<int64_t>(pw0, 16), gl, cp, true);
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
        return status{code::insufficient, subject::memory_bytes, 0, sbn4::algo::min(fast, low)};
    }
    bool inner_low = false;
    uint64_t need = 0;
    {
        const refl_frames f = refl_frames_of(x, leps, fn, ctx, false);
        need = f.fast;
        if (!f.pole && f.fast > room) {
            const refl_frames g = refl_frames_of(x, leps, fn, ctx, true);
            if (g.low > room) return status{code::insufficient, subject::memory_bytes, 0, sbn4::algo::min(f.fast, g.low)};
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
    const double lpsi = sbn4::algo::max(-r.lf, std::log2(std::log(r.ay) + 2)) + 1;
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
