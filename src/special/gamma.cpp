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
#include "series/constant.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace sbn4::special {

namespace {

using core::limb;
constexpr double ln2 = 0.69314718055994530942, ln2pi = 1.83787706640934548356;
constexpr size_t slack = 8;   // limbs after every take (the kernels' tail loads)

// ---------------------------------------------------------------------------------------------------------------
// Numbers of the plan (doubles; every bound rounded outward with a margin, docs/proofs/gamma-fn.md 2)

// the shift target: zmin = ceil(beta p) (bench/runs/2026-11-09_gamma: beta 0.12 best at 4096 bits, 0.2 at 65536)
double beta_of(int64_t p) noexcept { return p <= 8192 ? 0.12 : p <= 32768 ? 0.16 : 0.2; }
uint64_t zmin_of(int64_t p) noexcept { return std::max<uint64_t>(16, uint64_t(std::ceil(beta_of(p) * double(p)))); }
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

// fresh fp calls (each plans within the frame's room); a failure is an insufficient frame (the sizing reserved the
// largest sub-plan's frame above the takes, so it does not happen)
struct ops {
    const exec &e;
    bool ok = true;
    fx mul(limb *z, const fx &a, const fx &b, int64_t leps) noexcept {
        fxr r{0, 0};
        if (!fp::mul(e, r, z, a, b, leps).ok()) ok = false;
        return fx{z, r.e, r.ns};
    }
    fx div(limb *z, const fx &a, const fx &b, int64_t leps) noexcept {
        fxr r{0, 0};
        if (!fp::div(e, r, z, a, b, leps).ok()) ok = false;
        return fx{z, r.e, r.ns};
    }
    fx log(limb *z, const fx &a, int64_t leps) noexcept {
        fxr r{0, 0};
        if (!fp::log(e, r, z, a, leps).ok()) ok = false;
        return fx{z, r.e, r.ns};
    }
    fx exp(limb *z, const fx &a, int64_t leps) noexcept {
        fxr r{0, 0};
        if (!fp::exp(e, r, z, a, leps).ok()) ok = false;
        return fx{z, r.e, r.ns};
    }
    static fx add(limb *z, const fx &a, const fx &b, int64_t leps, bool sub = false) noexcept {
        if (!fp::len(b.ns)) return sub ? a : a;
        if (!fp::len(a.ns)) return sub ? fx{b.d, b.e, b.ns ^ fp::sign_bit} : b;
        const fxr r = sub ? core::fp::sub(z, a, b, leps) : core::fp::add(z, a, b, leps);
        return fx{z, r.e, r.ns};
    }
};
// the largest frame of a sub-call on k-limb values (mul, div, log, exp; none to fp_inline_max)
uint64_t sub_frame(int64_t k, unsigned threads) noexcept {
    if (k <= plan::fp_inline_max) return 0;
    plan::mul_limits ml;
    ml.threads = threads;
    uint64_t m = 0;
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
    uint64_t coef_limbs; // the storage's limbs (coefficients and log sqrt(2 pi))
    uint64_t bern_table, bern_frame;   // the exact part's table and frame
    double jmax;         // the float stream's largest power base
};
// relative bits c_k needs: log2 |c_k| over its grid lk - 2
double qbits(const ctx_shape &s, uint64_t k) noexcept { return std::max(64.0, lc(k) - (lk_of(k, s.p, s.lz, s.N) - 2)); }
// the exact value's bits (numerator and denominator, about log2 |B_2k| + 64)
double ebits(uint64_t k) noexcept { return lc(k) + std::log2(2.0 * double(k) * (2.0 * double(k) - 1)) + 64; }
// a coefficient's limbs on its grid (|c_k| < 2^lc(k))
size_t coef_limbs(const ctx_shape &s, uint64_t k) noexcept { return limbs_of(lc(k), lk_of(k, s.p, s.lz, s.N) - 2); }

ctx_shape ctx_shape_of(int64_t p, unsigned threads) noexcept {
    ctx_shape s{};
    s.p = p;
    s.zmin = zmin_of(p);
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
    s.coef_limbs += 2 * s.Lp;   // log sqrt(2 pi), pi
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

// factorial (lo, hi] into r (room fact_room), exact; temporaries on the frame
size_t fact_room(uint64_t lo, uint64_t hi) noexcept {
    int s = 0;
    const double b = (::lgamma_r(double(hi) + 1, &s) - ::lgamma_r(double(lo) + 1, &s)) / ln2 + 2;
    return size_t(b / 64) + 3;
}
template <bool M> size_t factorial(mem<M> &m, const exec &e, limb *r, uint64_t lo, uint64_t hi) noexcept {
    if constexpr (M) {   // (the run's temporaries along one path: below four times the result's room)
        m.take(4 * fact_room(lo, hi));
        return 0;
    } else {
        if (hi - lo <= 16) {
            size_t n = 1;
            r[0] = 1;
            for (uint64_t k = lo + 1; k <= hi; ++k) {
                const limb c = core::mul_1(r, r, n, k);
                if (c) r[n++] = c;
            }
            return n;
        }
        const uint64_t mid = lo + (hi - lo) / 2;
        frame_scope sc(e.stack);
        limb *a = m.take(fact_room(lo, mid)), *b = m.take(fact_room(mid, hi));
        const size_t an = factorial(m, e, a, lo, mid), bn = factorial(m, e, b, mid, hi);
        if (an >= bn) (void)sbn4::mul(exec{e.stack}, r, a, an, b, bn);
        else (void)sbn4::mul(exec{e.stack}, r, b, bn, a, an);
        size_t n = an + bn;
        while (n && !r[n - 1]) --n;
        return n;
    }
}

template <bool M> bool build_ctx(mem<M> &m, const exec &e, const ctx_shape &s, unsigned threads, limb *store_limbs,
                                 gamma_coef *coef, gamma_coef &ls, gamma_coef &pis) noexcept {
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
        const size_t fr = fact_room(0, 2 * k1 - 2);
        limb *fz = m.take(fr), *w2 = m.take(1);
        fx F{Fa, 0, 0};
        {
            if constexpr (M) {
                factorial(m, e, fz, 0, 2 * k1 - 2);
            } else {
                frame_scope sc(e.stack);
                const size_t fn = factorial(m, e, fz, 0, 2 * k1 - 2);
                const fx fac = trunc_view(int_fx(fz, fn), int64_t(fn) * 64 - s.Q - 64);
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
    double xv, lres;    // x, log2 |f(x)| (an estimate; the bound below adds a margin)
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
    const double lg = lgam2(c.xv);
    c.lres = fn == gamma_fn::gamma ? lg : fn == gamma_fn::rgamma ? -lg : std::log2(std::max(std::fabs(lg * ln2), 1e-300));
    if (c.lres + 2 < double(leps)) {
        c.zero = true;
        return c;
    }
    c.pw = fn == gamma_fn::lgamma ? -leps + 12 : int64_t(std::ceil(c.lres - double(leps))) + 12;
    c.pw = std::max<int64_t>(c.pw, 16);
    c.r = c.xv < double(zmin) ? uint64_t(std::ceil(double(zmin) - c.xv)) : 0;
    const double zv = c.xv + double(c.r);
    c.lz = std::log2(zv);
    c.N = n_for(c.pw, c.lz);
    c.m = c.r ? std::max<uint64_t>(1, std::min<uint64_t>(48, uint64_t(std::sqrt(double(c.r))))) : 0;
    c.Lw = size_t((double(c.pw) + 64 + std::max(0.0, c.lz) + std::max(0.0, c.lres)) / 64) + 6;
    return c;
}

// rf block coefficients: prod_{t < mm} (x + c0 + t) = sum a_i x^i, a_i of cl limbs
size_t block_limbs(uint64_t mm, uint64_t c0) noexcept { return size_t(double(mm) * std::log2(double(c0 + mm + 1)) / 64) + 2; }

template <bool M> bool run_call(mem<M> &m, const exec &e, const call_shape &c, const gamma_ctx &g, const fx &x, int64_t leps,
                                fxr &out, limb *z) noexcept {
    ops o{e};
    const int64_t pw = c.pw;
    // x~ = x on the grid that keeps psi(x) dx within 2^-(pw + 6): relative pw + log2(x (1 + log2 x)) + 8
    const double keep = double(pw) + 8 + std::max(0.0, std::log2(std::max(c.xv, 1.0) * (1 + std::log2(std::max(c.xv, 2.0)))));
    const int64_t xl = ifloor(std::log2(c.xv) - keep);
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
    // rf(x~, r) by rectangular splitting (relative pw + 8 + log2 blocks): powers x^0 .. x^m, each block's polynomial
    fx RF{nullptr, 0, 0};
    double lrf = 0;
    if (c.r) {
        const uint64_t mm = c.m, nb = (c.r + mm - 1) / mm;
        const double lx = std::log2(c.xv);
        const double rb = double(pw) + 16 + std::log2(double(nb) + 1);   // relative bits of every value here
        limb *pows = m.take(size_t(mm + 1) * Lw);
        const size_t cl = block_limbs(mm, c.r);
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
            for (uint64_t j0 = 0; j0 < c.r; j0 += mm) {
                const uint64_t mb = std::min<uint64_t>(mm, c.r - j0);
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
                for (uint64_t t = 0; t < mb; ++t) lb += std::log2(c.xv + double(j0 + t));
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
    }
    // the result
    limb *ez = m.take(2 * Lw + 8), *lrz = m.take(2 * Lw + 8);
    if constexpr (!M) {
        const int64_t L2 = (leps - 2) >> 6;
        (void)L2;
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
        } else {   // Gamma = exp(S) / rf, 1 / Gamma = rf exp(-S): into ez on leps - 1, then cut to that grid
            fx Sx = trunc_view(S, -pw - 6);
            const bool inv = c.fn == gamma_fn::rgamma;
            if (inv) Sx.ns ^= fp::sign_bit;
            fx res2{nullptr, 0, 0};
            if (c.r) {
                const fx Y = o.exp(lrz, Sx, ifloor(c.lres + (inv ? -lrf : lrf)) - pw - 6);
                res2 = inv ? o.mul(ez, Y, RF, leps - 1) : o.div(ez, Y, RF, leps - 1);
            } else {
                res2 = o.exp(ez, Sx, leps - 1);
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

status gamma_ctx_query(int64_t p, const gamma_limits &lim, gamma_ctx_plan &pl) noexcept {
    std::memset(&pl, 0, sizeof pl);
    if (p < 1 || p > gamma_max_p) return status{code::unsupported, subject::size_limit, gamma_limit_p, 0};
    const unsigned threads = std::max(1u, lim.threads);
    const ctx_shape s = ctx_shape_of(p, threads);
    pl.p = p, pl.zmin = s.zmin, pl.n = s.N, pl.k0 = s.K0, pl.threads = threads;
    pl.limbs = s.coef_limbs;
    pl.storage_bytes = (s.N + 1) * sizeof(gamma_coef) + pl.limbs * 8;
    mem<true> m;
    frame df;
    exec dummy{df};
    gamma_coef ls{}, pis{};
    build_ctx(m, dummy, s, threads, nullptr, nullptr, ls, pis);
    pl.frame_bytes = m.used + std::max<uint64_t>(sub_frame(int64_t(s.Lq) + 4, threads), s.bern_frame) +
                     sub_frame(int64_t(s.Lp) + 4, threads);
    {   // pi's plan frame (taken before the rest)
        series::series_limits sl;
        series::constant_plan cp;
        const int64_t P = std::max<int64_t>(s.p, s.Q) + 160;
        if (series::constant_query(series::constant_id::pi, -P, sl, series::series_switches{}, cp).ok()) pl.frame_bytes += cp.frame_bytes;
    }
    if (lim.memory_bytes && pl.frame_bytes > lim.memory_bytes) return status{code::insufficient, subject::memory_bytes, 0, pl.frame_bytes};
    return status{};
}

status gamma_ctx_execute(const gamma_ctx_plan &pl, const exec &e, void *storage, gamma_ctx &out) noexcept {
    gamma_coef *coef = static_cast<gamma_coef *>(storage);
    limb *limbs = reinterpret_cast<limb *>(coef + pl.n + 1);
    const ctx_shape s = ctx_shape_of(pl.p, pl.threads);
    std::memset(coef, 0, (pl.n + 1) * sizeof(gamma_coef));
    frame_scope sc(e.stack);
    mem<false> m{e.stack};
    gamma_coef ls{}, pis{};
    if (!build_ctx(m, e, s, pl.threads, limbs, coef, ls, pis)) return status{code::insufficient, subject::memory_bytes, 0, pl.frame_bytes};
    out = gamma_ctx{pl.p, pl.zmin, pl.n, coef, limbs, ls, pis};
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
    const double fd = std::ldexp(double(x.d[nf - 1]), int(64 * (ef - 1))) + (nf > 1 ? std::ldexp(double(x.d[nf - 2]), int(64 * (ef - 2))) : 0);
    const double fpd = r.upper ? 1.0 - fd : fd;
    r.lf = fpd > 1e-300 ? std::log2(fpd) : 64.0 * double(ef - 1) + std::log2(double(x.d[nf - 1]));
    double av = 0;
    for (int64_t i = n - 1, k = 0; i >= 0 && k < 2; --i, ++k) av += std::ldexp(double(x.d[i]), int(64 * (x.e - n + i)));
    r.ay = 1 + av;
    r.ly = lgam2(r.ay);
    r.ls = fpd > 1e-300 ? std::log2(std::sin(3.14159265358979323846 * std::min(fpd, 0.5))) : std::log2(3.14159265358979323846) + r.lf;
    return r;
}
double lres_of(gamma_fn fn, double lg) noexcept {
    return fn == gamma_fn::gamma ? lg : fn == gamma_fn::rgamma ? -lg : std::log2(std::max(std::fabs(lg * ln2), 1e-300));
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
    q.pw = fn == gamma_fn::lgamma ? -leps + 12 : int64_t(std::ceil(lres - double(leps))) + 12;
    q.pw = std::max<int64_t>(q.pw, 16);
    q.fy = fn == gamma_fn::lgamma ? gamma_fn::lgamma : gamma_fn::gamma;
    q.leps_y = fn == gamma_fn::lgamma ? leps - 4 : int64_t(std::floor(r.ly)) - q.pw - 6;
    q.L = size_t((double(q.pw) + 128 + std::fabs(r.ly) + std::fabs(r.ls)) / 64) + 8;
    return q;
}

}  // namespace

int64_t gamma_need(const fx &x, int64_t leps, gamma_fn fn) noexcept {
    double lres;
    if (x.ns & fp::sign_bit) {
        const refl r = refl_of(x);
        if (r.pole) return 0;
        lres = lres_of(fn, std::log2(3.14159265358979323846) - r.ls - r.ly);
    } else {
        lres = lres_of(fn, lgam2(xval(x)));
    }
    const int64_t top = int64_t(std::floor((lres + 2) / 64)) + 1;   // |f| < B^top
    const int64_t k = top - ((leps - 2) >> 6);
    return k > 0 ? k + 2 : 0;
}

namespace {
uint64_t positive_frame(const fx &x, int64_t leps, gamma_fn fn, const gamma_ctx *ctx) noexcept {
    const double xv = xval(x);
    const double lres = lres_of(fn, lgam2(xv));
    const int64_t pw0 = fn == gamma_fn::lgamma ? -leps + 12 : int64_t(std::ceil(lres - double(leps))) + 12;
    uint64_t extra = 0, zmin = 0;
    gamma_ctx_plan cp{};
    if (!ctx || ctx->p < pw0) {
        if (!gamma_ctx_query(std::max<int64_t>(pw0, 16), gamma_limits{}, cp).ok()) return UINT64_MAX / 4;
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
    run_call(m, dummy, c, g, x, leps, o, nullptr);
    return extra + m.used + sub_frame(int64_t(c.Lw) + 4, 1);
}
// the reflection's own takes (1 + |x|, 1 - f, pi f', sin, the inner result, products, logs) and pi's plan when the
// context does not hold pi to the bits needed
uint64_t refl_takes(const refl &r, const refl_plan &q, const gamma_ctx *ctx, uint64_t *pi_frame) noexcept {
    const size_t nx = size_t(std::max<int64_t>(1, int64_t(q.L))) + 4;
    uint64_t t = 0;
    for (size_t k : {nx + 4, nx + 4, 2 * q.L + 8, 2 * q.L + 8, 2 * q.L + 8, 2 * q.L + 8, 2 * q.L + 8, 2 * q.L + 8, size_t(1)}) t += uint64_t(k + slack) * 8 + 63;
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

uint64_t gamma_frame(const fx &x, int64_t leps, gamma_fn fn, const gamma_ctx *ctx) noexcept {
    if (!(x.ns & fp::sign_bit)) return positive_frame(x, leps, fn, ctx);
    const refl r = refl_of(x);
    if (r.pole) return 0;
    const refl_plan q = refl_plan_of(r, leps, fn);
    uint64_t pif = 0;
    const uint64_t t = refl_takes(r, q, ctx, &pif);
    // the inner call's argument 1 + |x|: its top two limbs (all the shapes read: xval's two limbs)
    const int64_t n = fp::len(x.ns);
    limb ad[2] = {0, 1};
    if (x.e >= 1) ad[1] = x.d[n - 1] + 1, ad[0] = n >= 2 ? x.d[n - 2] : 0;
    else ad[0] = x.e == 0 ? x.d[n - 1] : 0;
    const fx y{ad, 1, 2};
    return t + std::max<uint64_t>(pif, std::max<uint64_t>(positive_frame(y, q.leps_y, q.fy, ctx), sub_frame(int64_t(q.L) + 4, 1)));
}

namespace {
status positive_call(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps, gamma_fn fn, const gamma_ctx *ctx) noexcept {
    frame_scope sc(e.stack);
    const double xv = xval(x);
    const double lres = lres_of(fn, lgam2(xv));
    if (lres + 2 < double(leps)) {
        out = fxr{0, 0};
        return status{};
    }
    const int64_t pw0 = fn == gamma_fn::lgamma ? -leps + 12 : int64_t(std::ceil(lres - double(leps))) + 12;
    gamma_ctx own{};
    if (!ctx || ctx->p < pw0) {   // a context for this precision on the frame
        gamma_ctx_plan cp;
        gamma_limits gl;
        gl.threads = e.team.width ? e.team.width : 1;
        const status s = gamma_ctx_query(std::max<int64_t>(pw0, 16), gl, cp);
        if (!s.ok()) return s;
        void *st = e.stack.take<uint8_t>(size_t(cp.storage_bytes) + 64);
        const status s2 = gamma_ctx_execute(cp, e, st, own);
        if (!s2.ok()) return s2;
        ctx = &own;
    }
    const call_shape c = call_shape_of(x, leps, fn, ctx->zmin);
    mem<false> m{e.stack};
    if (!run_call(m, e, c, *ctx, x, leps, out, z)) return status{code::insufficient, subject::memory_bytes, 0, 0};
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
    const uint64_t need = gamma_frame(x, leps, fn, ctx);
    if (need > e.stack.room(1)) return status{code::insufficient, subject::memory_bytes, 0, need};   // (need counts 63 bytes of alignment per take)
    if (!(x.ns & fp::sign_bit)) {
        if (sign) *sign = 1;
        return positive_call(e, out, z, x, leps, fn, ctx);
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
    const double lres = lres_of(fn, std::log2(3.14159265358979323846) - r.ls - r.ly);
    if (lres + 2 < double(leps)) return out = fxr{0, 0}, status{};
    frame_scope sc(e.stack);
    mem<false> m{e.stack};
    ops o{e};
    const size_t nx = q.L + 4, L2 = 2 * q.L + 8;
    limb *yz = m.take(nx + 4), *fz = m.take(nx + 4), *thz = m.take(L2), *sz = m.take(L2), *gz = m.take(L2), *pz = m.take(L2),
         *lz = m.take(L2), *rz = m.take(L2), *wz = m.take(1);
    // 1 + |x| exactly (the grid of x's lowest limb)
    limb ow = 1;
    const fx one{&ow, 1, 1};
    const fx ax{x.d, x.e, uint64_t(n)};
    const fx y = ops::add(yz, one, ax, 64 * (x.e - n) - 64);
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
    const fx fp1 = r.upper ? ops::add(fz, one, r.f, 64 * (r.f.e - int64_t(fp::len(r.f.ns))) - 64, true) : r.f;
    const fx th = o.mul(thz, trunc_view(pi, -q.pw - 24), fp1, int64_t(std::floor(r.lf + 1.66)) - q.pw - 12);
    fxr sr{0, 0};
    if (!fp::sin(e, sr, sz, th, int64_t(std::floor(r.ls)) - q.pw - 10).ok()) return status{code::insufficient, subject::memory_bytes, 0, need};
    const fx s{sz, sr.e, sr.ns};
    // the inner value: Gamma(1 + |x|) (relative pw + 6), or log Gamma(1 + |x|) on leps - 4
    fxr gr{0, 0};
    const status gs = positive_call(e, gr, gz, y, q.leps_y, q.fy, ctx);
    if (!gs.ok()) return gs;
    const fx g{gz, gr.e, gr.ns};
    fx res{nullptr, 0, 0};
    if (fn == gamma_fn::lgamma) {   // log pi - log sin(pi f') - log Gamma(1 + |x|)
        const fx lp = o.log(lz, trunc_view(pi, leps - 16), leps - 4);
        const fx lsn = o.log(pz, s, leps - 4);
        const fx t = ops::add(thz, lp, lsn, leps - 3, true);
        res = ops::add(rz, t, g, leps - 2, true);
    } else {
        const fx sg = o.mul(pz, s, g, int64_t(std::floor(r.ls + r.ly)) - q.pw - 4);
        res = fn == gamma_fn::gamma ? o.div(rz, trunc_view(pi, -q.pw - 20), sg, leps - 1) : o.div(rz, sg, trunc_view(pi, -q.pw - 20), leps - 1);
    }
    if (!o.ok) return status{code::insufficient, subject::memory_bytes, 0, need};
    const fx t = trunc_view(res, leps - 1);
    std::memcpy(z, t.d, size_t(fp::len(t.ns)) * 8);
    out = fxr{t.e, t.ns};
    // the sign of the result: Gamma and 1/Gamma carry Gamma's sign; log|Gamma| is a log of a magnitude
    if (fn != gamma_fn::lgamma && !r.odd && fp::len(out.ns)) out.ns ^= fp::sign_bit;
    return status{};
}

}  // namespace sbn4::special
