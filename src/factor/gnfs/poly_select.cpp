// SPDX-License-Identifier: LGPL-3.0-or-later
// GNFS polynomial selection: exact sbig arithmetic, degree-general F_p root finding & irreducibility,
// skewed L2-norm + translation/rotation size optimization, Murphy alpha & E scoring,
// Base-m + Kleinjung (2008) Stage 1 + 2D root-sieve (`ropt`). Zero heap, zero TLS (contract 01).
#include "factor/gnfs/poly.hpp"
#include "common/algo.hpp"
#include "common/check.hpp"
#include "core/div_school.hpp"
#include "core/div_short.hpp"
#include "nt/word.hpp"
#include "plan/gcd.hpp"
#include "plan/mod.hpp"
#include <atomic>
#include <cmath>
#include <cstring>

namespace sbn4::factor::gnfs {

// ============================================================================
// 1. Exact fixed-capacity signed big-int (`sbig`) helpers
// ============================================================================

int sbig_cmp_abs(const sbig &a, const sbig &b) noexcept {
    if (a.n != b.n) return a.n < b.n ? -1 : 1;
    for (size_t i = a.n; i-- > 0;) {
        if (a.w[i] != b.w[i]) return a.w[i] < b.w[i] ? -1 : 1;
    }
    return 0;
}

int sbig_cmp(const sbig &a, const sbig &b) noexcept {
    if (a.n == 0 && b.n == 0) return 0;
    if (a.neg != b.neg) return a.neg ? -1 : 1;
    const int c = sbig_cmp_abs(a, b);
    return a.neg ? -c : c;
}

namespace {

void abs_add(sbig &out, const sbig &a, const sbig &b, bool out_neg) noexcept {
    const size_t hi = a.n >= b.n ? a.n : b.n;
    const size_t lo = a.n < b.n ? a.n : b.n;
    const core::limb *big = a.n >= b.n ? a.w : b.w;
    core::limb tmp[kMaxCoeffLimbs + 1]{};
    core::limb cy = lo ? core::add_n(tmp, a.w, b.w, lo) : 0;
    for (size_t i = lo; i < hi; ++i) {
        const core::limb s = big[i] + cy;
        cy = s < cy;
        tmp[i] = s;
    }
    size_t rn = hi;
    if (cy && rn < kMaxCoeffLimbs) tmp[rn++] = cy;
    out.set_limbs(tmp, rn, out_neg);
}

// Assumes |a| >= |b|.
void abs_sub(sbig &out, const sbig &a, const sbig &b, bool out_neg) noexcept {
    core::limb tmp[kMaxCoeffLimbs]{};
    core::limb bw = b.n ? core::sub_n(tmp, a.w, b.w, b.n) : 0;
    for (size_t i = b.n; i < a.n; ++i) {
        const core::limb v = a.w[i];
        tmp[i] = v - bw;
        bw = v < bw;
    }
    out.set_limbs(tmp, a.n, out_neg);
}

}  // namespace

void sbig_add(sbig &out, const sbig &a, const sbig &b) noexcept {
    if (a.n == 0) {
        out = b;
        return;
    }
    if (b.n == 0) {
        out = a;
        return;
    }
    if (a.neg == b.neg) {
        abs_add(out, a, b, a.neg);
    } else {
        const int c = sbig_cmp_abs(a, b);
        if (c == 0) {
            out.set_zero();
        } else if (c > 0) {
            abs_sub(out, a, b, a.neg);
        } else {
            abs_sub(out, b, a, b.neg);
        }
    }
}

void sbig_sub(sbig &out, const sbig &a, const sbig &b) noexcept {
    sbig nb = b;
    if (nb.n) nb.neg = !nb.neg;
    sbig_add(out, a, nb);
}

void sbig_mul(sbig &out, const sbig &a, const sbig &b) noexcept {
    if (a.n == 0 || b.n == 0) {
        out.set_zero();
        return;
    }
    core::limb prod[2 * kMaxCoeffLimbs]{};
    core::mul_basecase(prod, a.w, a.n, b.w, b.n);
    size_t pn = size_t(a.n) + size_t(b.n);
    while (pn > 0 && prod[pn - 1] == 0) --pn;
    SBN4_INVARIANT(pn <= kMaxCoeffLimbs, "gnfs::sbig_mul overflow");
    out.set_limbs(prod, pn, a.neg != b.neg);
}

void sbig_mul_u64(sbig &out, const sbig &a, uint64_t b) noexcept {
    if (a.n == 0 || b == 0) {
        out.set_zero();
        return;
    }
    core::limb tmp[kMaxCoeffLimbs + 1]{};
    const core::limb hi = core::mul_1(tmp, a.w, a.n, b);
    size_t rn = a.n;
    if (hi) {
        SBN4_INVARIANT(rn < kMaxCoeffLimbs, "gnfs::sbig_mul_u64 overflow");
        tmp[rn++] = hi;
    }
    out.set_limbs(tmp, rn, a.neg);
}

void sbig_mul_i64(sbig &out, const sbig &a, int64_t b) noexcept {
    if (a.n == 0 || b == 0) {
        out.set_zero();
        return;
    }
    const bool bneg = b < 0;
    const uint64_t bu = bneg ? uint64_t(-(b + 1)) + 1ull : uint64_t(b);
    sbig_mul_u64(out, a, bu);
    if (bneg && out.n) out.neg = !out.neg;
}

void sbig_divmod_abs(sbig &q, sbig &r, const sbig &a, const sbig &b) noexcept {
    SBN4_REQUIRE(b.n > 0, "sbig_divmod_abs: divisor zero");
    const int c = sbig_cmp_abs(a, b);
    if (c < 0) {
        q.set_zero();
        r = a;
        r.neg = false;
        return;
    }
    if (c == 0) {
        q.set_u64(1);
        r.set_zero();
        return;
    }
    core::limb qw[kMaxCoeffLimbs]{};
    core::limb rw[kMaxCoeffLimbs]{};
    if (b.n <= 2) {
        core::div_short(qw, rw, a.w, a.n, 0, b.w, b.n);
    } else {
        core::limb work[core::div_school_work(kMaxCoeffLimbs)]{};
        core::div_school(qw, rw, a.w, a.n, b.w, b.n, work);
    }
    q.set_limbs(qw, a.n, false);
    r.set_limbs(rw, b.n, false);
}

uint64_t sbig_mod_u64(const sbig &a, uint64_t m) noexcept {
    SBN4_REQUIRE(m > 0, "sbig_mod_u64: m == 0");
    if (a.n == 0 || m == 1) return 0;
    nt::u128 rem = 0;
    for (size_t i = a.n; i-- > 0;) rem = ((rem << 64) | a.w[i]) % m;
    const uint64_t r = uint64_t(rem);
    if (!a.neg || r == 0) return r;
    return m - r;
}

void sbig_mod_n(core::limb *out, const sbig &a, const core::limb *N, size_t nm) noexcept {
    std::memset(out, 0, nm * sizeof(core::limb));
    if (a.n == 0) return;
    sbig nb;
    nb.set_limbs(N, nm, false);
    sbig q, r;
    sbig_divmod_abs(q, r, a, nb);
    if (r.n == 0) return;
    if (!a.neg) {
        std::memcpy(out, r.w, r.n * sizeof(core::limb));
    } else {
        sbig diff;
        abs_sub(diff, nb, r, false);
        std::memcpy(out, diff.w, diff.n * sizeof(core::limb));
    }
}

uint32_t sbig_bitlen(const sbig &a) noexcept {
    if (a.n == 0) return 0;
    return uint32_t(a.n - 1) * 64u + uint32_t(64 - __builtin_clzll(a.w[a.n - 1]));
}

void poly_eval_homog_exact(sbig &out, const sbig *c, uint32_t deg, int64_t a, uint64_t b) noexcept {
    // Horner in (a, b): F(a, b) = sum_{i=0}^deg c[i] * a^i * b^(deg - i)
    // Maintain b_pow = b^k as we descend from i = deg down to 0:
    //   acc = c[deg]; b_pow = 1;
    //   for i = deg - 1 .. 0: acc = acc * a + c[i] * (b_pow *= b)
    out = c[deg];
    sbig bpow, term;
    bpow.set_u64(1);
    for (uint32_t i = deg; i-- > 0;) {
        sbig_mul_i64(out, out, a);
        sbig_mul_u64(bpow, bpow, b);
        if (!c[i].is_zero()) {
            sbig_mul(term, c[i], bpow);
            sbig_add(out, out, term);
        }
    }
}

void poly_eval_rat_exact(sbig &out, const sbig &g1, const sbig &g0, int64_t a, uint64_t b) noexcept {
    sbig t1, t2;
    sbig_mul_i64(t1, g1, a);
    sbig_mul_u64(t2, g0, b);
    sbig_sub(out, t1, t2);
}

// ============================================================================
// 2. Degree-general F_p[x] root finding & irreducibility (Cantor-Zassenhaus)
// ============================================================================

namespace {

struct fp_poly {
    uint64_t a[kMaxDegree + 1]{};  // stored in standard residues [0, p) or Montgomery domain
    int d = -1;
    void norm() noexcept {
        while (d >= 0 && a[d] == 0) --d;
    }
};

struct fp_ring {
    uint64_t p = 0;
    nt::mont64 M{3};
    bool use_mont = false;

    explicit fp_ring(uint64_t prime) noexcept : p(prime), M((prime & 1) && prime > 1 ? prime : 3), use_mont(prime > 2) {}

    uint64_t to(uint64_t x) const noexcept { return use_mont ? M.to(x) : (x & 1); }
    uint64_t from(uint64_t x) const noexcept { return use_mont ? M.from(x) : (x & 1); }
    uint64_t one() const noexcept { return use_mont ? M.one : 1; }
    uint64_t add(uint64_t a, uint64_t b) const noexcept { return use_mont ? M.add(a, b) : (a ^ b); }
    uint64_t sub(uint64_t a, uint64_t b) const noexcept { return use_mont ? M.sub(a, b) : (a ^ b); }
    uint64_t mul(uint64_t a, uint64_t b) const noexcept { return use_mont ? M.mul(a, b) : (a & b); }
    uint64_t inv(uint64_t a) const noexcept {
        if (!use_mont) return a & 1;
        const uint64_t std_a = M.from(a);
        return M.to(nt::invmod_u64(std_a, p));
    }
};

fp_poly fp_make_monic(const fp_ring &R, fp_poly f) noexcept {
    f.norm();
    if (f.d < 0) return f;
    const uint64_t lc_inv = R.inv(f.a[f.d]);
    for (int i = 0; i < f.d; ++i) f.a[i] = R.mul(f.a[i], lc_inv);
    f.a[f.d] = R.one();
    return f;
}

fp_poly fp_rem(const fp_ring &R, fp_poly a, const fp_poly &b) noexcept {
    a.norm();
    if (a.d < b.d || b.d < 0) return a;
    const uint64_t binv = (b.a[b.d] == R.one()) ? R.one() : R.inv(b.a[b.d]);
    while (a.d >= b.d) {
        const uint64_t q = (binv == R.one()) ? a.a[a.d] : R.mul(a.a[a.d], binv);
        const int shift = a.d - b.d;
        for (int i = 0; i < b.d; ++i) a.a[shift + i] = R.sub(a.a[shift + i], R.mul(q, b.a[i]));
        a.a[a.d] = 0;
        a.norm();
    }
    return a;
}

fp_poly fp_mul_mod(const fp_ring &R, const fp_poly &a, const fp_poly &b, const fp_poly &mod) noexcept {
    if (a.d < 0 || b.d < 0) return fp_poly{};
    uint64_t prod[2 * kMaxDegree + 1]{};
    for (int i = 0; i <= a.d; ++i) {
        if (!a.a[i]) continue;
        for (int j = 0; j <= b.d; ++j) prod[i + j] = R.add(prod[i + j], R.mul(a.a[i], b.a[j]));
    }
    int pd = a.d + b.d;
    while (pd >= 0 && prod[pd] == 0) --pd;
    const uint64_t minv = (mod.a[mod.d] == R.one()) ? R.one() : R.inv(mod.a[mod.d]);
    while (pd >= mod.d) {
        const uint64_t q = (minv == R.one()) ? prod[pd] : R.mul(prod[pd], minv);
        const int shift = pd - mod.d;
        for (int i = 0; i < mod.d; ++i) prod[shift + i] = R.sub(prod[shift + i], R.mul(q, mod.a[i]));
        prod[pd] = 0;
        while (pd >= 0 && prod[pd] == 0) --pd;
    }
    fp_poly res;
    res.d = pd;
    for (int i = 0; i <= pd; ++i) res.a[i] = prod[i];
    return res;
}

fp_poly fp_pow_mod(const fp_ring &R, fp_poly base, uint64_t exp, const fp_poly &mod) noexcept {
    fp_poly res;
    res.d = 0;
    res.a[0] = R.one();
    base = fp_rem(R, base, mod);
    while (exp > 0) {
        if (exp & 1) res = fp_mul_mod(R, res, base, mod);
        exp >>= 1;
        if (exp) base = fp_mul_mod(R, base, base, mod);
    }
    return res;
}

fp_poly fp_gcd(const fp_ring &R, fp_poly a, fp_poly b) noexcept {
    a.norm();
    b.norm();
    while (b.d >= 0) {
        fp_poly r = fp_rem(R, a, b);
        a = b;
        b = r;
    }
    return fp_make_monic(R, a);
}

void cz_split(const fp_ring &R, fp_poly g, uint64_t *out, uint32_t &cnt, uint64_t &rng) noexcept {
    g = fp_make_monic(R, g);
    if (g.d <= 0) return;
    if (g.d == 1) {
        const uint64_t c0 = R.from(g.a[0]);
        out[cnt++] = c0 ? R.p - c0 : 0;
        return;
    }
    if (g.d == 2) {
        const uint64_t b = R.from(g.a[1]);
        const uint64_t c = R.from(g.a[0]);
        const uint64_t disc = (uint64_t((nt::u128(b) * b) % R.p) + R.p - uint64_t((nt::u128(4) * c) % R.p)) % R.p;
        const uint64_t s = nt::sqrtmod(disc, R.p);
        if (s != UINT64_MAX) {
            const uint64_t inv2 = (R.p + 1) >> 1;
            const uint64_t nb = b ? R.p - b : 0;
            const uint64_t r1 = uint64_t((nt::u128((nb + s) % R.p) * inv2) % R.p);
            const uint64_t r2 = uint64_t((nt::u128((nb + R.p - s) % R.p) * inv2) % R.p);
            out[cnt++] = r1;
            if (r2 != r1) out[cnt++] = r2;
        }
        return;
    }
    // Check root 0
    if (g.a[0] == 0) {
        out[cnt++] = 0;
        for (int i = 0; i < g.d; ++i) g.a[i] = g.a[i + 1];
        g.a[g.d] = 0;
        --g.d;
        cz_split(R, g, out, cnt, rng);
        return;
    }
    const uint64_t half_p = (R.p - 1) >> 1;
    for (;;) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const uint64_t shift = rng % R.p;
        fp_poly lin;
        lin.d = 1;
        lin.a[0] = R.to(shift);
        lin.a[1] = R.one();
        fp_poly h = fp_pow_mod(R, lin, half_p, g);
        h.a[0] = R.sub(h.a[0], R.one());
        h.norm();
        fp_poly d = fp_gcd(R, g, h);
        if (d.d > 0 && d.d < g.d) {
            // Divide g by d cleanly
            fp_poly q;
            q.d = g.d - d.d;
            fp_poly rem = g;
            while (rem.d >= d.d) {
                const uint64_t qv = rem.a[rem.d];
                const int sh = rem.d - d.d;
                q.a[sh] = qv;
                for (int i = 0; i <= d.d; ++i) rem.a[sh + i] = R.sub(rem.a[sh + i], R.mul(qv, d.a[i]));
                rem.norm();
            }
            cz_split(R, d, out, cnt, rng);
            cz_split(R, q, out, cnt, rng);
            return;
        }
    }
}

}  // namespace

uint32_t poly_roots_mod_u64(const uint64_t *c_mod_p, uint32_t deg, uint64_t p, uint64_t *roots_out) noexcept {
    if (p < 2 || deg > kMaxDegree) return 0;
    int d = int(deg);
    while (d >= 0 && (c_mod_p[d] % p) == 0) --d;
    if (d <= 0) return 0;

    if (p == 2) {
        uint32_t cnt = 0;
        if ((c_mod_p[0] & 1) == 0) roots_out[cnt++] = 0;
        uint64_t s = 0;
        for (int i = 0; i <= d; ++i) s ^= (c_mod_p[i] & 1);
        if (s == 0) roots_out[cnt++] = 1;
        return cnt;
    }

    if (p <= 41) {
        uint32_t cnt = 0;
        for (uint64_t x = 0; x < p; ++x) {
            uint64_t v = c_mod_p[d] % p;
            for (int i = d - 1; i >= 0; --i) v = (v * x + (c_mod_p[i] % p)) % p;
            if (v == 0) roots_out[cnt++] = x;
        }
        return cnt;
    }

    const fp_ring R(p);
    fp_poly f;
    f.d = d;
    for (int i = 0; i <= d; ++i) f.a[i] = R.to(c_mod_p[i] % p);
    f = fp_make_monic(R, f);

    if (f.d == 1) {
        const uint64_t c0 = R.from(f.a[0]);
        roots_out[0] = c0 ? p - c0 : 0;
        return 1;
    }
    if (f.d == 2) {
        uint32_t cnt = 0;
        uint64_t rng = 0x123456789abcdef1ull;
        cz_split(R, f, roots_out, cnt, rng);
        if (cnt == 2 && roots_out[0] > roots_out[1]) algo::swap(roots_out[0], roots_out[1]);
        return cnt;
    }

    fp_poly xpoly;
    xpoly.d = 1;
    xpoly.a[0] = 0;
    xpoly.a[1] = R.one();
    fp_poly xp = fp_pow_mod(R, xpoly, p, f);
    // xp - x
    if (xp.d < 1) {
        xp.a[1] = R.sub(0, R.one());
        xp.d = 1;
    } else {
        xp.a[1] = R.sub(xp.a[1], R.one());
        xp.norm();
    }
    fp_poly g = fp_gcd(R, f, xp);
    uint32_t cnt = 0;
    uint64_t rng = p ^ 0x9e3779b97f4a7c15ull;
    cz_split(R, g, roots_out, cnt, rng);
    algo::sort(roots_out, roots_out + cnt);
    return cnt;
}

bool poly_is_irreducible_mod_u64(const uint64_t *c_mod_p, uint32_t deg, uint64_t p) noexcept {
    if (deg == 0 || deg > kMaxDegree || p < 2) return false;
    if ((c_mod_p[deg] % p) == 0) return false;
    if (deg == 1) return true;

    const fp_ring R(p);
    fp_poly f;
    f.d = int(deg);
    for (uint32_t i = 0; i <= deg; ++i) f.a[i] = R.to(c_mod_p[i] % p);
    f = fp_make_monic(R, f);

    fp_poly xk;
    xk.d = 1;
    xk.a[0] = 0;
    xk.a[1] = R.one();

    const uint32_t half = deg / 2u;
    for (uint32_t k = 1; k <= half; ++k) {
        xk = fp_pow_mod(R, xk, p, f);
        fp_poly diff = xk;
        if (diff.d < 1) {
            diff.a[1] = R.sub(0, R.one());
            diff.d = 1;
        } else {
            diff.a[1] = R.sub(diff.a[1], R.one());
            diff.norm();
        }
        fp_poly g = fp_gcd(R, f, diff);
        if (g.d > 0) return false;
    }
    return true;
}

// ============================================================================
// 3. Finalize, verify, skewness, Murphy alpha & Murphy E
// ============================================================================

void poly_optimize_skew(const double *cd, uint32_t deg, double &out_skew, double &out_lognorm) noexcept {
    auto eval_log_i = [&](double u) noexcept -> double {
        const double s = std::exp(u);
        double spow[2 * kMaxDegree + 1];
        // Compute s^(k - d) for k = 0 .. 2*d
        const double inv_s = 1.0 / s;
        spow[deg] = 1.0;
        for (uint32_t k = 1; k <= deg; ++k) {
            spow[deg + k] = spow[deg + k - 1] * s;
            spow[deg - k] = spow[deg - k + 1] * inv_s;
        }
        double sum = 0.0;
        for (uint32_t i = 0; i <= deg; ++i) {
            for (uint32_t j = (i & 1u); j <= deg; j += 2u) {
                const double w = 1.0 / (double(i + j + 1u) * double(2u * deg - i - j + 1u));
                sum += cd[i] * cd[j] * spow[i + j] * w;
            }
        }
        return (sum > 0.0) ? (0.5 * std::log(sum)) : 1e30;
    };

    // Initial bracket from (|c0| / |cd|)^(1/deg)
    double u0 = 0.0;
    if (std::fabs(cd[0]) > 0.0 && std::fabs(cd[deg]) > 0.0) {
        u0 = std::log(std::fabs(cd[0]) / std::fabs(cd[deg])) / double(deg);
    }
    if (u0 < -15.0) u0 = -15.0;
    if (u0 > 40.0) u0 = 40.0;

    // Coarse search around u0 + golden-section refinement
    double best_u = u0;
    double best_v = eval_log_i(u0);
    for (int step = -16; step <= 16; ++step) {
        const double u = u0 + 0.5 * double(step);
        const double v = eval_log_i(u);
        if (v < best_v) {
            best_v = v;
            best_u = u;
        }
    }
    double lo = best_u - 1.0;
    double hi = best_u + 1.0;
    constexpr double kPhi = 0.6180339887498948482;
    double x1 = hi - kPhi * (hi - lo);
    double x2 = lo + kPhi * (hi - lo);
    double f1 = eval_log_i(x1);
    double f2 = eval_log_i(x2);
    for (int it = 0; it < 36; ++it) {
        if (f1 < f2) {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - kPhi * (hi - lo);
            f1 = eval_log_i(x1);
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + kPhi * (hi - lo);
            f2 = eval_log_i(x2);
        }
    }
    const double uopt = 0.5 * (lo + hi);
    out_skew = std::exp(uopt);
    out_lognorm = eval_log_i(uopt);
}

namespace {

// Small prime list up to 2000 (303 primes) built on demand in a tiny stack buffer.
uint32_t build_small_primes(uint32_t bound, uint32_t *out, uint32_t cap) noexcept {
    if (bound < 2 || cap == 0) return 0;
    uint32_t cnt = 0;
    out[cnt++] = 2u;
    for (uint32_t p = 3u; p <= bound && cnt < cap; p += 2u) {
        bool ok = true;
        for (uint32_t i = 1; i < cnt; ++i) {
            const uint32_t q = out[i];
            if (q * q > p) break;
            if (p % q == 0) {
                ok = false;
                break;
            }
        }
        if (ok) out[cnt++] = p;
    }
    return cnt;
}

// Exact Dickman rho(u) via precomputed 81-point log(rho(u)) table on [0, 20] (step 0.25)
// computed from the strictly positive integral recurrence u*rho(u) = int_{u-1}^u rho(t) dt,
// with De Bruijn asymptotic tail for u > 20. Zero underflow, ~3 ns per call!
double dickman_rho(double u) noexcept {
    if (u <= 1.0) return 1.0;
    if (u <= 2.0) return 1.0 - std::log(u);
    static constexpr double kLogDickman[81] = {
        0.0000000000,   0.0000000000,   0.0000000000,   0.0000000000,   0.0000000000,   -0.2524996964,
        -0.5199758734,  -0.8201077239,  -1.1813870619,  -1.5966580688,  -2.0370567461,  -2.5115645739,
        -3.0228379861,  -3.5592248086,  -4.1196310361,  -4.7058613614,  -5.3147457589,  -5.9429705450,
        -6.5911294694,  -7.2582375130,  -7.9422597697,  -8.6425804960,  -9.3588754046,  -10.0900370567,
        -10.8352339826, -11.5941411974, -12.3661560532, -13.1505977488, -13.9470618427, -14.7551678923,
        -15.5744200538, -16.4044198869, -17.2448575703, -18.0953778585, -18.9556347095, -19.8253491498,
        -20.7042484784, -21.5920493918, -22.4885016115, -23.3933780109, -24.3064483201, -25.2274937363,
        -26.1563164194, -27.0927243194, -28.0365294500, -28.9875571852, -29.9456423456, -30.9106234388,
        -31.8823464686, -32.8606662885, -33.8454425860, -34.8365397562, -35.8338288874, -36.8371863485,
        -37.8464923556, -38.8616319012, -39.8824948014, -40.9089745248, -41.9409681473, -42.9783767258,
        -44.0211047646, -45.0690597826, -46.1221524923, -47.1802966892, -48.2434088559, -49.3114080998,
        -50.3842161759, -51.4617572603, -52.5439577797, -53.6307464073, -54.7220539674, -55.8178132722,
        -56.9179590612, -58.0224279588, -59.1311583626, -60.2440903555, -61.3611656667, -62.4823276041,
        -63.6075209716, -64.7366920200, -65.8697884010,
    };
    if (u >= 20.0) {
        const double lu = std::log(u);
        return std::exp(-u * (lu + std::log(lu) - 1.0));
    }
    const double pos = u * 4.0;
    const int idx = int(pos);
    const double frac = pos - double(idx);
    const double ln_v = (1.0 - frac) * kLogDickman[idx] + frac * kLogDickman[idx + 1];
    return std::exp(ln_v);
}

// Average p-adic valuation of F(a, b) for ramified small prime p via Hensel lifting up to depth 3.
double ramified_avg_val(const gnfs_poly &P, uint32_t p) noexcept {
    // Evaluate over all (a, b) mod p^2 with gcd(a, b, p) == 1 (exact for p <= 29, fast sample for larger p)
    if (p > 31u) {
        // Fallback: count affine + projective roots
        uint64_t cm[kMaxDegree + 1];
        for (uint32_t i = 0; i <= P.deg; ++i) cm[i] = sbig_mod_u64(P.c[i], p);
        uint64_t roots[kMaxDegree];
        uint32_t nr = poly_roots_mod_u64(cm, P.deg, p, roots);
        if (cm[P.deg] == 0) ++nr;
        return double(nr) * double(p) / (double(p + 1u) * double(p - 1u));
    }
    // For p == 2, lift to depth 5 (mod 32) over P^1(Z/16Z) (24 pts) to accurately score deep 2-adic roots!
    if (p == 2u) {
        uint64_t cm5[kMaxDegree + 1];
        for (uint32_t i = 0; i <= P.deg; ++i) cm5[i] = sbig_mod_u64(P.c[i], 32u);
        auto eval32 = [&](uint64_t a, uint64_t b) noexcept -> uint64_t {
            uint64_t acc = cm5[P.deg];
            uint64_t bp = 1;
            for (uint32_t i = P.deg; i-- > 0;) {
                acc = (acc * a) & 31u;
                bp = (bp * b) & 31u;
                acc = (acc + cm5[i] * bp) & 31u;
            }
            return acc;
        };
        double tot = 0.0;
        for (uint64_t r = 0; r < 16u; ++r) {
            const uint64_t v = eval32(r, 1u);
            tot += (v == 0u) ? 6.0 : double(__builtin_ctzll(v));
        }
        for (uint64_t k = 0; k < 8u; ++k) {
            const uint64_t v = eval32(1u, k * 2u);
            tot += (v == 0u) ? 6.0 : double(__builtin_ctzll(v));
        }
        return tot / 24.0;
    }
    // Exact expected valuation over P^1(Z/p^{e-1} Z): use p^4=16 for p=2 (fast, 24 pts) and p^3 for p=3..31.
    const uint64_t p2 = uint64_t(p) * uint64_t(p);
    const uint64_t p_top = (p == 2u) ? (p2 * p2) : (p2 * uint64_t(p));
    const uint64_t p_prev = p_top / uint64_t(p);
    const uint64_t proj_cnt = p_prev / uint64_t(p);
    const uint32_t e_top = (p == 2u) ? 4u : 3u;
    uint64_t cm3[kMaxDegree + 1];
    for (uint32_t i = 0; i <= P.deg; ++i) cm3[i] = sbig_mod_u64(P.c[i], p_top);

    auto eval_mod = [&](uint64_t a, uint64_t b, uint64_t mod) noexcept -> uint64_t {
        uint64_t acc = cm3[P.deg] % mod;
        uint64_t bp = 1;
        for (uint32_t i = P.deg; i-- > 0;) {
            acc = (acc * a) % mod;
            bp = (bp * b) % mod;
            acc = (acc + (cm3[i] % mod) * bp) % mod;
        }
        return acc;
    };

    auto val_of = [&](uint64_t v) noexcept -> double {
        if (v == 0u) return double(e_top) + 1.0 / double(p - 1u);
        uint32_t c = 0u;
        while ((v % p) == 0u) {
            v /= p;
            ++c;
        }
        return double(c);
    };

    double total_val = 0.0;
    const uint64_t n_pts = p_prev + proj_cnt;
    for (uint64_t r = 0; r < p_prev; ++r) total_val += val_of(eval_mod(r, 1, p_top));
    for (uint64_t k = 0; k < proj_cnt; ++k) total_val += val_of(eval_mod(1, k * p, p_top));
    return total_val / double(n_pts);
}

}  // namespace

double poly_murphy_alpha(const gnfs_poly &P, uint32_t bound) noexcept {
    uint32_t primes[512];
    const uint32_t np = build_small_primes(bound <= 3500u ? bound : 3500u, primes, 512u);
    double alpha = 0.0;
    uint64_t cm[kMaxDegree + 1];
    uint64_t roots[kMaxDegree];
    for (uint32_t idx = 0; idx < np; ++idx) {
        const uint32_t p = primes[idx];
        for (uint32_t i = 0; i <= P.deg; ++i) cm[i] = sbig_mod_u64(P.c[i], p);
        const uint32_t nr = poly_roots_mod_u64(cm, P.deg, p, roots);
        // Check if any root is ramified (f'(r) == 0 mod p) or projective ramified (p | c_d && p | c_{d-1})
        bool ramified = (cm[P.deg] == 0 && cm[P.deg - 1] == 0);
        if (!ramified && p <= 31u) {
            for (uint32_t j = 0; j < nr; ++j) {
                const uint64_t r = roots[j];
                uint64_t deriv = 0;
                for (uint32_t i = P.deg; i >= 1u; --i) {
                    deriv = (deriv * r + (uint64_t(i) * cm[i]) % p) % p;
                }
                if (deriv == 0) {
                    ramified = true;
                    break;
                }
            }
        }
        double avg_v = 0.0;
        if (ramified && p <= 31u) {
            avg_v = ramified_avg_val(P, p);
        } else {
            const uint32_t tot_r = nr + (cm[P.deg] == 0 ? 1u : 0u);
            avg_v = double(tot_r) * double(p) / (double(p + 1u) * double(p - 1u));
        }
        const double random_v = 1.0 / double(p - 1u);
        alpha += (random_v - avg_v) * std::log(double(p));
    }
    return alpha;
}

double poly_murphy_e(const gnfs_poly &P, double B0, double B1, double area) noexcept {
    const double lnB0 = std::log(B0 > 10.0 ? B0 : 10.0);
    const double lnB1 = std::log(B1 > 10.0 ? B1 : 10.0);
    // Auto-scale sieve area to match actual special-q lattice area (~q * W * J ~ 8 * B1^2, clamped to [1e7, 1e16])
    double eff_area = area;
    if (eff_area <= 0.0) {
        eff_area = B1 * B1 * 8.0;
        if (eff_area < 1.0e7) eff_area = 1.0e7;
        if (eff_area > 1.0e16) eff_area = 1.0e16;
    }
    // Cap effective skewness in Murphy-E to achievable special-q lattice aspect ratio (<= 4 * B1, scale_y >= 50)
    const double max_s_y = (eff_area / 2500.0 > 100.0) ? (eff_area / 2500.0) : 100.0;
    const double max_s_q = (B1 * 4.0 > 1000.0) ? (B1 * 4.0) : 1000.0;
    const double max_s = max_s_y < max_s_q ? max_s_y : max_s_q;
    const double eff_skew = (P.skew > 1e-12) ? ((P.skew < max_s) ? P.skew : max_s) : 1.0;
    const double sq_s = std::sqrt(eff_skew);
    const double sq_area = std::sqrt(eff_area);
    const double scale_x = sq_area * sq_s;
    const double scale_y = sq_area / sq_s;
    constexpr int K = 100;
    constexpr double kPi = 3.14159265358979323846;
    double sum = 0.0;
    for (int k = 0; k < K; ++k) {
        const double th = kPi * (double(k) + 0.5) / double(K);
        const double x = scale_x * std::cos(th);
        const double y = scale_y * std::sin(th);
        // Evaluate homogeneous F(x, y) and G(x, y)
        double fv = P.cd[P.deg];
        double yp = 1.0;
        for (uint32_t i = P.deg; i-- > 0;) {
            fv = fv * x + P.cd[i] * (yp *= y);
        }
        const double gv = P.g1_d * x - P.g0_d * y;
        const double af = std::fabs(fv);
        const double ag = std::fabs(gv);
        if (af <= 1.0 || ag <= 1.0) continue;
        const double u1 = (std::log(af) + P.alpha) / lnB1;
        const double u0 = std::log(ag) / lnB0;
        sum += dickman_rho(u1) * dickman_rho(u0);
    }
    return sum / double(K);
}

bool gnfs_poly_finalize(gnfs_poly &P, const core::limb *N, size_t nm, const exec &e, core::limb *lucky_factor,
                        size_t *lucky_limbs) noexcept {
    P.nm = uint8_t(nm);
    for (uint32_t i = 0; i <= P.deg; ++i) {
        P.c[i].normalize();
        P.cd[i] = P.c[i].to_double();
    }
    P.g1.normalize();
    P.g0.normalize();
    P.g1_d = P.g1.to_double();
    P.g0_d = P.g0.to_double();

    // Compute m = g0 * g1^-1 mod N
    core::limb g0_mod[16]{}, g1_mod[16]{}, g1_inv[16]{};
    sbig_mod_n(g0_mod, P.g0, N, nm);
    sbig_mod_n(g1_mod, P.g1, N, nm);
    size_t g1_n = nm;
    while (g1_n > 0 && g1_mod[g1_n - 1] == 0) --g1_n;
    if (g1_n == 0) return false;

    size_t inv_n = 0;
    bool invertible = false;
    if (!plan::invmod_one(e, g1_inv, inv_n, invertible, g1_mod, g1_n, N, nm).ok()) return false;
    if (!invertible) {
        if (lucky_factor && lucky_limbs) {
            size_t gn = 0;
            if (plan::gcd_one(e, lucky_factor, gn, g1_mod, g1_n, N, nm).ok() && gn > 0) *lucky_limbs = gn;
        }
        return false;
    }

    // Check gcd(c_d, N) == 1
    core::limb cd_mod[16]{};
    sbig_mod_n(cd_mod, P.c[P.deg], N, nm);
    size_t cd_n = nm;
    while (cd_n > 0 && cd_mod[cd_n - 1] == 0) --cd_n;
    if (cd_n == 0) return false;
    {
        core::limb gtmp[16]{};
        size_t gn = 0;
        if (!plan::gcd_one(e, gtmp, gn, cd_mod, cd_n, N, nm).ok()) return false;
        if (!(gn == 1 && gtmp[0] == 1)) {
            if (lucky_factor && lucky_limbs) {
                std::memcpy(lucky_factor, gtmp, gn * sizeof(core::limb));
                *lucky_limbs = gn;
            }
            return false;
        }
    }

    // m = g0_mod * g1_inv mod N
    sbig sb_g0, sb_g1inv, sb_prod;
    sb_g0.set_limbs(g0_mod, nm, false);
    sb_g1inv.set_limbs(g1_inv, inv_n, false);
    sbig_mul(sb_prod, sb_g0, sb_g1inv);
    sbig_mod_n(P.m, sb_prod, N, nm);

    // mhat = c_d * m mod N
    sbig sb_m, sb_cd;
    sb_m.set_limbs(P.m, nm, false);
    sb_cd.set_limbs(cd_mod, cd_n, false);
    sbig_mul(sb_prod, sb_cd, sb_m);
    sbig_mod_n(P.mhat, sb_prod, N, nm);

    // Build monic lift fhat(x) = c_d^(d-1) * f(x / c_d):
    //   fhat[d] = 1, fhat[d-1] = c[d-1], fhat[d-2] = c_d * c[d-2], ..., fhat[0] = c_d^(d-1) * c[0]
    P.fhat[P.deg].set_u64(1);
    sbig cd_pow;
    cd_pow.set_u64(1);
    for (uint32_t k = 1; k <= P.deg; ++k) {
        if (k >= 2) sbig_mul(cd_pow, cd_pow, P.c[P.deg]);
        sbig_mul(P.fhat[P.deg - k], P.c[P.deg - k], cd_pow);
    }

    poly_optimize_skew(P.cd, P.deg, P.skew, P.lognorm);
    return true;
}

bool gnfs_poly_verify(const gnfs_poly &P, const core::limb *N, size_t nm, const exec &e) noexcept {
    (void)e;
    if (P.deg < 2 || P.deg > kMaxDegree || P.c[P.deg].is_zero() || P.c[P.deg].neg || P.g1.is_zero() || P.g1.neg)
        return false;
    // Check f(m) == 0 (mod N) using exact Horner mod N
    sbig sb_n, sb_m, acc, cm, tmp;
    sb_n.set_limbs(N, nm, false);
    sb_m.set_limbs(P.m, nm, false);
    core::limb cm_w[16]{};
    sbig_mod_n(cm_w, P.c[P.deg], N, nm);
    acc.set_limbs(cm_w, nm, false);
    for (uint32_t i = P.deg; i-- > 0;) {
        sbig_mul(tmp, acc, sb_m);
        sbig_mod_n(cm_w, P.c[i], N, nm);
        cm.set_limbs(cm_w, nm, false);
        sbig_add(tmp, tmp, cm);
        sbig_mod_n(cm_w, tmp, N, nm);
        acc.set_limbs(cm_w, nm, false);
    }
    if (!acc.is_zero()) return false;

    // Also verify fhat(mhat) == 0 (mod N)
    sbig sb_mhat;
    sb_mhat.set_limbs(P.mhat, nm, false);
    acc.set_u64(1);
    for (uint32_t i = P.deg; i-- > 0;) {
        sbig_mul(tmp, acc, sb_mhat);
        sbig_mod_n(cm_w, P.fhat[i], N, nm);
        cm.set_limbs(cm_w, nm, false);
        sbig_add(tmp, tmp, cm);
        sbig_mod_n(cm_w, tmp, N, nm);
        acc.set_limbs(cm_w, nm, false);
    }
    return acc.is_zero();
}

// ============================================================================
// 4. Translation, rotation size-optimization & 2D root-sieve (`ropt`)
// ============================================================================

namespace {

// Translate f(x) -> f(x + t), g(x) -> g(x + t) (so g0 <- g0 - g1 * t).
void poly_translate(gnfs_poly &P, int64_t t) noexcept {
    if (t == 0) return;
    // Exact synthetic Taylor shift: for k = 0..d-1, for i = d-1 down to k: c[i] += t * c[i+1]
    sbig prod;
    for (uint32_t k = 0; k < P.deg; ++k) {
        for (uint32_t i = P.deg; i-- > k;) {
            sbig_mul_i64(prod, P.c[i + 1], t);
            sbig_add(P.c[i], P.c[i], prod);
        }
    }
    sbig_mul_i64(prod, P.g1, t);
    sbig_sub(P.g0, P.g0, prod);
}

// Rotate f(x) -> f(x) + u * x^k * g(x), where g(x) = g1 * x - g0 (k <= deg - 2).
void poly_rotate_term(gnfs_poly &P, uint32_t k, int64_t u) noexcept {
    if (u == 0 || k + 1u > P.deg) return;
    sbig t1, t2;
    sbig_mul_i64(t1, P.g1, u);
    sbig_add(P.c[k + 1u], P.c[k + 1u], t1);
    sbig_mul_i64(t2, P.g0, u);
    sbig_sub(P.c[k], P.c[k], t2);
}

// Rotate by a multi-limb sbig u: f(x) -> f(x) + u * x^k * g(x).
void poly_rotate_term_sbig(gnfs_poly &P, uint32_t k, const sbig &u) noexcept {
    if (u.is_zero() || k + 1u > P.deg) return;
    sbig t1, t2;
    sbig_mul(t1, P.g1, u);
    sbig_add(P.c[k + 1u], P.c[k + 1u], t1);
    sbig_mul(t2, P.g0, u);
    sbig_sub(P.c[k], P.c[k], t2);
}

// Exact skewed L2 inner product <A, B>_s on [-1, 1]^2.
double skewed_dot(const double *a, const double *b, uint32_t deg, double s) noexcept {
    double spow[2 * kMaxDegree + 1];
    const double inv_s = 1.0 / s;
    spow[deg] = 1.0;
    for (uint32_t k = 1; k <= deg; ++k) {
        spow[deg + k] = spow[deg + k - 1] * s;
        spow[deg - k] = spow[deg - k + 1] * inv_s;
    }
    double sum = 0.0;
    for (uint32_t i = 0; i <= deg; ++i) {
        for (uint32_t j = (i & 1u); j <= deg; j += 2u) {
            const double w = 1.0 / (double(i + j + 1u) * double(2u * deg - i - j + 1u));
            sum += a[i] * b[j] * spow[i + j] * w;
        }
    }
    return sum;
}

// Convert double step to exact sbig (handles |v| up to ~1e50 cleanly for huge initial rotations).
void double_to_sbig(sbig &out, double v) noexcept {
    if (!std::isfinite(v) || std::fabs(v) < 0.5) {
        out.set_zero();
        return;
    }
    const bool neg = v < 0.0;
    double av = std::fabs(v);
    if (av < 9.0e18) {
        out.set_u64(uint64_t(av + 0.5));
        if (out.n) out.neg = neg;
        return;
    }
    // Extract mantissa * 2^exp
    int exp = 0;
    const double frac = std::frexp(av, &exp);
    const uint64_t mant = uint64_t(frac * 9007199254740992.0 + 0.5);  // 53-bit integer
    const int sh = exp - 53;
    out.set_u64(mant);
    if (sh > 0 && sh < int((kMaxCoeffLimbs - 2) * 64)) {
        const unsigned wsh = unsigned(sh) / 64u;
        const unsigned bsh = unsigned(sh) % 64u;
        core::limb tmp[kMaxCoeffLimbs]{};
        tmp[wsh] = mant << bsh;
        if (bsh && wsh + 1u < kMaxCoeffLimbs) tmp[wsh + 1u] = mant >> (64u - bsh);
        out.set_limbs(tmp, wsh + (bsh ? 2u : 1u), neg);
    } else {
        out.neg = neg;
    }
}

// Evaluate Taylor-shifted coefficients of f(x + t) in FP64 (zero-heap, ~15 ns).
void shift_cd_double(const double *cd, uint32_t deg, double t, double *out) noexcept {
    for (uint32_t i = 0u; i <= deg; ++i) out[i] = cd[i];
    if (t == 0.0) return;
    for (uint32_t k = 0u; k < deg; ++k) {
        for (uint32_t i = deg; i-- > k;) out[i] += t * out[i + 1u];
    }
}

// Solve small m x m (m <= 6) symmetric positive-definite linear system A * x = b
// with diagonal scaling + partial pivoting for rock-solid FP64 conditioning.
bool solve_spd_small(const double A_in[6][6], const double b_in[6], uint32_t m, double x_out[6]) noexcept {
    double D[6];
    for (uint32_t i = 0u; i < m; ++i) {
        if (!(A_in[i][i] > 0.0) || !std::isfinite(A_in[i][i])) return false;
        D[i] = 1.0 / std::sqrt(A_in[i][i]);
    }
    double M[6][7]{};
    for (uint32_t i = 0u; i < m; ++i) {
        for (uint32_t j = 0u; j < m; ++j) M[i][j] = A_in[i][j] * D[i] * D[j];
        M[i][i] += 1e-12;
        M[i][m] = b_in[i] * D[i];
    }
    for (uint32_t col = 0u; col < m; ++col) {
        uint32_t piv = col;
        double max_a = std::fabs(M[col][col]);
        for (uint32_t r = col + 1u; r < m; ++r) {
            const double v = std::fabs(M[r][col]);
            if (v > max_a) {
                max_a = v;
                piv = r;
            }
        }
        if (!(max_a > 1e-14)) return false;
        if (piv != col) {
            for (uint32_t c = col; c <= m; ++c) algo::swap(M[col][c], M[piv][c]);
        }
        const double inv_p = 1.0 / M[col][col];
        for (uint32_t r = col + 1u; r < m; ++r) {
            const double f = M[r][col] * inv_p;
            for (uint32_t c = col + 1u; c <= m; ++c) M[r][c] -= f * M[col][c];
        }
    }
    for (uint32_t i = m; i-- > 0u;) {
        double s = M[i][m];
        for (uint32_t c = i + 1u; c < m; ++c) s -= M[i][c] * x_out[c];
        x_out[i] = s / M[i][i];
        if (!std::isfinite(x_out[i])) return false;
    }
    for (uint32_t i = 0u; i < m; ++i) x_out[i] *= D[i];
    return true;
}

// Joint continuous (t, s) translation + simultaneous multi-degree rotation (up to x^{d-2} * g(x))
// size optimization (Kleinjung / Bai-Bouvier-Kruppa-Zimmermann style).
void poly_size_optimize(gnfs_poly &P) noexcept {
    auto refresh_d = [&]() noexcept {
        for (uint32_t i = 0u; i <= P.deg; ++i) {
            P.c[i].normalize();
            P.cd[i] = P.c[i].to_double();
        }
        P.g1.normalize();
        P.g0.normalize();
        P.g1_d = P.g1.to_double();
        P.g0_d = P.g0.to_double();
    };

    refresh_d();
    poly_optimize_skew(P.cd, P.deg, P.skew, P.lognorm);

    const uint32_t d = P.deg;
    const uint32_t max_rot_k = (d >= 3u) ? (d - 2u) : 0u;  // up to x^(d-2)*g(x), matching CADO size_optimization.c!

    for (int outer = 0; outer < 8; ++outer) {
        bool changed = false;

        // 1. Joint (t, s) translation minimization of L2_skew_lognorm(f(x + t)):
        //    Includes quadratic c_{d-2}(t) == 0 seeds so Kleinjung polys (c_{d-1} ~ 0, c_{d-2} < 0)
        //    translate directly into the global L2-norm valley!
        if (std::fabs(P.cd[d]) > 0.0 && P.g1_d > 0.0 && P.g0_d > 0.0) {
            const double t_cap = algo::min<double>(4.0e18, 0.25 * (P.g0_d / P.g1_d));
            if (t_cap >= 1.0) {
                auto eval_t_ln = [&](double t) noexcept -> double {
                    if (std::fabs(t) > t_cap) return 1e30;
                    double cd_sh[kMaxDegree + 1];
                    shift_cd_double(P.cd, d, t, cd_sh);
                    double sk = 1.0, ln = 1e30;
                    poly_optimize_skew(cd_sh, d, sk, ln);
                    return ln;
                };

                double seeds[8];
                uint32_t ns = 0u;
                seeds[ns++] = 0.0;
                const double t_lin = -P.cd[d - 1u] / (double(d) * P.cd[d]);
                if (std::isfinite(t_lin) && std::fabs(t_lin) <= t_cap) seeds[ns++] = t_lin;
                const double qa = 0.5 * double(d) * double(d - 1u) * P.cd[d];
                const double qb = double(d - 1u) * P.cd[d - 1u];
                const double qc = P.cd[d - 2u];
                const double disc = qb * qb - 4.0 * qa * qc;
                double span = algo::max<double>(16.0, 0.5 * P.skew);
                if (disc > 0.0 && qa > 0.0) {
                    const double sdisc = std::sqrt(disc);
                    const double r1 = (-qb - sdisc) / (2.0 * qa);
                    const double r2 = (-qb + sdisc) / (2.0 * qa);
                    if (std::fabs(r1) <= t_cap) seeds[ns++] = r1;
                    if (std::fabs(r2) <= t_cap) seeds[ns++] = r2;
                    if (std::fabs(0.5 * (t_lin + r1)) <= t_cap) seeds[ns++] = 0.5 * (t_lin + r1);
                    if (std::fabs(0.5 * (t_lin + r2)) <= t_cap) seeds[ns++] = 0.5 * (t_lin + r2);
                    span = algo::max<double>(span, 0.5 * std::fabs(r2 - r1));
                }
                if (span > t_cap) span = t_cap;

                double best_t = 0.0;
                double best_v = P.lognorm;
                for (uint32_t i = 0u; i < ns; ++i) {
                    const double v = eval_t_ln(seeds[i]);
                    if (v < best_v) {
                        best_v = v;
                        best_t = seeds[i];
                    }
                }

                // Golden-section refinement around best_t
                double lo = best_t - span;
                double hi = best_t + span;
                if (lo < -t_cap) lo = -t_cap;
                if (hi > t_cap) hi = t_cap;
                constexpr double kPhi = 0.6180339887498948482;
                double x1 = hi - kPhi * (hi - lo);
                double x2 = lo + kPhi * (hi - lo);
                double f1 = eval_t_ln(x1);
                double f2 = eval_t_ln(x2);
                for (int it = 0; it < 28; ++it) {
                    if (f1 < f2) {
                        hi = x2;
                        x2 = x1;
                        f2 = f1;
                        x1 = hi - kPhi * (hi - lo);
                        f1 = eval_t_ln(x1);
                    } else {
                        lo = x1;
                        x1 = x2;
                        f1 = f2;
                        x2 = lo + kPhi * (hi - lo);
                        f2 = eval_t_ln(x2);
                    }
                }
                const double t_opt = (f1 < f2) ? x1 : x2;
                const int64_t t_int = int64_t(std::llround(t_opt));
                if (t_int != 0) {
                    gnfs_poly cand = P;
                    poly_translate(cand, t_int);
                    if (!cand.g0.is_zero() && !cand.g0.neg) {
                        double cd_tmp[kMaxDegree + 1];
                        for (uint32_t i = 0u; i <= d; ++i) cd_tmp[i] = cand.c[i].to_double();
                        double sk = 1.0, ln = 1e30;
                        poly_optimize_skew(cd_tmp, d, sk, ln);
                        if (ln < P.lognorm - 1e-6 && sk <= 1.0e9) {
                            P = cand;
                            refresh_d();
                            P.skew = sk;
                            P.lognorm = ln;
                            changed = true;
                        }
                    }
                }
            }
        }

        // 2. Simultaneous multi-degree rotation along b_k(x) = x^k * g(x) for k = 0 .. d - 2
        //    (solves exact (d-1) x (d-1) skewed-L2 Gram system — eliminates coordinate-descent zig-zagging!).
        const uint32_t m_rot = max_rot_k + 1u;
        if (m_rot >= 2u && m_rot <= 5u) {
            double basis[5][kMaxDegree + 1]{};
            for (uint32_t k = 0u; k < m_rot; ++k) {
                basis[k][k + 1u] = P.g1_d;
                basis[k][k] = -P.g0_d;
            }
            double G[6][6]{};
            double rhs[6]{};
            for (uint32_t i = 0u; i < m_rot; ++i) {
                rhs[i] = -skewed_dot(P.cd, basis[i], d, P.skew);
                for (uint32_t j = i; j < m_rot; ++j) {
                    const double gij = skewed_dot(basis[i], basis[j], d, P.skew);
                    G[i][j] = gij;
                    G[j][i] = gij;
                }
            }
            double u_sol[6]{};
            if (solve_spd_small(G, rhs, m_rot, u_sol)) {
                gnfs_poly cand = P;
                bool any_u = false;
                for (uint32_t k = 0u; k < m_rot; ++k) {
                    if (std::fabs(u_sol[k]) < 0.5) continue;
                    sbig us;
                    double_to_sbig(us, u_sol[k]);
                    if (!us.is_zero()) {
                        poly_rotate_term_sbig(cand, k, us);
                        any_u = true;
                    }
                }
                if (any_u) {
                    double cd_tmp[kMaxDegree + 1];
                    for (uint32_t i = 0u; i <= d; ++i) cd_tmp[i] = cand.c[i].to_double();
                    double sk = 1.0, ln = 1e30;
                    poly_optimize_skew(cd_tmp, d, sk, ln);
                    if (ln < P.lognorm - 1e-6 && sk <= algo::max<double>(P.skew * 16.0, 1.0e7)) {
                        P = cand;
                        refresh_d();
                        P.skew = sk;
                        P.lognorm = ln;
                        changed = true;
                    }
                }
            }
        }

        // 3. Single-axis fallback sweep k = d - 2 down to 0 (catches discrete rounding improvements).
        for (uint32_t k = max_rot_k + 1u; k-- > 0u;) {
            double bk[kMaxDegree + 1]{};
            bk[k + 1u] = P.g1_d;
            bk[k] = -P.g0_d;
            const double denom = skewed_dot(bk, bk, d, P.skew);
            if (denom <= 0.0) continue;
            const double num = skewed_dot(P.cd, bk, d, P.skew);
            const double u_opt = -num / denom;
            if (std::fabs(u_opt) < 0.6) continue;
            sbig us;
            double_to_sbig(us, u_opt);
            if (us.is_zero()) continue;
            gnfs_poly cand = P;
            poly_rotate_term_sbig(cand, k, us);
            double cd_tmp[kMaxDegree + 1];
            for (uint32_t i = 0u; i <= d; ++i) cd_tmp[i] = cand.c[i].to_double();
            double sk = 1.0, ln = 1e30;
            poly_optimize_skew(cd_tmp, d, sk, ln);
            if (ln < P.lognorm - 1e-6 && sk <= algo::max<double>(P.skew * 16.0, 1.0e7)) {
                P = cand;
                refresh_d();
                P.skew = sk;
                P.lognorm = ln;
                changed = true;
            }
        }

        if (!changed) break;
    }
}

// Build exact Base-(m, q) polynomial pair with F(m, q) == N and leading coeff a_d.
// Requires q | (N - a_d * m^d) and gcd(m, q) == 1.
bool build_mixed_base_poly(gnfs_poly &P, const sbig &N, uint32_t deg, uint64_t ad, const sbig &m,
                           uint64_t q) noexcept {
    P = {};
    P.deg = deg;
    P.c[deg].set_u64(ad);
    P.g1.set_u64(q);
    P.g0 = m;

    // Precompute powers m^0 .. m^deg
    sbig mp[kMaxDegree + 1];
    mp[0].set_u64(1);
    for (uint32_t i = 1; i <= deg; ++i) sbig_mul(mp[i], mp[i - 1], m);

    // T = N - ad * m^deg
    sbig T, term, q_sb;
    sbig_mul_u64(term, mp[deg], ad);
    sbig_sub(T, N, term);
    q_sb.set_u64(q);

    if (q == 1) {
        // Pure centered Base-m expansion!
        for (uint32_t i = deg; i-- > 1u;) {
            sbig quot, rem;
            sbig_divmod_abs(quot, rem, T, mp[i]);
            // Round to nearest integer
            sbig two_rem;
            sbig_add(two_rem, rem, rem);
            if (sbig_cmp_abs(two_rem, mp[i]) > 0) {
                sbig one;
                one.set_u64(1);
                sbig_add(quot, quot, one);
            }
            if (T.neg && !quot.is_zero()) quot.neg = true;
            P.c[i] = quot;
            sbig_mul(term, quot, mp[i]);
            sbig_sub(T, T, term);
        }
        P.c[0] = T;
        return true;
    }

    // General q > 1: check q | T and step down maintaining T = sum_{i=0}^k c_i m^i q^(k-i)
    if (sbig_mod_u64(T, q) != 0) return false;
    {
        sbig quot, rem;
        sbig_divmod_abs(quot, rem, T, q_sb);
        if (T.neg && !quot.is_zero()) quot.neg = true;
        T = quot;
    }
    const uint64_t m_mod_q = sbig_mod_u64(m, q);
    const uint64_t m_inv_q = nt::invmod_u64(m_mod_q, q);
    if (m_inv_q == 0) return false;

    uint64_t minv_pow[kMaxDegree + 1];
    minv_pow[0] = 1;
    for (uint32_t i = 1; i <= deg; ++i) minv_pow[i] = uint64_t((nt::u128(minv_pow[i - 1]) * m_inv_q) % q);

    for (uint32_t i = deg; i-- > 1u;) {
        // Target residue: c_i == T * (m^i)^-1 (mod q)
        const uint64_t t_mod = sbig_mod_u64(T, q);
        const uint64_t res = uint64_t((nt::u128(t_mod) * minv_pow[i]) % q);
        // Find integer c_i == res (mod q) nearest to T / m^i:
        //   c_i = res + q * round((T / m^i - res) / q) = res + q * round((T - res * m^i) / (q * m^i))
        sbig res_mi, num, q_mi, quot, rem;
        sbig_mul_u64(res_mi, mp[i], res);
        sbig_sub(num, T, res_mi);
        sbig_mul_u64(q_mi, mp[i], q);
        sbig_divmod_abs(quot, rem, num, q_mi);
        sbig two_rem;
        sbig_add(two_rem, rem, rem);
        if (sbig_cmp_abs(two_rem, q_mi) > 0) {
            sbig one;
            one.set_u64(1);
            sbig_add(quot, quot, one);
        }
        if (num.neg && !quot.is_zero()) quot.neg = true;
        sbig ci, q_quot, res_sb;
        sbig_mul_u64(q_quot, quot, q);
        res_sb.set_u64(res);
        sbig_add(ci, res_sb, q_quot);
        P.c[i] = ci;

        // T <- (T - c_i * m^i) / q (exact!)
        sbig_mul(term, ci, mp[i]);
        sbig_sub(T, T, term);
        if (sbig_mod_u64(T, q) != 0) return false;
        sbig_divmod_abs(quot, rem, T, q_sb);
        if (T.neg && !quot.is_zero()) quot.neg = true;
        T = quot;
    }
    P.c[0] = T;
    return true;
}

// Build exact Kleinjung (2008) polynomial pair given pre-solved (ad, adm1, m, l) satisfying
// l^2 | (N - ad*m^d - adm1*m^(d-1)*l) and gcd(m, l) == 1. Exact Base-(m, l) centered expansion.
bool build_kleinjung_poly(gnfs_poly &P, const sbig &N, uint32_t deg, uint64_t ad, int64_t adm1, const sbig &m,
                          uint64_t l) noexcept {
    if (l == 0u || m.is_zero() || m.neg) return false;
    P = {};
    P.deg = deg;
    P.c[deg].set_u64(ad);
    P.c[deg - 1u].set_i64(adm1);
    P.g1.set_u64(l);
    P.g0 = m;

    sbig mp[kMaxDegree + 1];
    mp[0].set_u64(1);
    for (uint32_t i = 1u; i <= deg; ++i) sbig_mul(mp[i], mp[i - 1u], m);

    sbig T, term, l_sb, quot, rem;
    l_sb.set_u64(l);
    sbig_mul_u64(term, mp[deg], ad);
    sbig_sub(T, N, term);
    if (sbig_mod_u64(T, l) != 0u) return false;
    sbig_divmod_abs(quot, rem, T, l_sb);
    if (!rem.is_zero()) return false;
    if (T.neg && !quot.is_zero()) quot.neg = true;
    T = quot;

    sbig_mul_i64(term, mp[deg - 1u], adm1);
    sbig_sub(T, T, term);

    const uint64_t m_mod_l = sbig_mod_u64(m, l);
    const uint64_t m_inv_l = nt::invmod_u64(m_mod_l, l);
    if (m_inv_l == 0u) return false;

    uint64_t minv_pow[kMaxDegree + 1];
    minv_pow[0] = 1u;
    for (uint32_t i = 1u; i <= deg; ++i) minv_pow[i] = uint64_t((nt::u128(minv_pow[i - 1u]) * m_inv_l) % l);

    for (uint32_t j = deg - 2u; j >= 1u; --j) {
        if (sbig_mod_u64(T, l) != 0u) return false;
        sbig_divmod_abs(quot, rem, T, l_sb);
        if (!rem.is_zero()) return false;
        if (T.neg && !quot.is_zero()) quot.neg = true;
        T = quot;

        // Centered residue a_j == T * m^{-j} (mod l) nearest to T / m^j:
        sbig qj, rj;
        sbig_divmod_abs(qj, rj, T, mp[j]);
        if (T.neg && !qj.is_zero()) qj.neg = true;
        const uint64_t t_mod = sbig_mod_u64(T, l);
        const uint64_t target = uint64_t((nt::u128(t_mod) * minv_pow[j]) % l);
        const uint64_t q_mod = sbig_mod_u64(qj, l);
        const uint64_t ku = (target + l - q_mod) % l;
        sbig aj, ks;
        if (ku <= (l >> 1)) {
            ks.set_u64(ku);
            sbig_add(aj, qj, ks);
        } else {
            ks.set_u64(l - ku);
            sbig_sub(aj, qj, ks);
        }
        P.c[j] = aj;
        sbig_mul(term, aj, mp[j]);
        sbig_sub(T, T, term);
    }

    if (sbig_mod_u64(T, l) != 0u) return false;
    sbig_divmod_abs(quot, rem, T, l_sb);
    if (!rem.is_zero()) return false;
    if (T.neg && !quot.is_zero()) quot.neg = true;
    P.c[0] = quot;
    return true;
}

uint32_t build_odd_primes_range(uint32_t lo, uint32_t hi, uint32_t *out, uint32_t cap) noexcept {
    if (lo > hi || cap == 0u) return 0u;
    uint32_t p = (lo < 3u) ? 3u : (lo | 1u);
    uint32_t cnt = 0u;
    for (; p <= hi && cnt < cap; p += 2u) {
        if (nt::is_prime(p)) out[cnt++] = p;
    }
    return cnt;
}

uint32_t build_congruent_primes(uint32_t lo, uint32_t hi, uint32_t deg, uint32_t *out, uint32_t cap) noexcept {
    if (lo > hi || cap == 0u || deg < 2u) return 0u;
    const uint32_t step = (deg & 1u) ? (2u * deg) : deg;
    uint32_t p = lo;
    if (p < step + 1u) p = step + 1u;
    const uint32_t rem = (p - 1u) % step;
    if (rem != 0u) p += step - rem;
    uint32_t cnt = 0u;
    for (; p <= hi && cnt < cap; p += step) {
        if (nt::is_prime(p)) out[cnt++] = p;
    }
    return cnt;
}

uint64_t primitive_dth_root_mod_p(uint32_t p, uint32_t deg) noexcept {
    if ((p - 1u) % deg != 0u) return 1u;
    for (uint64_t g = 2u; g < p; ++g) {
        const uint64_t z = nt::powmod(g, (p - 1u) / deg, p);
        if (z == 1u) continue;
        bool prim = true;
        for (uint32_t k = 1u; k < deg; ++k) {
            if (nt::powmod(z, k, p) == 1u) {
                prim = false;
                break;
            }
        }
        if (prim) return z;
    }
    return 1u;
}

// Find all roots of x^deg == a (mod p) for odd prime p (deg in {3, 4, 5, 6}, 0 < a < p).
// Uses precomputed primitive d-th root `zeta` when p == 1 (mod deg). Returns count in [0, deg].
uint32_t dth_roots_mod_p(uint64_t a, uint32_t deg, uint32_t p, uint64_t zeta, uint64_t *roots_out) noexcept {
    if (a == 0u) return 0u;
    if ((p - 1u) % deg == 0u) {
        const uint64_t r0 = nt::rootmod(a, deg, p);
        if (r0 == UINT64_MAX) return 0u;
        uint64_t r = r0;
        for (uint32_t k = 0u; k < deg; ++k) {
            roots_out[k] = r;
            r = (r * zeta) % p;
        }
        return deg;
    }
    if (deg == 3u || deg == 5u) {
        // gcd(deg, p - 1) == 1 -> unique root a^(deg^-1 mod (p-1)) mod p
        const uint64_t e = nt::invmod_u64(deg, p - 1u);
        roots_out[0] = nt::powmod(a, e, p);
        return 1u;
    }
    if (deg == 4u) {
        // p == 3 (mod 4): gcd(4, p - 1) == 2 -> 2 roots iff a is QR mod p
        const uint64_t s = nt::sqrtmod(a, p);
        if (s == UINT64_MAX) return 0u;
        uint64_t r = nt::sqrtmod(s, p);
        if (r == UINT64_MAX) r = nt::sqrtmod(p - s, p);
        if (r == UINT64_MAX) return 0u;
        roots_out[0] = r;
        roots_out[1] = p - r;
        return 2u;
    }
    if (deg == 6u) {
        // p == 5 (mod 6): gcd(3, p - 1) == 1 -> y = a^(3^-1 mod (p-1)), then sqrtmod(y, p)
        const uint64_t e3 = nt::invmod_u64(3u, p - 1u);
        const uint64_t y = nt::powmod(a, e3, p);
        const uint64_t r = nt::sqrtmod(y, p);
        if (r == UINT64_MAX) return 0u;
        roots_out[0] = r;
        roots_out[1] = p - r;
        return 2u;
    }
    return 0u;
}

// Lift root x1 of x^deg == n_mod_p2 (mod p) to root r = (x2 - m0_mod_p2) mod p^2 of (m0 + r)^deg == n_mod_p2 (mod p^2).
inline uint64_t hensel_lift_shift_p2(uint64_t x1, uint32_t deg, uint32_t p, uint64_t p2, uint64_t n_mod_p2,
                                     uint64_t m0_mod_p2) noexcept {
    uint64_t xp_d1 = 1u;
    for (uint32_t j = 0u; j < deg - 1u; ++j) xp_d1 = uint64_t((nt::u128(xp_d1) * x1) % p2);
    const uint64_t xp_d = uint64_t((nt::u128(xp_d1) * x1) % p2);
    const uint64_t val = (xp_d + p2 - n_mod_p2) % p2;
    const uint64_t qv = val / p;
    const uint64_t deriv = uint64_t((uint64_t(deg) * (xp_d1 % p)) % p);
    const uint64_t dinv = nt::invmod(deriv, p);
    const uint64_t delta = (p - (qv * dinv) % p) % p;
    const uint64_t x2 = (x1 + delta * p) % p2;
    return (x2 + p2 - m0_mod_p2) % p2;
}

// Compute integer d-th root floor(A^(1/d)) via Newton iteration on sbig.
void sbig_iroot(sbig &out, const sbig &A, uint32_t deg) noexcept {
    if (A.is_zero() || A.neg) {
        out.set_zero();
        return;
    }
    const double ad = A.to_double();
    const double approx = std::pow(ad, 1.0 / double(deg));
    double_to_sbig(out, approx);
    if (out.is_zero()) out.set_u64(1);

    // Exact Newton: x_{k+1} = ((d - 1) * x_k + floor(A / x_k^(d - 1))) / d
    sbig dm1_sb, d_sb;
    dm1_sb.set_u64(deg - 1u);
    d_sb.set_u64(deg);
    for (int it = 0; it < 20; ++it) {
        sbig xp;
        xp.set_u64(1);
        for (uint32_t j = 0; j < deg - 1u; ++j) sbig_mul(xp, xp, out);
        sbig q, r, num, next;
        sbig_divmod_abs(q, r, A, xp);
        sbig_mul(num, out, dm1_sb);
        sbig_add(num, num, q);
        sbig_divmod_abs(next, r, num, d_sb);
        if (sbig_cmp_abs(next, out) == 0) break;
        out = next;
    }
    // Adjust +/- 1 so out^deg <= A < (out + 1)^deg
    sbig one;
    one.set_u64(1);
    for (int step = 0; step < 8; ++step) {
        sbig xp;
        xp.set_u64(1);
        for (uint32_t j = 0; j < deg; ++j) sbig_mul(xp, xp, out);
        if (sbig_cmp_abs(xp, A) <= 0) break;
        sbig_sub(out, out, one);
    }
    for (int step = 0; step < 8; ++step) {
        sbig nxt, xp;
        sbig_add(nxt, out, one);
        xp.set_u64(1);
        for (uint32_t j = 0; j < deg; ++j) sbig_mul(xp, xp, nxt);
        if (sbig_cmp_abs(xp, A) > 0) break;
        out = nxt;
    }
}

// Fast exact average p-adic valuation of (cm[0..deg] mod pk) over P^1(Z/(pk/p)Z) for prime power pk = p^e <= 49.
double eval_avg_val_mod_pk(const uint64_t *cm, uint32_t deg, uint32_t p, uint32_t pk, uint32_t e) noexcept {
    const uint32_t p_prev = pk / p;
    const uint32_t proj_cnt = p_prev / p;
    auto eval_m = [&](uint32_t a, uint32_t b) noexcept -> uint32_t {
        uint32_t acc = uint32_t(cm[deg]);
        uint32_t bp = 1u;
        for (uint32_t i = deg; i-- > 0;) {
            acc = (acc * a) % pk;
            bp = (bp * b) % pk;
            acc = (acc + uint32_t(cm[i]) * bp) % pk;
        }
        return acc;
    };
    auto val_of = [&](uint32_t v) noexcept -> double {
        if (v == 0u) return double(e) + 1.0 / double(p - 1u);
        uint32_t c = 0u;
        while ((v % p) == 0u) {
            v /= p;
            ++c;
        }
        return double(c);
    };
    if (e == 1u) {
        uint32_t nr = (cm[deg] % p == 0u) ? 1u : 0u;
        for (uint32_t r = 0u; r < p; ++r) {
            if (eval_m(r, 1u) == 0u) ++nr;
        }
        return double(nr) * double(p) / (double(p + 1u) * double(p - 1u));
    }
    double tot = 0.0;
    for (uint32_t r = 0u; r < p_prev; ++r) tot += val_of(eval_m(r, 1u));
    for (uint32_t k = 0u; k < proj_cnt; ++k) tot += val_of(eval_m(1u, k * p));
    return tot / double(p_prev + proj_cnt);
}

uint64_t poly_content_small(const gnfs_poly &P) noexcept;
void poly_ropt_sublattice(const gnfs_poly &base, int64_t Mu, int64_t Mv, int64_t U_sub, int64_t V_sub, double B0,
                          double B1, gnfs_poly &best_p, uint32_t &ropt_tested) noexcept;

// Stage 2B-CRT: True 2D (u, v) Lifted Prime-Power CRT Root Optimization (BKVZ 2012/2016 / CADO-NFS ropt).
// Level-by-level beam-lifts (u mod p^{e_u}, v mod p^{e_v}) over {2^6, 3^4, 5^2, 7^2, 11, 13, 17, 19},
// combines globally optimal 2D CRT seeds mod (Mu, Mv), and launches 2D sublattice sieving over [p_next, 251]!
void poly_ropt_crt_climb(const gnfs_poly &base, double max_v_d, double max_u_d, double B0, double B1,
                         gnfs_poly &best_p, uint32_t &ropt_tested) noexcept {
    if (max_v_d < 256.0) return;

    struct pp_spec {
        uint32_t p;
        uint32_t pk_v;
        uint32_t e_v;
        uint32_t pk_u;
        uint32_t e_u;
        uint32_t keep;
    };
    static constexpr struct {
        uint32_t p;
        uint32_t ev_max;
        uint32_t eu_max;
        uint32_t keep;
    } kPDefs[8] = {
        {2u, 6u, 4u, 2u}, {3u, 4u, 3u, 2u}, {5u, 2u, 2u, 2u}, {7u, 2u, 1u, 1u},
        {11u, 1u, 1u, 1u}, {13u, 1u, 1u, 1u}, {17u, 1u, 0u, 1u}, {19u, 1u, 0u, 1u},
    };

    pp_spec chain[8];
    uint32_t n_ch = 0u;
    int64_t Mv = 1;
    int64_t Mu = 1;
    const double mv_lim = (max_v_d >= 4096.0) ? (max_v_d / 16.0) : (max_v_d / 4.0);
    const double mu_lim = (base.deg >= 4u && max_u_d >= 4.0) ? (max_u_d / 2.0) : 0.0;

    for (const auto &pd : kPDefs) {
        uint32_t ev = 0u, pkv = 1u;
        while (ev < pd.ev_max && double(Mv) * double(pkv) * double(pd.p) <= mv_lim) {
            ++ev;
            pkv *= pd.p;
        }
        if (ev == 0u) continue;
        uint32_t eu = 0u, pku = 1u;
        const uint32_t eu_cap = (pd.eu_max < ev) ? pd.eu_max : ev;
        while (eu < eu_cap && double(Mu) * double(pku) * double(pd.p) <= mu_lim) {
            ++eu;
            pku *= pd.p;
        }
        chain[n_ch++] = {pd.p, pkv, ev, pku, eu, pd.keep};
        Mv *= int64_t(pkv);
        Mu *= int64_t(pku);
    }
    if (n_ch < 2u || Mv < 16) return;

    // Level-by-level lifted 2D beam search per prime p^e: kBeam=12 keeps ALL mod-2 (4) & mod-3 (9) branches!
    uint32_t best_u[8][2]{};
    uint32_t best_v[8][2]{};
    uint32_t best_cnt[8]{};
    constexpr uint32_t kBeam = 12u;

    for (uint32_t ci = 0u; ci < n_ch; ++ci) {
        const uint32_t p = chain[ci].p;
        const uint32_t ev = chain[ci].e_v;
        const uint32_t eu = chain[ci].e_u;
        const uint32_t keep = chain[ci].keep;

        uint32_t bu[kBeam] = {0u};
        uint32_t bv[kBeam] = {0u};
        uint32_t b_cnt = 1u;
        uint32_t pk_prev = 1u;

        for (uint32_t lvl = 1u; lvl <= ev; ++lvl) {
            const uint32_t pk = pk_prev * p;
            uint64_t cbase[kMaxDegree + 1];
            for (uint32_t i = 0u; i <= base.deg; ++i) cbase[i] = sbig_mod_u64(base.c[i], pk);
            const uint64_t g1m = sbig_mod_u64(base.g1, pk);
            const uint64_t g0m = sbig_mod_u64(base.g0, pk);

            const uint32_t u_lifts = (lvl <= eu) ? p : 1u;
            const uint32_t want = (lvl == ev) ? keep : kBeam;
            uint32_t nu[kBeam]{};
            uint32_t nv[kBeam]{};
            double nsc[kBeam];
            for (uint32_t k = 0u; k < kBeam; ++k) nsc[k] = -1e30;
            uint32_t n_kept = 0u;

            for (uint32_t bi = 0u; bi < b_cnt; ++bi) {
                for (uint32_t du = 0u; du < u_lifts; ++du) {
                    const uint32_t uc = (lvl <= eu) ? (bu[bi] + du * pk_prev) : bu[bi];
                    const uint64_t ug1 = (uint64_t(uc) * g1m) % pk;
                    const uint64_t ug0 = (uint64_t(uc) * g0m) % pk;
                    for (uint32_t dv = 0u; dv < p; ++dv) {
                        const uint32_t vc = bv[bi] + dv * pk_prev;
                        uint64_t cm[kMaxDegree + 1];
                        for (uint32_t i = 0u; i <= base.deg; ++i) cm[i] = cbase[i];
                        if (uc != 0u) {
                            cm[2] = (cm[2] + ug1) % pk;
                            cm[1] = (cm[1] + pk - ug0) % pk;
                        }
                        cm[1] = (cm[1] + (uint64_t(vc) * g1m) % pk) % pk;
                        cm[0] = (cm[0] + pk - (uint64_t(vc) * g0m) % pk) % pk;

                        bool all_div = true;
                        for (uint32_t i = 0u; i <= base.deg; ++i) {
                            if ((cm[i] % p) != 0u) {
                                all_div = false;
                                break;
                            }
                        }
                        if (all_div) continue;

                        const double val = eval_avg_val_mod_pk(cm, base.deg, p, pk, lvl);
                        if (n_kept < want || val > nsc[n_kept - 1u]) {
                            uint32_t ins = (n_kept < want) ? n_kept++ : (want - 1u);
                            nu[ins] = uc;
                            nv[ins] = vc;
                            nsc[ins] = val;
                            while (ins > 0u && nsc[ins] > nsc[ins - 1u]) {
                                algo::swap(nsc[ins], nsc[ins - 1u]);
                                algo::swap(nu[ins], nu[ins - 1u]);
                                algo::swap(nv[ins], nv[ins - 1u]);
                                --ins;
                            }
                        }
                    }
                }
            }
            if (n_kept == 0u) return;
            b_cnt = n_kept;
            for (uint32_t k = 0u; k < b_cnt; ++k) {
                bu[k] = nu[k];
                bv[k] = nv[k];
            }
            pk_prev = pk;
        }
        best_cnt[ci] = b_cnt;
        for (uint32_t k = 0u; k < b_cnt; ++k) {
            best_u[ci][k] = bu[k];
            best_v[ci][k] = bv[k];
        }
    }

    // Combine top 2D residues across primes via exact CRT -> up to 12 globally optimal (u0, v0) mod (Mu, Mv)!
    constexpr uint32_t kMaxSeeds = 12u;
    int64_t cur_u[kMaxSeeds] = {0};
    int64_t cur_v[kMaxSeeds] = {0};
    uint32_t n_cur = 1u;
    int64_t cur_mu = 1;
    int64_t cur_mv = 1;

    for (uint32_t ci = 0u; ci < n_ch; ++ci) {
        const uint64_t pkv = chain[ci].pk_v;
        const uint64_t inv_v = nt::invmod_u64(uint64_t(cur_mv) % pkv, pkv);
        if (inv_v == 0u) return;
        const uint64_t pku = chain[ci].pk_u;
        const uint64_t inv_u = (pku > 1u) ? nt::invmod_u64(uint64_t(cur_mu) % pku, pku) : 1u;
        if (pku > 1u && inv_u == 0u) return;

        int64_t nxt_u[kMaxSeeds]{};
        int64_t nxt_v[kMaxSeeds]{};
        uint32_t n_nxt = 0u;
        for (uint32_t i = 0u; i < n_cur; ++i) {
            for (uint32_t j = 0u; j < best_cnt[ci] && n_nxt < kMaxSeeds; ++j) {
                const uint64_t rv = best_v[ci][j];
                const uint64_t cmv = uint64_t(cur_v[i]) % pkv;
                const uint64_t kv = (((rv + pkv - cmv) % pkv) * inv_v) % pkv;
                nxt_v[n_nxt] = cur_v[i] + int64_t(kv) * cur_mv;
                if (pku > 1u) {
                    const uint64_t ru = best_u[ci][j];
                    const uint64_t cmu = uint64_t(cur_u[i]) % pku;
                    const uint64_t ku = (((ru + pku - cmu) % pku) * inv_u) % pku;
                    nxt_u[n_nxt] = cur_u[i] + int64_t(ku) * cur_mu;
                } else {
                    nxt_u[n_nxt] = cur_u[i];
                }
                ++n_nxt;
            }
        }
        cur_mv *= int64_t(pkv);
        if (pku > 1u) cur_mu *= int64_t(pku);
        n_cur = n_nxt;
        for (uint32_t i = 0u; i < n_cur; ++i) {
            cur_u[i] = nxt_u[i];
            cur_v[i] = nxt_v[i];
        }
    }

    const int64_t V_sub = algo::min<int64_t>(1024, int64_t(max_v_d / double(cur_mv)));
    const int64_t Mu_sub = (cur_mu > 1) ? cur_mu : ((max_u_d >= 60.0 * 4.0) ? 60 : 12);
    const int64_t U_sub = (base.deg >= 4u && max_u_d >= double(Mu_sub) * 2.0)
                              ? algo::min<int64_t>(8, int64_t(max_u_d / double(Mu_sub)))
                              : 0;

    for (uint32_t s = 0u; s < n_cur; ++s) {
        int64_t v0 = cur_v[s];
        if (v0 > cur_mv / 2) v0 -= cur_mv;
        int64_t u0 = cur_u[s];
        if (cur_mu > 1 && u0 > cur_mu / 2) u0 -= cur_mu;
        if (std::fabs(double(v0)) > max_v_d) continue;
        if (u0 != 0 && std::fabs(double(u0)) > max_u_d * 1.5) continue;

        gnfs_poly seed = base;
        if (u0 != 0) poly_rotate_term(seed, 1u, u0);
        poly_rotate_term(seed, 0u, v0);
        if (poly_content_small(seed) != 1u) continue;
        for (uint32_t j = 0u; j <= seed.deg; ++j) seed.cd[j] = seed.c[j].to_double();
        poly_optimize_skew(seed.cd, seed.deg, seed.skew, seed.lognorm);
        seed.alpha = poly_murphy_alpha(seed, 2000u);
        seed.murphy_e = poly_murphy_e(seed, B0, B1);
        ++ropt_tested;
        if (seed.murphy_e > best_p.murphy_e) best_p = seed;
        if (V_sub >= 4) {
            poly_ropt_sublattice(seed, Mu_sub, cur_mv, U_sub, V_sub, B0, B1, best_p, ropt_tested);
        }
    }
}

// Stage 2B helper: BKVZ CRT sublattice 2D root-sieve around `base` using step moduli `(Mu, Mv)`
// that preserve all roots modulo prime powers dividing Mv (e.g. 2^3*3^2*5 = 360 or 2^2*3^2*5*7 = 1260),
// harvesting additional alpha from medium primes p in [7, 199] coprime to Mv!
void poly_ropt_sublattice(const gnfs_poly &base, int64_t Mu, int64_t Mv, int64_t U_sub, int64_t V_sub, double B0,
                          double B1, gnfs_poly &best_p, uint32_t &ropt_tested) noexcept {
    if (V_sub < 4 || Mv <= 1) return;
    const double base_norm2 = skewed_dot(base.cd, base.cd, base.deg, base.skew);
    if (base_norm2 <= 0.0) return;

    uint32_t all_p[64];
    const uint32_t np_all = build_small_primes(251u, all_p, 64u);

    struct sub_p_info {
        uint8_t p;
        uint8_t n_valid;
        float gain;
        uint8_t v0[252];
        uint8_t du[252];
    };
    sub_p_info ptab[56];
    uint32_t n_ptab = 0;
    for (uint32_t idx = 0; idx < np_all && n_ptab < 56u; ++idx) {
        const uint32_t p = all_p[idx];
        if (p < 7u || (uint64_t(Mv) % p) == 0) continue;
        const uint64_t mv_inv = nt::invmod(uint64_t(Mv) % p, p);
        const uint64_t mu_mod = uint64_t(Mu) % p;
        sub_p_info &pi = ptab[n_ptab];
        pi.p = uint8_t(p);
        pi.gain = float(double(p) * std::log(double(p)) / (double(p + 1u) * double(p - 1u)));
        uint64_t fc[kMaxDegree + 1];
        for (uint32_t i = 0; i <= base.deg; ++i) fc[i] = sbig_mod_u64(base.c[i], p);
        const uint64_t g1m = sbig_mod_u64(base.g1, p);
        const uint64_t g0m = sbig_mod_u64(base.g0, p);
        uint8_t nv = 0;
        for (uint32_t r = 0; r < p; ++r) {
            const uint64_t gr = (g1m * r + p - g0m) % p;
            if (gr == 0) continue;
            uint64_t fr = fc[base.deg];
            for (uint32_t i = base.deg; i-- > 0;) fr = (fr * r + fc[i]) % p;
            const uint64_t gr_inv = nt::invmod(gr, p);
            const uint64_t v_raw = (p - (fr * gr_inv) % p) % p;
            const uint64_t v0 = (v_raw * mv_inv) % p;
            const uint64_t du_raw = (mu_mod * r) % p;
            const uint64_t du = du_raw ? (((p - du_raw) * mv_inv) % p) : 0u;
            pi.v0[nv] = uint8_t(v0);
            pi.du[nv] = uint8_t(du);
            ++nv;
        }
        pi.n_valid = nv;
        if (nv > 0) ++n_ptab;
    }

    const size_t vlen = size_t(2 * V_sub + 1);
    float scores[2049];
    if (vlen > 2049u) return;

    struct top_uv {
        int64_t u;
        int64_t v;
        float score;
    };
    constexpr uint32_t kKeep = 8u;
    top_uv best_uv[kKeep];
    uint32_t n_kept = 0;

    for (int64_t us = -U_sub; us <= U_sub; ++us) {
        std::memset(scores, 0, vlen * sizeof(float));
        for (uint32_t idx = 0; idx < n_ptab; ++idx) {
            const sub_p_info &pi = ptab[idx];
            const uint32_t p = pi.p;
            const uint32_t u_mod = uint32_t(nt::smod(us, p));
            const uint32_t v_lo_mod = uint32_t(nt::smod(-V_sub, p));
            const float gain = pi.gain;
            for (uint8_t j = 0; j < pi.n_valid; ++j) {
                const uint32_t target = (uint32_t(pi.v0[j]) + u_mod * uint32_t(pi.du[j])) % p;
                const uint32_t off = (target + p - v_lo_mod) % p;
                for (size_t pos = off; pos < vlen; pos += p) scores[pos] += gain;
            }
        }
        for (size_t pos = 0; pos < vlen; ++pos) {
            const float sc = scores[pos];
            if (n_kept == kKeep && sc <= best_uv[kKeep - 1].score) continue;
            const int64_t vs = int64_t(pos) - V_sub;
            if (us == 0 && vs == 0) continue;
            const int64_t u_tot = us * Mu;
            const int64_t v_tot = vs * Mv;
            double ctmp[kMaxDegree + 1];
            for (uint32_t i = 0; i <= base.deg; ++i) ctmp[i] = base.cd[i];
            ctmp[1] += double(v_tot) * base.g1_d;
            ctmp[0] -= double(v_tot) * base.g0_d;
            if (u_tot != 0) {
                ctmp[2] += double(u_tot) * base.g1_d;
                ctmp[1] -= double(u_tot) * base.g0_d;
            }
            const double norm2 = skewed_dot(ctmp, ctmp, base.deg, base.skew);
            if (!(norm2 > 0.0)) continue;
            const float comb = sc - float(0.5 * std::log(norm2 / base_norm2));
            if (n_kept < kKeep || comb > best_uv[kKeep - 1].score) {
                uint32_t ins = n_kept < kKeep ? n_kept++ : kKeep - 1u;
                best_uv[ins] = {u_tot, v_tot, comb};
                while (ins > 0 && best_uv[ins].score > best_uv[ins - 1].score) {
                    algo::swap(best_uv[ins], best_uv[ins - 1]);
                    --ins;
                }
            }
        }
    }

    for (uint32_t i = 0; i < n_kept; ++i) {
        gnfs_poly cand = base;
        poly_rotate_term(cand, 0u, best_uv[i].v);
        if (best_uv[i].u != 0) poly_rotate_term(cand, 1u, best_uv[i].u);
        for (uint32_t j = 0; j <= cand.deg; ++j) cand.cd[j] = cand.c[j].to_double();
        poly_optimize_skew(cand.cd, cand.deg, cand.skew, cand.lognorm);
        cand.alpha = poly_murphy_alpha(cand, 2000u);
        cand.murphy_e = poly_murphy_e(cand, B0, B1);
        ++ropt_tested;
        if (cand.murphy_e > best_p.murphy_e) best_p = cand;
    }
}

// Two-Stage BKVZ 2D Root-sieve (`ropt`):
//   Stage 2A: Direct 2D prime + prime-power sieve f(x) + (w*x^2 + u*x + v)*g(x) over p <= 131 & p^e <= 128
//   Stage 2B: CRT sublattice jump (preserving {2,3,5,7} deep roots, sieving p in [11, 199]) for effort >= 2
//   Stage 2C: Translation polish (alpha-invariant L2-norm cleanup)
void poly_ropt_sieve(gnfs_poly &P, uint32_t effort, double B0, double B1, uint32_t &ropt_tested) noexcept {
    if (effort == 0) return;
    double b0[kMaxDegree + 1]{}, b1[kMaxDegree + 1]{}, b2[kMaxDegree + 1]{};
    b0[1] = P.g1_d;
    b0[0] = -P.g0_d;
    b1[2] = P.g1_d;
    b1[1] = -P.g0_d;
    b2[3] = P.g1_d;
    b2[2] = -P.g0_d;
    const double base_norm2 = skewed_dot(P.cd, P.cd, P.deg, P.skew);
    const double n0 = skewed_dot(b0, b0, P.deg, P.skew);
    const double n1 = (P.deg >= 3u) ? skewed_dot(b1, b1, P.deg, P.skew) : 0.0;
    const double n2 = (P.deg >= 5u) ? skewed_dot(b2, b2, P.deg, P.skew) : 0.0;
    if (base_norm2 <= 0.0 || n0 <= 0.0) return;

    // Allow up to ~5x L2-norm (+1.6 lognorm) during root search: deep BKVZ alpha gains of -3..-6
    // easily outweigh +1.0..+1.5 lognorm in Murphy E, and exact Murphy E rejects any bad trade-off!
    const double max_v_d = std::sqrt(25.0 * base_norm2 / n0);
    const double max_u_d = (P.deg >= 4u && n1 > 0.0) ? std::sqrt(16.0 * base_norm2 / n1) : 0.0;
    const double max_w_d = (P.deg >= 5u && n2 > 0.0 && effort >= 2u) ? std::sqrt(9.0 * base_norm2 / n2) : 0.0;

    const int64_t cap_v = (effort == 1u) ? 512 : ((effort == 2u) ? 6144 : 6144);
    const int64_t cap_u = (effort == 1u) ? 16 : ((effort == 2u) ? 96 : 128);
    const int64_t cap_w = (effort >= 3u) ? 4 : 2;
    const int64_t V = algo::min<int64_t>(cap_v, int64_t(max_v_d));
    const int64_t U = (P.deg >= 4u) ? algo::min<int64_t>(cap_u, int64_t(max_u_d)) : 0;
    const int64_t W_rot = (P.deg >= 5u && effort >= 2u) ? algo::min<int64_t>(cap_w, int64_t(max_w_d)) : 0;
    if (V < 4) return;

    uint32_t primes[36];
    const uint32_t np = build_small_primes(effort >= 2u ? 131u : 109u, primes, 36u);

    struct p_root_info {
        uint8_t p;
        uint8_t n_valid;
        float gain;
        uint8_t v0[132];
        uint8_t du[132];
        uint8_t dw[132];
    };
    p_root_info ptab[48];
    uint32_t n_ptab = 0;
    for (uint32_t idx = 0; idx < np; ++idx) {
        const uint32_t p = primes[idx];
        p_root_info &pi = ptab[n_ptab];
        pi.p = uint8_t(p);
        pi.gain = float(double(p) * std::log(double(p)) / (double(p + 1u) * double(p - 1u)));
        uint64_t fc[kMaxDegree + 1];
        for (uint32_t i = 0; i <= P.deg; ++i) fc[i] = sbig_mod_u64(P.c[i], p);
        const uint64_t g1m = sbig_mod_u64(P.g1, p);
        const uint64_t g0m = sbig_mod_u64(P.g0, p);
        uint8_t nv = 0;
        for (uint32_t r = 0; r < p; ++r) {
            const uint64_t gr = (g1m * r + p - g0m) % p;
            if (gr == 0) continue;
            uint64_t fr = fc[P.deg];
            for (uint32_t i = P.deg; i-- > 0;) fr = (fr * r + fc[i]) % p;
            const uint64_t gr_inv = nt::invmod(gr, p);
            const uint64_t v0 = (p - (fr * gr_inv) % p) % p;
            const uint64_t du = r ? (p - r) : 0;
            const uint64_t r2 = (uint64_t(r) * r) % p;
            const uint64_t dw = r2 ? (p - r2) : 0;
            pi.v0[nv] = uint8_t(v0);
            pi.du[nv] = uint8_t(du);
            pi.dw[nv] = uint8_t(dw);
            ++nv;
        }
        pi.n_valid = nv;
        ++n_ptab;
    }

    // Prime-power root sieving (p^e <= 128 for p in {2, 3, 5, 7, 11}) to capture deep ramified alpha gains!
    static constexpr struct {
        uint8_t p;
        uint8_t pk;
    } kPrimePowers[11] = {{2, 4},  {2, 8},  {2, 16}, {2, 32}, {2, 64}, {3, 9},
                          {3, 27}, {3, 81}, {5, 25}, {7, 49}, {11, 121}};
    for (const auto &pp : kPrimePowers) {
        const uint32_t p = pp.p;
        const uint32_t pk = pp.pk;
        p_root_info &pi = ptab[n_ptab];
        pi.p = uint8_t(pk);
        pi.gain = float(std::log(double(p)) / (double(pk / p) * double(p + 1u)));
        uint64_t fc[kMaxDegree + 1];
        for (uint32_t i = 0; i <= P.deg; ++i) fc[i] = sbig_mod_u64(P.c[i], pk);
        const uint64_t g1m = sbig_mod_u64(P.g1, pk);
        const uint64_t g0m = sbig_mod_u64(P.g0, pk);
        uint8_t nv = 0;
        for (uint32_t r = 0; r < pk; ++r) {
            const uint64_t gr = (g1m * r + pk - g0m) % pk;
            if (gr % p == 0) continue;
            uint64_t fr = fc[P.deg];
            for (uint32_t i = P.deg; i-- > 0;) fr = (fr * r + fc[i]) % pk;
            const uint64_t gr_inv = nt::invmod_u64(gr, pk);
            if (gr_inv == 0) continue;
            const uint64_t v0 = (pk - (fr * gr_inv) % pk) % pk;
            const uint64_t du = r ? (pk - r) : 0;
            const uint64_t r2 = (uint64_t(r) * r) % pk;
            const uint64_t dw = r2 ? (pk - r2) : 0;
            pi.v0[nv] = uint8_t(v0);
            pi.du[nv] = uint8_t(du);
            pi.dw[nv] = uint8_t(dw);
            ++nv;
        }
        pi.n_valid = nv;
        if (nv > 0) ++n_ptab;
    }

    const size_t vlen = size_t(2 * V + 1);
    float scores[12289];  // max 2*6144 + 1 = 12289 (~48 KB, L1/L2 resident!)
    SBN4_INVARIANT(vlen <= 12289u, "ropt: vlen exceeds buffer");

    struct top_wuv {
        int64_t w;
        int64_t u;
        int64_t v;
        float score;
    };
    constexpr uint32_t kKeepTop = 16u;
    top_wuv best_uv[kKeepTop];
    uint32_t n_kept = 0;

    for (int64_t w = -W_rot; w <= W_rot; ++w) {
        const int64_t u_lim = (w == 0) ? U : algo::min<int64_t>(U, 24);
        for (int64_t u = -u_lim; u <= u_lim; ++u) {
            std::memset(scores, 0, vlen * sizeof(float));
            for (uint32_t idx = 0; idx < n_ptab; ++idx) {
                const p_root_info &pi = ptab[idx];
                const uint32_t p = pi.p;
                const uint32_t u_mod = uint32_t(nt::smod(u, p));
                const uint32_t w_mod = w ? uint32_t(nt::smod(w, p)) : 0u;
                const uint32_t v_lo_mod = uint32_t(nt::smod(-V, p));
                const float gain = pi.gain;
                for (uint8_t j = 0; j < pi.n_valid; ++j) {
                    const uint32_t target =
                        (uint32_t(pi.v0[j]) + u_mod * uint32_t(pi.du[j]) + w_mod * uint32_t(pi.dw[j])) % p;
                    const uint32_t off = (target + p - v_lo_mod) % p;
                    for (size_t pos = off; pos < vlen; pos += p) scores[pos] += gain;
                }
            }
            for (size_t pos = 0; pos < vlen; ++pos) {
                const float sc = scores[pos];
                if (n_kept == kKeepTop && sc <= best_uv[kKeepTop - 1].score) continue;
                const int64_t v = int64_t(pos) - V;
                double ctmp[kMaxDegree + 1];
                for (uint32_t i = 0; i <= P.deg; ++i) ctmp[i] = P.cd[i];
                ctmp[1] += double(v) * P.g1_d;
                ctmp[0] -= double(v) * P.g0_d;
                if (u != 0) {
                    ctmp[2] += double(u) * P.g1_d;
                    ctmp[1] -= double(u) * P.g0_d;
                }
                if (w != 0) {
                    ctmp[3] += double(w) * P.g1_d;
                    ctmp[2] -= double(w) * P.g0_d;
                }
                const double norm2 = skewed_dot(ctmp, ctmp, P.deg, P.skew);
                if (!(norm2 > 0.0)) continue;
                const float comb = sc - float(0.5 * std::log(norm2 / base_norm2));
                if (n_kept < kKeepTop || comb > best_uv[kKeepTop - 1].score) {
                    uint32_t ins = n_kept < kKeepTop ? n_kept++ : kKeepTop - 1u;
                    best_uv[ins] = {w, u, v, comb};
                    while (ins > 0 && best_uv[ins].score > best_uv[ins - 1].score) {
                        algo::swap(best_uv[ins], best_uv[ins - 1]);
                        --ins;
                    }
                }
            }
        }
    }

    // Evaluate exact Murphy E on the top Stage 2A rotated candidates
    gnfs_poly best_p = P;
    best_p.alpha = poly_murphy_alpha(best_p, 2000u);
    best_p.murphy_e = poly_murphy_e(best_p, B0, B1);
    gnfs_poly sub_seeds[4];
    double sub_e[4]{};
    uint32_t n_seeds = 0;

    for (uint32_t i = 0; i < n_kept; ++i) {
        if (best_uv[i].w == 0 && best_uv[i].u == 0 && best_uv[i].v == 0) continue;
        gnfs_poly cand = P;
        poly_rotate_term(cand, 0u, best_uv[i].v);
        if (best_uv[i].u != 0) poly_rotate_term(cand, 1u, best_uv[i].u);
        if (best_uv[i].w != 0) poly_rotate_term(cand, 2u, best_uv[i].w);
        for (uint32_t j = 0; j <= cand.deg; ++j) cand.cd[j] = cand.c[j].to_double();
        poly_optimize_skew(cand.cd, cand.deg, cand.skew, cand.lognorm);
        cand.alpha = poly_murphy_alpha(cand, 2000u);
        cand.murphy_e = poly_murphy_e(cand, B0, B1);
        ++ropt_tested;
        if (cand.murphy_e > best_p.murphy_e) best_p = cand;
        if (effort >= 2u && (n_seeds < 4u || cand.murphy_e > sub_e[n_seeds - 1])) {
            uint32_t ins = n_seeds < 4u ? n_seeds++ : 3u;
            sub_seeds[ins] = cand;
            sub_e[ins] = cand.murphy_e;
            while (ins > 0 && sub_e[ins] > sub_e[ins - 1]) {
                algo::swap(sub_seeds[ins], sub_seeds[ins - 1]);
                algo::swap(sub_e[ins], sub_e[ins - 1]);
                --ins;
            }
        }
    }

    // Stage 2B: Global 2D (u, v) CRT prime-power climb + w-shifts (deg>=5) + chained BKVZ sublattice jump
    if (effort >= 2u) {
        // 1. Direct global 2D (u, v) CRT optimum + sublattice sieve over [p_next, 251]
        poly_ropt_crt_climb(P, max_v_d, max_u_d, B0, B1, best_p, ropt_tested);
        // For deg >= 5 with x^2*g(x) rotation headroom, also try small w-shifts before 2D (u, v) CRT climb!
        if (P.deg >= 5u && max_w_d >= 0.4 && max_v_d >= 4096.0) {
            static constexpr int64_t kSmallW[4] = {-1, 1, -2, 2};
            const uint32_t nw_try = (effort >= 3u) ? 4u : 2u;
            for (uint32_t wi = 0u; wi < nw_try; ++wi) {
                const int64_t w_sh = kSmallW[wi];
                if (double(w_sh < 0 ? -w_sh : w_sh) > max_w_d * 2.0) continue;
                gnfs_poly pw = P;
                poly_rotate_term(pw, 2u, w_sh);
                for (uint32_t j = 0u; j <= pw.deg; ++j) pw.cd[j] = pw.c[j].to_double();
                poly_optimize_skew(pw.cd, pw.deg, pw.skew, pw.lognorm);
                poly_ropt_crt_climb(pw, max_v_d, max_u_d, B0, B1, best_p, ropt_tested);
            }
        }
        // When max_u_d is small (2D CRT has e_u <= 1), also probe small u-rotations around P
        if (P.deg >= 4u && max_u_d >= 0.35 && max_v_d >= 2048.0) {
            static constexpr int64_t kSmallU[4] = {-1, 1, -2, 2};
            for (int64_t u_sh : kSmallU) {
                if (double(u_sh < 0 ? -u_sh : u_sh) > max_u_d * 2.5) continue;
                gnfs_poly pu = P;
                poly_rotate_term(pu, 1u, u_sh);
                for (uint32_t j = 0u; j <= pu.deg; ++j) pu.cd[j] = pu.c[j].to_double();
                poly_optimize_skew(pu.cd, pu.deg, pu.skew, pu.lognorm);
                poly_ropt_crt_climb(pu, max_v_d, max_u_d, B0, B1, best_p, ropt_tested);
            }
        }
        if (P.deg >= 4u && max_v_d >= 4096.0 && n_seeds > 0u) {
            for (uint32_t s = 0u; s < algo::min<uint32_t>(n_seeds, 2u); ++s) {
                poly_ropt_crt_climb(sub_seeds[s], max_v_d, max_u_d, B0, B1, best_p, ropt_tested);
            }
        }
    }
    if (effort >= 2u && n_seeds > 0) {
        static constexpr int64_t kSubMods1[4] = {2520, 1260, 360, 60};
        int64_t Mv1 = 0;
        for (int64_t m : kSubMods1) {
            if (max_v_d >= double(m) * 16.0) {
                Mv1 = m;
                break;
            }
        }
        if (Mv1 > 0) {
            const int64_t V_sub = algo::min<int64_t>(1024, int64_t(max_v_d / double(Mv1)));
            int64_t Mu = 60;
            if (max_u_d < 60.0 * 4.0) Mu = 12;
            const int64_t U_sub =
                (P.deg >= 4u && max_u_d >= double(Mu) * 2.0)
                    ? algo::min<int64_t>(effort >= 3u ? 16 : 12, int64_t(max_u_d / double(Mu)))
                    : 0;
            const uint32_t seeds_to_run = algo::min<uint32_t>(n_seeds, effort >= 3u ? 4u : 3u);
            for (uint32_t s = 0; s < seeds_to_run; ++s) {
                poly_ropt_sublattice(sub_seeds[s], Mu, Mv1, U_sub, V_sub, B0, B1, best_p, ropt_tested);
            }
            // Level 2 chained sublattice jump around Level-1 winner when v range is huge (c85..RSA-155)
            static constexpr int64_t kSubMods2[2] = {360360, 27720};
            int64_t Mv2 = 0;
            for (int64_t m : kSubMods2) {
                if (max_v_d >= double(m) * 16.0) {
                    Mv2 = m;
                    break;
                }
            }
            if (Mv2 > Mv1) {
                const int64_t V_sub2 = algo::min<int64_t>(1024, int64_t(max_v_d / double(Mv2)));
                const int64_t Mu2 = (max_u_d >= 360.0 * 4.0) ? 360 : ((max_u_d >= 60.0 * 4.0) ? 60 : 12);
                const int64_t U_sub2 =
                    (P.deg >= 4u && max_u_d >= double(Mu2) * 2.0)
                        ? algo::min<int64_t>(8, int64_t(max_u_d / double(Mu2)))
                        : 0;
                const gnfs_poly l2_seed = best_p;
                poly_ropt_sublattice(l2_seed, Mu2, Mv2, U_sub2, V_sub2, B0, B1, best_p, ropt_tested);
            }
        }
    }

    // Stage 2C: Translation polish (alpha is strictly translation-invariant; shrinks post-ropt lognorm!)
    if (std::fabs(best_p.cd[best_p.deg]) > 0.0) {
        const double td = -best_p.cd[best_p.deg - 1] / (double(best_p.deg) * best_p.cd[best_p.deg]);
        if (std::fabs(td) >= 0.6 && std::fabs(td) < 4.0e18) {
            const int64_t t0 = int64_t(std::llround(td));
            for (int64_t dt = -1; dt <= 1; ++dt) {
                const int64_t t = t0 + dt;
                if (t == 0) continue;
                gnfs_poly cand = best_p;
                poly_translate(cand, t);
                for (uint32_t j = 0; j <= cand.deg; ++j) cand.cd[j] = cand.c[j].to_double();
                cand.g0_d = cand.g0.to_double();
                poly_optimize_skew(cand.cd, cand.deg, cand.skew, cand.lognorm);
                cand.alpha = poly_murphy_alpha(cand, 2000u);
                cand.murphy_e = poly_murphy_e(cand, B0, B1);
                if (cand.murphy_e > best_p.murphy_e) best_p = cand;
            }
        }
    }

    P = best_p;
}

// Compute GCD of integer polynomial coefficients (to verify content == 1 or divide out content).
uint64_t poly_content_small(const gnfs_poly &P) noexcept {
    // Only check small primes 2..97 (if all coeffs divisible by a small prime, skip/reject)
    static constexpr uint32_t kPrimes[10] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29};
    for (uint32_t p : kPrimes) {
        bool all_div = true;
        for (uint32_t i = 0; i <= P.deg; ++i) {
            if (sbig_mod_u64(P.c[i], p) != 0) {
                all_div = false;
                break;
            }
        }
        if (all_div) return p;
    }
    return 1u;
}

// Quick check that f(x) is irreducible over Q by finding an inert prime p < 1000.
bool poly_quick_irreducible_check(const gnfs_poly &P) noexcept {
    uint32_t primes[180];
    const uint32_t np = build_small_primes(1000u, primes, 180u);
    uint64_t cm[kMaxDegree + 1];
    for (uint32_t idx = 0; idx < np; ++idx) {
        const uint32_t p = primes[idx];
        for (uint32_t i = 0; i <= P.deg; ++i) cm[i] = sbig_mod_u64(P.c[i], p);
        if (cm[P.deg] == 0) continue;
        if (poly_is_irreducible_mod_u64(cm, P.deg, p)) return true;
    }
    return false;
}

// Fast O(1) projective alpha bonus from smooth leading coefficient a_d (exact, never biases toward large lognorm!).
double estimate_ropt_alpha(const gnfs_poly &P, uint32_t ropt_effort) noexcept {
    if (ropt_effort == 0u) return 0.0;
    static constexpr uint32_t kProjP[6] = {2u, 3u, 5u, 7u, 11u, 13u};
    static constexpr double kProjBonus[6] = {0.231049, 0.274653, 0.268240, 0.243239, 0.199825, 0.183211};
    double proj = 0.0;
    for (uint32_t i = 0u; i < 6u; ++i) {
        if (sbig_mod_u64(P.c[P.deg], kProjP[i]) == 0u) proj -= kProjBonus[i];
    }
    return proj;
}

}  // namespace

status gnfs_poly_select(const exec &e, const core::limb *N, size_t nm, const poly_select_params &params,
                        gnfs_poly &best_out, poly_select_stats *stats, bool *found_factor, core::limb *factor_out,
                        size_t *factor_limbs) noexcept {
    if (stats) *stats = {};
    if (found_factor) *found_factor = false;

    sbig sb_N;
    sb_N.set_limbs(N, nm, false);
    const uint32_t nbits = sbig_bitlen(sb_N);
    const double ndigits = double(nbits) * 0.3010299956639812;

    uint32_t deg = params.degree;
    if (deg == 0) {
        if (ndigits < 65.0)
            deg = 3u;
        else if (ndigits < 108.0)
            deg = 4u;
        else
            deg = 5u;
    }
    if (deg < 3u || deg > kMaxDegree) return status{code::unsupported, subject::domain, 0, deg, kMaxDegree};

    // Keep top-K size+ropt-potential candidates before parallel 2D BKVZ ropt + exact Murphy E.
    // Allocate in e.stack when room permits (zero heap, keeps C++ call stack light!).
    constexpr uint32_t kStackKeep = 32u;
    gnfs_poly top_local[kStackKeep];
    double sc_local[kStackKeep];
    frame_scope top_pool_sc(e.stack);
    uint32_t max_keep = kStackKeep;
    gnfs_poly *top = top_local;
    double *top_score = sc_local;
    const uint32_t want_keep = (params.ropt_effort >= 3u) ? 160u : ((params.ropt_effort >= 2u) ? 96u : 32u);
    if (want_keep > kStackKeep && e.stack.room() >= size_t(want_keep) * (sizeof(gnfs_poly) + sizeof(double)) + (2u << 20)) {
        top = e.stack.take<gnfs_poly>(want_keep);
        top_score = e.stack.take<double>(want_keep);
        max_keep = want_keep;
    }
    uint32_t n_top = 0;
    uint32_t candidates_tested = 0;

    auto consider_candidate = [&](gnfs_poly &cand) noexcept {
        ++candidates_tested;
        if (poly_content_small(cand) != 1u) return;
        poly_size_optimize(cand);
        if (!poly_quick_irreducible_check(cand)) return;
        // Stage-1 ropt-aware Murphy-E pre-score: combines algebraic/rational norms, skewness,
        // and expected post-ropt alpha from 2D (u, v) rotation volume (O(1), zero prime loops!).
        cand.alpha = estimate_ropt_alpha(cand, params.ropt_effort);
        const double me = poly_murphy_e(cand, params.B0, params.B1);
        const double sc = (me > 0.0) ? -std::log(me) : 1e30;
        if (n_top < max_keep || sc < top_score[n_top - 1]) {
            uint32_t ins = n_top < max_keep ? n_top++ : max_keep - 1u;
            top[ins] = cand;
            top_score[ins] = sc;
            while (ins > 0 && top_score[ins] < top_score[ins - 1]) {
                algo::swap(top[ins], top[ins - 1]);
                algo::swap(top_score[ins], top_score[ins - 1]);
                --ins;
            }
        }
    };

    // ------------------------------------------------------------------------
    // Phase 1A: Smooth-a_d Base-m candidates (fast & always produces valid poly)
    // ------------------------------------------------------------------------
    static constexpr uint64_t kSmoothAds[] = {
        1,   2,   6,   12,   24,   30,   36,   48,   60,   72,   90,   120,  180,  210,  240,  300,
        360, 420, 480, 540,  600,  630,  720,  840,  960,  1080, 1260, 1440, 1680, 1800, 2100, 2520,
    };
    for (uint64_t ad : kSmoothAds) {
        if (params.ad_min && ad < params.ad_min) continue;
        if (params.ad_max && ad > params.ad_max) continue;
        // Require N / ad >= 2^deg so m >= 2
        sbig ad_sb, q_div, r_div, m0;
        ad_sb.set_u64(ad);
        if (sbig_cmp_abs(sb_N, ad_sb) <= 0) continue;
        sbig_divmod_abs(q_div, r_div, sb_N, ad_sb);
        sbig_iroot(m0, q_div, deg);
        if (m0.n == 0 || (m0.n == 1 && m0.w[0] < 3)) continue;

        gnfs_poly cand;
        if (build_mixed_base_poly(cand, sb_N, deg, ad, m0, 1u)) {
            consider_candidate(cand);
        }
    }

    // ------------------------------------------------------------------------
    // Phase 1B: Parallel Kleinjung (2008) Stage 1 (CADO-NFS polyselect.c algorithm):
    //   Ntilde = d^d * ad^(d-1) * N,  m0 = floor(Ntilde^(1/d)),  incr = 60,
    //   3-prime collision l = p1 * p2 * q (p1, p2 in [P, 2P], q = product of k small special-q primes)
    //   via L2-resident 16K generation-tagged hash table on i = (rp - rq) / q^2 mod p^2 in [-umax, umax],
    //   with small square-factor absorption p^2 | R and exact centered Base-(m, l) construction.
    // ------------------------------------------------------------------------
    if (params.enable_kleinjung && (ndigits >= 50.0 || params.kleinjung_p_max > 0)) {
        const unsigned nw = (e.team.t != nullptr && e.team.width > 1u) ? e.team.width : 1u;
        const bool deep = (params.ropt_effort >= 2u);
        const uint32_t ad_step =
            params.ad_step ? params.ad_step
                           : ((deg >= 5u && ndigits >= 125.0) ? 420u : ((deg >= 5u && ndigits >= 115.0) ? 210u : 60u));
        const uint32_t ad_lo = params.ad_min ? params.ad_min : ad_step;

        uint32_t P_lo = 1500u;
        if (params.kleinjung_p_max > 0u) {
            P_lo = params.kleinjung_p_max / 2u;
        } else if (!deep) {
            P_lo = (ndigits >= 90.0) ? 5000u : ((ndigits >= 75.0) ? 2500u : 1200u);
        } else if (ndigits >= 125.0) {
            P_lo = 18000u;
        } else if (ndigits >= 115.0) {
            P_lo = 26000u;
        } else if (ndigits >= 105.0) {
            P_lo = 16000u;
        } else if (ndigits >= 95.0) {
            P_lo = 10000u;
        } else if (ndigits >= 85.0) {
            P_lo = 8000u;
        } else if (ndigits >= 75.0) {
            P_lo = 5000u;
        } else if (ndigits >= 65.0) {
            P_lo = 3000u;
        } else {
            P_lo = 1500u;
        }
        if (P_lo < 250u) P_lo = 250u;
        if (P_lo > 50000u) P_lo = 50000u;
        const uint32_t P_hi = P_lo * 2u;

        uint32_t mult_ad = 32u;
        uint32_t target_nq = 16u;
        if (!deep) {
            mult_ad = (ndigits >= 90.0) ? (nw >= 4u ? 200u : 48u) : ((ndigits >= 75.0) ? 80u : 32u);
            target_nq = (ndigits >= 90.0) ? 32u : 16u;
        } else if (ndigits >= 125.0) {
            mult_ad = (nw >= 8u) ? 12000u : 2500u;
            target_nq = 128u;
        } else if (ndigits >= 115.0) {
            mult_ad = (nw >= 8u) ? 6000u : 1500u;
            target_nq = 128u;
        } else if (ndigits >= 105.0) {
            mult_ad = (nw >= 8u) ? 5500u : 1500u;
            target_nq = 96u;
        } else if (ndigits >= 95.0) {
            mult_ad = (nw >= 8u) ? 6000u : 1500u;
            target_nq = 64u;
        } else if (ndigits >= 85.0) {
            mult_ad = (nw >= 8u) ? 2500u : 600u;
            target_nq = 64u;
        } else if (ndigits >= 75.0) {
            mult_ad = (nw >= 8u) ? 1000u : 250u;
            target_nq = 64u;
        } else if (ndigits >= 65.0) {
            mult_ad = (nw >= 4u) ? 300u : 100u;
            target_nq = 32u;
        } else {
            mult_ad = (nw >= 4u) ? 120u : 48u;
            target_nq = 16u;
        }
        if (params.ropt_effort >= 3u) {
            mult_ad *= 2u;
            if (target_nq < 256u) target_nq *= 2u;
        }
        const uint32_t ad_hi = params.ad_max ? params.ad_max : (ad_step * mult_ad);

        // Precompute prime table P in [P_lo, P_hi], special-q pool q_i == 1 (mod d) < P_lo,
        // N mod p / p^2, and primitive d-th roots of unity ONCE (shared read-only across all threads!).
        constexpr uint32_t kMaxP = 4608u;
        constexpr uint32_t kMaxSqPool = 96u;

        uint32_t p_tab[kMaxP];
        const uint32_t n_P = build_odd_primes_range(P_lo, P_hi, p_tab, kMaxP);
        const uint32_t pr_cap = (n_P > 0u) ? n_P : 1u;
        const uint32_t hash_bits = (n_P > 2400u) ? 16u : ((n_P > 1100u) ? 15u : 14u);
        const uint32_t hash_cap = 1u << hash_bits;
        const uint32_t hash_mask = hash_cap - 1u;

        struct kl_ht_slot {
            int64_t iv;
            uint32_t p;
            uint32_t gen;
        };
        uint64_t p_zeta[kMaxP]{};
        uint64_t p_Nmod_p[kMaxP]{};
        uint64_t p_Nmod_p2[kMaxP]{};
        for (uint32_t i = 0u; i < n_P; ++i) {
            const uint32_t p = p_tab[i];
            p_zeta[i] = primitive_dth_root_mod_p(p, deg);
            p_Nmod_p[i] = sbig_mod_u64(sb_N, p);
            p_Nmod_p2[i] = sbig_mod_u64(sb_N, uint64_t(p) * uint64_t(p));
        }

        uint32_t sq_pool[kMaxSqPool];
        const uint32_t sq_hi = algo::min<uint32_t>(P_lo > 20u ? (P_lo - 1u) : 20u, 2000u);
        const uint32_t n_sq_pool = build_congruent_primes(5u, sq_hi, deg, sq_pool, kMaxSqPool);
        uint64_t sq_zeta[kMaxSqPool]{};
        uint64_t sq_Nmod_p[kMaxSqPool]{};
        uint64_t sq_Nmod_p2[kMaxSqPool]{};
        for (uint32_t i = 0u; i < n_sq_pool; ++i) {
            const uint32_t q = sq_pool[i];
            sq_zeta[i] = primitive_dth_root_mod_p(q, deg);
            sq_Nmod_p[i] = sbig_mod_u64(sb_N, q);
            sq_Nmod_p2[i] = sbig_mod_u64(sb_N, uint64_t(q) * uint64_t(q));
        }

        uint32_t absorb_p[64];
        const uint32_t n_absorb_p = build_small_primes(251u, absorb_p, 64u);

        uint64_t d_pow_d = 1u;
        for (uint32_t j = 0u; j < deg; ++j) d_pow_d *= uint64_t(deg);
        const int64_t umax = (n_P > 0u) ? (int64_t(p_tab[n_P - 1u]) * int64_t(p_tab[n_P - 1u])) : 0;

        struct p_roots_ad {
            uint32_t p;
            uint32_t nr;
            uint64_t r[kMaxDegree];
        };

        auto search_one_ad = [&](uint32_t ad, gnfs_poly *w_top, double *w_sc, uint32_t w_cap, uint32_t &w_ntop,
                                 uint32_t &w_tested, kl_ht_slot *ht, uint32_t &ht_gen, p_roots_ad *pr_buf,
                                 uint64_t *inv_qq) noexcept {
            if (n_P == 0u || umax <= 0) return;

            auto push_w = [&](gnfs_poly &cand) noexcept {
                ++w_tested;
                if (poly_content_small(cand) != 1u) return;
                poly_size_optimize(cand);
                if (!poly_quick_irreducible_check(cand)) return;
                cand.alpha = estimate_ropt_alpha(cand, params.ropt_effort);
                const double me = poly_murphy_e(cand, params.B0, params.B1);
                const double sc = (me > 0.0) ? -std::log(me) : 1e30;
                if (w_ntop < w_cap || sc < w_sc[w_ntop - 1]) {
                    uint32_t ins = w_ntop < w_cap ? w_ntop++ : w_cap - 1u;
                    w_top[ins] = cand;
                    w_sc[ins] = sc;
                    while (ins > 0 && w_sc[ins] < w_sc[ins - 1]) {
                        algo::swap(w_top[ins], w_top[ins - 1]);
                        algo::swap(w_sc[ins], w_sc[ins - 1]);
                        --ins;
                    }
                }
            };

            // Compute Ntilde = d^d * ad^(d-1) * N and m0 = floor(Ntilde^(1/d))
            sbig Ntilde = sb_N;
            sbig_mul_u64(Ntilde, Ntilde, d_pow_d);
            for (uint32_t j = 0u; j + 1u < deg; ++j) sbig_mul_u64(Ntilde, Ntilde, ad);
            sbig m0;
            sbig_iroot(m0, Ntilde, deg);
            if (m0.n == 0u || (m0.n == 1u && m0.w[0] < 1000u)) return;
            const double m0_d = m0.to_double();

            // Build lifted roots (m0 + r)^d == Ntilde (mod p^2) for all splitting p in [P_lo, P_hi]
            uint32_t n_pr = 0u;
            for (uint32_t pi = 0u; pi < n_P; ++pi) {
                const uint32_t p = p_tab[pi];
                if (ad % p == 0u || deg % p == 0u) continue;
                const uint64_t np = p_Nmod_p[pi];
                if (np == 0u) continue;
                uint64_t ad_dm1_p = 1u;
                const uint64_t ad_p = ad % p;
                for (uint32_t j = 0u; j + 1u < deg; ++j) ad_dm1_p = (ad_dm1_p * ad_p) % p;
                const uint64_t nt_p = uint64_t((nt::u128(d_pow_d % p) * ad_dm1_p % p) * np % p);
                uint64_t r1[kMaxDegree];
                const uint32_t nr = dth_roots_mod_p(nt_p, deg, p, p_zeta[pi], r1);
                if (nr == 0u) continue;

                const uint64_t p2 = uint64_t(p) * uint64_t(p);
                uint64_t ad_dm1_p2 = 1u;
                const uint64_t ad_p2 = ad % p2;
                for (uint32_t j = 0u; j + 1u < deg; ++j) ad_dm1_p2 = uint64_t((nt::u128(ad_dm1_p2) * ad_p2) % p2);
                const uint64_t nt_p2 =
                    uint64_t((nt::u128(d_pow_d % p2) * ad_dm1_p2 % p2) * nt::u128(p_Nmod_p2[pi]) % p2);
                const uint64_t m0_p2 = sbig_mod_u64(m0, p2);

                p_roots_ad &dst = pr_buf[n_pr++];
                dst.p = p;
                dst.nr = nr;
                for (uint32_t j = 0u; j < nr; ++j) dst.r[j] = hensel_lift_shift_p2(r1[j], deg, p, p2, nt_p2, m0_p2);
            }
            if (n_pr < 2u) return;

            auto handle_match = [&](uint32_t p1, uint32_t p2, int64_t i_val, uint64_t q, uint64_t rq) noexcept {
                uint64_t l = uint64_t(p1) * uint64_t(p2);
                if (q > 1u) {
                    if (l > (1ull << 61) / q) return;
                    l *= q;
                }
                const uint64_t dad = uint64_t(deg) * uint64_t(ad);
                const uint64_t l_inv_check = nt::invmod_u64(l % dad, dad);
                if (l_inv_check == 0u) return;

                // mtilde = m0 + rq + i_val * q^2
                sbig mtilde = m0;
                if (rq > 0u) {
                    sbig rsb;
                    rsb.set_u64(rq);
                    sbig_add(mtilde, mtilde, rsb);
                }
                if (i_val != 0) {
                    sbig q2i;
                    q2i.set_u64(q * q);
                    sbig_mul_i64(q2i, q2i, i_val);
                    sbig_add(mtilde, mtilde, q2i);
                }
                if (mtilde.neg || mtilde.is_zero()) return;

                // R = (Ntilde - mtilde^d) / l^2; absorb any extra small square factors p^2 | R into l!
                sbig mt_d, R, l_sb, quot, rem;
                mt_d.set_u64(1);
                for (uint32_t j = 0u; j < deg; ++j) sbig_mul(mt_d, mt_d, mtilde);
                sbig_sub(R, Ntilde, mt_d);
                l_sb.set_u64(l);
                if (sbig_mod_u64(R, l) != 0u) return;
                sbig_divmod_abs(quot, rem, R, l_sb);
                if (!rem.is_zero()) return;
                if (R.neg && !quot.is_zero()) quot.neg = true;
                R = quot;
                if (sbig_mod_u64(R, l) != 0u) return;
                sbig_divmod_abs(quot, rem, R, l_sb);
                if (!rem.is_zero()) return;
                if (R.neg && !quot.is_zero()) quot.neg = true;
                R = quot;

                for (uint32_t si = 0u; si < n_absorb_p && !R.is_zero(); ++si) {
                    const uint32_t sp = absorb_p[si];
                    if (deg % sp == 0u || ad % sp == 0u) continue;
                    const uint64_t sp2 = uint64_t(sp) * uint64_t(sp);
                    while (l <= (1ull << 61) / sp && !R.is_zero() && sbig_mod_u64(R, sp2) == 0u) {
                        l *= sp;
                        sbig sp2_sb;
                        sp2_sb.set_u64(sp2);
                        sbig_divmod_abs(quot, rem, R, sp2_sb);
                        if (R.neg && !quot.is_zero()) quot.neg = true;
                        R = quot;
                    }
                }

                // Recover centered a_{d-1} == mtilde / l (mod d*ad) and m = (mtilde - a_{d-1}*l) / (d*ad)
                const uint64_t l_inv_dad = nt::invmod_u64(l % dad, dad);
                if (l_inv_dad == 0u) return;
                const uint64_t adm1_u = uint64_t((nt::u128(sbig_mod_u64(mtilde, dad)) * l_inv_dad) % dad);
                const int64_t adm1 = (adm1_u * 2u >= dad) ? (int64_t(adm1_u) - int64_t(dad)) : int64_t(adm1_u);

                sbig al, num, m, dad_sb;
                al.set_u64(l);
                sbig_mul_i64(al, al, adm1);
                sbig_sub(num, mtilde, al);
                if (num.neg || num.is_zero()) return;
                dad_sb.set_u64(dad);
                sbig_divmod_abs(m, rem, num, dad_sb);
                if (!rem.is_zero() || m.is_zero()) return;

                gnfs_poly cand;
                if (!build_kleinjung_poly(cand, sb_N, deg, ad, adm1, m, l)) return;
                // CADO polyselect.c sign filter: reject when a_{d-2} has same sign as a_d > 0
                if (deg >= 4u && !cand.c[deg - 2u].is_zero() && !cand.c[deg - 2u].neg) return;
                push_w(cand);
            };

            auto run_collision_for_sq = [&](uint64_t q, uint64_t rq, bool use_inv_qq) noexcept {
                if (++ht_gen == 0u) {
                    std::memset(ht, 0, size_t(hash_cap) * sizeof(kl_ht_slot));
                    ht_gen = 1u;
                }
                uint32_t n_ins = 0u;
                const uint32_t ins_lim = (hash_cap * 3u) / 4u;

                auto insert_i = [&](int64_t iv, uint32_t p) noexcept {
                    const uint64_t ku = uint64_t(iv);
                    uint32_t h = uint32_t((ku * 0x9e3779b185ebca87ull) >> (64u - hash_bits)) & hash_mask;
                    for (uint32_t probe = 0u; probe < hash_cap; ++probe) {
                        kl_ht_slot &slot = ht[h];
                        if (slot.gen != ht_gen) {
                            slot.iv = iv;
                            slot.p = p;
                            slot.gen = ht_gen;
                            ++n_ins;
                            return;
                        }
                        if (slot.iv == iv && slot.p != p) {
                            handle_match(slot.p, p, iv, q, rq);
                        }
                        h = (h + 1u) & hash_mask;
                    }
                };

                for (uint32_t idx = 0u; idx < n_pr && n_ins < ins_lim; ++idx) {
                    const uint32_t p = pr_buf[idx].p;
                    const uint64_t p2 = uint64_t(p) * uint64_t(p);
                    const uint32_t nr = pr_buf[idx].nr;
                    const uint64_t rq_p2 = use_inv_qq ? (rq % p2) : 0u;
                    const uint64_t invq = use_inv_qq ? inv_qq[idx] : 1u;
                    if (use_inv_qq && invq == 0u) continue;
                    for (uint32_t j = 0u; j < nr; ++j) {
                        uint64_t u = pr_buf[idx].r[j];
                        if (use_inv_qq) {
                            const uint64_t diff = (u >= rq_p2) ? (u - rq_p2) : (u + p2 - rq_p2);
                            u = uint64_t((nt::u128(diff) * invq) % p2);
                        }
                        for (int64_t iv = int64_t(u); iv <= umax; iv += int64_t(p2)) insert_i(iv, p);
                        for (int64_t iv = int64_t(u) - int64_t(p2); iv >= -umax; iv -= int64_t(p2)) insert_i(iv, p);
                    }
                }
            };

            // 1. Direct 2-prime collisions (q = 1, l = p1 * p2) — essential for c50..c80 and bonus for c90+!
            if (double(umax) < 0.25 * m0_d) {
                run_collision_for_sq(1u, 0u, false);
            }

            // 2. Special-q 3-prime collisions (l = p1 * p2 * q, matching CADO-NFS collision_on_sq!)
            uint32_t sq_p[kMaxSqPool];
            uint64_t sq_r[kMaxSqPool][kMaxDegree];
            uint32_t n_sq = 0u;
            for (uint32_t si = 0u; si < n_sq_pool; ++si) {
                const uint32_t q = sq_pool[si];
                if (ad % q == 0u || deg % q == 0u) continue;
                const uint64_t nq_p = sq_Nmod_p[si];
                if (nq_p == 0u) continue;
                uint64_t ad_dm1 = 1u;
                const uint64_t ad_q = ad % q;
                for (uint32_t j = 0u; j + 1u < deg; ++j) ad_dm1 = (ad_dm1 * ad_q) % q;
                const uint64_t nt_q = uint64_t((nt::u128(d_pow_d % q) * ad_dm1 % q) * nq_p % q);
                uint64_t r1[kMaxDegree];
                const uint32_t nr = dth_roots_mod_p(nt_q, deg, q, sq_zeta[si], r1);
                if (nr != deg) continue;

                const uint64_t q2 = uint64_t(q) * uint64_t(q);
                uint64_t ad_dm1_q2 = 1u;
                const uint64_t ad_q2 = ad % q2;
                for (uint32_t j = 0u; j + 1u < deg; ++j) ad_dm1_q2 = uint64_t((nt::u128(ad_dm1_q2) * ad_q2) % q2);
                const uint64_t nt_q2 =
                    uint64_t((nt::u128(d_pow_d % q2) * ad_dm1_q2 % q2) * nt::u128(sq_Nmod_p2[si]) % q2);
                const uint64_t m0_q2 = sbig_mod_u64(m0, q2);

                sq_p[n_sq] = q;
                for (uint32_t j = 0u; j < deg; ++j) sq_r[n_sq][j] = hensel_lift_shift_p2(r1[j], deg, q, q2, nt_q2, m0_q2);
                ++n_sq;
            }
            if (n_sq == 0u) return;

            // Choose optimal number k of special-q prime factors (keep g1 in sweet spot for rich BKVZ ropt space;
            // let target_nq enumerate more q-combinations at that optimal k rather than forcing oversized k!)
            const double umax_d = double(umax);
            const uint32_t k_cap = (deg <= 4u) ? 3u : 4u;
            const uint64_t k_prod_lim = (deg <= 4u) ? 64u : ((ndigits >= 125.0) ? 200u : 125u);
            uint32_t k = 0u;
            uint64_t prod_r = 1u;
            double q_est = 1.0;
            while (k < n_sq && k < k_cap && prod_r < k_prod_lim) {
                const double nq_val = q_est * double(sq_p[k]);
                if (nq_val > double(1ull << 30)) break;
                if (umax_d * umax_d * nq_val >= m0_d) break;
                if (umax_d * nq_val * nq_val >= 0.25 * m0_d) break;
                q_est = nq_val;
                prod_r *= deg;
                ++k;
            }
            if (k == 0u) return;

            uint32_t idx_q[8]{};
            for (uint32_t t = 0u; t < k; ++t) idx_q[t] = t;
            uint32_t curr_nq = 0u;

            for (;;) {
                uint64_t q = 1u;
                bool q_ok = true;
                for (uint32_t t = 0u; t < k; ++t) {
                    if (q > (1ull << 30) / sq_p[idx_q[t]]) {
                        q_ok = false;
                        break;
                    }
                    q *= sq_p[idx_q[t]];
                }
                const double qd = double(q);
                if (q_ok && umax_d * umax_d * qd < m0_d && umax_d * qd * qd < 0.25 * m0_d) {
                    // Precompute 1 / q^2 (mod p^2) ONCE for all d^k roots of this q!
                    for (uint32_t idx = 0u; idx < n_pr; ++idx) {
                        const uint64_t p2 = uint64_t(pr_buf[idx].p) * uint64_t(pr_buf[idx].p);
                        const uint64_t qp = q % p2;
                        const uint64_t q2p = uint64_t((nt::u128(qp) * qp) % p2);
                        inv_qq[idx] = nt::invmod_u64(q2p, p2);
                    }

                    uint32_t ind_qr[8]{};
                    for (;;) {
                        uint64_t mod_acc = 1u;
                        uint64_t rq_acc = 0u;
                        for (uint32_t t = 0u; t < k; ++t) {
                            const uint32_t qi = sq_p[idx_q[t]];
                            const uint64_t qi2 = uint64_t(qi) * uint64_t(qi);
                            const uint64_t rt = sq_r[idx_q[t]][ind_qr[t]];
                            if (t == 0u) {
                                mod_acc = qi2;
                                rq_acc = rt;
                            } else {
                                const uint64_t inv = nt::invmod_u64(mod_acc % qi2, qi2);
                                const uint64_t diff = (rt + qi2 - (rq_acc % qi2)) % qi2;
                                const uint64_t step = uint64_t((nt::u128(diff) * inv) % qi2);
                                rq_acc += step * mod_acc;
                                mod_acc *= qi2;
                            }
                        }
                        run_collision_for_sq(q, rq_acc, true);
                        if (++curr_nq >= target_nq) break;

                        bool more_r = false;
                        for (uint32_t t = k; t-- > 0u;) {
                            if (ind_qr[t] + 1u < deg) {
                                ++ind_qr[t];
                                more_r = true;
                                break;
                            }
                            ind_qr[t] = 0u;
                        }
                        if (!more_r) break;
                    }
                }
                if (curr_nq >= target_nq) break;

                bool more_c = false;
                for (uint32_t pos = k; pos-- > 0u;) {
                    if (idx_q[pos] + (k - pos) < n_sq) {
                        ++idx_q[pos];
                        for (uint32_t j = pos + 1u; j < k; ++j) idx_q[j] = idx_q[j - 1u] + 1u;
                        more_c = true;
                        break;
                    }
                }
                if (!more_c) break;
            }
        };

        const uint32_t n_ad = (ad_hi >= ad_lo) ? ((ad_hi - ad_lo) / ad_step + 1u) : 0u;
        const uint32_t w_keep = algo::min<uint32_t>(max_keep, 64u);
        const size_t per_w_need = w_keep * (sizeof(gnfs_poly) + sizeof(double)) + size_t(hash_cap) * sizeof(kl_ht_slot) +
                                  size_t(pr_cap) * (sizeof(p_roots_ad) + sizeof(uint64_t)) + 128u;
        const size_t par_need = size_t(nw) * per_w_need + 16384u;
        if (nw > 1u && n_ad >= 2u && e.stack.room() >= par_need) {
            frame_scope psc(e.stack);
            gnfs_poly *w_top = e.stack.take<gnfs_poly>(size_t(nw) * w_keep);
            double *w_sc = e.stack.take<double>(size_t(nw) * w_keep);
            uint32_t *w_ntop = e.stack.take<uint32_t>(nw);
            uint32_t *w_tested = e.stack.take<uint32_t>(nw);
            kl_ht_slot *w_ht = e.stack.take<kl_ht_slot>(size_t(nw) * hash_cap);
            p_roots_ad *w_pr = e.stack.take<p_roots_ad>(size_t(nw) * pr_cap);
            uint64_t *w_inv = e.stack.take<uint64_t>(size_t(nw) * pr_cap);
            std::memset(w_ntop, 0, size_t(nw) * sizeof(uint32_t));
            std::memset(w_tested, 0, size_t(nw) * sizeof(uint32_t));
            std::memset(w_ht, 0, size_t(nw) * hash_cap * sizeof(kl_ht_slot));

            struct par_kl_ctx {
                decltype(search_one_ad) *fn;
                uint32_t ad_lo, ad_step, n_ad, w_keep, hash_cap, pr_cap;
                gnfs_poly *w_top;
                double *w_sc;
                uint32_t *w_ntop;
                uint32_t *w_tested;
                kl_ht_slot *w_ht;
                p_roots_ad *w_pr;
                uint64_t *w_inv;
                std::atomic<uint32_t> next_i{0};
            } kctx{&search_one_ad, ad_lo, ad_step, n_ad, w_keep, hash_cap, pr_cap, w_top, w_sc, w_ntop, w_tested, w_ht,
                   w_pr, w_inv, {0}};

            team_run(
                e.team,
                [](void *vp, unsigned rank, unsigned /*width*/) {
                    auto *c = static_cast<par_kl_ctx *>(vp);
                    uint32_t gen = 0u;
                    for (;;) {
                        const uint32_t idx = c->next_i.fetch_add(1u, std::memory_order_relaxed);
                        if (idx >= c->n_ad) break;
                        const uint32_t ad = c->ad_lo + idx * c->ad_step;
                        (*c->fn)(ad, c->w_top + size_t(rank) * c->w_keep, c->w_sc + size_t(rank) * c->w_keep, c->w_keep,
                                 c->w_ntop[rank], c->w_tested[rank], c->w_ht + size_t(rank) * c->hash_cap, gen,
                                 c->w_pr + size_t(rank) * c->pr_cap, c->w_inv + size_t(rank) * c->pr_cap);
                    }
                },
                &kctx);

            for (unsigned r = 0u; r < nw; ++r) {
                candidates_tested += w_tested[r];
                for (uint32_t i = 0u; i < w_ntop[r]; ++i) {
                    const double sc = w_sc[size_t(r) * w_keep + i];
                    if (n_top < max_keep || sc < top_score[n_top - 1]) {
                        uint32_t ins = n_top < max_keep ? n_top++ : max_keep - 1u;
                        top[ins] = w_top[size_t(r) * w_keep + i];
                        top_score[ins] = sc;
                        while (ins > 0u && top_score[ins] < top_score[ins - 1]) {
                            algo::swap(top[ins], top[ins - 1]);
                            algo::swap(top_score[ins], top_score[ins - 1]);
                            --ins;
                        }
                    }
                }
            }
        } else {
            frame_scope ssc(e.stack);
            const size_t ser_need = size_t(hash_cap) * sizeof(kl_ht_slot) +
                                    size_t(pr_cap) * (sizeof(p_roots_ad) + sizeof(uint64_t)) + 256u;
            if (e.stack.room() >= ser_need) {
                kl_ht_slot *ht = e.stack.take<kl_ht_slot>(hash_cap);
                p_roots_ad *pr_buf = e.stack.take<p_roots_ad>(pr_cap);
                uint64_t *inv_qq = e.stack.take<uint64_t>(pr_cap);
                std::memset(ht, 0, size_t(hash_cap) * sizeof(kl_ht_slot));
                uint32_t gen = 0u;
                for (uint32_t idx = 0u; idx < n_ad; ++idx) {
                    search_one_ad(ad_lo + idx * ad_step, top, top_score, max_keep, n_top, candidates_tested, ht, gen,
                                  pr_buf, inv_qq);
                }
            }
        }
    }

    if (n_top == 0) return status{code::unsupported, subject::domain, 0, 0, 1};

    // ------------------------------------------------------------------------
    // Phase 2: Parallel Two-Stage BKVZ `ropt` on top candidates & pick best Murphy E
    // ------------------------------------------------------------------------
    uint32_t ropt_tested = 0;
    const uint32_t ropt_lim = (params.ropt_effort >= 2u) ? max_keep : 8u;
    const uint32_t n_ropt = algo::min<uint32_t>(n_top, ropt_lim);
    const unsigned nw_ropt = (e.team.t != nullptr && e.team.width > 1u) ? e.team.width : 1u;

    if (nw_ropt > 1u && n_top >= 2u) {
        struct ropt_ctx {
            gnfs_poly *top;
            uint32_t n_top, n_ropt, effort;
            double B0, B1;
            std::atomic<uint32_t> next_i{0};
            std::atomic<uint32_t> total_tested{0};
        } rctx{top, n_top, n_ropt, params.ropt_effort, params.B0, params.B1, {0}, {0}};

        team_run(
            e.team,
            [](void *vp, unsigned /*rank*/, unsigned /*width*/) {
                auto *c = static_cast<ropt_ctx *>(vp);
                for (;;) {
                    const uint32_t i = c->next_i.fetch_add(1u, std::memory_order_relaxed);
                    if (i >= c->n_top) break;
                    if (i < c->n_ropt && c->effort > 0) {
                        uint32_t loc = 0;
                        poly_ropt_sieve(c->top[i], c->effort, c->B0, c->B1, loc);
                        c->total_tested.fetch_add(loc, std::memory_order_relaxed);
                    } else {
                        c->top[i].alpha = poly_murphy_alpha(c->top[i], 2000u);
                        c->top[i].murphy_e = poly_murphy_e(c->top[i], c->B0, c->B1);
                    }
                }
            },
            &rctx);
        ropt_tested = rctx.total_tested.load(std::memory_order_relaxed);
    } else {
        for (uint32_t i = 0; i < n_top; ++i) {
            if (i < n_ropt && params.ropt_effort > 0) {
                poly_ropt_sieve(top[i], params.ropt_effort, params.B0, params.B1, ropt_tested);
            } else {
                top[i].alpha = poly_murphy_alpha(top[i], 2000u);
                top[i].murphy_e = poly_murphy_e(top[i], params.B0, params.B1);
            }
        }
    }

    gnfs_poly winner{};
    double best_e = -1.0;

    for (uint32_t i = 0; i < n_top; ++i) {
        gnfs_poly cand = top[i];
        core::limb lf[16]{};
        size_t lf_n = 0;
        if (!gnfs_poly_finalize(cand, N, nm, e, lf, &lf_n)) {
            if (lf_n > 0) {
                if (found_factor) *found_factor = true;
                if (factor_out) std::memcpy(factor_out, lf, lf_n * sizeof(core::limb));
                if (factor_limbs) *factor_limbs = lf_n;
                return ok_status();
            }
            continue;
        }
        if (cand.murphy_e > best_e) {
            best_e = cand.murphy_e;
            winner = cand;
        }
    }

    if (best_e < 0.0) return status{code::unsupported, subject::domain, 0, 0, 1};
    best_out = winner;
    if (stats) {
        stats->candidates_tested = candidates_tested;
        stats->ropt_tested = ropt_tested;
        stats->best_lognorm = best_out.lognorm;
        stats->best_alpha = best_out.alpha;
        stats->best_murphy_e = best_out.murphy_e;
    }
    return ok_status();
}

}  // namespace sbn4::factor::gnfs
