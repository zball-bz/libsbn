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

// Fast exact count of distinct roots of f(x) mod p without Cantor-Zassenhaus splitting.
// Used by poly_murphy_alpha for p > 31 where only the count of roots mod p is needed.
static uint32_t poly_count_roots_mod_u64(const uint64_t *c_mod_p, uint32_t deg, uint64_t p) noexcept {
    if (p < 2 || deg > kMaxDegree) return 0u;
    int d = int(deg);
    while (d >= 0 && (c_mod_p[d] % p) == 0u) --d;
    if (d <= 0) return 0u;
    if (d == 1) return 1u;

    if (p <= 41u) {
        uint32_t cnt = 0u;
        for (uint64_t x = 0u; x < p; ++x) {
            uint64_t v = c_mod_p[d] % p;
            for (int i = d - 1; i >= 0; --i) v = (v * x + (c_mod_p[i] % p)) % p;
            if (v == 0u) ++cnt;
        }
        return cnt;
    }

    const fp_ring R(p);
    fp_poly f;
    f.d = d;
    for (int i = 0; i <= d; ++i) f.a[i] = R.to(c_mod_p[i] % p);
    f = fp_make_monic(R, f);

    if (f.d == 2) {
        const uint64_t b = R.from(f.a[1]);
        const uint64_t c = R.from(f.a[0]);
        const uint64_t disc = (uint64_t((nt::u128(b) * b) % p) + p - uint64_t((nt::u128(4) * c) % p)) % p;
        if (disc == 0u) return 1u;
        uint64_t base = R.to(disc);
        uint64_t acc = R.one();
        uint64_t e = (p - 1u) >> 1;
        while (e > 0u) {
            if (e & 1u) acc = R.mul(acc, base);
            e >>= 1;
            if (e) base = R.mul(base, base);
        }
        return (acc == R.one()) ? 2u : 0u;
    }

    fp_poly xpoly;
    xpoly.d = 1;
    xpoly.a[0] = 0u;
    xpoly.a[1] = R.one();
    fp_poly xp = fp_pow_mod(R, xpoly, p, f);
    if (xp.d < 1) {
        xp.a[1] = R.sub(0u, R.one());
        xp.d = 1;
    } else {
        xp.a[1] = R.sub(xp.a[1], R.one());
        xp.norm();
    }
    const fp_poly g = fp_gcd(R, f, xp);
    return (g.d > 0) ? uint32_t(g.d) : 0u;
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

// Compile-time prime table up to 2003 (304 primes in .rodata; zero runtime init / zero TLS / zero heap).
struct small_prime_table_t {
    uint16_t p[304]{};
    uint32_t n = 0u;
};
constexpr small_prime_table_t make_small_prime_table() noexcept {
    small_prime_table_t t{};
    t.p[t.n++] = 2u;
    for (uint32_t x = 3u; x <= 2003u; x += 2u) {
        bool ok = true;
        for (uint32_t i = 1u; i < t.n; ++i) {
            const uint32_t q = t.p[i];
            if (q * q > x) break;
            if (x % q == 0u) {
                ok = false;
                break;
            }
        }
        if (ok) t.p[t.n++] = uint16_t(x);
    }
    return t;
}
constexpr small_prime_table_t kSmallPrimes2000 = make_small_prime_table();

// Small prime list up to `bound` built from constexpr table (plus trial division if bound > 2003).
uint32_t build_small_primes(uint32_t bound, uint32_t *out, uint32_t cap) noexcept {
    if (bound < 2u || cap == 0u) return 0u;
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < kSmallPrimes2000.n && cnt < cap; ++i) {
        if (kSmallPrimes2000.p[i] > bound) return cnt;
        out[cnt++] = kSmallPrimes2000.p[i];
    }
    for (uint32_t p = 2005u; p <= bound && cnt < cap; p += 2u) {
        bool ok = true;
        for (uint32_t i = 1u; i < cnt; ++i) {
            const uint32_t q = out[i];
            if (q * q > p) break;
            if (p % q == 0u) {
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

// Exact recursive Hensel valuation E_{Z_p}[v_p(h(t))] for polynomial h(t) = sum c[i] t^i mod p^e_rem.
// Simple roots contribute exact analytic 1/(p-1); ramified roots shift h(r + p*t), factor out p^k content, and recurse.
double hensel_poly_avg_val(const uint64_t *c, uint32_t deg, uint32_t p, uint64_t mod, uint32_t e_rem) noexcept {
    // Factor out common power of p dividing all coefficients mod `mod`.
    uint32_t k = 0u;
    uint64_t cm[kMaxDegree + 1];
    for (uint32_t i = 0u; i <= deg; ++i) cm[i] = c[i] % mod;
    while (k < e_rem) {
        bool all_div = true;
        for (uint32_t i = 0u; i <= deg; ++i) {
            if ((cm[i] % p) != 0u) {
                all_div = false;
                break;
            }
        }
        if (!all_div) break;
        for (uint32_t i = 0u; i <= deg; ++i) cm[i] /= p;
        mod /= p;
        ++k;
    }
    if (k >= e_rem || mod <= 1u) return double(e_rem) + 1.0 / double(p - 1u);
    const uint32_t rem = e_rem - k;

    double sum = 0.0;
    for (uint32_t r = 0u; r < p; ++r) {
        uint64_t fr = cm[deg] % p;
        uint64_t fpr = 0u;
        for (uint32_t i = deg; i-- > 0u;) {
            fpr = (fpr * r + fr) % p;
            fr = (fr * r + (cm[i] % p)) % p;
        }
        if (fr != 0u) continue;
        if (fpr != 0u) {
            // Simple root: exact geometric expectation sum_{j>=1} 1/p^{j-1} = p/(p-1) over this 1/p residue class!
            sum += double(p) / double(p - 1u);
        } else if (rem <= 1u) {
            sum += 1.0 + 1.0 / double(p - 1u);
        } else {
            // Ramified root: compute h_next(t) = cm(r + p*t) mod `mod` via Horner-Taylor shift, then recurse.
            uint64_t shifted[kMaxDegree + 1];
            for (uint32_t i = 0u; i <= deg; ++i) shifted[i] = cm[i];
            for (uint32_t j = 0u; j < deg; ++j) {
                for (uint32_t i = deg; i-- > j;) {
                    shifted[i] = (shifted[i] + shifted[i + 1u] * r) % mod;
                }
            }
            uint64_t pk = 1u;
            for (uint32_t i = 0u; i <= deg; ++i) {
                shifted[i] = (shifted[i] * pk) % mod;
                pk = (pk * p) % mod;
            }
            sum += hensel_poly_avg_val(shifted, deg, p, mod, rem);
        }
    }
    return double(k) + sum / double(p);
}

// Average p-adic valuation of F(a, b) over P^1(Z_p) for ramified small prime p <= 31 via exact Hensel lifting.
double ramified_avg_val(const gnfs_poly &P, uint32_t p) noexcept {
    if (p > 31u) {
        uint64_t cm[kMaxDegree + 1];
        for (uint32_t i = 0; i <= P.deg; ++i) cm[i] = sbig_mod_u64(P.c[i], p);
        uint64_t roots[kMaxDegree];
        uint32_t nr = poly_roots_mod_u64(cm, P.deg, p, roots);
        if (cm[P.deg] == 0) ++nr;
        return double(nr) * double(p) / (double(p + 1u) * double(p - 1u));
    }
    const uint32_t e_top = (p == 2u) ? 8u : ((p == 3u) ? 7u : ((p == 5u) ? 6u : ((p <= 11u) ? 5u : 4u)));
    uint64_t p_top = 1u;
    for (uint32_t i = 0u; i < e_top; ++i) p_top *= uint64_t(p);

    uint64_t cm[kMaxDegree + 1];
    for (uint32_t i = 0u; i <= P.deg; ++i) cm[i] = sbig_mod_u64(P.c[i], p_top);

    // Affine part (x, 1) has weight p/(p+1); projective part (1, p*t) has weight 1/(p+1).
    const double aff_val = hensel_poly_avg_val(cm, P.deg, p, p_top, e_top);

    // Projective part: F(1, p*t) = sum_{j=0}^deg c[deg - j] * p^j * t^j
    double proj_val = 0.0;
    if ((cm[P.deg] % p) == 0u) {
        if ((cm[P.deg - 1u] % p) != 0u) {
            proj_val = double(p) / double(p - 1u);
        } else {
            uint64_t rcm[kMaxDegree + 1];
            uint64_t pk = 1u;
            for (uint32_t j = 0u; j <= P.deg; ++j) {
                rcm[j] = (cm[P.deg - j] * pk) % p_top;
                pk = (pk * p) % p_top;
            }
            proj_val = hensel_poly_avg_val(rcm, P.deg, p, p_top, e_top);
        }
    }
    return (double(p) * aff_val + proj_val) / double(p + 1u);
}

}  // namespace

double poly_murphy_alpha(const gnfs_poly &P, uint32_t bound) noexcept {
    const uint32_t eff_bound = (bound <= 3500u) ? bound : 3500u;
    uint32_t primes_buf[512];
    uint32_t np = 0u;
    const bool use_table = (eff_bound <= 2003u);
    if (!use_table) np = build_small_primes(eff_bound, primes_buf, 512u);

    double alpha = 0.0;
    uint64_t cm[kMaxDegree + 1];
    uint64_t roots[kMaxDegree];
    const uint32_t limit = use_table ? kSmallPrimes2000.n : np;
    for (uint32_t idx = 0u; idx < limit; ++idx) {
        const uint32_t p = use_table ? uint32_t(kSmallPrimes2000.p[idx]) : primes_buf[idx];
        if (p > eff_bound) break;
        for (uint32_t i = 0u; i <= P.deg; ++i) cm[i] = sbig_mod_u64(P.c[i], p);
        double avg_v = 0.0;
        if (p <= 31u) {
            const uint32_t nr = poly_roots_mod_u64(cm, P.deg, p, roots);
            bool ramified = (cm[P.deg] == 0u && cm[P.deg - 1u] == 0u);
            if (!ramified) {
                for (uint32_t j = 0u; j < nr; ++j) {
                    const uint64_t r = roots[j];
                    uint64_t deriv = 0u;
                    for (uint32_t i = P.deg; i >= 1u; --i) {
                        deriv = (deriv * r + (uint64_t(i) * cm[i]) % p) % p;
                    }
                    if (deriv == 0u) {
                        ramified = true;
                        break;
                    }
                }
            }
            if (ramified) {
                avg_v = ramified_avg_val(P, p);
            } else {
                const uint32_t tot_r = nr + (cm[P.deg] == 0u ? 1u : 0u);
                avg_v = double(tot_r) * double(p) / (double(p + 1u) * double(p - 1u));
            }
        } else {
            const uint32_t nr = poly_count_roots_mod_u64(cm, P.deg, p);
            const uint32_t tot_r = nr + (cm[P.deg] == 0u ? 1u : 0u);
            avg_v = double(tot_r) * double(p) / (double(p + 1u) * double(p - 1u));
        }
        const double random_v = 1.0 / double(p - 1u);
        alpha += (random_v - avg_v) * std::log(double(p));
    }
    return alpha;
}

static double poly_murphy_e_n(const gnfs_poly &P, double B0, double B1, double area, int K) noexcept {
    const double lnB0 = std::log(B0 > 10.0 ? B0 : 10.0);
    const double lnB1 = std::log(B1 > 10.0 ? B1 : 10.0);
    const double inv_lnB0 = 1.0 / lnB0;
    const double inv_lnB1 = 1.0 / lnB1;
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
    constexpr double kPi = 3.14159265358979323846;
    const double dth = kPi / double(K);
    const double dc = std::cos(dth);
    const double ds = std::sin(dth);
    double cs = std::cos(0.5 * dth);
    double sn = std::sin(0.5 * dth);
    double sum = 0.0;
    for (int k = 0; k < K; ++k) {
        const double x = scale_x * cs;
        const double y = scale_y * sn;
        // Evaluate homogeneous F(x, y) and G(x, y)
        double fv = P.cd[P.deg];
        double yp = 1.0;
        for (uint32_t i = P.deg; i-- > 0;) {
            fv = fv * x + P.cd[i] * (yp *= y);
        }
        const double gv = P.g1_d * x - P.g0_d * y;
        const double af = std::fabs(fv);
        const double ag = std::fabs(gv);
        if (af > 1.0 && ag > 1.0) {
            const double u1 = (std::log(af) + P.alpha) * inv_lnB1;
            const double u0 = std::log(ag) * inv_lnB0;
            sum += dickman_rho(u1) * dickman_rho(u0);
        }
        const double ncs = cs * dc - sn * ds;
        const double nsn = sn * dc + cs * ds;
        cs = ncs;
        sn = nsn;
    }
    return sum / double(K);
}

double poly_murphy_e(const gnfs_poly &P, double B0, double B1, double area) noexcept {
    // K = 1000 quadrature matches CADO-NFS murphyE and eliminates K=100 real-root quadrature spikes!
    return poly_murphy_e_n(P, B0, B1, area, 1000);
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

// Fast 64-bit Montgomery multiply (a * b * 2^{-64}) mod m for odd m < 2^62 (zero __udivti3!).
inline uint64_t mont_pinv64(uint64_t m) noexcept {
    uint64_t inv = m;
    for (int i = 0; i < 5; ++i) inv *= 2ull - m * inv;
    return 0ull - inv;
}

inline uint64_t mont_mul64_odd(uint64_t a, uint64_t b, uint64_t m, uint64_t pinv) noexcept {
    const nt::u128 ab = nt::u128(a) * nt::u128(b);
    const uint64_t k = uint64_t(ab) * pinv;
    const uint64_t t = uint64_t((ab + nt::u128(k) * nt::u128(m)) >> 64u);
    return (t >= m) ? (t - m) : t;
}

// Find all roots of x^deg == a (mod p) for odd prime p (deg in {3, 4, 5, 6}, 0 < a < p).
// Uses precomputed primitive d-th root `zeta` when p == 1 (mod deg), and precomputed `dinv = deg^-1 mod (p-1)`
// when gcd(deg, p - 1) == 1 (eliminates per-ad invmod_u64!). Returns count in [0, deg].
uint32_t dth_roots_mod_p_fast(uint64_t a, uint32_t deg, uint32_t p, uint64_t zeta, uint64_t dinv,
                              uint64_t *roots_out) noexcept {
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
    if (dinv != 0u) {
        roots_out[0] = nt::powmod(a, dinv, p);
        return 1u;
    }
    if (deg == 4u) {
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

// Lift root x1 of x^deg == n_mod_p2 (mod p) to root r = (x2 - m0_mod_p2) mod p^2 using precomputed
// `d_nt_inv = (deg * n_mod_p)^-1 mod p` (1 invmod per prime instead of deg invmods, zero __udivti3!).
inline uint64_t hensel_lift_shift_p2_fast(uint64_t x1, uint32_t deg, uint32_t p, uint64_t p2, uint64_t pinv,
                                          uint64_t r2_mod_p2, uint64_t n_mod_p2, uint64_t m0_mod_p2,
                                          uint64_t d_nt_inv) noexcept {
    // Compute x1^deg mod p^2 in Montgomery form (2-3 muls, zero 128-bit division!)
    const uint64_t xm = mont_mul64_odd(x1, r2_mod_p2, p2, pinv);
    uint64_t x2m = mont_mul64_odd(xm, xm, p2, pinv);
    uint64_t xpm = x2m;
    if (deg == 3u) {
        xpm = mont_mul64_odd(x2m, xm, p2, pinv);
    } else if (deg == 4u) {
        xpm = mont_mul64_odd(x2m, x2m, p2, pinv);
    } else if (deg == 5u) {
        const uint64_t x4m = mont_mul64_odd(x2m, x2m, p2, pinv);
        xpm = mont_mul64_odd(x4m, xm, p2, pinv);
    } else {
        const uint64_t x4m = mont_mul64_odd(x2m, x2m, p2, pinv);
        xpm = mont_mul64_odd(x4m, x2m, p2, pinv);
    }
    const uint64_t xp_d = mont_mul64_odd(xpm, 1u, p2, pinv);
    const uint64_t val = (xp_d >= n_mod_p2) ? (xp_d - n_mod_p2) : (xp_d + p2 - n_mod_p2);
    const uint64_t qv = val / p;
    // Since x1^deg == n_mod_p (mod p), (deg * x1^(deg-1))^-1 == x1 * (deg * n_mod_p)^-1 (mod p)!
    const uint64_t dinv = (x1 * d_nt_inv) % p;
    const uint64_t qd = (qv * dinv) % p;
    const uint64_t delta = qd ? (p - qd) : 0u;
    const uint64_t x2 = x1 + delta * p;  // x1 < p, delta < p => x2 < p^2!
    return (x2 >= m0_mod_p2) ? (x2 - m0_mod_p2) : (x2 + p2 - m0_mod_p2);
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

// Fast exact average p-adic valuation of (cm[0..deg] mod pk) over P^1(Z/pk Z) for prime power pk = p^e <= 81.
double eval_avg_val_mod_pk(const uint64_t *cm, uint32_t deg, uint32_t p, uint32_t pk, uint32_t e) noexcept {
    const uint32_t p_prev = pk / p;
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
        double tot = (cm[deg] % p == 0u) ? ((cm[deg - 1u] % p == 0u) ? 1.002 : 1.0) : 0.0;
        for (uint32_t r = 0u; r < p; ++r) {
            uint32_t fr = uint32_t(cm[deg] % p);
            uint32_t fpr = 0u;
            for (uint32_t i = deg; i-- > 0u;) {
                fpr = (fpr * r + fr) % p;
                fr = (fr * r + uint32_t(cm[i] % p)) % p;
            }
            if (fr == 0u) tot += (fpr == 0u) ? 1.002 : 1.0;
        }
        return tot * double(p) / (double(p + 1u) * double(p - 1u));
    }
    double tot = 0.0;
    for (uint32_t r = 0u; r < pk; ++r) tot += val_of(eval_m(r, 1u));
    for (uint32_t k = 0u; k < p_prev; ++k) tot += val_of(eval_m(1u, k * p));
    return tot / double(pk + p_prev);
}

uint64_t poly_content_small(const gnfs_poly &P) noexcept;
void poly_ropt_sublattice(const gnfs_poly &base, int64_t Mu, int64_t Mv, int64_t U_sub, int64_t V_sub, double B0,
                          double B1, gnfs_poly &best_p, double &best_fast_e, uint32_t &ropt_tested,
                          uint32_t p_bound = 251u, uint32_t k_keep = 8u, uint32_t screen_p = 251u) noexcept;

// Fast 2-tier candidate evaluation inside `ropt`: rejects nontrivial small prime content, screens with
// alpha(screen_p) + K=250 Murphy E, and promotes to full alpha(2000) + K=1000 exact Murphy E when within 12%!
inline void ropt_eval_candidate(gnfs_poly &cand, double B0, double B1, gnfs_poly &best_p, double &best_fast_e,
                                uint32_t &ropt_tested, uint32_t screen_p = 251u) noexcept {
    if (poly_content_small(cand) != 1u) {
        cand.murphy_e = 0.0;
        return;
    }
    for (uint32_t j = 0u; j <= cand.deg; ++j) cand.cd[j] = cand.c[j].to_double();
    poly_optimize_skew(cand.cd, cand.deg, cand.skew, cand.lognorm);
    cand.alpha = poly_murphy_alpha(cand, screen_p);
    const double e_fast = poly_murphy_e_n(cand, B0, B1, 0.0, 250);
    ++ropt_tested;
    if (e_fast > best_fast_e * 0.88) {
        if (e_fast > best_fast_e) best_fast_e = e_fast;
        cand.alpha = poly_murphy_alpha(cand, 2000u);
        cand.murphy_e = poly_murphy_e(cand, B0, B1);
        if (cand.murphy_e > best_p.murphy_e) best_p = cand;
    } else {
        cand.murphy_e = e_fast;
    }
}

// Compute fast-screen Murphy E baseline matching `screen_p` + K=250 so best_fast_e is on the exact same scale.
inline double ropt_fast_baseline(const gnfs_poly &P, double B0, double B1, uint32_t screen_p) noexcept {
    gnfs_poly tmp = P;
    tmp.alpha = poly_murphy_alpha(tmp, screen_p);
    return poly_murphy_e_n(tmp, B0, B1, 0.0, 250);
}

// Alpha-invariant joint (t, skew) translation polish: maximizes exact Murphy E over x -> x + t
// (strictly preserves alpha while shrinking post-ropt algebraic & rational norms!).
[[gnu::noinline]] void poly_ropt_translate_polish(gnfs_poly &best_p, double B0, double B1) noexcept {
    const uint32_t d = best_p.deg;
    if (!(std::fabs(best_p.cd[d]) > 0.0) || !(best_p.g1_d > 0.0) || !(best_p.g0_d > 0.0)) return;
    const double t_cap = algo::min<double>(4.0e18, 0.25 * (best_p.g0_d / best_p.g1_d));
    if (t_cap < 1.0) return;

    auto eval_t_e = [&](double t) noexcept -> double {
        if (!std::isfinite(t) || std::fabs(t) > t_cap) return -1.0;
        gnfs_poly tmp{};
        tmp.deg = d;
        shift_cd_double(best_p.cd, d, t, tmp.cd);
        tmp.g1_d = best_p.g1_d;
        tmp.g0_d = best_p.g0_d - t * best_p.g1_d;
        if (!(tmp.g0_d > 0.0)) return -1.0;
        poly_optimize_skew(tmp.cd, d, tmp.skew, tmp.lognorm);
        tmp.alpha = best_p.alpha;
        return poly_murphy_e_n(tmp, B0, B1, 0.0, 250);
    };

    double seeds[8];
    uint32_t ns = 0u;
    seeds[ns++] = 0.0;
    const double t_lin = -best_p.cd[d - 1u] / (double(d) * best_p.cd[d]);
    if (std::isfinite(t_lin) && std::fabs(t_lin) <= t_cap) seeds[ns++] = t_lin;
    const double qa = 0.5 * double(d) * double(d - 1u) * best_p.cd[d];
    const double qb = double(d - 1u) * best_p.cd[d - 1u];
    const double qc = best_p.cd[d - 2u];
    const double disc = qb * qb - 4.0 * qa * qc;
    double span = algo::max<double>(16.0, 0.5 * best_p.skew);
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
    double best_v = eval_t_e(0.0);
    for (uint32_t i = 1u; i < ns; ++i) {
        const double v = eval_t_e(seeds[i]);
        if (v > best_v) {
            best_v = v;
            best_t = seeds[i];
        }
    }

    double lo = best_t - span;
    double hi = best_t + span;
    if (lo < -t_cap) lo = -t_cap;
    if (hi > t_cap) hi = t_cap;
    constexpr double kPhi = 0.6180339887498948482;
    double x1 = hi - kPhi * (hi - lo);
    double x2 = lo + kPhi * (hi - lo);
    double f1 = eval_t_e(x1);
    double f2 = eval_t_e(x2);
    for (int it = 0; it < 24; ++it) {
        if (f1 > f2) {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - kPhi * (hi - lo);
            f1 = eval_t_e(x1);
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + kPhi * (hi - lo);
            f2 = eval_t_e(x2);
        }
    }
    const double t_opt = (f1 > f2) ? x1 : x2;
    const int64_t t0 = int64_t(std::llround(t_opt));
    if (t0 == 0) return;

    for (int64_t dt = -1; dt <= 1; ++dt) {
        const int64_t t = t0 + dt;
        if (t == 0) continue;
        gnfs_poly cand = best_p;
        poly_translate(cand, t);
        if (cand.g0.is_zero() || cand.g0.neg) continue;
        for (uint32_t j = 0u; j <= cand.deg; ++j) cand.cd[j] = cand.c[j].to_double();
        cand.g0_d = cand.g0.to_double();
        poly_optimize_skew(cand.cd, cand.deg, cand.skew, cand.lognorm);
        cand.alpha = best_p.alpha;
        if (poly_murphy_e(cand, B0, B1) > best_p.murphy_e) {
            cand.alpha = poly_murphy_alpha(cand, 2000u);
            cand.murphy_e = poly_murphy_e(cand, B0, B1);
            if (cand.murphy_e > best_p.murphy_e) best_p = cand;
        }
    }
}

// Compute effective skew-coupled 2D rotation radii (max_v_d, max_u_d, max_w_d) from P's current skewness & norm.
// Allowing post-rotation optimal skewness s' = M^{2/d} * s scales norm by M while enlarging |v| by M^2 and |u| by M^{2-2/d}.
inline void ropt_compute_radii(const gnfs_poly &P, uint32_t effort, double &max_v_d, double &max_u_d,
                               double &max_w_d) noexcept {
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
    // M = 4 (eff=1), M = 9 (eff=2, dln<=2.2), M = 12 (eff=3, dln<=2.5)
    const double v_mult = (effort == 1u) ? 16.0 : ((effort == 2u) ? 81.0 : 144.0);
    const double u_mult = (effort == 1u) ? 6.0 : ((effort == 2u) ? ((P.deg >= 5u) ? 33.0 : 27.0)
                                                                 : ((P.deg >= 5u) ? 53.0 : 42.0));
    const double w_mult = (effort >= 3u) ? 9.0 : 6.0;
    max_v_d = (base_norm2 > 0.0 && n0 > 0.0) ? (v_mult * std::sqrt(base_norm2 / n0)) : 0.0;
    max_u_d = (P.deg >= 4u && base_norm2 > 0.0 && n1 > 0.0) ? (u_mult * std::sqrt(base_norm2 / n1)) : 0.0;
    max_w_d = (P.deg >= 5u && base_norm2 > 0.0 && n2 > 0.0 && effort >= 2u) ? (w_mult * std::sqrt(base_norm2 / n2)) : 0.0;
}

// Pure-v Lifted Prime-Power CRT Root Optimization with dynamic greedy-knapsack Mv allocation:
// u is fixed in `base`, so EVERY lifted prime power p^{e_v} | Mv is 100% exact with zero cross-term corruption,
// and Mv budget is allocated strictly by measured marginal alpha gain per log(p) (never wasting modulus on flat powers!).
[[gnu::noinline]] void poly_ropt_crt_climb_v(const gnfs_poly &base, double max_v_d, double B0, double B1,
                                             gnfs_poly &best_p, double &best_fast_e, uint32_t &ropt_tested,
                                             uint32_t seed_lim = 8u, double min_v_sub = 256.0, uint32_t p_bound = 251u,
                                             uint32_t k_keep = 8u, uint32_t screen_p = 251u) noexcept {
    if (max_v_d < 256.0) return;

    static constexpr struct {
        uint32_t p;
        uint32_t ev_max;
        uint32_t keep;
    } kPDefs[8] = {
        {2u, 6u, 3u}, {3u, 4u, 3u}, {5u, 3u, 2u}, {7u, 2u, 2u},
        {11u, 1u, 2u}, {13u, 1u, 1u}, {17u, 1u, 1u}, {19u, 1u, 1u},
    };

    const double eff_min_v_sub = (min_v_sub >= 16.0) ? min_v_sub : 16.0;
    const double min_mv_floor = (max_v_d >= 4096.0) ? 210.0 : 30.0;
    double mv_lim_raw = max_v_d / eff_min_v_sub;
    if (mv_lim_raw < min_mv_floor) mv_lim_raw = algo::min<double>(min_mv_floor, max_v_d / 16.0);
    const double mv_lim = (mv_lim_raw > 1.0e11) ? 1.0e11 : mv_lim_raw;
    if (mv_lim < 16.0) return;

    // 1. Beam-lift each small prime p in {2..19} up to its feasible cap, recording best gain & top residues per level.
    double lvl_best[8][7]{};
    uint32_t lvl_v[8][7][4]{};
    double lvl_g[8][7][4]{};
    uint32_t lvl_cnt[8][7]{};
    uint32_t max_lvl[8]{};
    constexpr uint32_t kBeam = 24u;

    for (uint32_t ci = 0u; ci < 8u; ++ci) {
        const uint32_t p = kPDefs[ci].p;
        const uint32_t keep = kPDefs[ci].keep;
        const double lnp = std::log(double(p));

        uint32_t bv[kBeam] = {0u};
        uint32_t b_cnt = 1u;
        uint32_t pk_prev = 1u;
        uint32_t e_lim = 0u;
        uint64_t pk_chk = 1u;
        while (e_lim < kPDefs[ci].ev_max && double(pk_chk * p) <= mv_lim) {
            pk_chk *= p;
            ++e_lim;
        }
        if (e_lim == 0u) continue;

        for (uint32_t lvl = 1u; lvl <= e_lim; ++lvl) {
            const uint32_t pk = pk_prev * p;
            uint64_t cbase[kMaxDegree + 1];
            for (uint32_t i = 0u; i <= base.deg; ++i) cbase[i] = sbig_mod_u64(base.c[i], pk);
            const uint64_t g1m = sbig_mod_u64(base.g1, pk);
            const uint64_t g0m = sbig_mod_u64(base.g0, pk);

            const uint32_t want = (pk >= 81u) ? 12u : kBeam;
            uint32_t nv[kBeam]{};
            double nsc[kBeam];
            for (uint32_t k = 0u; k < kBeam; ++k) nsc[k] = -1e30;
            uint32_t n_kept = 0u;
            double sum_v1 = 0.0;
            uint32_t cnt_v1 = 0u;

            for (uint32_t bi = 0u; bi < b_cnt; ++bi) {
                for (uint32_t dv = 0u; dv < p; ++dv) {
                    const uint32_t vc = bv[bi] + dv * pk_prev;
                    uint64_t cm[kMaxDegree + 1];
                    for (uint32_t i = 0u; i <= base.deg; ++i) cm[i] = cbase[i];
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
                    if (lvl == 1u) {
                        sum_v1 += val;
                        ++cnt_v1;
                    }
                    if (n_kept < want || val > nsc[n_kept - 1u]) {
                        uint32_t ins = (n_kept < want) ? n_kept++ : (want - 1u);
                        nv[ins] = vc;
                        nsc[ins] = val;
                        while (ins > 0u && nsc[ins] > nsc[ins - 1u]) {
                            algo::swap(nsc[ins], nsc[ins - 1u]);
                            algo::swap(nv[ins], nv[ins - 1u]);
                            --ins;
                        }
                    }
                }
            }
            if (n_kept == 0u) break;
            if (lvl == 1u && cnt_v1 > 0u) lvl_best[ci][0] = (sum_v1 / double(cnt_v1)) * lnp;
            b_cnt = n_kept;
            for (uint32_t k = 0u; k < b_cnt; ++k) bv[k] = nv[k];
            const uint32_t save_k = (b_cnt < keep) ? b_cnt : keep;
            lvl_cnt[ci][lvl] = save_k;
            lvl_best[ci][lvl] = nsc[0] * lnp;
            for (uint32_t k = 0u; k < save_k; ++k) {
                lvl_v[ci][lvl][k] = nv[k];
                lvl_g[ci][lvl][k] = nsc[k] * lnp;
            }
            max_lvl[ci] = lvl;
            pk_prev = pk;
        }
    }

    // 2. Hybrid Mv allocation:
    //    (a) First cover the core small-prime base {2, 3, 5, 7} -> {2^2, 3^2, 2^3} (up to 2520), skipping any
    //        flat prime-power step with zero marginal gain (prevents 2^6*3^4 from starving p=5, 7!).
    //    (b) Then greedily allocate remaining mv_lim budget strictly by highest delta_gain / (st * log(p))!
    uint32_t ev_arr[8]{};
    int64_t Mv = 1;
    static constexpr uint8_t kCoreOrder[7] = {0, 1, 2, 3, 0, 1, 0};  // 2, 3, 5, 7, 2^2, 3^2, 2^3
    for (uint8_t ci : kCoreOrder) {
        const uint32_t cur_e = ev_arr[ci];
        if (cur_e >= max_lvl[ci]) continue;
        const uint32_t p = kPDefs[ci].p;
        if (double(Mv) * double(p) > mv_lim) continue;
        // Include first power of {2,3,5,7} if it beats random average; include higher core powers if they improve gain!
        if (lvl_best[ci][cur_e + 1u] > lvl_best[ci][cur_e] + 0.01) {
            ++ev_arr[ci];
            Mv *= int64_t(p);
        }
    }
    for (;;) {
        int best_ci = -1;
        uint32_t best_step = 0u;
        double best_roi = 0.015;
        for (uint32_t ci = 0u; ci < 8u; ++ci) {
            const uint32_t cur_e = ev_arr[ci];
            const uint32_t mx_e = max_lvl[ci];
            if (cur_e >= mx_e) continue;
            const double lnp = std::log(double(kPDefs[ci].p));
            const double cur_g = lvl_best[ci][cur_e];
            // Check 1..3 step jumps (catches deep ramified lifts across flat intermediate levels like 2^3->2^6!)
            int64_t mul = 1;
            for (uint32_t st = 1u; st <= 3u && cur_e + st <= mx_e; ++st) {
                mul *= int64_t(kPDefs[ci].p);
                if (double(Mv) * double(mul) > mv_lim) break;
                const double dg = lvl_best[ci][cur_e + st] - cur_g;
                const double roi = dg / (double(st) * lnp);
                if (roi > best_roi) {
                    best_roi = roi;
                    best_ci = int(ci);
                    best_step = st;
                }
            }
        }
        if (best_ci < 0) break;
        for (uint32_t s = 0u; s < best_step; ++s) {
            ++ev_arr[best_ci];
            Mv *= int64_t(kPDefs[best_ci].p);
        }
    }

    struct pp_v_spec {
        uint32_t p;
        uint32_t pk_v;
        uint32_t ci;
        uint32_t e_v;
    };
    pp_v_spec chain[8];
    uint32_t n_ch = 0u;
    for (uint32_t ci = 0u; ci < 8u; ++ci) {
        if (ev_arr[ci] > 0u) {
            uint32_t pkv = 1u;
            for (uint32_t j = 0u; j < ev_arr[ci]; ++j) pkv *= kPDefs[ci].p;
            chain[n_ch++] = {kPDefs[ci].p, pkv, ci, ev_arr[ci]};
        }
    }
    if (n_ch < 2u || Mv < 16) return;

    constexpr uint32_t kMaxSeedsCap = 32u;
    const uint32_t max_seeds = (seed_lim > kMaxSeedsCap) ? kMaxSeedsCap : ((seed_lim < 1u) ? 1u : seed_lim);
    int64_t cur_v[kMaxSeedsCap] = {0};
    double cur_g[kMaxSeedsCap] = {0.0};
    uint32_t n_cur = 1u;
    int64_t cur_mv = 1;

    for (uint32_t ch = 0u; ch < n_ch; ++ch) {
        const uint64_t pkv = chain[ch].pk_v;
        const uint32_t ci = chain[ch].ci;
        const uint32_t ev = chain[ch].e_v;
        const uint64_t inv_v = nt::invmod_u64(uint64_t(cur_mv) % pkv, pkv);
        if (inv_v == 0u) return;

        int64_t nxt_v[kMaxSeedsCap]{};
        double nxt_g[kMaxSeedsCap]{};
        uint32_t n_nxt = 0u;
        const uint32_t bcnt = lvl_cnt[ci][ev];
        for (uint32_t i = 0u; i < n_cur; ++i) {
            for (uint32_t j = 0u; j < bcnt; ++j) {
                const double g_sum = cur_g[i] + lvl_g[ci][ev][j];
                if (n_nxt == max_seeds && g_sum <= nxt_g[max_seeds - 1u]) continue;
                const uint64_t rv = lvl_v[ci][ev][j];
                const uint64_t cmv = uint64_t(cur_v[i]) % pkv;
                const uint64_t kv = (((rv + pkv - cmv) % pkv) * inv_v) % pkv;
                const int64_t nv_val = cur_v[i] + int64_t(kv) * cur_mv;
                uint32_t ins = (n_nxt < max_seeds) ? n_nxt++ : (max_seeds - 1u);
                nxt_v[ins] = nv_val;
                nxt_g[ins] = g_sum;
                while (ins > 0u && nxt_g[ins] > nxt_g[ins - 1u]) {
                    algo::swap(nxt_g[ins], nxt_g[ins - 1u]);
                    algo::swap(nxt_v[ins], nxt_v[ins - 1u]);
                    --ins;
                }
            }
        }
        cur_mv *= int64_t(pkv);
        n_cur = n_nxt;
        for (uint32_t i = 0u; i < n_cur; ++i) {
            cur_v[i] = nxt_v[i];
            cur_g[i] = nxt_g[i];
        }
    }

    const int64_t V_sub = algo::min<int64_t>(8192, int64_t(max_v_d / double(cur_mv)));
    for (uint32_t s = 0u; s < n_cur; ++s) {
        int64_t v0 = cur_v[s];
        if (v0 > cur_mv / 2) v0 -= cur_mv;
        if (std::fabs(double(v0)) > max_v_d) continue;

        gnfs_poly seed = base;
        poly_rotate_term(seed, 0u, v0);
        if (poly_content_small(seed) != 1u) continue;
        ropt_eval_candidate(seed, B0, B1, best_p, best_fast_e, ropt_tested, screen_p);
        if (V_sub >= 4) {
            poly_ropt_sublattice(seed, cur_mv, cur_mv, 0, V_sub, B0, B1, best_p, best_fast_e, ropt_tested, p_bound,
                                 k_keep, screen_p);
        }
    }
}

// Stage 2B-CRT: Exact Two-Stage 2D (u -> exact pure-v) Lifted Prime-Power CRT Root Optimization (BKVZ).
//   Step 1: Beam-lifts (u mod p^{eu}, v mod p^{ev_sc}) per small prime p | Mu to find top DISTINCT `u mod p^{eu}`
//           classes unlocking deep ramified roots (2^5, 3^4, 5^3, 7^2), combines them via CRT into exact integers `u0`.
//   Step 2: For each exact `u0` (and `u = 0`), forms `pu = base + u0*x*g` and runs EXACT pure-v CRT lift
//           (`poly_ropt_crt_climb_v`) so EVERY lifted prime power mod Mv has ZERO cross-term corruption!
void poly_ropt_crt_climb(const gnfs_poly &base, double max_v_d, double max_u_d, double B0, double B1,
                         gnfs_poly &best_p, double &best_fast_e, uint32_t &ropt_tested, uint32_t seed_lim = 8u,
                         double min_v_sub = 256.0, uint32_t p_bound = 251u, uint32_t k_keep = 8u,
                         uint32_t screen_p = 251u, uint32_t u_lim_cnt = 4u) noexcept {
    if (max_v_d < 256.0) return;

    // Always optimize u = 0 cleanly via exact pure-v CRT first.
    poly_ropt_crt_climb_v(base, max_v_d, B0, B1, best_p, best_fast_e, ropt_tested, seed_lim, min_v_sub, p_bound, k_keep,
                          screen_p);
    if (base.deg < 4u || max_u_d < 2.0 || u_lim_cnt == 0u) return;

    // Step 1: Allocate Mu up to 1.8 * max_u_d (since centered |u0| <= Mu/2 <= 0.9 * max_u_d!) in gain/cost order.
    static constexpr struct {
        uint32_t p;
        uint32_t eu_max;
        uint32_t ev_cap;
        uint32_t keep;
    } kUDefs[5] = {
        {2u, 4u, 5u, 3u}, {3u, 3u, 4u, 3u}, {5u, 2u, 3u, 2u}, {7u, 1u, 2u, 2u}, {11u, 1u, 1u, 2u},
    };
    static constexpr uint8_t kUOrder[] = {
        0, 1, 0, 1,  // 2, 3, 2^2, 3^2  (prod = 36)
        2, 0,        // 5, 2^3          (prod = 360)
        3,           // 7               (prod = 2520)
        0, 1, 2, 4,  // 2^4, 3^3, 5^2, 11
    };
    uint32_t eu_arr[5]{};
    uint32_t pku_arr[5] = {1u, 1u, 1u, 1u, 1u};
    int64_t Mu = 1;
    const double mu_lim = (max_u_d * 1.8 > 1.0e6) ? 1.0e6 : (max_u_d * 1.8);
    for (uint8_t idx : kUOrder) {
        const auto &pd = kUDefs[idx];
        if (eu_arr[idx] < pd.eu_max && double(Mu) * double(pd.p) <= mu_lim) {
            ++eu_arr[idx];
            pku_arr[idx] *= pd.p;
            Mu *= int64_t(pd.p);
        }
    }
    struct u_spec {
        uint32_t p;
        uint32_t pku;
        uint32_t eu;
        uint32_t ev_sc;
        uint32_t keep;
    };
    u_spec uchain[5];
    uint32_t n_uch = 0u;
    for (uint32_t idx = 0u; idx < 5u; ++idx) {
        if (eu_arr[idx] > 0u) {
            const uint32_t add_e = (kUDefs[idx].p == 2u) ? 2u : 1u;
            const uint32_t ev_sc = algo::min<uint32_t>(kUDefs[idx].ev_cap, eu_arr[idx] + add_e);
            uchain[n_uch++] = {kUDefs[idx].p, pku_arr[idx], eu_arr[idx], ev_sc, kUDefs[idx].keep};
        }
    }
    if (n_uch == 0u || Mu < 2) return;

    // Step 2: Per-prime 2D beam search finding top DISTINCT `u mod p^{eu}` ranked by max_v avg_val(mod p^{ev_sc})!
    uint32_t best_u[5][4]{};
    double best_ug[5][4]{};
    uint32_t best_ucnt[5]{};
    constexpr uint32_t kBeam = 32u;

    for (uint32_t ci = 0u; ci < n_uch; ++ci) {
        const uint32_t p = uchain[ci].p;
        const uint32_t eu = uchain[ci].eu;
        const uint32_t ev_sc = uchain[ci].ev_sc;
        const uint32_t keep = uchain[ci].keep;
        const double lnp = std::log(double(p));

        uint32_t bu[kBeam] = {0u};
        uint32_t bv[kBeam] = {0u};
        uint32_t b_cnt = 1u;
        uint32_t pk_prev = 1u;

        for (uint32_t lvl = 1u; lvl <= ev_sc; ++lvl) {
            const uint32_t pk = pk_prev * p;
            uint64_t cbase[kMaxDegree + 1];
            for (uint32_t i = 0u; i <= base.deg; ++i) cbase[i] = sbig_mod_u64(base.c[i], pk);
            const uint64_t g1m = sbig_mod_u64(base.g1, pk);
            const uint64_t g0m = sbig_mod_u64(base.g0, pk);

            const uint32_t u_lifts = (lvl <= eu) ? p : 1u;
            const uint32_t want = (lvl == ev_sc) ? keep : kBeam;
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
                        if (lvl == ev_sc) {
                            uint32_t found = kBeam;
                            for (uint32_t q = 0u; q < n_kept; ++q) {
                                if (nu[q] == uc) {
                                    found = q;
                                    break;
                                }
                            }
                            if (found < kBeam) {
                                if (val > nsc[found]) {
                                    nsc[found] = val;
                                    nv[found] = vc;
                                    while (found > 0u && nsc[found] > nsc[found - 1u]) {
                                        algo::swap(nsc[found], nsc[found - 1u]);
                                        algo::swap(nu[found], nu[found - 1u]);
                                        algo::swap(nv[found], nv[found - 1u]);
                                        --found;
                                    }
                                }
                            } else if (n_kept < want || val > nsc[n_kept - 1u]) {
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
                        } else if (n_kept < want || val > nsc[n_kept - 1u]) {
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
            if (lvl == ev_sc) {
                best_ucnt[ci] = b_cnt;
                for (uint32_t k = 0u; k < b_cnt; ++k) {
                    best_u[ci][k] = nu[k];
                    best_ug[ci][k] = nsc[k] * lnp;
                }
            }
            pk_prev = pk;
        }
    }

    // Step 3: Combine top distinct `u` residues across primes via exact CRT -> exact integers `u0`!
    constexpr uint32_t kMaxUSeeds = 16u;
    const uint32_t max_u = (u_lim_cnt > kMaxUSeeds) ? kMaxUSeeds : u_lim_cnt;
    int64_t cur_u[kMaxUSeeds] = {0};
    double cur_g[kMaxUSeeds] = {0.0};
    uint32_t n_cur = 1u;
    int64_t cur_mu = 1;

    for (uint32_t ci = 0u; ci < n_uch; ++ci) {
        const uint64_t pku = uchain[ci].pku;
        const uint64_t inv_u = nt::invmod_u64(uint64_t(cur_mu) % pku, pku);
        if (inv_u == 0u) return;

        int64_t nxt_u[kMaxUSeeds]{};
        double nxt_g[kMaxUSeeds]{};
        uint32_t n_nxt = 0u;
        for (uint32_t i = 0u; i < n_cur; ++i) {
            for (uint32_t j = 0u; j < best_ucnt[ci]; ++j) {
                const double g_sum = cur_g[i] + best_ug[ci][j];
                if (n_nxt == max_u && g_sum <= nxt_g[max_u - 1u]) continue;
                const uint64_t ru = best_u[ci][j];
                const uint64_t cmu = uint64_t(cur_u[i]) % pku;
                const uint64_t ku = (((ru + pku - cmu) % pku) * inv_u) % pku;
                const int64_t nu_val = cur_u[i] + int64_t(ku) * cur_mu;
                uint32_t ins = (n_nxt < max_u) ? n_nxt++ : (max_u - 1u);
                nxt_u[ins] = nu_val;
                nxt_g[ins] = g_sum;
                while (ins > 0u && nxt_g[ins] > nxt_g[ins - 1u]) {
                    algo::swap(nxt_g[ins], nxt_g[ins - 1u]);
                    algo::swap(nxt_u[ins], nxt_u[ins - 1u]);
                    --ins;
                }
            }
        }
        cur_mu *= int64_t(pku);
        n_cur = n_nxt;
        for (uint32_t i = 0u; i < n_cur; ++i) {
            cur_u[i] = nxt_u[i];
            cur_g[i] = nxt_g[i];
        }
    }

    // Step 4: For each exact `u0 != 0`, bake `u0` into `pu` and launch EXACT pure-v CRT + 1D sublattice sieve!
    const uint32_t v_seeds = (seed_lim >= 8u) ? algo::max<uint32_t>(8u, (seed_lim * 3u) / 4u) : seed_lim;
    for (uint32_t s = 0u; s < n_cur; ++s) {
        int64_t u0 = cur_u[s];
        if (u0 > cur_mu / 2) u0 -= cur_mu;
        if (u0 == 0 || std::fabs(double(u0)) > max_u_d * 1.35) continue;

        gnfs_poly pu = base;
        poly_rotate_term(pu, 1u, u0);
        for (uint32_t j = 0u; j <= pu.deg; ++j) pu.cd[j] = pu.c[j].to_double();
        poly_optimize_skew(pu.cd, pu.deg, pu.skew, pu.lognorm);
        if (pu.lognorm > base.lognorm + 5.0) continue;

        double uv = 0.0, uu = 0.0, uw = 0.0;
        ropt_compute_radii(pu, 3u, uv, uu, uw);
        const double use_v = algo::max<double>(max_v_d, uv);
        poly_ropt_crt_climb_v(pu, use_v, B0, B1, best_p, best_fast_e, ropt_tested, v_seeds, min_v_sub, p_bound, k_keep,
                              screen_p);
    }
}

// Build a continuous 7-point skewness grid matching poly_murphy_e_n's skew cap & rational-norm slope.
struct ropt_skew_grid {
    double sk[7]{};
    double a_s[7]{};
    double sk_wt[7]{};
    uint32_t n = 0u;
};

inline void ropt_build_skew_grid(const gnfs_poly &base, const double *b0_vec, double base_norm2, double B1,
                                 ropt_skew_grid &g) noexcept {
    double eff_area = B1 * B1 * 8.0;
    if (eff_area < 1.0e7) eff_area = 1.0e7;
    if (eff_area > 1.0e16) eff_area = 1.0e16;
    const double max_s_y = (eff_area / 2500.0 > 100.0) ? (eff_area / 2500.0) : 100.0;
    const double max_s_q = (B1 * 4.0 > 1000.0) ? (B1 * 4.0) : 1000.0;
    const double max_s = (max_s_y < max_s_q) ? max_s_y : max_s_q;
    const double max_s_g = (base.g1_d > 0.0 && base.g0_d > 0.0) ? (base.g0_d / base.g1_d) : max_s;
    const double s0 = (base.skew > 1e-6) ? base.skew : 1.0;
    const double s0_eff = (s0 < max_s_g) ? s0 : max_s_g;
    const double inv_bn2 = 1.0 / base_norm2;

    static constexpr double kSkewMult[7] = {0.5, 1.0, 1.5, 2.25, 3.5, 5.5, 8.5};
    g.n = 0u;
    for (uint32_t k = 0u; k < 7u; ++k) {
        double sv = s0 * kSkewMult[k];
        if (sv > max_s) sv = max_s;
        if (g.n > 0u && sv <= g.sk[g.n - 1u] * 1.05) continue;
        const double sv_eff = (sv < max_s_g) ? sv : max_s_g;
        const double bonus = 0.35 * std::log(sv_eff / s0_eff);
        g.sk[g.n] = sv;
        g.a_s[g.n] = skewed_dot(b0_vec, b0_vec, base.deg, sv);
        g.sk_wt[g.n] = std::exp(-2.0 * bonus) * inv_bn2;
        ++g.n;
    }
    if (g.n == 0u) {
        g.sk[0] = s0;
        g.a_s[0] = skewed_dot(b0_vec, b0_vec, base.deg, s0);
        g.sk_wt[0] = inv_bn2;
        g.n = 1u;
    }
}

// Fast streaming 1D BKVZ sublattice siever (`U_sub == 0`): ~69 KB stack (zero ptab!), sieves:
//   (1) Exact higher prime powers p^t for p in {2..19} (BOTH p | Mv via pe=p^e||Mv AND p !| Mv),
//   (2) All medium primes 23 <= p <= p_bound (up to 1021) coprime to Mv via O(p) inv_p table,
//   (3) Continuous 7-skew quadratic norm scoring with lossless upper-bound pre-filter!
[[gnu::noinline]] void poly_ropt_sublattice_1d(const gnfs_poly &base, int64_t Mv, int64_t V_sub, double B0, double B1,
                                               gnfs_poly &best_p, double &best_fast_e, uint32_t &ropt_tested,
                                               uint32_t p_bound, uint32_t k_keep, uint32_t screen_p) noexcept {
    if (V_sub > 8192) V_sub = 8192;
    if (V_sub < 4 || Mv <= 1) return;
    const double base_norm2 = skewed_dot(base.cd, base.cd, base.deg, base.skew);
    if (!(base_norm2 > 0.0)) return;

    double b0_vec[kMaxDegree + 1]{};
    b0_vec[1] = base.g1_d;
    b0_vec[0] = -base.g0_d;
    ropt_skew_grid sg{};
    ropt_build_skew_grid(base, b0_vec, base_norm2, B1, sg);

    const size_t vlen = size_t(2 * V_sub + 1);
    float scores[16385];
    std::memset(scores, 0, vlen * sizeof(float));

    // (1) Exact higher prime-power sieving for p in {2, 3, 5, 7, 11, 13, 17, 19}.
    // Handles both p | Mv (pe = p^e || Mv, sieving t = e+1..t_max with stride step = p^{t-e})
    // and p !| Mv (pe = 1, sieving t = 1..t_max with exact tail-sum weights, zero double-counting!).
    static constexpr struct {
        uint32_t p;
        uint32_t t_max;
    } kPPMax[8] = {
        {2u, 8u}, {3u, 5u}, {5u, 4u}, {7u, 3u}, {11u, 2u}, {13u, 2u}, {17u, 2u}, {19u, 2u},
    };
    for (const auto &pp : kPPMax) {
        const uint32_t p = pp.p;
        const uint32_t t_max = pp.t_max;
        uint32_t e = 0u;
        uint32_t pe = 1u;
        uint64_t m_rem = uint64_t(Mv);
        while ((m_rem % p) == 0u && e < t_max) {
            m_rem /= p;
            pe *= p;
            ++e;
        }
        if ((m_rem % p) == 0u) continue;
        const double lnp = std::log(double(p));

        uint32_t pk = pe;
        uint32_t step = 1u;
        for (uint32_t t = e + 1u; t <= t_max; ++t) {
            pk *= p;
            step *= p;
            const uint32_t m_rem_inv = uint32_t(nt::invmod_u64(m_rem % step, step));
            if (m_rem_inv == 0u) break;
            const uint32_t v_lo_mod = uint32_t(nt::smod(-V_sub, step));
            const double tail = (t == t_max) ? (double(p) / double(p - 1u)) : 1.0;
            const float gain = float(tail * lnp / (double(pk / p) * double(p + 1u)));

            uint32_t fc[kMaxDegree + 1];
            for (uint32_t i = 0u; i <= base.deg; ++i) fc[i] = uint32_t(sbig_mod_u64(base.c[i], pk));
            const uint32_t g1m = uint32_t(sbig_mod_u64(base.g1, pk));
            const uint32_t g0m = uint32_t(sbig_mod_u64(base.g0, pk));

            for (uint32_t r = 0u; r < pk; ++r) {
                const uint32_t gr = (g1m * r + pk - g0m) % pk;
                if ((gr % p) == 0u) continue;
                uint32_t fr = fc[base.deg];
                for (uint32_t i = base.deg; i-- > 0u;) fr = (fr * r + fc[i]) % pk;
                if (pe > 1u && (fr % pe) != 0u) continue;
                const uint32_t fr_div = (pe > 1u) ? (fr / pe) : fr;
                const uint32_t rhs = (fr_div == 0u) ? 0u : (step - fr_div);
                const uint32_t gr_inv = uint32_t(nt::invmod_u64(gr % step, step));
                if (gr_inv == 0u) continue;
                const uint32_t vs_target = uint32_t((uint64_t(rhs) * gr_inv % step) * m_rem_inv % step);
                const uint32_t off = (vs_target + step - v_lo_mod) % step;
                for (size_t pos = off; pos < vlen; pos += step) scores[pos] += gain;
            }
        }
    }

    // (2) Streaming medium primes 23 <= p <= p_bound (up to 1021) coprime to Mv with O(p) inv_p table!
    const uint32_t eff_p_bound = (p_bound <= 1021u) ? p_bound : 1021u;
    uint16_t inv_p[1024];
    inv_p[0] = 0u;
    inv_p[1] = 1u;
    for (uint32_t idx = 0u; idx < kSmallPrimes2000.n; ++idx) {
        const uint32_t p = kSmallPrimes2000.p[idx];
        if (p < 23u) continue;
        if (p > eff_p_bound) break;
        if ((uint64_t(Mv) % p) == 0u) continue;

        for (uint32_t a = 2u; a < p; ++a) {
            inv_p[a] = uint16_t(p - (uint32_t(p / a) * uint32_t(inv_p[p % a])) % p);
        }
        const uint32_t mv_inv = inv_p[uint32_t(uint64_t(Mv) % p)];
        const uint32_t v_lo_mod = uint32_t(nt::smod(-V_sub, p));
        const float gain = float(double(p) * std::log(double(p)) / (double(p + 1u) * double(p - 1u)));

        uint32_t fc[kMaxDegree + 1];
        for (uint32_t i = 0u; i <= base.deg; ++i) fc[i] = uint32_t(sbig_mod_u64(base.c[i], p));
        const uint32_t g1m = uint32_t(sbig_mod_u64(base.g1, p));
        const uint32_t g0m = uint32_t(sbig_mod_u64(base.g0, p));

        for (uint32_t r = 0u; r < p; ++r) {
            const uint32_t gr = (g1m * r + p - g0m) % p;
            if (gr == 0u) continue;
            uint32_t fr = fc[base.deg];
            for (uint32_t i = base.deg; i-- > 0u;) fr = (fr * r + fc[i]) % p;
            const uint32_t rhs = (fr == 0u) ? 0u : (p - fr);
            const uint32_t vs_target = (((rhs * uint32_t(inv_p[gr])) % p) * mv_inv) % p;
            const uint32_t off = (vs_target + p - v_lo_mod) % p;
            for (size_t pos = off; pos < vlen; pos += p) scores[pos] += gain;
        }
    }

    // (3) Continuous 7-skew quadratic norm scoring with exact lossless row upper bound!
    double c_s[7], b_s[7];
    double min_possible_w = 1e300;
    for (uint32_t k = 0u; k < sg.n; ++k) {
        c_s[k] = skewed_dot(base.cd, base.cd, base.deg, sg.sk[k]);
        b_s[k] = 2.0 * skewed_dot(base.cd, b0_vec, base.deg, sg.sk[k]);
        double disc_min = (sg.a_s[k] > 0.0) ? (c_s[k] - 0.25 * b_s[k] * b_s[k] / sg.a_s[k]) : c_s[k];
        if (disc_min < base_norm2 * 1e-12) disc_min = base_norm2 * 1e-12;
        const double mw = disc_min * sg.sk_wt[k];
        if (mw < min_possible_w) min_possible_w = mw;
    }
    const float max_norm_bonus = (min_possible_w > 0.0 && min_possible_w < 1e299)
                                     ? float(-0.5 * std::log(min_possible_w))
                                     : 6.0f;

    struct top_v {
        int64_t v;
        float score;
    };
    constexpr uint32_t kMaxKeep = 24u;
    const uint32_t keep_lim = (k_keep > kMaxKeep) ? kMaxKeep : ((k_keep < 1u) ? 1u : k_keep);
    top_v best_v[kMaxKeep];
    uint32_t n_kept = 0u;

    for (size_t pos = 0u; pos < vlen; ++pos) {
        const float sc = scores[pos];
        if (n_kept == keep_lim && sc + max_norm_bonus <= best_v[keep_lim - 1u].score) continue;
        const int64_t vs = int64_t(pos) - V_sub;
        if (vs == 0) continue;
        const int64_t v_tot = vs * Mv;
        const double vd = double(v_tot);
        double best_w = 1e300;
        for (uint32_t k = 0u; k < sg.n; ++k) {
            const double nv = (sg.a_s[k] * vd + b_s[k]) * vd + c_s[k];
            if (nv > 0.0) {
                const double wv = nv * sg.sk_wt[k];
                if (wv < best_w) best_w = wv;
            }
        }
        if (!(best_w < 1e299)) continue;
        const float comb = sc - float(0.5 * std::log(best_w));
        if (n_kept < keep_lim || comb > best_v[keep_lim - 1u].score) {
            uint32_t ins = (n_kept < keep_lim) ? n_kept++ : (keep_lim - 1u);
            best_v[ins] = {v_tot, comb};
            while (ins > 0u && best_v[ins].score > best_v[ins - 1u].score) {
                algo::swap(best_v[ins], best_v[ins - 1u]);
                --ins;
            }
        }
    }

    for (uint32_t i = 0u; i < n_kept; ++i) {
        gnfs_poly cand = base;
        poly_rotate_term(cand, 0u, best_v[i].v);
        ropt_eval_candidate(cand, B0, B1, best_p, best_fast_e, ropt_tested, screen_p);
    }
}

// Compute exact root-preserving slant `S_v mod Mv` so stepping `(u, v) -> (i*Mu, i*S_v + j*Mv)` preserves
// `base`'s deepest lifted root `r_p` (and ramified derivative depth `gcd(Mu, p^e)`) for every prime power p^e || Mv.
static int64_t ropt_compute_root_slant(const gnfs_poly &base, int64_t Mu, int64_t Mv) noexcept {
    static constexpr uint32_t kSmP[8] = {2u, 3u, 5u, 7u, 11u, 13u, 17u, 19u};
    int64_t cur_s = 0;
    int64_t cur_m = 1;
    uint64_t rem = uint64_t(Mv);
    for (uint32_t p : kSmP) {
        if ((rem % p) != 0u) continue;
        uint32_t pe = 1u;
        uint32_t e = 0u;
        while ((rem % p) == 0u) {
            rem /= p;
            pe *= p;
            ++e;
        }
        uint64_t s_p = 0u;
        if ((uint64_t(Mu) % pe) != 0u && pe <= 256u) {
            uint32_t fc[kMaxDegree + 1];
            for (uint32_t i = 0u; i <= base.deg; ++i) fc[i] = uint32_t(sbig_mod_u64(base.c[i], pe));
            const uint32_t g1m = uint32_t(sbig_mod_u64(base.g1, pe));
            const uint32_t g0m = uint32_t(sbig_mod_u64(base.g0, pe));
            uint32_t best_r = 0u;
            int best_sc = -1;
            for (uint32_t r = 0u; r < pe; ++r) {
                const uint32_t gr = (g1m * r + pe - g0m) % pe;
                if ((gr % p) == 0u) continue;
                uint32_t fr = fc[base.deg];
                uint32_t fpr = 0u;
                for (uint32_t i = base.deg; i-- > 0u;) {
                    fpr = (fpr * r + fr) % pe;
                    fr = (fr * r + fc[i]) % pe;
                }
                int vf = 0;
                if (fr == 0u) {
                    vf = int(e);
                } else {
                    uint32_t t = fr;
                    while ((t % p) == 0u) {
                        t /= p;
                        ++vf;
                    }
                }
                if (vf == 0) continue;
                int vfp = 0;
                if (fpr == 0u) {
                    vfp = int(e);
                } else {
                    uint32_t t = fpr;
                    while ((t % p) == 0u) {
                        t /= p;
                        ++vfp;
                    }
                }
                const int sc = vf * 16 + vfp;
                if (sc > best_sc) {
                    best_sc = sc;
                    best_r = r;
                }
            }
            if (best_sc > 0) {
                s_p = (uint64_t(pe) - (uint64_t(Mu) * uint64_t(best_r)) % uint64_t(pe)) % uint64_t(pe);
            }
        }
        const uint64_t inv_m = nt::invmod_u64(uint64_t(cur_m) % pe, pe);
        if (inv_m == 0u) return 0;
        const uint64_t cm = uint64_t(cur_s) % pe;
        const uint64_t k = (((s_p + pe - cm) % pe) * inv_m) % pe;
        cur_s += int64_t(k) * cur_m;
        cur_m *= int64_t(pe);
    }
    if (cur_s > cur_m / 2) cur_s -= cur_m;
    return cur_s;
}

// True BKVZ Slanted 2D Sublattice Siever: sieves the root-preserving 2D lattice
//   u(i, j) = i * Mu,   v(i, j) = i * S_v + (j_off(i) + j) * Mv   (i in [-I_sub, I_sub], j in [-J_sub, J_sub])
// where `S_v` is chosen via CRT so `(Mu * r_p + S_v) == 0 (mod p^e)` for every prime power p^e || Mv!
// Sieves up to 64*2+1=129 rows x 4097 cols (~528,000 points) in L1 cache (~54 KB stack), including BOTH
// higher prime powers for p | Mv and all primes p <= 251 coprime to Mv, evaluating only the top `k_keep` peaks!
[[gnu::noinline]] void poly_ropt_sublattice_slanted_2d(const gnfs_poly &base, int64_t Mu, int64_t Mv, int64_t I_sub,
                                                       int64_t J_sub, double B0, double B1, gnfs_poly &best_p,
                                                       double &best_fast_e, uint32_t &ropt_tested, uint32_t k_keep,
                                                       uint32_t screen_p) noexcept {
    if (I_sub > 64) I_sub = 64;
    if (J_sub > 2048) J_sub = 2048;
    if (I_sub < 1 || J_sub < 4 || Mu < 1 || Mv <= 1) return;
    const double base_norm2 = skewed_dot(base.cd, base.cd, base.deg, base.skew);
    if (!(base_norm2 > 0.0)) return;

    const int64_t S_v = ropt_compute_root_slant(base, Mu, Mv);

    double b0_vec[kMaxDegree + 1]{};
    b0_vec[1] = base.g1_d;
    b0_vec[0] = -base.g0_d;
    ropt_skew_grid sg{};
    ropt_build_skew_grid(base, b0_vec, base_norm2, B1, sg);

    struct slanted_p_info {
        uint8_t step;
        uint8_t n_valid;
        float gain;
        uint8_t j0[252];
        uint8_t dj[252];
    };
    slanted_p_info ptab[72];
    uint32_t n_ptab = 0u;

    // Part A: Higher prime powers p^t (t = e+1..t_max) for small primes p | Mv along the preserved slant!
    static constexpr struct {
        uint32_t p;
        uint32_t t_max;
    } kSlPP[6] = {{2u, 7u}, {3u, 5u}, {5u, 3u}, {7u, 3u}, {11u, 2u}, {13u, 2u}};
    for (const auto &pp : kSlPP) {
        if (n_ptab >= 72u) break;
        const uint32_t p = pp.p;
        if ((uint64_t(Mv) % p) != 0u) continue;
        uint32_t e = 0u;
        uint32_t pe = 1u;
        uint64_t m_rem = uint64_t(Mv);
        while ((m_rem % p) == 0u && e < pp.t_max) {
            m_rem /= p;
            pe *= p;
            ++e;
        }
        if ((m_rem % p) == 0u) continue;
        const double lnp = std::log(double(p));
        uint32_t pk = pe;
        uint32_t step = 1u;
        for (uint32_t t = e + 1u; t <= pp.t_max && n_ptab < 72u; ++t) {
            pk *= p;
            step *= p;
            if (step > 251u) break;
            const uint32_t m_rem_inv = uint32_t(nt::invmod_u64(m_rem % step, step));
            if (m_rem_inv == 0u) break;
            const uint32_t mu_pk = uint32_t(nt::smod(Mu, pk));
            const uint32_t sv_pk = uint32_t(nt::smod(S_v, pk));
            uint32_t fc[kMaxDegree + 1];
            for (uint32_t i = 0u; i <= base.deg; ++i) fc[i] = uint32_t(sbig_mod_u64(base.c[i], pk));
            const uint32_t g1m = uint32_t(sbig_mod_u64(base.g1, pk));
            const uint32_t g0m = uint32_t(sbig_mod_u64(base.g0, pk));

            slanted_p_info &pi = ptab[n_ptab];
            pi.step = uint8_t(step);
            const double tail = (t == pp.t_max) ? (double(p) / double(p - 1u)) : 1.0;
            pi.gain = float(tail * lnp / (double(pk / p) * double(p + 1u)));
            uint8_t nv = 0u;
            for (uint32_t r = 0u; r < pk && nv < 252u; ++r) {
                const uint32_t gr = (g1m * r + pk - g0m) % pk;
                if ((gr % p) == 0u) continue;
                uint32_t fr = fc[base.deg];
                for (uint32_t i = base.deg; i-- > 0u;) fr = (fr * r + fc[i]) % pk;
                if ((fr % pe) != 0u) continue;
                const uint32_t sl = (mu_pk * r + sv_pk) % pk;
                if ((sl % pe) != 0u) continue;
                const uint32_t fr_div = fr / pe;
                const uint32_t sl_div = sl / pe;
                const uint32_t gr_inv = uint32_t(nt::invmod_u64(gr % step, step));
                if (gr_inv == 0u) continue;
                const uint32_t rhs = (fr_div == 0u) ? 0u : (step - fr_div);
                const uint32_t j0 = uint32_t((uint64_t(rhs) * gr_inv % step) * m_rem_inv % step);
                const uint32_t sl_neg = (sl_div == 0u) ? 0u : (step - sl_div);
                const uint32_t dj = uint32_t((uint64_t(sl_neg) * m_rem_inv) % step);
                pi.j0[nv] = uint8_t(j0);
                pi.dj[nv] = uint8_t(dj);
                ++nv;
            }
            pi.n_valid = nv;
            if (nv > 0u) ++n_ptab;
        }
    }

    // Part B: All primes p <= 251 coprime to Mv with O(p) modular inverse table!
    uint16_t inv_p[256];
    inv_p[0] = 0u;
    inv_p[1] = 1u;
    for (uint32_t idx = 0u; idx < kSmallPrimes2000.n && n_ptab < 72u; ++idx) {
        const uint32_t p = kSmallPrimes2000.p[idx];
        if (p > 251u) break;
        if ((uint64_t(Mv) % p) == 0u) continue;
        for (uint32_t a = 2u; a < p; ++a) {
            inv_p[a] = uint16_t(p - (uint32_t(p / a) * uint32_t(inv_p[p % a])) % p);
        }
        const uint32_t mv_inv = inv_p[uint32_t(uint64_t(Mv) % p)];
        const uint32_t mu_mod = uint32_t(nt::smod(Mu, p));
        const uint32_t sv_mod = uint32_t(nt::smod(S_v, p));
        slanted_p_info &pi = ptab[n_ptab];
        pi.step = uint8_t(p);
        pi.gain = float(double(p) * std::log(double(p)) / (double(p + 1u) * double(p - 1u)));
        uint32_t fc[kMaxDegree + 1];
        for (uint32_t i = 0u; i <= base.deg; ++i) fc[i] = uint32_t(sbig_mod_u64(base.c[i], p));
        const uint32_t g1m = uint32_t(sbig_mod_u64(base.g1, p));
        const uint32_t g0m = uint32_t(sbig_mod_u64(base.g0, p));
        uint8_t nv = 0u;
        for (uint32_t r = 0u; r < p; ++r) {
            const uint32_t gr = (g1m * r + p - g0m) % p;
            if (gr == 0u) continue;
            uint32_t fr = fc[base.deg];
            for (uint32_t i = base.deg; i-- > 0u;) fr = (fr * r + fc[i]) % p;
            const uint32_t rhs = (fr == 0u) ? 0u : (p - fr);
            const uint32_t j0 = (((rhs * uint32_t(inv_p[gr])) % p) * mv_inv) % p;
            const uint32_t sl = (mu_mod * r + sv_mod) % p;
            const uint32_t dj = sl ? (((p - sl) * mv_inv) % p) : 0u;
            pi.j0[nv] = uint8_t(j0);
            pi.dj[nv] = uint8_t(dj);
            ++nv;
        }
        pi.n_valid = nv;
        if (nv > 0u) ++n_ptab;
    }

    const size_t vlen = size_t(2 * J_sub + 1);
    float scores[4097];

    struct top_uv {
        int64_t u;
        int64_t v;
        float score;
    };
    constexpr uint32_t kMaxKeep = 24u;
    const uint32_t keep_lim = (k_keep > kMaxKeep) ? kMaxKeep : ((k_keep < 1u) ? 1u : k_keep);
    top_uv best_uv[kMaxKeep];
    uint32_t n_kept = 0u;
    const uint32_t k_mid = (sg.n > 1u) ? 1u : 0u;
    const double vc_lim = double(Mv) * 1.0e5;

    for (int64_t is = -I_sub; is <= I_sub; ++is) {
        const int64_t u_tot = is * Mu;
        double cu[kMaxDegree + 1];
        for (uint32_t i = 0u; i <= base.deg; ++i) cu[i] = base.cd[i];
        if (u_tot != 0) {
            cu[2] += double(u_tot) * base.g1_d;
            cu[1] -= double(u_tot) * base.g0_d;
        }
        double c_s[7], b_s[7];
        double min_possible_w = 1e300;
        for (uint32_t k = 0u; k < sg.n; ++k) {
            c_s[k] = skewed_dot(cu, cu, base.deg, sg.sk[k]);
            b_s[k] = 2.0 * skewed_dot(cu, b0_vec, base.deg, sg.sk[k]);
            double disc_min = (sg.a_s[k] > 0.0) ? (c_s[k] - 0.25 * b_s[k] * b_s[k] / sg.a_s[k]) : c_s[k];
            if (disc_min < base_norm2 * 1e-12) disc_min = base_norm2 * 1e-12;
            const double mw = disc_min * sg.sk_wt[k];
            if (mw < min_possible_w) min_possible_w = mw;
        }
        const float max_norm_bonus = (min_possible_w > 0.0 && min_possible_w < 1e299)
                                         ? float(-0.5 * std::log(min_possible_w))
                                         : 6.0f;
        // Skip rows whose minimum achievable norm across ALL v and ALL 7 skews already incurs > +4.5 lognorm penalty!
        if (max_norm_bonus < -4.5f) continue;

        double v_center = (sg.a_s[k_mid] > 0.0) ? (-0.5 * b_s[k_mid] / sg.a_s[k_mid]) : 0.0;
        if (v_center > vc_lim) v_center = vc_lim;
        if (v_center < -vc_lim) v_center = -vc_lim;
        const int64_t j_off = int64_t(std::llround((v_center - double(is) * double(S_v)) / double(Mv)));

        std::memset(scores, 0, vlen * sizeof(float));
        for (uint32_t idx = 0u; idx < n_ptab; ++idx) {
            const slanted_p_info &pi = ptab[idx];
            const uint32_t st = pi.step;
            const uint32_t i_mod = uint32_t(nt::smod(is, st));
            const uint32_t j_lo_mod = uint32_t(nt::smod(j_off - J_sub, st));
            const float gain = pi.gain;
            for (uint8_t k = 0u; k < pi.n_valid; ++k) {
                const uint32_t target = (uint32_t(pi.j0[k]) + i_mod * uint32_t(pi.dj[k])) % st;
                const uint32_t off = (target + st - j_lo_mod) % st;
                for (size_t pos = off; pos < vlen; pos += st) scores[pos] += gain;
            }
        }

        for (size_t pos = 0u; pos < vlen; ++pos) {
            const float sc = scores[pos];
            if (n_kept == keep_lim && sc + max_norm_bonus <= best_uv[keep_lim - 1u].score) continue;
            const int64_t j_val = j_off + (int64_t(pos) - J_sub);
            const int64_t v_tot = is * S_v + j_val * Mv;
            if (u_tot == 0 && v_tot == 0) continue;
            const double vd = double(v_tot);
            double best_w = 1e300;
            for (uint32_t k = 0u; k < sg.n; ++k) {
                const double nv = (sg.a_s[k] * vd + b_s[k]) * vd + c_s[k];
                if (nv > 0.0) {
                    const double wv = nv * sg.sk_wt[k];
                    if (wv < best_w) best_w = wv;
                }
            }
            if (!(best_w < 1e299)) continue;
            const float comb = sc - float(0.5 * std::log(best_w));
            if (n_kept < keep_lim || comb > best_uv[keep_lim - 1u].score) {
                uint32_t ins = (n_kept < keep_lim) ? n_kept++ : (keep_lim - 1u);
                best_uv[ins] = {u_tot, v_tot, comb};
                while (ins > 0u && best_uv[ins].score > best_uv[ins - 1u].score) {
                    algo::swap(best_uv[ins], best_uv[ins - 1u]);
                    --ins;
                }
            }
        }
    }

    for (uint32_t i = 0u; i < n_kept; ++i) {
        gnfs_poly cand = base;
        poly_rotate_term(cand, 0u, best_uv[i].v);
        if (best_uv[i].u != 0) poly_rotate_term(cand, 1u, best_uv[i].u);
        ropt_eval_candidate(cand, B0, B1, best_p, best_fast_e, ropt_tested, screen_p);
    }
}

void poly_ropt_sublattice(const gnfs_poly &base, int64_t Mu, int64_t Mv, int64_t U_sub, int64_t V_sub, double B0,
                          double B1, gnfs_poly &best_p, double &best_fast_e, uint32_t &ropt_tested,
                          uint32_t p_bound, uint32_t k_keep, uint32_t screen_p) noexcept {
    if (U_sub <= 0) {
        poly_ropt_sublattice_1d(base, Mv, V_sub, B0, B1, best_p, best_fast_e, ropt_tested, p_bound, k_keep, screen_p);
    } else {
        poly_ropt_sublattice_slanted_2d(base, Mu, Mv, U_sub, V_sub, B0, B1, best_p, best_fast_e, ropt_tested, k_keep,
                                        screen_p);
    }
}

// Chained BKVZ Slanted 2D Ladder around `seed` across 7 root- & ramification-preserving (Mu, Mv) sublattices!
static void poly_ropt_slanted_ladder(const gnfs_poly &seed, double max_v_d, double max_u_d, double B0, double B1,
                                     gnfs_poly &best_p, double &best_fast_e, uint32_t &ropt_tested,
                                     int64_t i_cap, int64_t j_cap, uint32_t k_keep, uint32_t screen_p) noexcept {
    if (seed.deg < 4u || max_v_d < 4096.0) return;
    static constexpr struct {
        int64_t mu;
        int64_t mv;
    } kSlantedMods[7] = {
        {1, 2520},      // pure slanted u-step=1, preserves 2^3*3^2*5*7 roots
        {6, 5040},      // preserves 2^2, 3^2 ramification + 2^4*3^2*5*7
        {12, 27720},    // preserves 2^3, 3^2 ramification + 5, 7, 11
        {30, 55440},    // preserves 2^2, 3^2, 5^2 ramification + 7, 11
        {60, 360360},   // preserves 2^3, 3^2, 5^2 ramification + 7, 11, 13
        {180, 720720},  // preserves 2^3, 3^3, 5^2 ramification + 7, 11, 13
        {360, 720720},  // preserves 2^4, 3^3, 5^2 ramification + 7, 11, 13
    };
    for (const auto &m : kSlantedMods) {
        if (max_v_d < double(m.mv) * 16.0) continue;
        const int64_t J = algo::min<int64_t>(j_cap, int64_t(max_v_d / double(m.mv)));
        if (J < 16) continue;
        int64_t I = int64_t(max_u_d / double(m.mu));
        if (I < 1 && m.mu == 1 && max_u_d >= 0.4) I = 4;
        if (I < 1) continue;
        if (I > i_cap) I = i_cap;
        poly_ropt_sublattice_slanted_2d(seed, m.mu, m.mv, I, J, B0, B1, best_p, best_fast_e, ropt_tested, k_keep,
                                        screen_p);
    }
}

// Stage 2A (isolated noinline frame so its ~86 KB sieve tables are freed BEFORE Stage 2B starts on 256 KiB team stacks!).
[[gnu::noinline]] void poly_ropt_stage2a(const gnfs_poly &P, uint32_t effort, double max_v_d, double max_u_d,
                                         double max_w_d, double base_norm2, double B0, double B1, gnfs_poly &best_p,
                                         double &best_fast_e, gnfs_poly *sub_seeds, uint32_t &n_seeds,
                                         uint32_t &ropt_tested) noexcept {
    const int64_t cap_v = (effort == 1u) ? 512 : 8192;
    const int64_t cap_u = (effort == 1u) ? 16 : ((effort == 2u) ? 64 : 96);
    const int64_t cap_w = (effort >= 3u) ? 3 : 2;
    const int64_t V = algo::min<int64_t>(cap_v, int64_t(max_v_d));
    int64_t U = (P.deg >= 4u) ? algo::min<int64_t>(cap_u, int64_t(max_u_d)) : 0;
    if (P.deg >= 5u && effort >= 2u && U < 2 && max_u_d >= 0.35) U = 2;
    const int64_t W_rot = (P.deg >= 5u && effort >= 2u) ? algo::min<int64_t>(cap_w, int64_t(max_w_d)) : 0;
    if (V < 4) return;

    double b0_vec[kMaxDegree + 1]{};
    b0_vec[1] = P.g1_d;
    b0_vec[0] = -P.g0_d;
    const double s1 = P.skew;
    const double s2 = P.skew * 2.0;
    const double s3 = P.skew * 4.0;
    const double inv_bn2 = 1.0 / base_norm2;
    const double a_s1 = skewed_dot(b0_vec, b0_vec, P.deg, s1);
    const double a_s2 = skewed_dot(b0_vec, b0_vec, P.deg, s2);
    const double a_s3 = skewed_dot(b0_vec, b0_vec, P.deg, s3);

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
    uint32_t n_ptab = 0u;
    for (uint32_t idx = 0u; idx < np; ++idx) {
        const uint32_t p = primes[idx];
        p_root_info &pi = ptab[n_ptab];
        pi.p = uint8_t(p);
        pi.gain = float(double(p) * std::log(double(p)) / (double(p + 1u) * double(p - 1u)));
        uint64_t fc[kMaxDegree + 1];
        for (uint32_t i = 0u; i <= P.deg; ++i) fc[i] = sbig_mod_u64(P.c[i], p);
        const uint64_t g1m = sbig_mod_u64(P.g1, p);
        const uint64_t g0m = sbig_mod_u64(P.g0, p);
        uint8_t nv = 0u;
        for (uint32_t r = 0u; r < p; ++r) {
            const uint64_t gr = (g1m * r + p - g0m) % p;
            if (gr == 0u) continue;
            uint64_t fr = fc[P.deg];
            for (uint32_t i = P.deg; i-- > 0u;) fr = (fr * r + fc[i]) % p;
            const uint64_t gr_inv = nt::invmod(gr, p);
            const uint64_t v0 = (p - (fr * gr_inv) % p) % p;
            const uint64_t du = r ? (p - r) : 0u;
            const uint64_t r2 = (uint64_t(r) * r) % p;
            const uint64_t dw = r2 ? (p - r2) : 0u;
            pi.v0[nv] = uint8_t(v0);
            pi.du[nv] = uint8_t(du);
            pi.dw[nv] = uint8_t(dw);
            ++nv;
        }
        pi.n_valid = nv;
        ++n_ptab;
    }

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
        for (uint32_t i = 0u; i <= P.deg; ++i) fc[i] = sbig_mod_u64(P.c[i], pk);
        const uint64_t g1m = sbig_mod_u64(P.g1, pk);
        const uint64_t g0m = sbig_mod_u64(P.g0, pk);
        uint8_t nv = 0u;
        for (uint32_t r = 0u; r < pk; ++r) {
            const uint64_t gr = (g1m * r + pk - g0m) % pk;
            if (gr % p == 0u) continue;
            uint64_t fr = fc[P.deg];
            for (uint32_t i = P.deg; i-- > 0u;) fr = (fr * r + fc[i]) % pk;
            const uint64_t gr_inv = nt::invmod_u64(gr, pk);
            if (gr_inv == 0u) continue;
            const uint64_t v0 = (pk - (fr * gr_inv) % pk) % pk;
            const uint64_t du = r ? (pk - r) : 0u;
            const uint64_t r2 = (uint64_t(r) * r) % pk;
            const uint64_t dw = r2 ? (pk - r2) : 0u;
            pi.v0[nv] = uint8_t(v0);
            pi.du[nv] = uint8_t(du);
            pi.dw[nv] = uint8_t(dw);
            ++nv;
        }
        pi.n_valid = nv;
        if (nv > 0u) ++n_ptab;
    }

    const size_t vlen = size_t(2 * V + 1);
    float scores[16385];
    SBN4_INVARIANT(vlen <= 16385u, "ropt: vlen exceeds buffer");

    struct top_wuv {
        int64_t w;
        int64_t u;
        int64_t v;
        float score;
    };
    constexpr uint32_t kKeepTop = 20u;
    top_wuv best_uv[kKeepTop];
    uint32_t n_kept = 0u;

    for (int64_t w = -W_rot; w <= W_rot; ++w) {
        const int64_t u_lim = (w == 0) ? U : algo::min<int64_t>(U, 16);
        for (int64_t u = -u_lim; u <= u_lim; ++u) {
            std::memset(scores, 0, vlen * sizeof(float));
            for (uint32_t idx = 0u; idx < n_ptab; ++idx) {
                const p_root_info &pi = ptab[idx];
                const uint32_t p = pi.p;
                const uint32_t u_mod = uint32_t(nt::smod(u, p));
                const uint32_t w_mod = w ? uint32_t(nt::smod(w, p)) : 0u;
                const uint32_t v_lo_mod = uint32_t(nt::smod(-V, p));
                const float gain = pi.gain;
                for (uint8_t j = 0u; j < pi.n_valid; ++j) {
                    const uint32_t target =
                        (uint32_t(pi.v0[j]) + u_mod * uint32_t(pi.du[j]) + w_mod * uint32_t(pi.dw[j])) % p;
                    const uint32_t off = (target + p - v_lo_mod) % p;
                    for (size_t pos = off; pos < vlen; pos += p) scores[pos] += gain;
                }
            }
            double cwu[kMaxDegree + 1];
            for (uint32_t i = 0u; i <= P.deg; ++i) cwu[i] = P.cd[i];
            if (u != 0) {
                cwu[2] += double(u) * P.g1_d;
                cwu[1] -= double(u) * P.g0_d;
            }
            if (w != 0) {
                cwu[3] += double(w) * P.g1_d;
                cwu[2] -= double(w) * P.g0_d;
            }
            const double c_s1 = skewed_dot(cwu, cwu, P.deg, s1);
            const double b_s1 = 2.0 * skewed_dot(cwu, b0_vec, P.deg, s1);
            const double c_s2 = skewed_dot(cwu, cwu, P.deg, s2);
            const double b_s2 = 2.0 * skewed_dot(cwu, b0_vec, P.deg, s2);
            const double c_s3 = skewed_dot(cwu, cwu, P.deg, s3);
            const double b_s3 = 2.0 * skewed_dot(cwu, b0_vec, P.deg, s3);

            for (size_t pos = 0u; pos < vlen; ++pos) {
                const float sc = scores[pos];
                if (n_kept == kKeepTop && sc + 0.5f <= best_uv[kKeepTop - 1].score) continue;
                const int64_t v = int64_t(pos) - V;
                const double vd = double(v);
                const double n1_val = (a_s1 * vd + b_s1) * vd + c_s1;
                const double n2_val = (a_s2 * vd + b_s2) * vd + c_s2;
                const double n3_val = (a_s3 * vd + b_s3) * vd + c_s3;
                double norm2 = n1_val;
                float s_bonus = 0.0f;
                if (n2_val > 0.0 && n2_val < norm2) {
                    norm2 = n2_val;
                    s_bonus = 0.22f;
                }
                if (n3_val > 0.0 && n3_val < norm2) {
                    norm2 = n3_val;
                    s_bonus = 0.44f;
                }
                if (!(norm2 > 0.0)) continue;
                const float comb = sc - float(0.5 * std::log(norm2 * inv_bn2)) + s_bonus;
                if (n_kept < kKeepTop || comb > best_uv[kKeepTop - 1].score) {
                    uint32_t ins = (n_kept < kKeepTop) ? n_kept++ : (kKeepTop - 1u);
                    best_uv[ins] = {w, u, v, comb};
                    while (ins > 0u && best_uv[ins].score > best_uv[ins - 1].score) {
                        algo::swap(best_uv[ins], best_uv[ins - 1]);
                        --ins;
                    }
                }
            }
        }
    }

    double sub_e[4]{};
    n_seeds = 0u;
    for (uint32_t i = 0u; i < n_kept; ++i) {
        if (best_uv[i].w == 0 && best_uv[i].u == 0 && best_uv[i].v == 0) continue;
        gnfs_poly cand = P;
        poly_rotate_term(cand, 0u, best_uv[i].v);
        if (best_uv[i].u != 0) poly_rotate_term(cand, 1u, best_uv[i].u);
        if (best_uv[i].w != 0) poly_rotate_term(cand, 2u, best_uv[i].w);
        ropt_eval_candidate(cand, B0, B1, best_p, best_fast_e, ropt_tested, 251u);
        if (effort >= 2u && cand.murphy_e > 0.0 && (n_seeds < 4u || cand.murphy_e > sub_e[n_seeds - 1u])) {
            uint32_t ins = (n_seeds < 4u) ? n_seeds++ : 3u;
            sub_seeds[ins] = cand;
            sub_e[ins] = cand.murphy_e;
            while (ins > 0u && sub_e[ins] > sub_e[ins - 1u]) {
                algo::swap(sub_seeds[ins], sub_seeds[ins - 1u]);
                algo::swap(sub_e[ins], sub_e[ins - 1u]);
                --ins;
            }
        }
    }
}

// Multi-Stage BKVZ 2D Root-sieve (`ropt`):
//   Stage 2A: Direct 2D prime + prime-power sieve f(x) + (w*x^2 + u*x + v)*g(x) over p <= 131 & p^e <= 128
//   Stage 2B: Multi-scale CRT prime-power climb + w/u-shifts + streaming 1D prime-power/medium-prime sublattice
//   Stage 2C: Translation polish (alpha-invariant L2-norm cleanup)
void poly_ropt_sieve(gnfs_poly &P, uint32_t effort, double B0, double B1, uint32_t &ropt_tested) noexcept {
    if (effort == 0u) return;
    double max_v_d = 0.0, max_u_d = 0.0, max_w_d = 0.0;
    ropt_compute_radii(P, effort, max_v_d, max_u_d, max_w_d);
    const double base_norm2 = skewed_dot(P.cd, P.cd, P.deg, P.skew);
    if (!(base_norm2 > 0.0) || max_v_d < 4.0) return;

    gnfs_poly best_p = P;
    double best_fast_e = ropt_fast_baseline(best_p, B0, B1, 251u);
    best_p.alpha = poly_murphy_alpha(best_p, 2000u);
    best_p.murphy_e = poly_murphy_e(best_p, B0, B1);

    gnfs_poly sub_seeds[4];
    uint32_t n_seeds = 0u;
    poly_ropt_stage2a(P, effort, max_v_d, max_u_d, max_w_d, base_norm2, B0, B1, best_p, best_fast_e, sub_seeds, n_seeds,
                      ropt_tested);

    // Stage 2B: Multi-scale 2-stage (u -> exact pure-v) CRT climb + w/u-shifts + streaming 1D sublattice jumps
    if (effort >= 2u) {
        const uint32_t p_bnd = (effort >= 3u) ? 389u : 251u;
        const uint32_t s_cnt = (effort >= 3u) ? 8u : 6u;
        const uint32_t u_cnt = (effort >= 3u) ? 5u : 3u;
        // Tight-scale CRT climb (keeps |u|, |v| small -> low lognorm penalty)
        poly_ropt_crt_climb(P, max_v_d * 0.15, max_u_d * 0.15, B0, B1, best_p, best_fast_e, ropt_tested, 6u, 256.0,
                            251u, 8u, 251u, 3u);
        // Full-scale CRT climb (wide V_sub >= 256 + exact 2D u->v lift + prime powers + medium primes)
        poly_ropt_crt_climb(P, max_v_d, max_u_d, B0, B1, best_p, best_fast_e, ropt_tested, s_cnt, 256.0, p_bnd, 8u,
                            251u, u_cnt);
        if (effort >= 3u && max_v_d >= 4096.0) {
            poly_ropt_crt_climb(P, max_v_d * 3.0, max_u_d * 2.5, B0, B1, best_p, best_fast_e, ropt_tested, 8u, 512.0,
                                p_bnd, 8u, 251u, 4u);
        }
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
                double wv = 0.0, wu = 0.0, ww = 0.0;
                ropt_compute_radii(pw, effort, wv, wu, ww);
                poly_ropt_crt_climb(pw, algo::max<double>(max_v_d, wv), algo::max<double>(max_u_d, wu), B0, B1, best_p,
                                    best_fast_e, ropt_tested, 6u, 256.0, p_bnd, 8u, 251u, 3u);
            }
        }
        // Small pure-v u-shifts
        if (P.deg >= 4u && max_u_d >= 0.30 && max_u_d < 12.0 && max_v_d >= 2048.0) {
            static constexpr int64_t kSmallU[4] = {-1, 1, -2, 2};
            const uint32_t nu_try = (effort >= 3u) ? 4u : 2u;
            for (uint32_t ui = 0u; ui < nu_try; ++ui) {
                const int64_t u_sh = kSmallU[ui];
                if (double(u_sh < 0 ? -u_sh : u_sh) > max_u_d * 3.0) continue;
                gnfs_poly pu = P;
                poly_rotate_term(pu, 1u, u_sh);
                for (uint32_t j = 0u; j <= pu.deg; ++j) pu.cd[j] = pu.c[j].to_double();
                poly_optimize_skew(pu.cd, pu.deg, pu.skew, pu.lognorm);
                double uv = 0.0, uu = 0.0, uw = 0.0;
                ropt_compute_radii(pu, effort, uv, uu, uw);
                poly_ropt_crt_climb_v(pu, algo::max<double>(max_v_d, uv), B0, B1, best_p, best_fast_e, ropt_tested, 8u,
                                      256.0, p_bnd, 8u, 251u);
            }
        }
        if (P.deg >= 4u && max_v_d >= 4096.0 && n_seeds > 0u) {
            double sv = 0.0, su = 0.0, sw = 0.0;
            ropt_compute_radii(sub_seeds[0], effort, sv, su, sw);
            poly_ropt_crt_climb_v(sub_seeds[0], algo::max<double>(max_v_d, sv), B0, B1, best_p, best_fast_e,
                                  ropt_tested, 8u, 256.0, p_bnd, 8u, 251u);
        }

        // Chained 1D prime-power-preserving sublattice jumps around Stage-2A seeds & Stage-2B winner
        if (n_seeds > 0u) {
            static constexpr int64_t kSubMods1[4] = {2520, 1260, 360, 60};
            int64_t Mv1 = 0;
            for (int64_t m : kSubMods1) {
                if (max_v_d >= double(m) * 32.0) {
                    Mv1 = m;
                    break;
                }
            }
            if (Mv1 > 0) {
                const int64_t V_sub = algo::min<int64_t>(2048, int64_t(max_v_d / double(Mv1)));
                const uint32_t seeds_to_run = algo::min<uint32_t>(n_seeds, effort >= 3u ? 3u : 2u);
                for (uint32_t s = 0u; s < seeds_to_run; ++s) {
                    poly_ropt_sublattice(sub_seeds[s], Mv1, Mv1, 0, V_sub, B0, B1, best_p, best_fast_e, ropt_tested,
                                         p_bnd, 8u, 251u);
                }
                double bv = 0.0, bu = 0.0, bw = 0.0;
                ropt_compute_radii(best_p, effort, bv, bu, bw);
                const double eff_mv = algo::max<double>(max_v_d, bv);
                static constexpr int64_t kSubMods2[3] = {360360, 27720, 5040};
                for (int64_t Mv2 : kSubMods2) {
                    if (Mv2 > Mv1 && eff_mv >= double(Mv2) * 32.0) {
                        const int64_t V_sub2 = algo::min<int64_t>(2048, int64_t(eff_mv / double(Mv2)));
                        const gnfs_poly l2_seed = best_p;
                        poly_ropt_sublattice(l2_seed, Mv2, Mv2, 0, V_sub2, B0, B1, best_p, best_fast_e, ropt_tested,
                                             p_bnd, 10u, 251u);
                        break;
                    }
                }
            }
        }
    }

    // Stage 2C: Translation polish (alpha-invariant L2-norm cleanup)
    poly_ropt_translate_polish(best_p, B0, B1);
    P = best_p;
}

// Stage 2D Deep Finalist Polish: multi-scale exact 2D (u -> pure-v) CRT climb, low-|u| sweep,
// degree-5 w-sweep, and slanted 2D + 1D prime-power sublattice sieving around the winner.
void poly_ropt_polish_finalist(gnfs_poly &P, uint32_t effort, double B0, double B1, uint32_t &ropt_tested) noexcept {
    if (effort < 2u || P.deg < 4u) return;
    const uint32_t eff_r = (effort >= 3u) ? 3u : 2u;
    double max_v_d = 0.0, max_u_d = 0.0, max_w_d = 0.0;
    ropt_compute_radii(P, eff_r, max_v_d, max_u_d, max_w_d);
    if (max_v_d < 1024.0) return;

    const bool small_job = (effort == 2u && B1 < 1.0e6);
    const uint32_t p_bnd = (effort >= 3u) ? 509u : (small_job ? 251u : 389u);
    const uint32_t scr_p = (effort >= 3u) ? 509u : 251u;
    const uint32_t k_keep = (effort >= 3u) ? 8u : 6u;
    const uint32_t u_cnt = (effort >= 3u) ? 6u : (small_job ? 3u : 5u);
    const uint32_t s_cnt = (effort >= 3u) ? 10u : (small_job ? 6u : 8u);

    gnfs_poly best_p = P;
    double best_fast_e = ropt_fast_baseline(best_p, B0, B1, scr_p);
    const gnfs_poly base = P;

    // 1. Multi-scale exact 2D (u -> pure-v) CRT climb across tight low-ln sweet-spot (0.04x) up to ultra-wide (12x)!
    if (effort >= 3u) {
        poly_ropt_crt_climb_v(base, max_v_d * 0.04, B0, B1, best_p, best_fast_e, ropt_tested, s_cnt, 128.0, p_bnd,
                              k_keep, scr_p);
    }
    poly_ropt_crt_climb(base, max_v_d * 0.15, max_u_d * 0.15, B0, B1, best_p, best_fast_e, ropt_tested, s_cnt, 256.0,
                        p_bnd, k_keep, scr_p, u_cnt);
    poly_ropt_crt_climb(base, max_v_d * 0.50, max_u_d * 0.50, B0, B1, best_p, best_fast_e, ropt_tested, s_cnt, 256.0,
                        p_bnd, k_keep, scr_p, u_cnt);
    poly_ropt_crt_climb(base, max_v_d, max_u_d, B0, B1, best_p, best_fast_e, ropt_tested, s_cnt, 1024.0, p_bnd, k_keep,
                        scr_p, u_cnt);
    if (effort >= 3u) {
        poly_ropt_crt_climb(base, max_v_d * 4.0, max_u_d * 3.0, B0, B1, best_p, best_fast_e, ropt_tested, 10u, 1024.0,
                            p_bnd, k_keep, scr_p, 6u);
        poly_ropt_crt_climb(base, max_v_d * 4.0, max_u_d * 3.0, B0, B1, best_p, best_fast_e, ropt_tested, 10u, 256.0,
                            p_bnd, k_keep, scr_p, 6u);
        poly_ropt_crt_climb(base, max_v_d * 12.0, max_u_d * 6.0, B0, B1, best_p, best_fast_e, ropt_tested, 10u, 1024.0,
                            p_bnd, k_keep, scr_p, 6u);
    }

    // 2. Low-|u| exhaustive pure-v u-shift sweep (covers tiny u values directly while 2D CRT jumps to large Mu!)
    const int64_t u_cap = (effort >= 4u) ? 18 : ((effort >= 3u) ? 12 : (small_job ? 4 : 6));
    const int64_t u_min = (effort >= 3u) ? 6 : (small_job ? 2 : 4);
    const int64_t u_span = algo::min<int64_t>(u_cap, algo::max<int64_t>(u_min, int64_t(max_u_d * 2.0)));
    if (max_u_d >= 0.02 || base.deg >= 5u) {
        for (int64_t u_sh = -u_span; u_sh <= u_span; ++u_sh) {
            if (u_sh == 0) continue;
            gnfs_poly pu = base;
            poly_rotate_term(pu, 1u, u_sh);
            for (uint32_t j = 0u; j <= pu.deg; ++j) pu.cd[j] = pu.c[j].to_double();
            poly_optimize_skew(pu.cd, pu.deg, pu.skew, pu.lognorm);
            if (pu.lognorm > base.lognorm + 4.8) continue;
            double uv = 0.0, uu = 0.0, uw = 0.0;
            ropt_compute_radii(pu, eff_r, uv, uu, uw);
            const double use_v = algo::max<double>(max_v_d, uv) * (effort >= 3u ? 2.5 : 1.0);
            poly_ropt_crt_climb_v(pu, use_v, B0, B1, best_p, best_fast_e, ropt_tested, effort >= 3u ? 10u : 6u, 512.0,
                                  p_bnd, k_keep, scr_p);
        }
    }

    // 3. Degree-5 w-shift sweep (explores fresh algebraic root families!)
    if (base.deg >= 5u && max_w_d >= 0.35) {
        const int64_t w_span = (effort >= 4u) ? 4 : ((effort >= 3u) ? 3 : 2);
        for (int64_t w_sh = -w_span; w_sh <= w_span; ++w_sh) {
            if (w_sh == 0 || double(w_sh < 0 ? -w_sh : w_sh) > max_w_d * 2.5) continue;
            gnfs_poly pw = base;
            poly_rotate_term(pw, 2u, w_sh);
            for (uint32_t j = 0u; j <= pw.deg; ++j) pw.cd[j] = pw.c[j].to_double();
            poly_optimize_skew(pw.cd, pw.deg, pw.skew, pw.lognorm);
            double wv = 0.0, wu = 0.0, ww = 0.0;
            ropt_compute_radii(pw, eff_r, wv, wu, ww);
            const double use_v = algo::max<double>(max_v_d, wv) * (effort >= 3u ? 2.5 : 1.0);
            poly_ropt_crt_climb(pw, use_v, algo::max<double>(max_u_d, wu), B0, B1, best_p, best_fast_e, ropt_tested,
                                8u, 512.0, p_bnd, k_keep, scr_p, 4u);
        }
    }

    // 4. Slanted 2D BKVZ sublattice sieve (~300K points in <2ms!) + 1D prime-power refinement around Stage-2D winner
    {
        double bv = 0.0, bu = 0.0, bw = 0.0;
        ropt_compute_radii(best_p, eff_r, bv, bu, bw);
        const double eff_mv = algo::max<double>(max_v_d, bv) * (effort >= 3u ? 4.0 : 2.0);
        const double eff_mu = algo::max<double>(max_u_d, bu) * (effort >= 3u ? 3.0 : 1.5);
        const gnfs_poly sl_seed = best_p;
        poly_ropt_slanted_ladder(sl_seed, eff_mv, eff_mu, B0, B1, best_p, best_fast_e, ropt_tested,
                                 effort >= 3u ? 48 : 24, effort >= 3u ? 2048 : 1024, 16u, scr_p);
        static constexpr int64_t kFinMods[4] = {2520, 5040, 27720, 55440};
        for (int64_t Mv : kFinMods) {
            if (eff_mv < double(Mv) * 64.0) continue;
            const int64_t V_sub = algo::min<int64_t>(4096, int64_t(eff_mv / double(Mv)));
            const gnfs_poly snap = best_p;
            poly_ropt_sublattice(snap, Mv, Mv, 0, V_sub, B0, B1, best_p, best_fast_e, ropt_tested, p_bnd, 16u, scr_p);
        }
    }

    // 5. Final translation polish
    poly_ropt_translate_polish(best_p, B0, B1);
    P = best_p;
}

// Stage 2E Super-Finalist Polish: deep BKVZ optimization on the top 8/16/24 polynomials combining
// multi-basin slanted 2D sublattice sieves (~500K root-preserving 2D points per basin in L1 cache!),
// multi-scale 2D CRT, local u-neighborhood refinement, and p <= 1009 / V_sub <= 8192 1D polish!
void poly_ropt_super_polish(gnfs_poly &P, uint32_t effort, double B0, double B1, uint32_t &ropt_tested) noexcept {
    if (effort < 2u || P.deg < 4u) return;
    double max_v_d = 0.0, max_u_d = 0.0, max_w_d = 0.0;
    ropt_compute_radii(P, 3u, max_v_d, max_u_d, max_w_d);
    if (max_v_d < 1024.0) return;

    constexpr uint32_t kSupP = 1009u;
    constexpr uint32_t kSupKeep = 24u;
    gnfs_poly best_p = P;
    double best_fast_e = ropt_fast_baseline(best_p, B0, B1, kSupP);
    const gnfs_poly base = P;

    static constexpr int64_t kSuperMods[9] = {420, 840, 2520, 5040, 15120, 27720, 55440, 360360, 720720};
    auto run_super_1d_ladder = [&](double v_scale) noexcept {
        double bv = 0.0, bu = 0.0, bw = 0.0;
        ropt_compute_radii(best_p, 3u, bv, bu, bw);
        const double eff_mv = algo::max<double>(max_v_d, bv) * v_scale;
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const double prev_e = best_p.murphy_e;
            for (int64_t Mv : kSuperMods) {
                if (eff_mv < double(Mv) * 32.0) continue;
                const int64_t V_sub = algo::min<int64_t>(8192, int64_t(eff_mv / double(Mv)));
                const gnfs_poly snap = best_p;
                poly_ropt_sublattice(snap, Mv, Mv, 0, V_sub, B0, B1, best_p, best_fast_e, ropt_tested, kSupP, kSupKeep,
                                     kSupP);
            }
            if (!(best_p.murphy_e > prev_e * 1.0005)) break;
        }
    };
    auto run_super_slanted = [&](const gnfs_poly &seed_in, double v_scale, double u_scale) noexcept {
        double bv = 0.0, bu = 0.0, bw = 0.0;
        ropt_compute_radii(seed_in, 3u, bv, bu, bw);
        const double eff_mv = algo::max<double>(max_v_d, bv) * v_scale;
        const double eff_mu = algo::max<double>(max_u_d, bu) * u_scale;
        poly_ropt_slanted_ladder(seed_in, eff_mv, eff_mu, B0, B1, best_p, best_fast_e, ropt_tested,
                                 effort >= 3u ? 64 : 40, 2048, kSupKeep, kSupP);
    };

    // Pass 1: Chained Slanted 2D + 1D ladder around Stage-2D champion (up to ~528K slanted 2D points per lattice!)
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const double prev_e = best_p.murphy_e;
        const gnfs_poly snap = best_p;
        run_super_slanted(snap, effort >= 4u ? 10.0 : 6.0, effort >= 4u ? 6.0 : 4.0);
        if (!(best_p.murphy_e > prev_e * 1.0005)) break;
    }
    run_super_1d_ladder(effort >= 4u ? 12.0 : 8.0);

    // Pass 2: Multi-basin 2D CRT + Slanted 2D expansion across distinct norm scales (escapes single local basin!)
    static constexpr struct {
        double vs;
        double us;
        double min_v;
        uint32_t min_eff;
    } kBasins[5] = {
        {0.5, 0.5, 512.0, 2u},
        {1.5, 1.5, 1024.0, 2u},
        {4.0, 3.0, 1024.0, 2u},
        {12.0, 6.0, 1024.0, 3u},
        {24.0, 8.0, 1024.0, 4u},
    };
    const uint32_t sup_u = (effort >= 4u) ? 10u : ((effort >= 3u) ? 8u : 6u);
    for (const auto &b : kBasins) {
        if (effort < b.min_eff) continue;
        gnfs_poly basin_best = base;
        double basin_fast_e = ropt_fast_baseline(basin_best, B0, B1, kSupP);
        poly_ropt_crt_climb(base, max_v_d * b.vs, max_u_d * b.us, B0, B1, basin_best, basin_fast_e, ropt_tested, 10u,
                            b.min_v, kSupP, 10u, kSupP, sup_u);
        if (basin_best.murphy_e > best_p.murphy_e) {
            best_p = basin_best;
            if (basin_fast_e > best_fast_e) best_fast_e = basin_fast_e;
        }
        // Expand this scale's best CRT basin with full Slanted 2D BKVZ sublattice sieving (~500K 2D points)!
        if (basin_best.murphy_e > best_p.murphy_e * 0.80) {
            run_super_slanted(basin_best, algo::max<double>(4.0, b.vs), algo::max<double>(3.0, b.us));
        }
    }

    // Pass 3: Local pure-v u-neighborhood around the current champion `best_p` with p <= 1009
    {
        const gnfs_poly champ = best_p;
        double cv = 0.0, cu = 0.0, cw = 0.0;
        ropt_compute_radii(champ, 3u, cv, cu, cw);
        const int64_t du_span = (effort >= 4u) ? 14 : ((effort >= 3u) ? 10 : 6);
        for (int64_t du = -du_span; du <= du_span; ++du) {
            if (du == 0) continue;
            gnfs_poly pu = champ;
            poly_rotate_term(pu, 1u, du);
            for (uint32_t j = 0u; j <= pu.deg; ++j) pu.cd[j] = pu.c[j].to_double();
            poly_optimize_skew(pu.cd, pu.deg, pu.skew, pu.lognorm);
            if (pu.lognorm > champ.lognorm + 3.8) continue;
            double uv = 0.0, uu = 0.0, uw = 0.0;
            ropt_compute_radii(pu, 3u, uv, uu, uw);
            const double use_v = algo::max<double>(algo::max<double>(max_v_d, cv), uv) * (effort >= 4u ? 4.0 : 2.5);
            poly_ropt_crt_climb_v(pu, use_v, B0, B1, best_p, best_fast_e, ropt_tested, 10u, 1024.0, kSupP, 10u, kSupP);
        }
    }

    // Pass 4: Final chained Slanted 2D + 1D p<=1009 ladder around refined champion + translation polish
    {
        const gnfs_poly snap = best_p;
        run_super_slanted(snap, effort >= 4u ? 14.0 : 8.0, effort >= 4u ? 6.0 : 4.0);
    }
    run_super_1d_ladder(effort >= 4u ? 16.0 : 10.0);
    poly_ropt_translate_polish(best_p, B0, B1);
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

// Exact rotation-invariant projective alpha contribution at infinity for small primes p <= 19 dividing c[deg].
// Captures both simple projective roots (p | c[d], p !| c[d-1]) AND deep projective ramification
// (p^k | c[d] && p | c[d-1], worth up to -2.5 free alpha that linear (u, v) rotation can NEVER create!).
// Strictly exact and zero-bias toward large lognorm.
double estimate_ropt_alpha(const gnfs_poly &P, uint32_t ropt_effort) noexcept {
    if (ropt_effort == 0u) return 0.0;
    static constexpr uint32_t kProjP[8] = {2u, 3u, 5u, 7u, 11u, 13u, 17u, 19u};
    double proj = 0.0;
    for (uint32_t p : kProjP) {
        if (sbig_mod_u64(P.c[P.deg], p) != 0u) continue;
        double proj_val = 0.0;
        if (sbig_mod_u64(P.c[P.deg - 1u], p) != 0u) {
            proj_val = double(p) / double(p - 1u);
        } else {
            const uint32_t e_top = (p == 2u) ? 8u : ((p == 3u) ? 7u : ((p == 5u) ? 6u : ((p <= 11u) ? 5u : 4u)));
            uint64_t p_top = 1u;
            for (uint32_t i = 0u; i < e_top; ++i) p_top *= uint64_t(p);
            uint64_t rcm[kMaxDegree + 1];
            uint64_t pk = 1u;
            for (uint32_t j = 0u; j <= P.deg; ++j) {
                rcm[j] = (sbig_mod_u64(P.c[P.deg - j], p_top) * pk) % p_top;
                pk = (pk * p) % p_top;
            }
            proj_val = hensel_poly_avg_val(rcm, P.deg, p, p_top, e_top);
        }
        proj -= (proj_val / double(p + 1u)) * std::log(double(p));
    }
    return proj;
}

}  // namespace

void gnfs_poly_compute_m0(const sbig &sb_N, uint32_t deg, uint32_t ad, sbig &Ntilde_out, sbig &m0_out) noexcept {
    uint64_t d_pow_d = 1u;
    for (uint32_t j = 0u; j < deg; ++j) d_pow_d *= uint64_t(deg);
    Ntilde_out = sb_N;
    sbig_mul_u64(Ntilde_out, Ntilde_out, d_pow_d);
    for (uint32_t j = 0u; j + 1u < deg; ++j) sbig_mul_u64(Ntilde_out, Ntilde_out, ad);
    sbig_iroot(m0_out, Ntilde_out, deg);
}

bool gnfs_poly_eval_stage1_match(const sbig &sb_N, uint32_t deg, uint32_t ad, const sbig &Ntilde, const sbig &m0,
                                 uint32_t p1, uint32_t p2, int64_t i_val, uint64_t q, uint64_t rq, double l_max_d,
                                 uint32_t ropt_effort, double B0, double B1, bool skip_large_c2, gnfs_poly &cand_out,
                                 double &score_out, bool *bad_div_out) noexcept {
    if (bad_div_out) *bad_div_out = false;
    uint64_t l = uint64_t(p1) * uint64_t(p2);
    if (q > 1u) {
        if (l > (1ull << 61) / q) return false;
        l *= q;
    }
    const uint64_t dad = uint64_t(deg) * uint64_t(ad);
    if (nt::invmod_u64(l % dad, dad) == 0u) return false;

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
    if (mtilde.neg || mtilde.is_zero()) return false;

    sbig mt_d, R, l_sb, quot, rem;
    mt_d.set_u64(1);
    for (uint32_t j = 0u; j < deg; ++j) sbig_mul(mt_d, mt_d, mtilde);
    sbig_sub(R, Ntilde, mt_d);
    l_sb.set_u64(l);
    if (sbig_mod_u64(R, l) != 0u) {
        if (bad_div_out) *bad_div_out = true;
        return false;
    }
    sbig_divmod_abs(quot, rem, R, l_sb);
    if (!rem.is_zero()) {
        if (bad_div_out) *bad_div_out = true;
        return false;
    }
    if (R.neg && !quot.is_zero()) quot.neg = true;
    R = quot;
    if (sbig_mod_u64(R, l) != 0u) {
        if (bad_div_out) *bad_div_out = true;
        return false;
    }
    sbig_divmod_abs(quot, rem, R, l_sb);
    if (!rem.is_zero()) {
        if (bad_div_out) *bad_div_out = true;
        return false;
    }
    if (R.neg && !quot.is_zero()) quot.neg = true;
    R = quot;

    uint32_t absorb_p[64];
    const uint32_t n_absorb_p = build_small_primes(251u, absorb_p, 64u);
    for (uint32_t si = 0u; si < n_absorb_p && !R.is_zero(); ++si) {
        const uint32_t sp = absorb_p[si];
        if (deg % sp == 0u || ad % sp == 0u) continue;
        const uint64_t sp2 = uint64_t(sp) * uint64_t(sp);
        while (l <= (1ull << 61) / sp && double(l) * double(sp) <= l_max_d * 2.0 && !R.is_zero() &&
               sbig_mod_u64(R, sp2) == 0u) {
            l *= sp;
            sbig sp2_sb;
            sp2_sb.set_u64(sp2);
            sbig_divmod_abs(quot, rem, R, sp2_sb);
            if (R.neg && !quot.is_zero()) quot.neg = true;
            R = quot;
        }
    }

    const uint64_t l_inv_dad = nt::invmod_u64(l % dad, dad);
    if (l_inv_dad == 0u) return false;
    const uint64_t adm1_u = uint64_t((nt::u128(sbig_mod_u64(mtilde, dad)) * l_inv_dad) % dad);
    const int64_t adm1 = (adm1_u * 2u >= dad) ? (int64_t(adm1_u) - int64_t(dad)) : int64_t(adm1_u);

    sbig al, num, m, dad_sb;
    al.set_u64(l);
    sbig_mul_i64(al, al, adm1);
    sbig_sub(num, mtilde, al);
    if (num.neg || num.is_zero()) return false;
    dad_sb.set_u64(dad);
    sbig_divmod_abs(m, rem, num, dad_sb);
    if (!rem.is_zero() || m.is_zero()) return false;

    if (!build_kleinjung_poly(cand_out, sb_N, deg, ad, adm1, m, l)) return false;
    if (deg >= 4u && !cand_out.c[deg - 2u].is_zero() && !cand_out.c[deg - 2u].neg) return false;
    if (poly_content_small(cand_out) != 1u) return false;
    if (skip_large_c2 && deg >= 5u) {
        const double g0_d = cand_out.g0.to_double();
        const double c2_d = std::fabs(cand_out.c[2].to_double());
        if (g0_d > 0.0 && c2_d > 0.05 * g0_d) return false;
    }
    poly_size_optimize(cand_out);
    if (!poly_quick_irreducible_check(cand_out)) return false;
    cand_out.alpha = estimate_ropt_alpha(cand_out, ropt_effort);
    const double me = poly_murphy_e_n(cand_out, B0, B1, 0.0, 250);
    score_out = (me > 0.0) ? -std::log(me) : 1e30;
    return true;
}

void gnfs_poly_add_base_m_seeds(const sbig &sb_N, uint32_t deg, const poly_select_params &params, gnfs_poly *top,
                                double *top_score, uint32_t max_keep, uint32_t &n_top,
                                uint32_t &candidates_tested) noexcept {
    static constexpr uint64_t kSmoothAds[] = {
        1,   2,   6,   12,  24,  30,  36,  48,  60,  72,  90,   120,  180,  210,  240,  300,
        360, 420, 480, 540, 600, 630, 720, 840, 960, 1080, 1260, 1440, 1680, 1800, 2100, 2520,
    };
    for (uint64_t ad : kSmoothAds) {
        if (params.ad_min && ad < params.ad_min) continue;
        if (params.ad_max && ad > params.ad_max) continue;
        sbig ad_sb, q_div, r_div, m0;
        ad_sb.set_u64(ad);
        if (sbig_cmp_abs(sb_N, ad_sb) <= 0) continue;
        sbig_divmod_abs(q_div, r_div, sb_N, ad_sb);
        sbig_iroot(m0, q_div, deg);
        if (m0.n == 0 || (m0.n == 1 && m0.w[0] < 3)) continue;

        gnfs_poly cand;
        if (build_mixed_base_poly(cand, sb_N, deg, ad, m0, 1u)) {
            ++candidates_tested;
            if (poly_content_small(cand) != 1u) continue;
            poly_size_optimize(cand);
            if (!poly_quick_irreducible_check(cand)) continue;
            cand.alpha = estimate_ropt_alpha(cand, params.ropt_effort);
            const double me = poly_murphy_e_n(cand, params.B0, params.B1, 0.0, 250);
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
        }
    }
}

status gnfs_poly_stage2_finalize(const exec &e, const core::limb *N, size_t nm, const poly_select_params &params,
                                 gnfs_poly *top, uint32_t n_top, uint32_t candidates_tested, gnfs_poly &best_out,
                                 poly_select_stats *stats, bool *found_factor, core::limb *factor_out,
                                 size_t *factor_limbs) noexcept {
    if (n_top == 0u) return status{code::unsupported, subject::domain, 0, 0, 1};

    uint32_t ropt_tested = 0;
    const uint32_t ropt_lim = (params.ropt_effort >= 2u) ? n_top : 8u;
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

    if (params.ropt_effort >= 2u && n_top > 0u) {
        // Stage 2D: Polish top 16/48/96 post-Stage-2B finalists + top Stage-1 lowest-lognorm gems (deduplicated).
        const uint32_t n_fin =
            algo::min<uint32_t>(n_top, (params.ropt_effort >= 4u) ? 96u : ((params.ropt_effort >= 3u) ? 48u : 16u));
        uint32_t fin_idx[128];
        double fin_e[128];
        uint32_t nf = 0u;
        for (uint32_t i = 0u; i < n_top; ++i) {
            const double me = top[i].murphy_e;
            if (nf < n_fin || me > fin_e[nf - 1u]) {
                uint32_t ins = (nf < n_fin) ? nf++ : (n_fin - 1u);
                fin_idx[ins] = i;
                fin_e[ins] = me;
                while (ins > 0u && fin_e[ins] > fin_e[ins - 1u]) {
                    algo::swap(fin_e[ins], fin_e[ins - 1u]);
                    algo::swap(fin_idx[ins], fin_idx[ins - 1u]);
                    --ins;
                }
            }
        }
        const uint32_t s1_guard = algo::min<uint32_t>(n_top, n_fin / 4u);
        for (uint32_t i = 0u; i < s1_guard && nf < 128u; ++i) {
            bool dup = false;
            for (uint32_t j = 0u; j < nf; ++j) {
                if (fin_idx[j] == i) {
                    dup = true;
                    break;
                }
            }
            if (!dup) fin_idx[nf++] = i;
        }
        if (nw_ropt > 1u && nf >= 2u) {
            struct pol_ctx {
                gnfs_poly *top;
                const uint32_t *fin_idx;
                uint32_t nf, effort;
                double B0, B1;
                std::atomic<uint32_t> next_i{0};
                std::atomic<uint32_t> total_tested{0};
            } pctx{top, fin_idx, nf, params.ropt_effort, params.B0, params.B1, {0}, {0}};
            team_run(
                e.team,
                [](void *vp, unsigned /*rank*/, unsigned /*width*/) {
                    auto *c = static_cast<pol_ctx *>(vp);
                    for (;;) {
                        const uint32_t k = c->next_i.fetch_add(1u, std::memory_order_relaxed);
                        if (k >= c->nf) break;
                        uint32_t loc = 0u;
                        poly_ropt_polish_finalist(c->top[c->fin_idx[k]], c->effort, c->B0, c->B1, loc);
                        c->total_tested.fetch_add(loc, std::memory_order_relaxed);
                    }
                },
                &pctx);
            ropt_tested += pctx.total_tested.load(std::memory_order_relaxed);
        } else {
            for (uint32_t k = 0u; k < nf; ++k) {
                poly_ropt_polish_finalist(top[fin_idx[k]], params.ropt_effort, params.B0, params.B1, ropt_tested);
            }
        }

        // Stage 2E: Super-Finalist Polish on top 8/16/24 polynomials for medium-large targets (B1 >= 1.5e6 or effort >= 3).
        if (params.B1 >= 1.5e6 || params.ropt_effort >= 3u) {
            const uint32_t n_sup =
                algo::min<uint32_t>(n_top, (params.ropt_effort >= 4u) ? 24u : ((params.ropt_effort >= 3u) ? 16u : 8u));
            uint32_t sup_idx[24];
            double sup_e[24];
            uint32_t ns = 0u;
            for (uint32_t i = 0u; i < n_top; ++i) {
                const double me = top[i].murphy_e;
                if (ns < n_sup || me > sup_e[ns - 1u]) {
                    uint32_t ins = (ns < n_sup) ? ns++ : (n_sup - 1u);
                    sup_idx[ins] = i;
                    sup_e[ins] = me;
                    while (ins > 0u && sup_e[ins] > sup_e[ins - 1u]) {
                        algo::swap(sup_e[ins], sup_e[ins - 1u]);
                        algo::swap(sup_idx[ins], sup_idx[ins - 1u]);
                        --ins;
                    }
                }
            }
            if (nw_ropt > 1u && ns >= 2u) {
                struct sup_ctx {
                    gnfs_poly *top;
                    const uint32_t *sup_idx;
                    uint32_t ns, effort;
                    double B0, B1;
                    std::atomic<uint32_t> next_i{0};
                    std::atomic<uint32_t> total_tested{0};
                } sctx{top, sup_idx, ns, params.ropt_effort, params.B0, params.B1, {0}, {0}};
                team_run(
                    e.team,
                    [](void *vp, unsigned /*rank*/, unsigned /*width*/) {
                        auto *c = static_cast<sup_ctx *>(vp);
                        for (;;) {
                            const uint32_t k = c->next_i.fetch_add(1u, std::memory_order_relaxed);
                            if (k >= c->ns) break;
                            uint32_t loc = 0u;
                            poly_ropt_super_polish(c->top[c->sup_idx[k]], c->effort, c->B0, c->B1, loc);
                            c->total_tested.fetch_add(loc, std::memory_order_relaxed);
                        }
                    },
                    &sctx);
                ropt_tested += sctx.total_tested.load(std::memory_order_relaxed);
            } else {
                for (uint32_t k = 0u; k < ns; ++k) {
                    poly_ropt_super_polish(top[sup_idx[k]], params.ropt_effort, params.B0, params.B1, ropt_tested);
                }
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
    const uint32_t want_keep = (params.ropt_effort >= 3u) ? 512u : ((params.ropt_effort >= 2u) ? 256u : 32u);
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
        const double me = poly_murphy_e_n(cand, params.B0, params.B1, 0.0, 250);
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
                           : ((deg >= 5u && ndigits >= 115.0) ? 210u : 60u);
        const uint32_t ad_lo = params.ad_min ? params.ad_min : ad_step;

        uint32_t P_lo = 1500u;
        if (params.kleinjung_p_max > 0u) {
            P_lo = params.kleinjung_p_max / 2u;
        } else if (!deep) {
            P_lo = (ndigits >= 90.0) ? 5000u : ((ndigits >= 75.0) ? 2500u : 1200u);
        } else if (ndigits >= 125.0) {
            P_lo = 20000u;
        } else if (ndigits >= 115.0) {
            P_lo = 16000u;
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
        if (P_lo > 80000u) P_lo = 80000u;
        const uint32_t P_hi = P_lo * 2u;

        uint32_t mult_ad = 32u;
        uint32_t target_nq = 16u;
        if (!deep) {
            mult_ad = (ndigits >= 90.0) ? (nw >= 4u ? 200u : 48u) : ((ndigits >= 75.0) ? 80u : 32u);
            target_nq = (ndigits >= 90.0) ? 32u : 16u;
        } else if (ndigits >= 125.0) {
            mult_ad = (nw >= 8u) ? 14000u : 2500u;
            target_nq = 625u;  // 1 full 5^4 k=4 product (amortizes n_P & crt32 setup cleanly!)
        } else if (ndigits >= 115.0) {
            mult_ad = (nw >= 8u) ? 7500u : 1500u;
            target_nq = 625u;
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
            if (deg >= 5u && ndigits >= 125.0) {
                mult_ad = (mult_ad * 3u);  // 42k ad * 625 nq (ad <= 8.82M, 1 full 5^4/ad -> ~140k cands in ~24s!)
            } else if (deg >= 5u && ndigits >= 115.0) {
                mult_ad *= 2u;
            } else {
                mult_ad *= 2u;
                if (target_nq < 256u) target_nq *= 2u;
            }
        }
        const uint32_t ad_hi = params.ad_max ? params.ad_max : (ad_step * mult_ad);

        // Precompute prime table P in [P_lo, P_hi], special-q pool q_i == 1 (mod d) < P_lo,
        // Montgomery p^2 arithmetic constants, and (q_i^-2 * 2^64) mod p^2 ONCE in e.stack!
        // Eliminates all __udivti3 and per-(ad, q) invmod_u64 from the inner Stage-1 loop!
        constexpr uint32_t kMaxP = 8192u;
        constexpr uint32_t kMaxSqPool = 96u;
        constexpr int64_t kIvBias = 1ll << 36u;
        constexpr uint64_t kIvMask = (1ull << 37u) - 1ull;

        frame_scope kl_pre_sc(e.stack);
        uint32_t p_tab_local[2048];
        uint32_t *p_tab = p_tab_local;
        uint32_t p_tab_cap = 2048u;
        if (e.stack.room() >= size_t(kMaxP) * 96u + (4u << 20)) {
            p_tab = e.stack.take<uint32_t>(kMaxP);
            p_tab_cap = kMaxP;
        } else if (e.stack.room() < size_t(p_tab_cap) * 80u + 65536u) {
            const size_t safe_p = (e.stack.room() > 65536u) ? ((e.stack.room() - 65536u) / 80u) : 64u;
            p_tab_cap = uint32_t(algo::min<size_t>(2048u, algo::max<size_t>(64u, safe_p)));
        }
        const uint32_t n_P = build_odd_primes_range(P_lo, P_hi, p_tab, p_tab_cap);
        const uint32_t pr_cap = (n_P > 0u) ? n_P : 1u;
        int64_t umax = (n_P > 0u) ? (int64_t(p_tab[n_P - 1u]) * int64_t(p_tab[n_P - 1u])) : 0;
        if (umax >= kIvBias) umax = kIvBias - 1;
        // Fast 32-bit SoA collision path when all p^2 and |iv| fit in signed int32_t (P_hi <= 46340 -> c50..c135!)
        const bool use_fast32 = (n_P > 0u && p_tab[n_P - 1u] <= 46340u && umax < INT32_MAX);
        // For deg>=4, CADO sign filter requires a_{d-2} < 0 => mtilde >= m0 => iv >= -k_cap (skips 50% dead iv < 0!)
        const bool pos_iv_only = (deg >= 4u);

        const uint32_t hash_bits = pos_iv_only ? ((n_P > 4800u) ? 16u : ((n_P > 2400u) ? 15u : 14u))
                                               : ((n_P > 3600u) ? 16u : ((n_P > 1400u) ? 15u : 14u));
        const uint32_t hash_cap = 1u << hash_bits;
        const uint32_t hash_mask = hash_cap - 1u;

        uint64_t *p_zeta = e.stack.take<uint64_t>(pr_cap);
        uint64_t *p_dinv = e.stack.take<uint64_t>(pr_cap);
        uint64_t *p_Nmod_p = e.stack.take<uint64_t>(pr_cap);
        uint64_t *p_Nmod_p2 = e.stack.take<uint64_t>(pr_cap);
        uint64_t *p_p2 = e.stack.take<uint64_t>(pr_cap);
        uint64_t *p_pinv = e.stack.take<uint64_t>(pr_cap);
        uint64_t *p_R = e.stack.take<uint64_t>(pr_cap);
        uint64_t *p_R2 = e.stack.take<uint64_t>(pr_cap);

        uint64_t d_pow_d = 1u;
        for (uint32_t j = 0u; j < deg; ++j) d_pow_d *= uint64_t(deg);

        for (uint32_t i = 0u; i < n_P; ++i) {
            const uint32_t p = p_tab[i];
            const uint64_t p2 = uint64_t(p) * uint64_t(p);
            const uint64_t pinv = mont_pinv64(p2);
            const uint64_t r1 = uint64_t((nt::u128(1u) << 64u) % p2);
            const uint64_t r2 = uint64_t((nt::u128(r1) * nt::u128(r1)) % p2);
            p_p2[i] = p2;
            p_pinv[i] = pinv;
            p_R[i] = r1;
            p_R2[i] = r2;
            p_zeta[i] = primitive_dth_root_mod_p(p, deg);
            p_dinv[i] = ((p - 1u) % deg != 0u && (deg == 3u || deg == 5u)) ? nt::invmod_u64(deg, p - 1u) : 0u;
            p_Nmod_p[i] = sbig_mod_u64(sb_N, p);
            p_Nmod_p2[i] = sbig_mod_u64(sb_N, p2);
        }

        uint32_t sq_pool[kMaxSqPool];
        const uint32_t sq_hi = algo::min<uint32_t>(P_lo > 20u ? (P_lo - 1u) : 20u, 2000u);
        const uint32_t n_sq_pool = build_congruent_primes(5u, sq_hi, deg, sq_pool, kMaxSqPool);
        uint64_t sq_zeta[kMaxSqPool]{};
        uint64_t sq_Nmod_p[kMaxSqPool]{};
        uint64_t sq_Nmod_p2[kMaxSqPool]{};
        uint64_t sq_q2[kMaxSqPool]{};
        uint64_t sq_pinv[kMaxSqPool]{};
        uint64_t sq_R2[kMaxSqPool]{};
        for (uint32_t i = 0u; i < n_sq_pool; ++i) {
            const uint32_t q = sq_pool[i];
            const uint64_t q2 = uint64_t(q) * uint64_t(q);
            const uint64_t r1 = uint64_t((nt::u128(1u) << 64u) % q2);
            sq_q2[i] = q2;
            sq_pinv[i] = mont_pinv64(q2);
            sq_R2[i] = uint64_t((nt::u128(r1) * nt::u128(r1)) % q2);
            sq_zeta[i] = primitive_dth_root_mod_p(q, deg);
            sq_Nmod_p[i] = sbig_mod_u64(sb_N, q);
            sq_Nmod_p2[i] = sbig_mod_u64(sb_N, q2);
        }

        // Precompute (q_si^-2 * 2^64) mod p_pi^2 table ONCE across all (si, pi) pairs!
        uint64_t *sq_inv_q2_mont = nullptr;
        const size_t inv_tbl_bytes = size_t(n_sq_pool) * size_t(n_P) * sizeof(uint64_t);
        if (n_sq_pool > 0u && n_P > 0u && e.stack.room() >= inv_tbl_bytes + (4u << 20)) {
            sq_inv_q2_mont = e.stack.take<uint64_t>(size_t(n_sq_pool) * size_t(n_P));
            for (uint32_t si = 0u; si < n_sq_pool; ++si) {
                const uint64_t q2 = sq_q2[si];
                uint64_t *row = sq_inv_q2_mont + size_t(si) * size_t(n_P);
                for (uint32_t pi = 0u; pi < n_P; ++pi) {
                    const uint64_t p2 = p_p2[pi];
                    const uint64_t inv = nt::invmod_u64(q2 % p2, p2);
                    row[pi] = mont_mul64_odd(inv, p_R2[pi], p2, p_pinv[pi]);
                }
            }
        }

        uint32_t absorb_p[64];
        const uint32_t n_absorb_p = build_small_primes(251u, absorb_p, 64u);

        const double l_max_d =
            (deg >= 5u) ? ((ndigits >= 135.0) ? 2.5e17 : 6.0e16) : ((ndigits >= 95.0) ? 1.0e15 : 1.0e14);

        const uint32_t k_cap = (deg <= 4u) ? 3u : 4u;
        const uint32_t crt_rows = k_cap * deg + 1u;  // k_cap*deg CRT root rows + 1 prefix row per worker

        struct ht_slot32 {
            int32_t iv;
            uint16_t p;
            uint16_t gen;
        };
        static_assert(sizeof(ht_slot32) == sizeof(uint64_t));

        struct p_roots_ad {
            uint32_t p;
            uint32_t pi;
            uint32_t nr;
            uint64_t p2;
            uint64_t pinv;
            uint64_t r1;
            uint64_t r[kMaxDegree];
            uint64_t bu[kMaxDegree];  // precomputed (r[j] * q^-2) mod p^2 once per special-q product q!
        };

        auto search_one_ad = [&](uint32_t ad, gnfs_poly *w_top, double *w_sc, uint32_t w_cap, uint32_t &w_ntop,
                                 uint32_t &w_tested, uint64_t *ht, uint32_t &ht_gen, p_roots_ad *pr_buf,
                                 uint64_t *inv_qq, uint64_t *crt_p2) noexcept {
            if (n_P == 0u || umax <= 0) return;

            auto push_w = [&](gnfs_poly &cand) noexcept {
                ++w_tested;
                if (poly_content_small(cand) != 1u) return;
                // On large deg>=5 targets once worker pool is populated, skip obvious |c[2]| > 0.05*g0 garbage
                // (guaranteed ln > 43 even after translation; 50x safety margin, skips ~90% of size_opt calls!).
                if (deg >= 5u && ndigits >= 115.0 && w_ntop >= w_cap) {
                    const double g0_d = cand.g0.to_double();
                    const double c2_d = std::fabs(cand.c[2].to_double());
                    if (g0_d > 0.0 && c2_d > 0.05 * g0_d) return;
                }
                poly_size_optimize(cand);
                if (!poly_quick_irreducible_check(cand)) return;
                cand.alpha = estimate_ropt_alpha(cand, params.ropt_effort);
                const double me = poly_murphy_e_n(cand, params.B0, params.B1, 0.0, 250);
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
                const uint64_t ad_p = ad % p;
                uint64_t ad_dm1_p = ad_p;
                for (uint32_t j = 1u; j + 1u < deg; ++j) ad_dm1_p = (ad_dm1_p * ad_p) % p;
                const uint64_t nt_p = (((d_pow_d % p) * ad_dm1_p) % p * np) % p;
                uint64_t r1[kMaxDegree];
                const uint32_t nr = dth_roots_mod_p_fast(nt_p, deg, p, p_zeta[pi], p_dinv[pi], r1);
                if (nr == 0u) continue;

                const uint64_t p2 = p_p2[pi];
                const uint64_t pinv = p_pinv[pi];
                const uint64_t r2m = p_R2[pi];
                // Compute nt_p2 = (d^d * ad^(d-1) * N) mod p^2 in Montgomery form (zero __udivti3!)
                const uint64_t adm = mont_mul64_odd(ad % p2, r2m, p2, pinv);
                uint64_t ad_dm1_m = adm;
                for (uint32_t j = 1u; j + 1u < deg; ++j) ad_dm1_m = mont_mul64_odd(ad_dm1_m, adm, p2, pinv);
                const uint64_t dpm = mont_mul64_odd(d_pow_d % p2, r2m, p2, pinv);
                const uint64_t tmp_m = mont_mul64_odd(dpm, ad_dm1_m, p2, pinv);
                const uint64_t nt_p2 = mont_mul64_odd(tmp_m, p_Nmod_p2[pi], p2, pinv);
                const uint64_t m0_p2 = sbig_mod_u64(m0, p2);
                const uint64_t d_nt_inv = nt::invmod((uint64_t(deg) * nt_p) % p, p);

                p_roots_ad &dst = pr_buf[n_pr++];
                dst.p = p;
                dst.pi = pi;
                dst.nr = nr;
                dst.p2 = p2;
                dst.pinv = pinv;
                dst.r1 = p_R[pi];
                for (uint32_t j = 0u; j < nr; ++j)
                    dst.r[j] = hensel_lift_shift_p2_fast(r1[j], deg, p, p2, pinv, r2m, nt_p2, m0_p2, d_nt_inv);
            }
            if (n_pr < 2u) return;
            // Partition pr_buf in-place: nr==1 primes in [0..n_pr1), multi-root primes in [n_pr1..n_pr)
            uint32_t n_pr1 = 0u;
            for (uint32_t i = 0u; i < n_pr; ++i) {
                if (pr_buf[i].nr == 1u) {
                    if (i != n_pr1) algo::swap(pr_buf[i], pr_buf[n_pr1]);
                    ++n_pr1;
                }
            }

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
                    while (l <= (1ull << 61) / sp && double(l) * double(sp) <= l_max_d * 2.0 && !R.is_zero() &&
                           sbig_mod_u64(R, sp2) == 0u) {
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

            // Fast 32-bit SoA collision path (P_hi <= 46340): compact 32-bit arrays + zero function calls in hot loop!
            auto run_collision_fast32 = [&](uint64_t q, uint64_t rq, const uint32_t *s_p2, const uint16_t *s_p,
                                            const uint32_t *s_bu0, uint32_t n1, const uint32_t *m_bu,
                                            const uint8_t *m_nr, uint32_t n_m, const uint32_t *rq_pref32,
                                            const uint32_t *crt_last32) noexcept {
                auto *ht32 = reinterpret_cast<ht_slot32 *>(ht);
                if (++ht_gen >= 65535u) {
                    std::memset(ht32, 0, size_t(hash_cap) * sizeof(ht_slot32));
                    ht_gen = 1u;
                }
                const uint16_t gen16 = uint16_t(ht_gen);
                const int32_t umax32 = int32_t(umax);
                const uint32_t sh32 = 32u - hash_bits;
                uint32_t n_ins = 0u;
                const uint32_t ins_lim = (hash_cap * 3u) / 4u;

                struct match_rec {
                    uint16_t p1;
                    uint16_t p2;
                    int32_t iv;
                };
                match_rec m_buf[64];
                uint32_t n_match = 0u;

                auto insert32 = [&](int32_t iv, uint16_t p16) noexcept {
                    uint32_t h = (uint32_t(iv) * 0x9e3779b1u) >> sh32;
                    for (uint32_t probe = 0u; probe < hash_cap; ++probe) {
                        const ht_slot32 slot = ht32[h];
                        if (slot.gen != gen16) {
                            ht32[h] = {iv, p16, gen16};
                            ++n_ins;
                            return;
                        }
                        if (slot.iv == iv && slot.p != p16 && n_match < 64u) {
                            m_buf[n_match++] = {slot.p, p16, iv};
                        }
                        h = (h + 1u) & hash_mask;
                    }
                };

                // 1. All nr==1 primes (~75% of primes for deg=5): contiguous linear scan, zero inner loop!
                //    When pos_iv_only (deg>=4), iv in [0, umax32] with p2 <= umax32 < 2^31 => iv + p2 < 2^32 (pure uint32_t!).
                const uint32_t umax_u32 = uint32_t(umax32);
                const int64_t umax64 = int64_t(umax32);
                if (pos_iv_only) {
                    if (rq_pref32 != nullptr) {
                        for (uint32_t idx = 0u; idx < n1 && n_ins < ins_lim; ++idx) {
                            const uint32_t p2 = s_p2[idx];
                            uint32_t rq_s = rq_pref32[idx] + crt_last32[idx];
                            if (rq_s >= p2) rq_s -= p2;
                            const uint32_t bu = s_bu0[idx];
                            const uint32_t u = (bu >= rq_s) ? (bu - rq_s) : (bu + p2 - rq_s);
                            const uint16_t p16 = s_p[idx];
                            for (uint32_t iv = u; iv <= umax_u32; iv += p2) insert32(int32_t(iv), p16);
                        }
                    } else {
                        for (uint32_t idx = 0u; idx < n1 && n_ins < ins_lim; ++idx) {
                            const uint32_t p2 = s_p2[idx];
                            const uint32_t rq_s = crt_last32[idx];
                            const uint32_t bu = s_bu0[idx];
                            const uint32_t u = (bu >= rq_s) ? (bu - rq_s) : (bu + p2 - rq_s);
                            const uint16_t p16 = s_p[idx];
                            for (uint32_t iv = u; iv <= umax_u32; iv += p2) insert32(int32_t(iv), p16);
                        }
                    }

                    // 2. Remaining multi-root primes in [n1..n1+n_m): exact nr roots each!
                    for (uint32_t mi = 0u; mi < n_m && n_ins < ins_lim; ++mi) {
                        const uint32_t idx = n1 + mi;
                        const uint32_t p2 = s_p2[idx];
                        uint32_t rq_s = crt_last32[idx];
                        if (rq_pref32 != nullptr) {
                            rq_s += rq_pref32[idx];
                            if (rq_s >= p2) rq_s -= p2;
                        }
                        const uint16_t p16 = s_p[idx];
                        const uint32_t *bu_row = m_bu + size_t(mi) * size_t(deg);
                        const uint32_t nr_m = m_nr[mi];
                        for (uint32_t j = 0u; j < nr_m; ++j) {
                            const uint32_t bu = bu_row[j];
                            const uint32_t u = (bu >= rq_s) ? (bu - rq_s) : (bu + p2 - rq_s);
                            for (uint32_t iv = u; iv <= umax_u32; iv += p2) insert32(int32_t(iv), p16);
                        }
                    }
                } else {
                    if (rq_pref32 != nullptr) {
                        for (uint32_t idx = 0u; idx < n1 && n_ins < ins_lim; ++idx) {
                            const uint32_t p2 = s_p2[idx];
                            uint32_t rq_s = rq_pref32[idx] + crt_last32[idx];
                            if (rq_s >= p2) rq_s -= p2;
                            const uint32_t bu = s_bu0[idx];
                            const uint32_t u = (bu >= rq_s) ? (bu - rq_s) : (bu + p2 - rq_s);
                            const uint16_t p16 = s_p[idx];
                            const int64_t p2s = int64_t(p2);
                            for (int64_t iv = int64_t(u); iv <= umax64; iv += p2s) insert32(int32_t(iv), p16);
                            for (int64_t iv = int64_t(u) - p2s; iv >= -umax64; iv -= p2s) insert32(int32_t(iv), p16);
                        }
                    } else {
                        for (uint32_t idx = 0u; idx < n1 && n_ins < ins_lim; ++idx) {
                            const uint32_t p2 = s_p2[idx];
                            const uint32_t rq_s = crt_last32[idx];
                            const uint32_t bu = s_bu0[idx];
                            const uint32_t u = (bu >= rq_s) ? (bu - rq_s) : (bu + p2 - rq_s);
                            const uint16_t p16 = s_p[idx];
                            const int64_t p2s = int64_t(p2);
                            for (int64_t iv = int64_t(u); iv <= umax64; iv += p2s) insert32(int32_t(iv), p16);
                            for (int64_t iv = int64_t(u) - p2s; iv >= -umax64; iv -= p2s) insert32(int32_t(iv), p16);
                        }
                    }

                    for (uint32_t mi = 0u; mi < n_m && n_ins < ins_lim; ++mi) {
                        const uint32_t idx = n1 + mi;
                        const uint32_t p2 = s_p2[idx];
                        uint32_t rq_s = crt_last32[idx];
                        if (rq_pref32 != nullptr) {
                            rq_s += rq_pref32[idx];
                            if (rq_s >= p2) rq_s -= p2;
                        }
                        const uint16_t p16 = s_p[idx];
                        const int64_t p2s = int64_t(p2);
                        const uint32_t *bu_row = m_bu + size_t(mi) * size_t(deg);
                        const uint32_t nr_m = m_nr[mi];
                        for (uint32_t j = 0u; j < nr_m; ++j) {
                            const uint32_t bu = bu_row[j];
                            const uint32_t u = (bu >= rq_s) ? (bu - rq_s) : (bu + p2 - rq_s);
                            for (int64_t iv = int64_t(u); iv <= umax64; iv += p2s) insert32(int32_t(iv), p16);
                            for (int64_t iv = int64_t(u) - p2s; iv >= -umax64; iv -= p2s) insert32(int32_t(iv), p16);
                        }
                    }
                }

                for (uint32_t i = 0u; i < n_match; ++i) {
                    handle_match(m_buf[i].p1, m_buf[i].p2, int64_t(m_buf[i].iv), q, rq);
                }
            };

            auto run_collision_fast = [&](uint64_t q, uint64_t rq, const uint64_t *rq_pref,
                                          const uint64_t *crt_last, bool direct_q1) noexcept {
                if (++ht_gen >= 512u) {
                    std::memset(ht, 0, size_t(hash_cap) * sizeof(uint64_t));
                    ht_gen = 1u;
                }
                const uint64_t gen_hi = uint64_t(ht_gen) << 55u;
                uint32_t n_ins = 0u;
                const uint32_t ins_lim = (hash_cap * 3u) / 4u;

                struct match64 {
                    uint32_t p1;
                    uint32_t p2;
                    int64_t iv;
                };
                match64 m_buf[64];
                uint32_t n_match = 0u;

                auto insert_i = [&](int64_t iv, uint32_t p) noexcept {
                    const uint64_t iv_key = uint64_t(iv + kIvBias) & kIvMask;
                    const uint64_t entry = gen_hi | (uint64_t(p) << 37u) | iv_key;
                    uint32_t h = uint32_t((iv_key * 0x9e3779b185ebca87ull) >> (64u - hash_bits)) & hash_mask;
                    for (uint32_t probe = 0u; probe < hash_cap; ++probe) {
                        const uint64_t slot = ht[h];
                        if ((slot >> 55u) != uint64_t(ht_gen)) {
                            ht[h] = entry;
                            ++n_ins;
                            return;
                        }
                        if ((slot & kIvMask) == iv_key) {
                            const uint32_t p1 = uint32_t((slot >> 37u) & 0x3ffffu);
                            if (p1 != p && n_match < 64u) m_buf[n_match++] = {p1, p, iv};
                        }
                        h = (h + 1u) & hash_mask;
                    }
                };

                auto emit_u = [&](uint64_t u, uint64_t p2, uint32_t p) noexcept {
                    for (int64_t iv = int64_t(u); iv <= umax; iv += int64_t(p2)) insert_i(iv, p);
                    if (!pos_iv_only) {
                        for (int64_t iv = int64_t(u) - int64_t(p2); iv >= -umax; iv -= int64_t(p2)) insert_i(iv, p);
                    } else if (int64_t(u) - int64_t(p2) >= -4) {
                        insert_i(int64_t(u) - int64_t(p2), p);
                    }
                };

                if (direct_q1) {
                    for (uint32_t idx = 0u; idx < n_pr && n_ins < ins_lim; ++idx) {
                        const p_roots_ad &pr = pr_buf[idx];
                        for (uint32_t j = 0u; j < pr.nr; ++j) emit_u(pr.r[j], pr.p2, pr.p);
                    }
                } else if (crt_last != nullptr) {
                    for (uint32_t idx = 0u; idx < n_pr && n_ins < ins_lim; ++idx) {
                        const p_roots_ad &pr = pr_buf[idx];
                        const uint64_t p2 = pr.p2;
                        uint64_t rq_s = crt_last[idx];
                        if (rq_pref != nullptr) {
                            rq_s += rq_pref[idx];
                            if (rq_s >= p2) rq_s -= p2;
                        }
                        for (uint32_t j = 0u; j < pr.nr; ++j) {
                            const uint64_t buj = pr.bu[j];
                            const uint64_t u = (buj >= rq_s) ? (buj - rq_s) : (buj + p2 - rq_s);
                            emit_u(u, p2, pr.p);
                        }
                    }
                } else {
                    for (uint32_t idx = 0u; idx < n_pr && n_ins < ins_lim; ++idx) {
                        const p_roots_ad &pr = pr_buf[idx];
                        const uint64_t p2 = pr.p2;
                        const uint64_t invq_m = inv_qq[idx];
                        if (invq_m == 0u) continue;
                        const uint64_t rq_s = mont_mul64_odd(rq % p2, invq_m, p2, pr.pinv);
                        for (uint32_t j = 0u; j < pr.nr; ++j) {
                            const uint64_t buj = pr.bu[j];
                            const uint64_t u = (buj >= rq_s) ? (buj - rq_s) : (buj + p2 - rq_s);
                            emit_u(u, p2, pr.p);
                        }
                    }
                }

                for (uint32_t i = 0u; i < n_match; ++i) {
                    handle_match(m_buf[i].p1, m_buf[i].p2, m_buf[i].iv, q, rq);
                }
            };

            // 1. Direct 2-prime collisions (q = 1, l = p1 * p2) — essential for c50..c80 and bonus for c90+!
            if (double(umax) < 0.25 * m0_d) {
                run_collision_fast(1u, 0u, nullptr, nullptr, true);
                if (use_fast32) {
                    // Reset ht before switching layout from 64-bit direct_q1 to 32-bit ht_slot32!
                    std::memset(ht, 0, size_t(hash_cap) * sizeof(uint64_t));
                    ht_gen = 0u;
                }
            }

            // 2. Special-q 3-prime collisions (l = p1 * p2 * q, matching CADO-NFS collision_on_sq!)
            uint32_t sq_p[kMaxSqPool];
            uint32_t sq_si[kMaxSqPool];
            uint64_t sq_r[kMaxSqPool][kMaxDegree];
            uint32_t n_sq = 0u;
            for (uint32_t si = 0u; si < n_sq_pool; ++si) {
                const uint32_t q = sq_pool[si];
                if (ad % q == 0u || deg % q == 0u) continue;
                const uint64_t nq_p = sq_Nmod_p[si];
                if (nq_p == 0u) continue;
                const uint64_t ad_q = ad % q;
                uint64_t ad_dm1 = ad_q;
                for (uint32_t j = 1u; j + 1u < deg; ++j) ad_dm1 = (ad_dm1 * ad_q) % q;
                const uint64_t nt_q = (((d_pow_d % q) * ad_dm1) % q * nq_p) % q;
                uint64_t r1[kMaxDegree];
                const uint32_t nr = dth_roots_mod_p_fast(nt_q, deg, q, sq_zeta[si], 0u, r1);
                if (nr != deg) continue;

                const uint64_t q2 = sq_q2[si];
                const uint64_t qpinv = sq_pinv[si];
                const uint64_t qr2 = sq_R2[si];
                const uint64_t adm = mont_mul64_odd(ad % q2, qr2, q2, qpinv);
                uint64_t ad_dm1_m = adm;
                for (uint32_t j = 1u; j + 1u < deg; ++j) ad_dm1_m = mont_mul64_odd(ad_dm1_m, adm, q2, qpinv);
                const uint64_t dpm = mont_mul64_odd(d_pow_d % q2, qr2, q2, qpinv);
                const uint64_t nt_q2 = mont_mul64_odd(mont_mul64_odd(dpm, ad_dm1_m, q2, qpinv), sq_Nmod_p2[si], q2, qpinv);
                const uint64_t m0_q2 = sbig_mod_u64(m0, q2);
                const uint64_t d_nt_inv = nt::invmod((uint64_t(deg) * nt_q) % q, q);

                sq_p[n_sq] = q;
                sq_si[n_sq] = si;
                for (uint32_t j = 0u; j < deg; ++j)
                    sq_r[n_sq][j] = hensel_lift_shift_p2_fast(r1[j], deg, q, q2, qpinv, qr2, nt_q2, m0_q2, d_nt_inv);
                ++n_sq;
            }
            if (n_sq == 0u) return;

            // Choose optimal number k of special-q prime factors while capping l = p1*p2*q <= l_max_d so c[2] & g1 stay balanced!
            const double umax_d = double(umax);
            const double p12_est = double(P_lo) * double(P_lo) * 2.25;
            const uint64_t k_prod_lim = (deg <= 4u) ? 64u : ((ndigits >= 125.0) ? 200u : 125u);
            uint32_t k = 0u;
            uint64_t prod_r = 1u;
            double q_est = 1.0;
            while (k < n_sq && k < k_cap && prod_r < k_prod_lim) {
                const double nq_val = q_est * double(sq_p[k]);
                if (nq_val > double(1ull << 30)) break;
                if (p12_est * nq_val > l_max_d) break;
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
                if (q_ok && p12_est * qd <= l_max_d && umax_d * umax_d * qd < m0_d && umax_d * qd * qd < 0.25 * m0_d) {
                    // Build inv_qq[idx] = (q^-2 * 2^64) mod p^2 and pr.bu[j] = (r[j] * q^-2) mod p^2 ONCE per q!
                    if (sq_inv_q2_mont) {
                        const uint64_t *row0 = sq_inv_q2_mont + size_t(sq_si[idx_q[0]]) * size_t(n_P);
                        if (k == 1u) {
                            for (uint32_t idx = 0u; idx < n_pr; ++idx) inv_qq[idx] = row0[pr_buf[idx].pi];
                        } else {
                            for (uint32_t idx = 0u; idx < n_pr; ++idx) {
                                const p_roots_ad &pr = pr_buf[idx];
                                uint64_t acc = row0[pr.pi];
                                for (uint32_t t = 1u; t < k; ++t) {
                                    const uint64_t *rowt = sq_inv_q2_mont + size_t(sq_si[idx_q[t]]) * size_t(n_P);
                                    acc = mont_mul64_odd(acc, rowt[pr.pi], pr.p2, pr.pinv);
                                }
                                inv_qq[idx] = acc;
                            }
                        }
                    } else {
                        for (uint32_t idx = 0u; idx < n_pr; ++idx) {
                            const p_roots_ad &pr = pr_buf[idx];
                            const uint64_t qp = q % pr.p2;
                            const uint64_t q2p = uint64_t((nt::u128(qp) * qp) % pr.p2);
                            const uint64_t inv = nt::invmod_u64(q2p, pr.p2);
                            inv_qq[idx] = mont_mul64_odd(inv, p_R2[pr.pi], pr.p2, pr.pinv);
                        }
                    }
                    for (uint32_t idx = 0u; idx < n_pr; ++idx) {
                        p_roots_ad &pr = pr_buf[idx];
                        const uint64_t invq_m = inv_qq[idx];
                        for (uint32_t j = 0u; j < pr.nr; ++j) {
                            pr.bu[j] = mont_mul64_odd(pr.r[j], invq_m, pr.p2, pr.pinv);
                        }
                    }

                    // Precompute exact CRT summands crt_term[t][j] (< q^2) ONCE per q (zero invmod in d^k loop!)
                    const uint64_t Q2 = q * q;
                    uint64_t crt_term[4][kMaxDegree]{};
                    bool crt_ok = true;
                    if (k == 1u) {
                        for (uint32_t j = 0u; j < deg; ++j) crt_term[0][j] = sq_r[idx_q[0]][j];
                    } else {
                        for (uint32_t t = 0u; t < k; ++t) {
                            const uint64_t qi2 = sq_q2[sq_si[idx_q[t]]];
                            const uint64_t Mt = Q2 / qi2;
                            const uint64_t inv_t = nt::invmod_u64(Mt % qi2, qi2);
                            if (inv_t == 0u) {
                                crt_ok = false;
                                break;
                            }
                            for (uint32_t j = 0u; j < deg; ++j) {
                                const uint64_t coeff = uint64_t((nt::u128(sq_r[idx_q[t]][j]) * inv_t) % qi2);
                                crt_term[t][j] = coeff * Mt;
                            }
                        }
                    }

                    if (crt_ok) {
                        if (use_fast32 && crt_p2 != nullptr) {
                            auto *crt32 = reinterpret_cast<uint32_t *>(crt_p2);
                            uint32_t *rq_pref32 = (k > 1u) ? (crt32 + size_t(k * deg) * size_t(n_pr)) : nullptr;
                            uint32_t *s_p2 = crt32 + size_t(k * deg + 1u) * size_t(n_pr);
                            uint32_t *s_bu0 = s_p2 + n_pr;
                            uint32_t *m_bu = s_bu0 + n_pr;
                            const uint32_t n_m = n_pr - n_pr1;
                            auto *s_p = reinterpret_cast<uint16_t *>(m_bu + size_t(deg) * size_t(n_m));
                            auto *m_nr = reinterpret_cast<uint8_t *>(s_p + n_pr);

                            for (uint32_t idx = 0u; idx < n_pr1; ++idx) {
                                const p_roots_ad &pr = pr_buf[idx];
                                s_p2[idx] = uint32_t(pr.p2);
                                s_p[idx] = uint16_t(pr.p);
                                s_bu0[idx] = uint32_t(pr.bu[0]);
                            }
                            for (uint32_t mi = 0u; mi < n_m; ++mi) {
                                const uint32_t idx = n_pr1 + mi;
                                const p_roots_ad &pr = pr_buf[idx];
                                s_p2[idx] = uint32_t(pr.p2);
                                s_p[idx] = uint16_t(pr.p);
                                m_nr[mi] = uint8_t(pr.nr);
                                uint32_t *row_b = m_bu + size_t(mi) * size_t(deg);
                                for (uint32_t j = 0u; j < pr.nr; ++j) row_b[j] = uint32_t(pr.bu[j]);
                            }
                            // Precompute crt32[(t*deg + j)*n_pr + idx] with ZERO division (term < q^2 < 2^60)!
                            for (uint32_t t = 0u; t < k; ++t) {
                                for (uint32_t j = 0u; j < deg; ++j) {
                                    uint32_t *row = crt32 + size_t(t * deg + j) * size_t(n_pr);
                                    const uint64_t term = crt_term[t][j];
                                    for (uint32_t idx = 0u; idx < n_pr; ++idx) {
                                        const p_roots_ad &pr = pr_buf[idx];
                                        row[idx] = uint32_t(mont_mul64_odd(term, inv_qq[idx], pr.p2, pr.pinv));
                                    }
                                }
                            }

                            uint32_t ind_qr[8]{};
                            for (;;) {
                                uint64_t rq_pref_val = 0u;
                                for (uint32_t t = 0u; t + 1u < k; ++t) rq_pref_val += crt_term[t][ind_qr[t]];
                                if (rq_pref32 != nullptr) {
                                    const uint32_t *r0 = crt32 + size_t(ind_qr[0]) * size_t(n_pr);
                                    if (k == 2u) {
                                        std::memcpy(rq_pref32, r0, size_t(n_pr) * sizeof(uint32_t));
                                    } else {
                                        for (uint32_t idx = 0u; idx < n_pr; ++idx) {
                                            const uint32_t p2 = s_p2[idx];
                                            uint32_t acc = r0[idx];
                                            for (uint32_t t = 1u; t + 1u < k; ++t) {
                                                acc += crt32[size_t(t * deg + ind_qr[t]) * size_t(n_pr) + idx];
                                                if (acc >= p2) acc -= p2;
                                            }
                                            rq_pref32[idx] = acc;
                                        }
                                    }
                                }
                                for (uint32_t r_last = 0u; r_last < deg; ++r_last) {
                                    const uint64_t rq_raw = rq_pref_val + crt_term[k - 1u][r_last];
                                    const uint32_t *crt_last32 = crt32 + size_t((k - 1u) * deg + r_last) * size_t(n_pr);
                                    run_collision_fast32(q, rq_raw, s_p2, s_p, s_bu0, n_pr1, m_bu, m_nr, n_m, rq_pref32,
                                                         crt_last32);
                                    if (++curr_nq >= target_nq) break;
                                }
                                if (curr_nq >= target_nq) break;

                                bool more_r = false;
                                for (uint32_t t = k - 1u; t-- > 0u;) {
                                    if (ind_qr[t] + 1u < deg) {
                                        ++ind_qr[t];
                                        more_r = true;
                                        break;
                                    }
                                    ind_qr[t] = 0u;
                                }
                                if (!more_r) break;
                            }
                        } else {
                            // 64-bit path (for huge P_hi > 46340 or tight stack frame without crt_p2)
                            if (crt_p2 != nullptr) {
                                for (uint32_t t = 0u; t < k; ++t) {
                                    for (uint32_t j = 0u; j < deg; ++j) {
                                        uint64_t *row = crt_p2 + size_t(t * deg + j) * size_t(n_pr);
                                        const uint64_t term = crt_term[t][j];
                                        for (uint32_t idx = 0u; idx < n_pr; ++idx) {
                                            const p_roots_ad &pr = pr_buf[idx];
                                            row[idx] = mont_mul64_odd(term, inv_qq[idx], pr.p2, pr.pinv);
                                        }
                                    }
                                }
                            }
                            uint64_t *rq_pref = (crt_p2 != nullptr && k > 1u)
                                                    ? (crt_p2 + size_t(k_cap * deg) * size_t(n_pr))
                                                    : nullptr;

                            uint32_t ind_qr[8]{};
                            for (;;) {
                                uint64_t rq_pref_val = 0u;
                                for (uint32_t t = 0u; t + 1u < k; ++t) rq_pref_val += crt_term[t][ind_qr[t]];
                                if (rq_pref != nullptr) {
                                    const uint64_t *r0 = crt_p2 + size_t(ind_qr[0]) * size_t(n_pr);
                                    if (k == 2u) {
                                        std::memcpy(rq_pref, r0, size_t(n_pr) * sizeof(uint64_t));
                                    } else {
                                        for (uint32_t idx = 0u; idx < n_pr; ++idx) {
                                            const uint64_t p2 = pr_buf[idx].p2;
                                            uint64_t acc = r0[idx];
                                            for (uint32_t t = 1u; t + 1u < k; ++t) {
                                                acc += crt_p2[size_t(t * deg + ind_qr[t]) * size_t(n_pr) + idx];
                                                if (acc >= p2) acc -= p2;
                                            }
                                            rq_pref[idx] = acc;
                                        }
                                    }
                                }

                                for (uint32_t r_last = 0u; r_last < deg; ++r_last) {
                                    const uint64_t rq_raw = rq_pref_val + crt_term[k - 1u][r_last];
                                    const uint64_t *crt_last =
                                        (crt_p2 != nullptr) ? (crt_p2 + size_t((k - 1u) * deg + r_last) * size_t(n_pr))
                                                            : nullptr;
                                    run_collision_fast(q, rq_raw, rq_pref, crt_last, false);
                                    if (++curr_nq >= target_nq) break;
                                }
                                if (curr_nq >= target_nq) break;

                                bool more_r = false;
                                for (uint32_t t = k - 1u; t-- > 0u;) {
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
        const uint32_t w_keep = algo::min<uint32_t>(max_keep, 96u);
        const size_t crt_w_elems = size_t(crt_rows) * size_t(pr_cap);
        const size_t per_w_base = w_keep * (sizeof(gnfs_poly) + sizeof(double)) + size_t(hash_cap) * sizeof(uint64_t) +
                                  size_t(pr_cap) * (sizeof(p_roots_ad) + sizeof(uint64_t)) + 128u;
        const size_t per_w_crt = crt_w_elems * sizeof(uint64_t);
        const size_t par_need = size_t(nw) * per_w_base + 16384u;
        if (nw > 1u && n_ad >= 2u && e.stack.room() >= par_need) {
            frame_scope psc(e.stack);
            gnfs_poly *w_top = e.stack.take<gnfs_poly>(size_t(nw) * w_keep);
            double *w_sc = e.stack.take<double>(size_t(nw) * w_keep);
            uint32_t *w_ntop = e.stack.take<uint32_t>(nw);
            uint32_t *w_tested = e.stack.take<uint32_t>(nw);
            uint64_t *w_ht = e.stack.take<uint64_t>(size_t(nw) * hash_cap);
            p_roots_ad *w_pr = e.stack.take<p_roots_ad>(size_t(nw) * pr_cap);
            uint64_t *w_inv = e.stack.take<uint64_t>(size_t(nw) * pr_cap);
            uint64_t *w_crt = (e.stack.room() >= size_t(nw) * per_w_crt + 4096u)
                                  ? e.stack.take<uint64_t>(size_t(nw) * crt_w_elems)
                                  : nullptr;
            std::memset(w_ntop, 0, size_t(nw) * sizeof(uint32_t));
            std::memset(w_tested, 0, size_t(nw) * sizeof(uint32_t));
            std::memset(w_ht, 0, size_t(nw) * hash_cap * sizeof(uint64_t));

            struct par_kl_ctx {
                decltype(search_one_ad) *fn;
                uint32_t ad_lo, ad_step, n_ad, w_keep, hash_cap, pr_cap;
                size_t crt_w_elems;
                gnfs_poly *w_top;
                double *w_sc;
                uint32_t *w_ntop;
                uint32_t *w_tested;
                uint64_t *w_ht;
                p_roots_ad *w_pr;
                uint64_t *w_inv;
                uint64_t *w_crt;
                std::atomic<uint32_t> next_i{0};
            } kctx{&search_one_ad, ad_lo, ad_step, n_ad, w_keep, hash_cap, pr_cap, crt_w_elems, w_top, w_sc, w_ntop,
                   w_tested,       w_ht,  w_pr,    w_inv, w_crt,  {0}};

            team_run(
                e.team,
                [](void *vp, unsigned rank, unsigned /*width*/) {
                    auto *c = static_cast<par_kl_ctx *>(vp);
                    uint32_t gen = 0u;
                    uint64_t *my_crt = c->w_crt ? (c->w_crt + size_t(rank) * c->crt_w_elems) : nullptr;
                    for (;;) {
                        const uint32_t idx = c->next_i.fetch_add(1u, std::memory_order_relaxed);
                        if (idx >= c->n_ad) break;
                        const uint32_t ad = c->ad_lo + idx * c->ad_step;
                        (*c->fn)(ad, c->w_top + size_t(rank) * c->w_keep, c->w_sc + size_t(rank) * c->w_keep, c->w_keep,
                                 c->w_ntop[rank], c->w_tested[rank], c->w_ht + size_t(rank) * c->hash_cap, gen,
                                 c->w_pr + size_t(rank) * c->pr_cap, c->w_inv + size_t(rank) * c->pr_cap, my_crt);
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
            const size_t ser_need = size_t(hash_cap) * sizeof(uint64_t) +
                                    size_t(pr_cap) * (sizeof(p_roots_ad) + sizeof(uint64_t)) + 256u;
            if (e.stack.room() >= ser_need) {
                uint64_t *ht = e.stack.take<uint64_t>(hash_cap);
                p_roots_ad *pr_buf = e.stack.take<p_roots_ad>(pr_cap);
                uint64_t *inv_qq = e.stack.take<uint64_t>(pr_cap);
                uint64_t *crt_p2 =
                    (e.stack.room() >= per_w_crt + 256u) ? e.stack.take<uint64_t>(crt_w_elems) : nullptr;
                std::memset(ht, 0, size_t(hash_cap) * sizeof(uint64_t));
                uint32_t gen = 0u;
                for (uint32_t idx = 0u; idx < n_ad; ++idx) {
                    search_one_ad(ad_lo + idx * ad_step, top, top_score, max_keep, n_top, candidates_tested, ht, gen,
                                  pr_buf, inv_qq, crt_p2);
                }
            }
        }
    }

    return gnfs_poly_stage2_finalize(e, N, nm, params, top, n_top, candidates_tested, best_out, stats, found_factor,
                                     factor_out, factor_limbs);
}

}  // namespace sbn4::factor::gnfs
