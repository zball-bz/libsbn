// SPDX-License-Identifier: LGPL-3.0-or-later
// GNFS rational + algebraic square root via balanced product tree + 60-bit inert-prime p-adic Newton lift.
// Zero heap allocation, zero TLS (contract 01).
#include "factor/gnfs/sqrt.hpp"
#include "common/algo.hpp"
#include "common/check.hpp"
#include "core/div_short.hpp"
#include "nt/word.hpp"
#include "plan/div.hpp"
#include "plan/gcd.hpp"
#include "plan/mod.hpp"
#include "plan/mul.hpp"
#include "plan/sqrt.hpp"
#include <cmath>
#include <cstring>

namespace sbn4::factor::gnfs {

namespace {

// ============================================================================
// 1. Dynamic-length signed big integer backed by caller's `frame`
// ============================================================================

struct zint {
    core::limb *w = nullptr;
    size_t n = 0;
    bool neg = false;

    void norm() noexcept {
        while (n > 0 && w[n - 1] == 0) --n;
        if (n == 0) neg = false;
    }
    bool is_zero() const noexcept { return n == 0; }
};

inline int zint_cmp_abs(const zint &a, const zint &b) noexcept {
    if (a.n != b.n) return a.n < b.n ? -1 : 1;
    for (size_t i = a.n; i-- > 0;) {
        if (a.w[i] != b.w[i]) return a.w[i] < b.w[i] ? -1 : 1;
    }
    return 0;
}

inline size_t zint_bitlen(const zint &a) noexcept {
    if (a.n == 0) return 0;
    return (a.n - 1u) * 64u + size_t(64 - __builtin_clzll(a.w[a.n - 1]));
}

inline zint zint_alloc_copy(frame &dst, const core::limb *src, size_t n, bool neg) noexcept {
    while (n > 0 && src[n - 1] == 0) --n;
    zint r{};
    if (n == 0) return r;
    r.w = dst.take<core::limb>(n);
    std::memcpy(r.w, src, n * sizeof(core::limb));
    r.n = n;
    r.neg = neg;
    return r;
}

inline zint zint_from_sbig(frame &dst, const sbig &s) noexcept { return zint_alloc_copy(dst, s.w, s.n, s.neg); }

// Allocate a + b into `dst` (signed).
zint zint_add(frame &dst, const zint &a, const zint &b) noexcept {
    if (a.n == 0) return zint_alloc_copy(dst, b.w, b.n, b.neg);
    if (b.n == 0) return zint_alloc_copy(dst, a.w, a.n, a.neg);
    if (a.neg == b.neg) {
        const size_t hi = a.n >= b.n ? a.n : b.n;
        const size_t lo = a.n < b.n ? a.n : b.n;
        const core::limb *big = a.n >= b.n ? a.w : b.w;
        core::limb *out = dst.take<core::limb>(hi + 1u);
        core::limb cy = core::add_n(out, a.w, b.w, lo);
        for (size_t i = lo; i < hi; ++i) {
            const core::limb s = big[i] + cy;
            cy = s < cy;
            out[i] = s;
        }
        size_t rn = hi;
        if (cy) out[rn++] = cy;
        zint r{out, rn, a.neg};
        r.norm();
        return r;
    }
    const int c = zint_cmp_abs(a, b);
    if (c == 0) return zint{};
    const zint &hi = c > 0 ? a : b;
    const zint &lo = c > 0 ? b : a;
    core::limb *out = dst.take<core::limb>(hi.n);
    core::limb bw = core::sub_n(out, hi.w, lo.w, lo.n);
    for (size_t i = lo.n; i < hi.n; ++i) {
        const core::limb v = hi.w[i];
        out[i] = v - bw;
        bw = v < bw;
    }
    zint r{out, hi.n, hi.neg};
    r.norm();
    return r;
}

zint zint_sub(frame &dst, const zint &a, const zint &b) noexcept {
    zint nb = b;
    if (nb.n) nb.neg = !nb.neg;
    return zint_add(dst, a, nb);
}

// Multiply a * b using plan::mul_call (NTT48 / PQ16 / u52 / basecase) with result in `dst` and temps in `e.stack`.
status zint_mul(const exec &e, frame &dst, const zint &a, const zint &b, zint &out,
                const plan::tuning &tu) noexcept {
    out = {};
    if (a.n == 0 || b.n == 0) return ok_status();
    const size_t rn = a.n + b.n;
    core::limb *rw = dst.take<core::limb>(rn);
    const status st = plan::mul_call(e, rw, a.w, a.n, b.w, b.n, tu);
    if (!st.ok()) return st;
    out = {rw, rn, a.neg != b.neg};
    out.norm();
    return ok_status();
}

// Compute nonnegative Euclidean remainder `a mod M` (M > 0, `Mn` limbs) into `dst` (safe even when &dst == &e.stack!).
status zint_mod_pos(const exec &e, frame &dst, const zint &a, const core::limb *M, size_t Mn, zint &out,
                    const plan::tuning &tu) noexcept {
    out = {};
    while (Mn > 0 && M[Mn - 1] == 0) --Mn;
    if (Mn == 0 || a.n == 0) return ok_status();

    core::limb *r = dst.take<core::limb>(Mn);
    std::memset(r, 0, Mn * sizeof(core::limb));
    size_t rn = 0;

    if (a.n < Mn || (a.n == Mn && zint_cmp_abs(a, zint{const_cast<core::limb *>(M), Mn, false}) < 0)) {
        std::memcpy(r, a.w, a.n * sizeof(core::limb));
        rn = a.n;
    } else {
        frame_scope sc(e.stack);
        const size_t qn = a.n - Mn + 1u;
        core::limb *q = e.stack.take<core::limb>(qn);
        const status st = plan::fdiv_residue(e, q, r, a.w, a.n, M, Mn, plan::residue_want::remainder, tu);
        if (!st.ok()) return st;
        rn = Mn;
    }

    while (rn > 0 && r[rn - 1] == 0) --rn;
    if (rn == 0) return ok_status();
    if (a.neg) {
        core::limb bw = core::sub_n(r, M, r, rn);
        for (size_t i = rn; i < Mn; ++i) {
            const core::limb v = M[i];
            r[i] = v - bw;
            bw = v < bw;
        }
        rn = Mn;
        while (rn > 0 && r[rn - 1] == 0) --rn;
    }
    out = {r, rn, false};
    return ok_status();
}

// Remainder of signed zint modulo 64-bit prime p > 0.
uint64_t zint_mod_u64(const zint &a, uint64_t p) noexcept {
    if (a.n == 0 || p <= 1) return 0;
    nt::u128 rem = 0;
    for (size_t i = a.n; i-- > 0;) rem = ((rem << 64) | a.w[i]) % p;
    const uint64_t r = uint64_t(rem);
    return (!a.neg || r == 0) ? r : (p - r);
}

// Multiply a * b mod N (fixed small modulus N of `nm` limbs, inputs < N). Safe when `out` aliases `a` or `b`!
void mulmod_n(const exec &e, core::limb *out, const core::limb *a, const core::limb *b, const core::limb *N, size_t nm,
              const plan::tuning &tu) noexcept {
    size_t an = nm, bn = nm;
    while (an > 0 && a[an - 1] == 0) --an;
    while (bn > 0 && b[bn - 1] == 0) --bn;
    if (an == 0 || bn == 0) {
        std::memset(out, 0, nm * sizeof(core::limb));
        return;
    }

    frame_scope sc(e.stack);
    core::limb *prod = e.stack.take<core::limb>(an + bn);
    (void)plan::mul_call(e, prod, a, an, b, bn, tu);
    size_t pn = an + bn;
    while (pn > 0 && prod[pn - 1] == 0) --pn;
    std::memset(out, 0, nm * sizeof(core::limb));
    if (pn == 0) return;
    if (pn < nm || (pn == nm && zint_cmp_abs(zint{prod, pn, false}, zint{const_cast<core::limb *>(N), nm, false}) < 0)) {
        std::memcpy(out, prod, pn * sizeof(core::limb));
        return;
    }
    core::limb *q = e.stack.take<core::limb>(pn - nm + 1u);
    (void)plan::fdiv_residue(e, q, out, prod, pn, N, nm, plan::residue_want::remainder, tu);
}

// ============================================================================
// 2. Integer polynomial of degree < deg modulo monic fhat(x)
// ============================================================================

struct zpoly {
    zint c[kMaxDegree]{};
};

// Reduce degree <= 2*deg - 2 polynomial `W` modulo monic `fhat[0..deg]` (with fhat[deg] == 1),
// storing `deg` coefficients into `dst`. If `M != nullptr`, reduces modulo `M[0..Mn)` at every step!
status zpoly_mul_mod_fhat(const exec &e, frame &dst, const zpoly &A, const zpoly &B, const zint *fhat, uint32_t deg,
                          const core::limb *M, size_t Mn, zpoly &out, const plan::tuning &tu) noexcept {
    // Notice: if `dst` aliases `e.stack`, do NOT rewind `e.stack` over `out`!
    // Always pass disjoint `dst` and `e.stack` (enforced by caller splitting `out_f` and `work_f`).
    SBN4_REQUIRE(&dst != &e.stack, "zpoly_mul_mod_fhat: dst and e.stack must be disjoint");
    frame_scope sc(e.stack);
    zint W[2 * kMaxDegree]{};
    for (uint32_t i = 0; i < deg; ++i) {
        if (A.c[i].is_zero()) continue;
        for (uint32_t j = 0; j < deg; ++j) {
            if (B.c[j].is_zero()) continue;
            zint p{};
            status st = zint_mul(e, e.stack, A.c[i], B.c[j], p, tu);
            if (!st.ok()) return st;
            if (M) {
                zint pm{};
                st = zint_mod_pos(e, e.stack, p, M, Mn, pm, tu);
                if (!st.ok()) return st;
                p = pm;
            }
            W[i + j] = zint_add(e.stack, W[i + j], p);
            if (M && !W[i + j].is_zero()) {
                zint wm{};
                st = zint_mod_pos(e, e.stack, W[i + j], M, Mn, wm, tu);
                if (!st.ok()) return st;
                W[i + j] = wm;
            }
        }
    }

    // Reduce W[k] for k = 2*deg - 2 down to deg using monic fhat
    for (uint32_t k = 2u * deg - 1u; k-- > deg;) {
        if (W[k].is_zero()) continue;
        const zint wk = W[k];
        const uint32_t sh = k - deg;
        for (uint32_t j = 0; j < deg; ++j) {
            if (fhat[j].is_zero()) continue;
            zint term{};
            status st = zint_mul(e, e.stack, wk, fhat[j], term, tu);
            if (!st.ok()) return st;
            W[sh + j] = zint_sub(e.stack, W[sh + j], term);
            if (M && !W[sh + j].is_zero()) {
                zint wm{};
                st = zint_mod_pos(e, e.stack, W[sh + j], M, Mn, wm, tu);
                if (!st.ok()) return st;
                W[sh + j] = wm;
            }
        }
        W[k] = {};
    }

    // Copy final reduced coefficients into caller's `dst` frame
    for (uint32_t i = 0; i < deg; ++i) {
        if (M) {
            const status st = zint_mod_pos(e, dst, W[i], M, Mn, out.c[i], tu);
            if (!st.ok()) return st;
        } else {
            out.c[i] = zint_alloc_copy(dst, W[i].w, W[i].n, W[i].neg);
        }
    }
    return ok_status();
}

// Balanced binary product tree of rational norms |G(a, b)| (or p for free rels) into `dst` (disjoint from `we.stack`).
status rat_product_tree(const exec &we, frame &dst, const gnfs_poly &P, const gnfs_rel_rec *rels, const uint32_t *idx,
                        size_t lo, size_t hi, zint &out, const plan::tuning &tu) noexcept {
    if (lo >= hi) {
        core::limb one = 1;
        out = zint_alloc_copy(dst, &one, 1, false);
        return ok_status();
    }
    if (hi - lo == 1u) {
        const gnfs_rel_rec &rec = rels[idx[lo]];
        if (rec.flags & kRelFlagFree) {
            core::limb pw = uint64_t(rec.a);
            out = zint_alloc_copy(dst, &pw, 1, false);
        } else {
            sbig G;
            poly_eval_rat_exact(G, P.g1, P.g0, rec.a, rec.b);
            G.neg = false;
            out = zint_from_sbig(dst, G);
        }
        return ok_status();
    }
    const size_t mid = lo + ((hi - lo) >> 1);
    const frame::mark m_dst = dst.save();
    zint left{}, right{};
    status st = rat_product_tree(we, dst, P, rels, idx, lo, mid, left, tu);
    if (!st.ok()) return st;
    st = rat_product_tree(we, dst, P, rels, idx, mid, hi, right, tu);
    if (!st.ok()) return st;

    frame_scope wsc(we.stack);
    zint prod{};
    st = zint_mul(we, we.stack, left, right, prod, tu);
    if (!st.ok()) return st;
    dst.rewind(m_dst);
    out = zint_alloc_copy(dst, prod.w, prod.n, prod.neg);
    return ok_status();
}

// Balanced binary product tree of algebraic factors (c_d * a - b * alpha_hat) (or p for free rels) in Z[x]/(fhat(x)).
// Invariant: `dst` and `we.stack` are strictly disjoint; rewinds `dst` back to mark before storing compacted product!
status alg_product_tree(const exec &we, frame &dst, const gnfs_poly &P, const zint *fhat, const gnfs_rel_rec *rels,
                        const uint32_t *idx, size_t lo, size_t hi, zpoly &out, const plan::tuning &tu) noexcept {
    out = {};
    if (lo >= hi) {
        core::limb one = 1;
        out.c[0] = zint_alloc_copy(dst, &one, 1, false);
        return ok_status();
    }
    if (hi - lo == 1u) {
        const gnfs_rel_rec &rec = rels[idx[lo]];
        if (rec.flags & kRelFlagFree) {
            core::limb pw = uint64_t(rec.a);
            out.c[0] = zint_alloc_copy(dst, &pw, 1, false);
        } else {
            sbig c0, c1;
            sbig_mul_i64(c0, P.c[P.deg], rec.a);
            c1.set_u64(rec.b);
            c1.neg = true;
            out.c[0] = zint_from_sbig(dst, c0);
            out.c[1] = zint_from_sbig(dst, c1);
        }
        return ok_status();
    }
    const size_t mid = lo + ((hi - lo) >> 1);
    const frame::mark m_dst = dst.save();
    zpoly left{}, right{};
    status st = alg_product_tree(we, dst, P, fhat, rels, idx, lo, mid, left, tu);
    if (!st.ok()) return st;
    st = alg_product_tree(we, dst, P, fhat, rels, idx, mid, hi, right, tu);
    if (!st.ok()) return st;

    frame_scope wsc(we.stack);
    size_t ml = 1, mr = 1;
    for (uint32_t i = 0; i < P.deg; ++i) {
        if (left.c[i].n > ml) ml = left.c[i].n;
        if (right.c[i].n > mr) mr = right.c[i].n;
    }
    const size_t tmp_bytes = (ml + mr + 32u) * sizeof(core::limb) * size_t(P.deg) * 2u + 4096u;
    frame tmp_out = we.stack.sub(tmp_bytes);
    zpoly prod{};
    st = zpoly_mul_mod_fhat(we, tmp_out, left, right, fhat, P.deg, nullptr, 0, prod, tu);
    if (!st.ok()) return st;
    dst.rewind(m_dst);
    for (uint32_t i = 0; i < P.deg; ++i) out.c[i] = zint_alloc_copy(dst, prod.c[i].w, prod.c[i].n, prod.c[i].neg);
    return ok_status();
}

// ============================================================================
// 3. Complex Durand-Kerner root finder -> exact Lagrange bit-bound on |beta_j|
// ============================================================================

struct cplx {
    double re = 0.0;
    double im = 0.0;
};

inline cplx c_add(cplx a, cplx b) noexcept { return {a.re + b.re, a.im + b.im}; }
inline cplx c_sub(cplx a, cplx b) noexcept { return {a.re - b.re, a.im - b.im}; }
inline cplx c_mul(cplx a, cplx b) noexcept { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
inline cplx c_div(cplx a, cplx b) noexcept {
    const double d = b.re * b.re + b.im * b.im;
    return {(a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d};
}
inline double c_abs(cplx a) noexcept { return std::hypot(a.re, a.im); }

// Compute safe upper bound (in bits) on max_j |beta_j| where beta(x)^2 = A(x) mod fhat(x).
size_t estimate_beta_coeff_bits(const gnfs_poly &P, const zpoly &A) noexcept {
    const uint32_t d = P.deg;
    double fh[kMaxDegree + 1];
    double max_fh = 1.0;
    for (uint32_t i = 0; i <= d; ++i) {
        fh[i] = P.fhat[i].to_double();
        if (std::fabs(fh[i]) > max_fh) max_fh = std::fabs(fh[i]);
    }
    // Scale polynomial so root radius ~ 1 for numerical stability in Durand-Kerner
    const double R = std::pow(max_fh, 1.0 / double(d)) + 1.0;
    double f_scaled[kMaxDegree + 1];
    double rpow = 1.0;
    for (uint32_t i = d + 1u; i-- > 0;) {
        f_scaled[i] = fh[i] / rpow;
        rpow *= R;
    }

    cplx roots[kMaxDegree];
    constexpr double kTwoPi = 6.28318530717958647692;
    for (uint32_t k = 0; k < d; ++k) {
        const double ang = kTwoPi * (double(k) + 0.17) / double(d);
        roots[k] = {std::cos(ang), std::sin(ang)};
    }
    for (int it = 0; it < 200; ++it) {
        double max_step = 0.0;
        for (uint32_t k = 0; k < d; ++k) {
            cplx fv = {f_scaled[d], 0.0};
            for (uint32_t i = d; i-- > 0;) fv = c_add(c_mul(fv, roots[k]), {f_scaled[i], 0.0});
            cplx denom = {1.0, 0.0};
            for (uint32_t j = 0; j < d; ++j) {
                if (j != k) denom = c_mul(denom, c_sub(roots[k], roots[j]));
            }
            if (c_abs(denom) < 1e-300) continue;
            const cplx step = c_div(fv, denom);
            roots[k] = c_sub(roots[k], step);
            const double sa = c_abs(step);
            if (sa > max_step) max_step = sa;
        }
        if (max_step < 1e-13) break;
    }
    for (uint32_t k = 0; k < d; ++k) {
        roots[k].re *= R;
        roots[k].im *= R;
    }

    // Extract max bit-length of A's coefficients & compute log2(|A(root_k)|) safely without double overflow!
    size_t max_A_bits = 1;
    for (uint32_t i = 0; i < d; ++i) {
        const size_t b = zint_bitlen(A.c[i]);
        if (b > max_A_bits) max_A_bits = b;
    }
    double max_log2_root = 0.0;
    for (uint32_t k = 0; k < d; ++k) {
        const double ra = c_abs(roots[k]);
        if (ra > 1.0) {
            const double lr = std::log2(ra);
            if (lr > max_log2_root) max_log2_root = lr;
        }
    }
    // Upper bound on log2(|A(root_k)|) <= max_A_bits + (d - 1) * max_log2_root + log2(d)
    const double log2_beta_eval = 0.5 * (double(max_A_bits) + double(d - 1u) * max_log2_root + 4.0);

    // Vandermonde inverse bound via Lagrange basis polynomials prod_{l!=k} (1 + |r_l|) / |r_k - r_l|
    double max_log2_vander = 0.0;
    for (uint32_t k = 0; k < d; ++k) {
        double num = 0.0, den = 0.0;
        for (uint32_t l = 0; l < d; ++l) {
            if (l == k) continue;
            num += std::log2(1.0 + c_abs(roots[l]));
            const double diff = c_abs(c_sub(roots[k], roots[l]));
            den += std::log2(diff > 1e-30 ? diff : 1e-30);
        }
        if (num - den > max_log2_vander) max_log2_vander = num - den;
    }
    const double total = log2_beta_eval + (max_log2_vander > 0.0 ? max_log2_vander : 0.0) + 256.0;
    return size_t(total > 256.0 ? total : 256.0);
}

// ============================================================================
// 4. Finite-field F_{p^d} = F_p[x]/(fhat(x)) Tonelli-Shanks & inverse (p < 2^62)
// ============================================================================

struct fpd_elem {
    uint64_t a[kMaxDegree]{};  // Montgomery domain mod p
};

struct fpd_ctx {
    uint64_t p = 0;
    nt::mont64 M{3};
    uint32_t d = 0;
    uint64_t fh[kMaxDegree]{};  // monic fhat[0..d-1] in Montgomery domain

    void init(uint64_t prime, const uint64_t *fhat_mod_p, uint32_t deg) noexcept {
        p = prime;
        M = nt::mont64(prime);
        d = deg;
        for (uint32_t i = 0; i < deg; ++i) fh[i] = M.to(fhat_mod_p[i] % prime);
    }

    fpd_elem one() const noexcept {
        fpd_elem r{};
        r.a[0] = M.one;
        return r;
    }
    bool is_zero(const fpd_elem &x) const noexcept {
        for (uint32_t i = 0; i < d; ++i)
            if (x.a[i] != 0) return false;
        return true;
    }
    bool is_one(const fpd_elem &x) const noexcept {
        if (x.a[0] != M.one) return false;
        for (uint32_t i = 1; i < d; ++i)
            if (x.a[i] != 0) return false;
        return true;
    }
    bool eq(const fpd_elem &x, const fpd_elem &y) const noexcept {
        for (uint32_t i = 0; i < d; ++i)
            if (x.a[i] != y.a[i]) return false;
        return true;
    }

    fpd_elem mul(const fpd_elem &x, const fpd_elem &y) const noexcept {
        uint64_t w[2 * kMaxDegree]{};
        for (uint32_t i = 0; i < d; ++i) {
            if (!x.a[i]) continue;
            for (uint32_t j = 0; j < d; ++j) w[i + j] = M.add(w[i + j], M.mul(x.a[i], y.a[j]));
        }
        for (uint32_t k = 2u * d - 1u; k-- > d;) {
            const uint64_t wk = w[k];
            if (!wk) continue;
            const uint32_t sh = k - d;
            for (uint32_t j = 0; j < d; ++j) w[sh + j] = M.sub(w[sh + j], M.mul(wk, fh[j]));
        }
        fpd_elem r{};
        for (uint32_t i = 0; i < d; ++i) r.a[i] = w[i];
        return r;
    }

    fpd_elem pow_limbs(fpd_elem base, const core::limb *exp, size_t en) const noexcept {
        while (en > 0 && exp[en - 1] == 0) --en;
        fpd_elem r = one();
        if (en == 0) return r;
        const int top = 63 - __builtin_clzll(exp[en - 1]);
        for (size_t wi = en; wi-- > 0;) {
            const int hi_b = (wi == en - 1u) ? top : 63;
            for (int b = hi_b; b >= 0; --b) {
                r = mul(r, r);
                if ((exp[wi] >> b) & 1ull) r = mul(r, base);
            }
        }
        return r;
    }

    // Multiplicative inverse in F_{p^d} via extended polynomial GCD mod p.
    fpd_elem inv(const fpd_elem &x) const noexcept {
        // Maintain r0, r1 (degree <= d) and t0, t1 (degree < d) in F_p[x]
        uint64_t r0[kMaxDegree + 1]{}, r1[kMaxDegree + 1]{};
        uint64_t t0[kMaxDegree + 1]{}, t1[kMaxDegree + 1]{};
        for (uint32_t i = 0; i < d; ++i) r0[i] = fh[i];
        r0[d] = M.one;
        int d0 = int(d);
        int d1 = int(d) - 1;
        for (uint32_t i = 0; i < d; ++i) r1[i] = x.a[i];
        while (d1 >= 0 && r1[d1] == 0) --d1;
        t1[0] = M.one;

        while (d1 > 0) {
            const uint64_t lc1_inv = M.to(nt::invmod_u64(M.from(r1[d1]), p));
            uint64_t q[kMaxDegree + 1]{};
            int dq = d0 - d1;
            uint64_t rem[kMaxDegree + 1]{};
            for (int i = 0; i <= d0; ++i) rem[i] = r0[i];
            int dr = d0;
            while (dr >= d1) {
                const uint64_t qv = M.mul(rem[dr], lc1_inv);
                const int sh = dr - d1;
                q[sh] = qv;
                for (int i = 0; i <= d1; ++i) rem[sh + i] = M.sub(rem[sh + i], M.mul(qv, r1[i]));
                while (dr >= 0 && rem[dr] == 0) --dr;
            }
            // t_next = t0 - q * t1
            uint64_t tn[kMaxDegree + 1]{};
            for (int i = 0; i <= int(d); ++i) tn[i] = t0[i];
            for (int i = 0; i <= dq; ++i) {
                if (!q[i]) continue;
                for (int j = 0; j < int(d); ++j) {
                    if (i + j <= int(d)) tn[i + j] = M.sub(tn[i + j], M.mul(q[i], t1[j]));
                }
            }
            std::memcpy(r0, r1, sizeof(r0));
            d0 = d1;
            std::memcpy(r1, rem, sizeof(r1));
            d1 = dr;
            std::memcpy(t0, t1, sizeof(t0));
            std::memcpy(t1, tn, sizeof(t1));
        }
        // Now r1 is nonzero constant r1[0]; scale t1 by r1[0]^-1
        const uint64_t inv_c = M.to(nt::invmod_u64(M.from(r1[0]), p));
        fpd_elem res{};
        for (uint32_t i = 0; i < d; ++i) res.a[i] = M.mul(t1[i], inv_c);
        return res;
    }
};

// Compute y0 = a0^(-1/2) in F_{p^d} using Tonelli-Shanks. Returns false iff a0 is not a square in F_{p^d}.
bool fpd_inv_sqrt(const fpd_ctx &F, const fpd_elem &a0, fpd_elem &y0_out) noexcept {
    if (F.is_zero(a0)) return false;

    // Compute Q = p^d and Q - 1 = 2^s * t (t odd) in sbig (<= 6 limbs)
    sbig Q, one;
    Q.set_u64(1);
    one.set_u64(1);
    for (uint32_t i = 0; i < F.d; ++i) sbig_mul_u64(Q, Q, F.p);
    sbig qm1;
    sbig_sub(qm1, Q, one);

    // Helper: shift right by k bits
    auto shr_sbig = [](const sbig &in, unsigned bits) noexcept -> sbig {
        sbig r = in;
        while (bits >= 64u && r.n > 0) {
            for (uint8_t i = 0; i + 1u < r.n; ++i) r.w[i] = r.w[i + 1u];
            --r.n;
            bits -= 64u;
        }
        if (bits > 0 && r.n > 0) {
            for (uint8_t i = 0; i < r.n; ++i) {
                r.w[i] >>= bits;
                if (i + 1u < r.n) r.w[i] |= r.w[i + 1u] << (64u - bits);
            }
            r.normalize();
        }
        return r;
    };

    // Legendre check: a0^((Q-1)/2) == 1
    const sbig half_qm1 = shr_sbig(qm1, 1u);
    const fpd_elem leg = F.pow_limbs(a0, half_qm1.w, half_qm1.n);
    if (!F.is_one(leg)) return false;

    // Factor Q - 1 = 2^s * t
    unsigned s = 0;
    sbig t = qm1;
    while (t.n > 0 && (t.w[0] & 1ull) == 0) {
        t = shr_sbig(t, 1u);
        ++s;
    }

    fpd_elem root{};
    if (s == 1u) {
        // Fast path: Q == 3 (mod 4) => sqrt(a0) = a0^((Q + 1) / 4)
        sbig qp1;
        sbig_add(qp1, Q, one);
        const sbig exp = shr_sbig(qp1, 2u);
        root = F.pow_limbs(a0, exp.w, exp.n);
    } else {
        // Find a quadratic non-residue z in F_{p^d}
        fpd_elem z{};
        uint64_t rng = 0x507a11a512345679ull ^ F.p;
        for (int tries = 0; tries < 256; ++tries) {
            for (uint32_t i = 0; i < F.d; ++i) {
                rng = rng * 6364136223846793005ull + 1442695040888963407ull;
                z.a[i] = F.M.to(rng % F.p);
            }
            if (F.is_zero(z)) continue;
            const fpd_elem zl = F.pow_limbs(z, half_qm1.w, half_qm1.n);
            fpd_elem m1{};
            m1.a[0] = F.M.minus_one();
            if (F.eq(zl, m1)) break;
        }

        sbig tp1;
        sbig_add(tp1, t, one);
        const sbig half_tp1 = shr_sbig(tp1, 1u);

        fpd_elem c = F.pow_limbs(z, t.w, t.n);
        fpd_elem r = F.pow_limbs(a0, half_tp1.w, half_tp1.n);
        fpd_elem u = F.pow_limbs(a0, t.w, t.n);
        unsigned m = s;

        while (!F.is_one(u)) {
            unsigned i = 1u;
            fpd_elem u2 = F.mul(u, u);
            while (i < m && !F.is_one(u2)) {
                u2 = F.mul(u2, u2);
                ++i;
            }
            if (i >= m) return false;
            fpd_elem b = c;
            for (unsigned j = 0; j + i + 1u < m; ++j) b = F.mul(b, b);
            r = F.mul(r, b);
            c = F.mul(b, b);
            u = F.mul(u, c);
            m = i;
        }
        root = r;
    }

    // Sanity check root^2 == a0
    if (!F.eq(F.mul(root, root), a0)) return false;
    y0_out = F.inv(root);
    return true;
}

// Divide nonnegative integer `x < M` by 2 modulo odd `M[0..Mn)` into `dst`.
zint zint_halve_mod_odd(frame &dst, const zint &x, const core::limb *M, size_t Mn) noexcept {
    if (x.is_zero()) return zint{};
    core::limb *out = dst.take<core::limb>(Mn + 1u);
    std::memset(out, 0, (Mn + 1u) * sizeof(core::limb));
    std::memcpy(out, x.w, x.n * sizeof(core::limb));
    size_t rn = x.n;
    if (out[0] & 1ull) {
        const size_t lo = rn < Mn ? rn : Mn;
        const size_t hi = rn > Mn ? rn : Mn;
        const core::limb *big = rn >= Mn ? out : M;
        core::limb cy = lo ? core::add_n(out, out, M, lo) : 0;
        for (size_t i = lo; i < hi; ++i) {
            const core::limb s = big[i] + cy;
            cy = s < cy;
            out[i] = s;
        }
        rn = hi;
        if (cy) out[rn++] = cy;
    }
    // Right shift by 1 bit
    for (size_t i = 0; i < rn; ++i) {
        out[i] >>= 1;
        if (i + 1u < rn) out[i] |= (out[i + 1u] & 1ull) << 63;
    }
    zint r{out, rn, false};
    r.norm();
    return r;
}

}  // namespace

size_t gnfs_sqrt_bytes(size_t max_dep_rels, uint32_t deg, size_t nm) noexcept {
    // Each relation contributes ~80 bits to rational product and ~120 bits to algebraic product.
    // Peak memory is ~30 * deg * final_product_bytes (covers balanced product tree + p-adic lifting + NTT scratch).
    const size_t r = max_dep_rels > 64u ? max_dep_rels : 64u;
    const size_t alg_limbs = (r * 128u) / 64u + 64u;
    const size_t base = alg_limbs * sizeof(core::limb) * size_t(deg) * 48u;
    return base + r * sizeof(uint32_t) + nm * 64u + (4u << 20);
}

status gnfs_sqrt_extract(const exec &e, const core::limb *N, size_t nm, const gnfs_poly &P, const gnfs_rel_rec *rels,
                         size_t num_rels, const uint64_t *rel_parity, uint32_t num_deps, core::limb *factor_out,
                         size_t &factor_limbs, bool &found, gnfs_sqrt_stats *stats, const plan::tuning &tu) noexcept {
    found = false;
    factor_limbs = 0;
    if (stats) *stats = {};
    if (num_deps == 0 || num_rels == 0) return ok_status();

    const uint32_t max_d = num_deps <= 64u ? num_deps : 64u;
    const uint32_t deg = P.deg;

    // Precompute fhat'(mhat) mod N and c_d * g1^-1 mod N ONCE across all dependencies
    core::limb cd_g1inv[16]{};
    core::limb fhat_prime_mhat[16]{};
    {
        core::limb cd_m[16]{}, g1_m[16]{}, g1_inv[16]{};
        sbig_mod_n(cd_m, P.c[deg], N, nm);
        sbig_mod_n(g1_m, P.g1, N, nm);
        size_t g1n = nm;
        while (g1n > 0 && g1_m[g1n - 1] == 0) --g1n;
        size_t invn = 0;
        bool inv_ok = false;
        const status st = plan::invmod_one(e, g1_inv, invn, inv_ok, g1_m, g1n, N, nm, tu);
        if (!st.ok()) return st;
        if (!inv_ok) {
            size_t gn = 0;
            const status gst = plan::gcd_one(e, factor_out, gn, g1_m, g1n, N, nm, tu);
            if (!gst.ok()) return gst;
            if (gn > 0 && !(gn == 1 && factor_out[0] == 1)) {
                found = true;
                factor_limbs = gn;
                return ok_status();
            }
            return status{code::integrity, subject::none, 0, 0, 0};
        }
        core::limb g1_inv_pad[16]{};
        std::memcpy(g1_inv_pad, g1_inv, invn * sizeof(core::limb));
        mulmod_n(e, cd_g1inv, cd_m, g1_inv_pad, N, nm, tu);

        // fhat'(mhat) = sum_{i=1}^deg i * fhat[i] * mhat^(i-1) mod N
        core::limb acc[16]{}, term[16]{};
        sbig d_sb;
        d_sb.set_u64(deg);
        sbig_mod_n(acc, d_sb, N, nm);  // fhat[deg] == 1
        for (uint32_t i = deg - 1u; i >= 1u; --i) {
            mulmod_n(e, acc, acc, P.mhat, N, nm, tu);
            sbig ci;
            sbig_mul_u64(ci, P.fhat[i], i);
            sbig_mod_n(term, ci, N, nm);
            // acc = (acc + term) mod N
            core::limb cy = core::add_n(acc, acc, term, nm);
            if (cy || zint_cmp_abs(zint{acc, nm, false}, zint{const_cast<core::limb *>(N), nm, false}) >= 0) {
                core::sub_n(acc, acc, N, nm);
            }
        }
        std::memcpy(fhat_prime_mhat, acc, nm * sizeof(core::limb));
    }

    frame_scope outer_sc(e.stack);
    uint32_t *dep_idx = e.stack.take<uint32_t>(num_rels);

    // Split remaining e.stack into two strictly disjoint frames: `out_f` (45%, persistent dependency results)
    // and `work_f` (55%, temporary scratch for product trees, NTT48 multiplies, and Newton steps).
    const size_t avail = e.stack.room();
    if (avail < 65536u) return status{code::insufficient, subject::memory_bytes, 0, 65536u, avail};
    const size_t out_bytes = (avail * 9u / 20u) & ~size_t(63u);
    frame out_f = e.stack.sub(out_bytes);
    const size_t work_bytes = e.stack.room() & ~size_t(63u);
    frame work_f = e.stack.sub(work_bytes);
    const exec we{work_f, e.team};

    // Pre-convert fhat[0..deg] and fhat'^2 mod fhat into zint (tiny, in out_f)
    zint fhat_z[kMaxDegree + 1];
    for (uint32_t i = 0; i <= deg; ++i) fhat_z[i] = zint_from_sbig(out_f, P.fhat[i]);

    zpoly fhat_prime{};
    for (uint32_t i = 1; i <= deg; ++i) {
        sbig ci;
        sbig_mul_u64(ci, P.fhat[i], i);
        fhat_prime.c[i - 1u] = zint_from_sbig(out_f, ci);
    }
    zpoly fhat_prime_sq{};
    {
        const status st = zpoly_mul_mod_fhat(we, out_f, fhat_prime, fhat_prime, fhat_z, deg, nullptr, 0, fhat_prime_sq, tu);
        if (!st.ok()) return st;
    }

    // Try each independent dependency vector d = 0 .. max_d - 1
    for (uint32_t d = 0; d < max_d; ++d) {
        const uint64_t dbit = 1ull << d;
        size_t n_dep = 0;
        size_t n_norm = 0;
        size_t n_free = 0;
        uint32_t rat_neg_par = 0;
        uint32_t alg_neg_par = 0;
        uint64_t qc_xor = 0;
        for (size_t r = 0; r < num_rels; ++r) {
            if (rel_parity[r] & dbit) {
                dep_idx[n_dep++] = uint32_t(r);
                const gnfs_rel_rec &rec = rels[r];
                qc_xor ^= rec.qc_mask;
                if (rec.flags & kRelFlagFree) {
                    ++n_free;
                } else {
                    ++n_norm;
                    if (rec.flags & kRelFlagRatNeg) rat_neg_par ^= 1u;
                    if (rec.flags & kRelFlagAlgNeg) alg_neg_par ^= 1u;
                }
            }
        }
        if (n_dep == 0) continue;
        if (stats) {
            ++stats->deps_tried;
            stats->dep_rels = uint32_t(n_dep);
            stats->dep_free_rels = uint32_t(n_free);
        }
        // Invariant checks: |S_norm| even, signs even, QC xor == 0
        if ((n_norm & 1u) || rat_neg_par || alg_neg_par || qc_xor != 0) {
            if (stats) stats->fail_stage = 1;
            continue;
        }

        frame_scope dep_out_sc(out_f);
        frame_scope dep_work_sc(work_f);

        // --------------------------------------------------------------------
        // Step 1: Rational Square Root Y mod N via product tree + exact integer sqrt
        // --------------------------------------------------------------------
        const frame::mark m_rat = out_f.save();
        zint rat_prod{};
        status st = rat_product_tree(we, out_f, P, rels, dep_idx, 0, n_dep, rat_prod, tu);
        if (!st.ok()) return st;
        if (rat_prod.is_zero()) continue;

        const size_t sn = (rat_prod.n + 1u) / 2u;
        core::limb *rat_sq = out_f.take<core::limb>(sn);
        core::limb *rat_rem = out_f.take<core::limb>(sn + 1u);
        st = plan::fsqrt_residue(we, rat_sq, rat_rem, rat_prod.w, rat_prod.n, plan::root_want::remainder, tu);
        if (!st.ok()) return st;

        bool rem_zero = true;
        for (size_t i = 0; i <= sn; ++i) {
            if (rat_rem[i] != 0) {
                rem_zero = false;
                break;
            }
        }
        if (stats) stats->rat_square_ok = rem_zero;
        if (!rem_zero) {
            if (stats) stats->fail_stage = 2;
            continue;
        }

        // Y0 = rat_sq mod N
        zint y0_z{};
        st = zint_mod_pos(we, out_f, zint{rat_sq, sn, false}, N, nm, y0_z, tu);
        if (!st.ok()) return st;
        core::limb Y[16]{};
        if (y0_z.n) std::memcpy(Y, y0_z.w, y0_z.n * sizeof(core::limb));

        // Y = Y0 * fhat'(mhat) * (c_d * g1^-1)^(n_norm / 2) mod N
        mulmod_n(we, Y, Y, fhat_prime_mhat, N, nm, tu);
        const uint64_t half_norm = uint64_t(n_norm >> 1);
        if (half_norm > 0) {
            core::limb scale_pow[16]{};
            size_t spn = 0;
            core::limb exp_w = half_norm;
            size_t base_n = nm;
            while (base_n > 0 && cd_g1inv[base_n - 1] == 0) --base_n;
            st = plan::powmod_one(we, scale_pow, spn, cd_g1inv, base_n, &exp_w, 1, N, nm, tu);
            if (!st.ok()) return st;
            core::limb sp_pad[16]{};
            std::memcpy(sp_pad, scale_pow, spn * sizeof(core::limb));
            mulmod_n(we, Y, Y, sp_pad, N, nm, tu);
        }

        // Reclaim all Step 1 rational product-tree memory before starting Step 2!
        out_f.rewind(m_rat);

        // --------------------------------------------------------------------
        // Step 2: Algebraic Product Tree A(x) = fhat'(x)^2 * prod (c_d*a - b*x) * prod p mod fhat(x)
        // --------------------------------------------------------------------
        zpoly raw_alg{};
        st = alg_product_tree(we, out_f, P, fhat_z, rels, dep_idx, 0, n_dep, raw_alg, tu);
        if (!st.ok()) return st;

        zpoly A{};
        st = zpoly_mul_mod_fhat(we, out_f, raw_alg, fhat_prime_sq, fhat_z, deg, nullptr, 0, A, tu);
        if (!st.ok()) return st;

        const size_t beta_bits = estimate_beta_coeff_bits(P, A);
        if (stats) stats->alg_bits = uint32_t(beta_bits);

        // --------------------------------------------------------------------
        // Step 3: Pick 60-bit inert prime p (fhat irreducible mod p, A != 0 mod p) & base inv-sqrt in F_{p^d}
        // --------------------------------------------------------------------
        uint64_t p_inert = 0;
        uint64_t fhat_mod_p[kMaxDegree + 1]{};
        fpd_ctx F{};
        fpd_elem a0{};
        for (uint64_t cand_p = (1ull << 60) - 1ull; cand_p > (1ull << 58); cand_p -= 2ull) {
            if (!nt::is_prime(cand_p)) continue;
            for (uint32_t i = 0; i <= deg; ++i) fhat_mod_p[i] = sbig_mod_u64(P.fhat[i], cand_p);
            if (!poly_is_irreducible_mod_u64(fhat_mod_p, deg, cand_p)) continue;
            F.init(cand_p, fhat_mod_p, deg);
            for (uint32_t i = 0; i < deg; ++i) a0.a[i] = F.M.to(zint_mod_u64(A.c[i], cand_p));
            if (F.is_zero(a0)) continue;
            p_inert = cand_p;
            break;
        }
        if (p_inert == 0) {
            if (stats) stats->fail_stage = 3;
            continue;
        }

        fpd_elem y0_fpd{};
        if (!fpd_inv_sqrt(F, a0, y0_fpd)) {
            if (stats) {
                stats->alg_square_ok = false;
                stats->fail_stage = 4;
            }
            continue;
        }

        // --------------------------------------------------------------------
        // Step 4: p-adic Newton-Hensel lift: y_{k+1} = y_k + (y_k * (1 - A * y_k^2)) / 2 mod p^(2^(k+1))
        // `out_f` holds `M_cur, y_cur`; each step uses `work_f` split into `step_out` + `step_work` and rewinds 100%!
        // --------------------------------------------------------------------
        core::limb p_w = p_inert;
        uint32_t lift_steps = 0;
        const size_t target_bits = beta_bits + 4u;
        const frame::mark m_lift_base = out_f.save();
        zint M_cur = zint_alloc_copy(out_f, &p_w, 1, false);
        zpoly y_cur{};
        for (uint32_t i = 0; i < deg; ++i) {
            const uint64_t v = F.M.from(y0_fpd.a[i]);
            if (v) y_cur.c[i] = zint_alloc_copy(out_f, &v, 1, false);
        }

        while (zint_bitlen(M_cur) < target_bits) {
            ++lift_steps;
            frame_scope wsc(work_f);
            // Carve `step_out` from work_f for intermediate polynomials (disjoint from remaining `work_f`!)
            const size_t mn_est = M_cur.n * 2u + 4u;
            const size_t step_out_bytes = mn_est * sizeof(core::limb) * size_t(deg) * 10u + 8192u;
            frame step_out = work_f.sub(step_out_bytes);

            zint M_next{};
            st = zint_mul(we, step_out, M_cur, M_cur, M_next, tu);
            if (!st.ok()) return st;

            zpoly A_mod{};
            for (uint32_t i = 0; i < deg; ++i) {
                st = zint_mod_pos(we, step_out, A.c[i], M_next.w, M_next.n, A_mod.c[i], tu);
                if (!st.ok()) return st;
            }
            zpoly Y2{};
            st = zpoly_mul_mod_fhat(we, step_out, y_cur, y_cur, fhat_z, deg, M_next.w, M_next.n, Y2, tu);
            if (!st.ok()) return st;

            zpoly T{};
            st = zpoly_mul_mod_fhat(we, step_out, A_mod, Y2, fhat_z, deg, M_next.w, M_next.n, T, tu);
            if (!st.ok()) return st;

            zpoly E{};
            core::limb one_w = 1;
            const zint one_z{&one_w, 1, false};
            const zint diff0 = zint_sub(step_out, one_z, T.c[0]);
            st = zint_mod_pos(we, step_out, diff0, M_next.w, M_next.n, E.c[0], tu);
            if (!st.ok()) return st;
            for (uint32_t i = 1; i < deg; ++i) {
                if (!T.c[i].is_zero()) E.c[i] = zint_sub(step_out, M_next, T.c[i]);
            }

            zpoly D{};
            st = zpoly_mul_mod_fhat(we, step_out, y_cur, E, fhat_z, deg, M_next.w, M_next.n, D, tu);
            if (!st.ok()) return st;

            zpoly y_tmp{};
            for (uint32_t i = 0; i < deg; ++i) {
                const zint dh = zint_halve_mod_odd(step_out, D.c[i], M_next.w, M_next.n);
                const zint sum = zint_add(step_out, y_cur.c[i], dh);
                st = zint_mod_pos(we, step_out, sum, M_next.w, M_next.n, y_tmp.c[i], tu);
                if (!st.ok()) return st;
            }

            // Compactly overwrite (M_cur, y_cur) back at `m_lift_base` in `out_f` (constant peak memory!)
            out_f.rewind(m_lift_base);
            M_cur = zint_alloc_copy(out_f, M_next.w, M_next.n, false);
            for (uint32_t i = 0; i < deg; ++i) {
                y_cur.c[i] = zint_alloc_copy(out_f, y_tmp.c[i].w, y_tmp.c[i].n, false);
            }
        }
        if (stats) stats->lift_steps = lift_steps;

        // Compute beta = (A * y_cur) mod (fhat, M_cur) and center-lift into (-M_cur/2, M_cur/2]
        zpoly beta{};
        {
            frame_scope wsc(work_f);
            const size_t am_bytes = M_cur.n * sizeof(core::limb) * size_t(deg) * 2u + 4096u;
            frame am_f = work_f.sub(am_bytes);
            zpoly A_mod{};
            for (uint32_t i = 0; i < deg; ++i) {
                st = zint_mod_pos(we, am_f, A.c[i], M_cur.w, M_cur.n, A_mod.c[i], tu);
                if (!st.ok()) return st;
            }
            st = zpoly_mul_mod_fhat(we, out_f, A_mod, y_cur, fhat_z, deg, M_cur.w, M_cur.n, beta, tu);
            if (!st.ok()) return st;
        }

        // Center-lift each beta.c[i]: if 2 * beta.c[i] > M_cur, beta.c[i] = -(M_cur - beta.c[i])
        for (uint32_t i = 0; i < deg; ++i) {
            if (beta.c[i].is_zero()) continue;
            frame_scope wsc(work_f);
            zint twice = zint_add(work_f, beta.c[i], beta.c[i]);
            if (zint_cmp_abs(twice, M_cur) > 0) {
                zint diff = zint_sub(out_f, M_cur, beta.c[i]);
                diff.neg = true;
                beta.c[i] = diff;
            }
        }

        // Fast exactness check: verify beta(x)^2 == A(x) mod (fhat(x), p_chk) for an independent 60-bit prime p_chk!
        uint64_t p_chk = p_inert - 2ull;
        while (!nt::is_prime(p_chk)) p_chk -= 2ull;
        uint64_t fh_chk[kMaxDegree + 1]{};
        for (uint32_t i = 0; i <= deg; ++i) fh_chk[i] = sbig_mod_u64(P.fhat[i], p_chk);
        fpd_ctx Fchk{};
        Fchk.init(p_chk, fh_chk, deg);
        fpd_elem b_chk{}, a_chk{};
        for (uint32_t i = 0; i < deg; ++i) {
            b_chk.a[i] = Fchk.M.to(zint_mod_u64(beta.c[i], p_chk));
            a_chk.a[i] = Fchk.M.to(zint_mod_u64(A.c[i], p_chk));
        }
        const bool alg_ok = Fchk.eq(Fchk.mul(b_chk, b_chk), a_chk);
        if (stats) stats->alg_square_ok = alg_ok;
        if (!alg_ok) {
            // Check whether beta^2 == A mod p_inert (distinguishes Newton lift bug vs A not being a true integer square!)
            fpd_elem bp{}, ap{};
            for (uint32_t i = 0; i < deg; ++i) {
                bp.a[i] = F.M.to(zint_mod_u64(beta.c[i], p_inert));
                ap.a[i] = F.M.to(zint_mod_u64(A.c[i], p_inert));
            }
            const bool mod_p_ok = F.eq(F.mul(bp, bp), ap);
            if (stats) stats->fail_stage = mod_p_ok ? 5 : 8;  // 5 = lift ok mod p, A not a square/too big; 8 = lift broken!
            continue;
        }

        // --------------------------------------------------------------------
        // Step 5: Evaluate X = beta(mhat) mod N and test gcd(|X - Y|, N)
        // --------------------------------------------------------------------
        core::limb X[16]{};
        {
            frame_scope wsc(work_f);
            zint top_mod{};
            st = zint_mod_pos(we, out_f, beta.c[deg - 1u], N, nm, top_mod, tu);
            if (!st.ok()) return st;
            if (top_mod.n) std::memcpy(X, top_mod.w, top_mod.n * sizeof(core::limb));
            for (uint32_t i = deg - 1u; i-- > 0;) {
                mulmod_n(we, X, X, P.mhat, N, nm, tu);
                zint cm{};
                st = zint_mod_pos(we, out_f, beta.c[i], N, nm, cm, tu);
                if (!st.ok()) return st;
                if (cm.n) {
                    core::limb cpad[16]{};
                    std::memcpy(cpad, cm.w, cm.n * sizeof(core::limb));
                    const core::limb cy = core::add_n(X, X, cpad, nm);
                    if (cy || zint_cmp_abs(zint{X, nm, false}, zint{const_cast<core::limb *>(N), nm, false}) >= 0) {
                        core::sub_n(X, X, N, nm);
                    }
                }
            }
        }

        // Verify X^2 == Y^2 (mod N)
        core::limb X2[16]{}, Y2[16]{};
        mulmod_n(we, X2, X, X, N, nm, tu);
        mulmod_n(we, Y2, Y, Y, N, nm, tu);
        const bool cong = (std::memcmp(X2, Y2, nm * sizeof(core::limb)) == 0);
        if (stats) stats->cong_ok = cong;
        if (!cong) {
            if (stats) stats->fail_stage = 6;
            continue;
        }

        // Compute |X - Y| and check gcd(|X - Y|, N)
        core::limb diff[16]{};
        const int cmp_xy = zint_cmp_abs(zint{X, nm, false}, zint{Y, nm, false});
        if (cmp_xy == 0) {
            if (stats) stats->fail_stage = 7;
            continue;
        }
        if (cmp_xy > 0)
            core::sub_n(diff, X, Y, nm);
        else
            core::sub_n(diff, Y, X, nm);
        size_t dn = nm;
        while (dn > 0 && diff[dn - 1] == 0) --dn;
        if (dn == 0) continue;

        core::limb g[16]{};
        size_t gn = 0;
        st = plan::gcd_one(we, g, gn, diff, dn, N, nm, tu);
        if (!st.ok()) return st;
        if (gn > 0 && !(gn == 1 && g[0] == 1) &&
            !(gn == nm && std::memcmp(g, N, nm * sizeof(core::limb)) == 0)) {
            std::memcpy(factor_out, g, gn * sizeof(core::limb));
            factor_limbs = gn;
            found = true;
            return ok_status();
        }
    }

    return ok_status();
}

}  // namespace sbn4::factor::gnfs
