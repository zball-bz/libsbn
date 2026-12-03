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
#include "team/team.hpp"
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

// Square a * a using plan::sqr_call with result in `dst` and temps in `e.stack`.
status zint_sqr(const exec &e, frame &dst, const zint &a, zint &out, const plan::tuning &tu) noexcept {
    out = {};
    if (a.n == 0) return ok_status();
    const size_t rn = 2u * a.n;
    core::limb *rw = dst.take<core::limb>(rn);
    const status st = plan::sqr_call(e, rw, a.w, a.n, tu);
    if (!st.ok()) return st;
    out = {rw, rn, false};
    out.norm();
    return ok_status();
}

// Linear-time multiply of signed zint `a` by small positive uint64_t `b` into `dst`.
zint zint_mul_u64(frame &dst, const zint &a, uint64_t b) noexcept {
    if (a.n == 0 || b == 0u) return zint{};
    if (b == 1u) return zint_alloc_copy(dst, a.w, a.n, a.neg);
    core::limb *out = dst.take<core::limb>(a.n + 1u);
    core::limb cy = 0;
    for (size_t i = 0; i < a.n; ++i) {
        const nt::u128 prod = nt::u128(a.w[i]) * b + cy;
        out[i] = core::limb(prod);
        cy = core::limb(prod >> 64);
    }
    size_t rn = a.n;
    if (cy) out[rn++] = cy;
    zint r{out, rn, a.neg};
    r.norm();
    return r;
}

// Linear-time exact division of signed zint `a` by tiny positive `d` (known `d | a`) into `dst`.
zint zint_divexact_u64(frame &dst, const zint &a, uint64_t d) noexcept {
    if (a.is_zero() || d <= 1u) return zint_alloc_copy(dst, a.w, a.n, a.neg);
    const unsigned tz = unsigned(__builtin_ctzll(d));
    const uint64_t odd = d >> tz;
    core::limb *out = dst.take<core::limb>(a.n);
    size_t n = a.n;
    if (tz > 0u) {
        for (size_t i = 0; i < n; ++i) {
            out[i] = a.w[i] >> tz;
            if (i + 1u < n) out[i] |= a.w[i + 1u] << (64u - tz);
        }
        while (n > 0 && out[n - 1] == 0) --n;
    } else {
        std::memcpy(out, a.w, n * sizeof(core::limb));
    }
    if (odd > 1u && n > 0) {
        const uint64_t inv = nt::binvert(odd);
        uint64_t borrow = 0;
        for (size_t i = 0; i < n; ++i) {
            const uint64_t xi = out[i];
            const uint64_t diff = xi - borrow;
            const uint64_t b1 = (xi < borrow) ? 1ull : 0ull;
            const uint64_t qi = diff * inv;
            out[i] = qi;
            borrow = uint64_t((nt::u128(qi) * odd) >> 64) + b1;
        }
        SBN4_INVARIANT(borrow == 0, "zint_divexact_u64: inexact division");
        while (n > 0 && out[n - 1] == 0) --n;
    }
    return zint{out, n, n ? a.neg : false};
}

// Precomputed Barrett reciprocal mu = floor(2^(128*m) / M) for fast repeated reduction mod M (m limbs).
struct barrett_ctx {
    const core::limb *M = nullptr;
    size_t m = 0;
    core::limb *mu = nullptr;
    size_t mun = 0;
};

status barrett_init(const exec &e, frame &dst, const core::limb *M, size_t Mn, barrett_ctx &ctx,
                    const plan::tuning &tu) noexcept {
    ctx = {};
    while (Mn > 0 && M[Mn - 1] == 0) --Mn;
    ctx.M = M;
    ctx.m = Mn;
    if (Mn < 48u) return ok_status();  // below 48 limbs, fdiv_residue is already < 2 us
    frame_scope sc(e.stack);
    const size_t num_n = 2u * Mn + 1u;
    if (e.stack.room() < (num_n + Mn + 4u) * sizeof(core::limb) * 4u ||
        dst.room() < (Mn + 2u) * sizeof(core::limb) + 64u) {
        return ok_status();  // gracefully fall back to fdiv_residue if frame is tight
    }
    core::limb *num = e.stack.take<core::limb>(num_n);
    std::memset(num, 0, (num_n - 1u) * sizeof(core::limb));
    num[num_n - 1u] = 1ull;
    core::limb *q = dst.take<core::limb>(Mn + 2u);
    std::memset(q, 0, (Mn + 2u) * sizeof(core::limb));
    const status st = plan::fdiv_residue(e, q, nullptr, num, num_n, M, Mn, plan::residue_want::quotient, tu);
    if (!st.ok()) return st;
    size_t qn = Mn + 2u;
    while (qn > 0 && q[qn - 1] == 0) --qn;
    ctx.mu = q;
    ctx.mun = qn;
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

// Fast nonnegative Euclidean remainder `a mod ctx.M` using precomputed Barrett reciprocal `ctx.mu` (exact!).
// Falls back cleanly to `zint_mod_pos` when `ctx.mu == nullptr` or `e.stack` is tight.
status zint_mod_barrett(const exec &e, frame &dst, const zint &a, const barrett_ctx &ctx, zint &out,
                        const plan::tuning &tu) noexcept {
    out = {};
    const size_t m = ctx.m;
    if (m == 0 || a.n == 0) return ok_status();

    const zint M_z{const_cast<core::limb *>(ctx.M), m, false};
    if (a.n < m || (a.n == m && zint_cmp_abs(a, M_z) < 0)) {
        if (!a.neg) {
            out = zint_alloc_copy(dst, a.w, a.n, false);
            return ok_status();
        }
        core::limb *r = dst.take<core::limb>(m);
        core::limb bw = core::sub_n(r, ctx.M, a.w, a.n);
        for (size_t i = a.n; i < m; ++i) {
            const core::limb v = ctx.M[i];
            r[i] = v - bw;
            bw = v < bw;
        }
        size_t rn = m;
        while (rn > 0 && r[rn - 1] == 0) --rn;
        out = {r, rn, false};
        return ok_status();
    }

    // For tiny quotients (a.n <= m + 4) or missing reciprocal or tight stack, fdiv_residue is already optimal!
    const size_t need_barrett = (12u * m + 64u) * sizeof(core::limb) + 8192u;
    if (!ctx.mu || a.n <= m + 4u || e.stack.room() < need_barrett) {
        return zint_mod_pos(e, dst, a, ctx.M, m, out, tu);
    }

    // Reduce |a| in m-limb blocks from top down; each block has length <= 2*m limbs -> 1 Barrett step!
    frame_scope sc(e.stack);
    core::limb *rem = e.stack.take<core::limb>(m + 2u);
    core::limb *cur = e.stack.take<core::limb>(2u * m + 2u);
    core::limb *q2 = e.stack.take<core::limb>(m + 1u + ctx.mun + 1u);
    core::limb *qm = e.stack.take<core::limb>(2u * m + 2u);

    size_t pos = a.n;
    size_t rem_n = 0;
    {
        const size_t top_take = (pos >= m) ? m : pos;
        pos -= top_take;
        std::memcpy(rem, a.w + pos, top_take * sizeof(core::limb));
        rem_n = top_take;
        while (rem_n > 0 && rem[rem_n - 1] == 0) --rem_n;
        if (rem_n == m && zint_cmp_abs(zint{rem, rem_n, false}, M_z) >= 0) {
            core::sub_n(rem, rem, ctx.M, m);
            while (rem_n > 0 && rem[rem_n - 1] == 0) --rem_n;
        }
    }

    while (pos > 0) {
        const size_t take = (pos >= m) ? m : pos;
        pos -= take;
        std::memcpy(cur, a.w + pos, take * sizeof(core::limb));
        if (rem_n > 0) std::memcpy(cur + take, rem, rem_n * sizeof(core::limb));
        size_t cn = take + rem_n;
        while (cn > 0 && cur[cn - 1] == 0) --cn;
        if (cn < m || (cn == m && zint_cmp_abs(zint{cur, cn, false}, M_z) < 0)) {
            if (cn > 0) std::memcpy(rem, cur, cn * sizeof(core::limb));
            rem_n = cn;
            continue;
        }

        const size_t q1n = cn - (m - 1u);  // 1 <= q1n <= m + 1
        status st = plan::mul_call(e, q2, cur + (m - 1u), q1n, ctx.mu, ctx.mun, tu);
        if (!st.ok()) return st;
        const size_t q2n = q1n + ctx.mun;
        size_t qn = (q2n > m + 1u) ? (q2n - (m + 1u)) : 0u;
        const core::limb *qptr = q2 + (m + 1u);
        while (qn > 0 && qptr[qn - 1] == 0) --qn;

        // rem = (cur - q * M) mod B^(m+1); proven in [0, 3*M) < B^(m+1)
        const size_t lo_n = (cn < m + 1u) ? cn : (m + 1u);
        std::memcpy(rem, cur, lo_n * sizeof(core::limb));
        if (lo_n < m + 1u) std::memset(rem + lo_n, 0, (m + 1u - lo_n) * sizeof(core::limb));
        if (qn > 0) {
            st = plan::mul_call(e, qm, qptr, qn, ctx.M, m, tu);
            if (!st.ok()) return st;
            const size_t qm_lo = ((qn + m) < (m + 1u)) ? (qn + m) : (m + 1u);
            core::limb bw = core::sub_n(rem, rem, qm, qm_lo);
            for (size_t i = qm_lo; i < m + 1u && bw; ++i) {
                const core::limb v = rem[i];
                rem[i] = v - bw;
                bw = v < bw;
            }
        }
        rem_n = m + 1u;
        while (rem_n > 0 && rem[rem_n - 1] == 0) --rem_n;
        while (rem_n > m || (rem_n == m && zint_cmp_abs(zint{rem, rem_n, false}, M_z) >= 0)) {
            core::limb bw = core::sub_n(rem, rem, ctx.M, m);
            for (size_t i = m; i < rem_n && bw; ++i) {
                const core::limb v = rem[i];
                rem[i] = v - bw;
                bw = v < bw;
            }
            while (rem_n > 0 && rem[rem_n - 1] == 0) --rem_n;
        }
    }

    if (rem_n == 0) return ok_status();
    core::limb *r = dst.take<core::limb>(m);
    if (!a.neg) {
        std::memcpy(r, rem, rem_n * sizeof(core::limb));
        out = {r, rem_n, false};
        return ok_status();
    }
    core::limb bw = core::sub_n(r, ctx.M, rem, rem_n);
    for (size_t i = rem_n; i < m; ++i) {
        const core::limb v = ctx.M[i];
        r[i] = v - bw;
        bw = v < bw;
    }
    size_t rn = m;
    while (rn > 0 && r[rn - 1] == 0) --rn;
    out = {r, rn, false};
    return ok_status();
}

// Fast exact division q = a / ctx.M for nonnegative multiple `a` of odd `ctx.M` with `a < ctx.M^2 < B^(2m)`.
// Uses precomputed Barrett `mu` + 1-limb mod 2^64 tie-break (ONLY 1 half-size multiply, ZERO residue multiply!).
status zint_divexact_barrett(const exec &e, frame &dst, const zint &a, const barrett_ctx &ctx, zint &out,
                             const plan::tuning &tu) noexcept {
    out = {};
    if (a.is_zero()) return ok_status();
    const size_t m = ctx.m;
    SBN4_REQUIRE(!a.neg && m > 0 && (ctx.M[0] & 1ull) != 0ull, "zint_divexact_barrett: requires positive odd M");

    if (ctx.mu && a.n >= m && a.n <= 2u * m && e.stack.room() >= (3u * m + 16u) * sizeof(core::limb) + 4096u) {
        frame_scope sc(e.stack);
        const size_t q1n = a.n - (m - 1u);
        core::limb *q2 = e.stack.take<core::limb>(q1n + ctx.mun + 1u);
        const status st = plan::mul_call(e, q2, a.w + (m - 1u), q1n, ctx.mu, ctx.mun, tu);
        if (!st.ok()) return st;
        const size_t q2n = q1n + ctx.mun;
        size_t qn = (q2n > m + 1u) ? (q2n - (m + 1u)) : 0u;
        const core::limb *qptr = q2 + (m + 1u);
        while (qn > 0 && qptr[qn - 1] == 0) --qn;

        // Exact error delta = q_true - q in {0, 1, 2}; uniquely identified mod 2^64 since M[0] is odd!
        const uint64_t q_lo = qn ? qptr[0] : 0ull;
        const uint64_t m0 = ctx.M[0];
        const uint64_t r0 = a.w[0] - q_lo * m0;
        uint64_t delta = 3ull;
        if (r0 == 0ull)
            delta = 0ull;
        else if (r0 == m0)
            delta = 1ull;
        else if (r0 == (m0 << 1u))
            delta = 2ull;

        if (delta <= 2ull) {
            core::limb *res = dst.take<core::limb>(qn + 1u);
            if (qn > 0) std::memcpy(res, qptr, qn * sizeof(core::limb));
            size_t rn = qn;
            if (delta > 0ull) {
                core::limb cy = delta;
                for (size_t i = 0; i < rn && cy; ++i) {
                    const core::limb s = res[i] + cy;
                    cy = s < cy;
                    res[i] = s;
                }
                if (cy) res[rn++] = cy;
            }
            while (rn > 0 && res[rn - 1] == 0) --rn;
            out = {res, rn, false};
            return ok_status();
        }
    }

    // Fallback: exact division via plan::fdiv_residue
    if (a.n < m) return ok_status();
    const size_t qn = a.n - m + 1u;
    core::limb *q = dst.take<core::limb>(qn);
    std::memset(q, 0, qn * sizeof(core::limb));
    const status st = plan::fdiv_residue(e, q, nullptr, a.w, a.n, ctx.M, m, plan::residue_want::exact, tu);
    if (!st.ok()) return st;
    size_t rn = qn;
    while (rn > 0 && q[rn - 1] == 0) --rn;
    out = {q, rn, false};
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

// Evaluate A(+t) and A(-t) simultaneously (for t in {1, 2, 3}, deg in {3, 4, 5}) into `dst`.
void zpoly_eval_pm(frame &dst, const zpoly &A, uint32_t deg, uint64_t t, zint &pos_out, zint &neg_out) noexcept {
    const uint64_t t2 = t * t;
    zint even = A.c[0];
    if (deg > 2u) {
        zint ehi = A.c[2];
        if (deg > 4u && !A.c[4].is_zero()) {
            const zint t2a4 = (t2 == 1u) ? A.c[4] : zint_mul_u64(dst, A.c[4], t2);
            ehi = zint_add(dst, ehi, t2a4);
        }
        if (!ehi.is_zero()) {
            const zint t2e = (t2 == 1u) ? ehi : zint_mul_u64(dst, ehi, t2);
            even = zint_add(dst, even, t2e);
        }
    }
    zint odd = A.c[1];
    if (deg > 3u && !A.c[3].is_zero()) {
        const zint t2a3 = (t2 == 1u) ? A.c[3] : zint_mul_u64(dst, A.c[3], t2);
        odd = zint_add(dst, odd, t2a3);
    }
    if (t > 1u && !odd.is_zero()) odd = zint_mul_u64(dst, odd, t);
    pos_out = zint_add(dst, even, odd);
    neg_out = zint_sub(dst, even, odd);
}

// Evaluate A(t) via Horner's rule (t >= 2) into `dst`.
zint zpoly_eval_pos(frame &dst, const zpoly &A, uint32_t deg, uint64_t t) noexcept {
    zint v = A.c[deg - 1u];
    for (uint32_t i = deg - 1u; i-- > 0;) {
        if (!v.is_zero()) v = zint_mul_u64(dst, v, t);
        if (!A.c[i].is_zero()) v = zint_add(dst, v, A.c[i]);
    }
    return v;
}

// Schoolbook raw product W[0 .. 2*deg - 2] = A * B into `w_dst` (exploits symmetry when &A == &B).
status zpoly_mul_raw_schoolbook(const exec &e, frame &w_dst, const zpoly &A, const zpoly &B, uint32_t deg, zint *W,
                                const plan::tuning &tu) noexcept {
    frame_scope sc(e.stack);
    zint acc[2 * kMaxDegree]{};
    const bool is_sqr = (&A == &B);
    if (is_sqr) {
        for (uint32_t i = 0; i < deg; ++i) {
            if (A.c[i].is_zero()) continue;
            zint sq{};
            const status st = zint_sqr(e, e.stack, A.c[i], sq, tu);
            if (!st.ok()) return st;
            acc[2u * i] = zint_add(e.stack, acc[2u * i], sq);
            for (uint32_t j = i + 1u; j < deg; ++j) {
                if (A.c[j].is_zero()) continue;
                zint p{};
                const status mst = zint_mul(e, e.stack, A.c[i], A.c[j], p, tu);
                if (!mst.ok()) return mst;
                const zint p2 = zint_add(e.stack, p, p);
                acc[i + j] = zint_add(e.stack, acc[i + j], p2);
            }
        }
    } else {
        for (uint32_t i = 0; i < deg; ++i) {
            if (A.c[i].is_zero()) continue;
            for (uint32_t j = 0; j < deg; ++j) {
                if (B.c[j].is_zero()) continue;
                zint p{};
                const status st = zint_mul(e, e.stack, A.c[i], B.c[j], p, tu);
                if (!st.ok()) return st;
                acc[i + j] = zint_add(e.stack, acc[i + j], p);
            }
        }
    }
    for (uint32_t k = 0; k < 2u * deg - 1u; ++k) {
        W[k] = zint_alloc_copy(w_dst, acc[k].w, acc[k].n, acc[k].neg);
    }
    return ok_status();
}

// Exact Toom evaluation-interpolation raw polynomial multiply W[0 .. 2*deg - 2] = A * B into `w_dst`.
// Uses 5-pt (deg=3), 7-pt (deg=4), or 9-pt (deg=5) Toom with `zint_sqr` when `&A == &B`.
status zpoly_mul_raw_toom(const exec &e, frame &w_dst, const zpoly &A, const zpoly &B, uint32_t deg, zint *W,
                          const plan::tuning &tu) noexcept {
    size_t max_a = 0, max_b = 0;
    for (uint32_t i = 0; i < deg; ++i) {
        if (A.c[i].n > max_a) max_a = A.c[i].n;
        if (B.c[i].n > max_b) max_b = B.c[i].n;
    }
    if (max_a == 0 || max_b == 0) {
        for (uint32_t k = 0; k < 2u * deg - 1u; ++k) W[k] = {};
        return ok_status();
    }

    const size_t min_ab = max_a < max_b ? max_a : max_b;
    const size_t npts = 2u * size_t(deg) - 1u;
    const size_t prod_limbs = max_a + max_b + 8u;
    const size_t pv_bytes = npts * prod_limbs * sizeof(core::limb) + 4096u;
    // Require generous stack room so Toom point products + NTT scratch never exhaust `e.stack`.
    const size_t need_bytes = pv_bytes + (14u * prod_limbs + 128u) * sizeof(core::limb) + 16384u;
    if (deg < 3u || deg > 5u || min_ab < 16u || e.stack.room() < need_bytes) {
        return zpoly_mul_raw_schoolbook(e, w_dst, A, B, deg, W, tu);
    }

    frame_scope sc(e.stack);
    frame pv_f = e.stack.sub(pv_bytes);
    const bool is_sqr = (&A == &B);

    auto mul_pt = [&](const zint &av, const zint &bv, zint &out_p) noexcept -> status {
        return is_sqr ? zint_sqr(e, pv_f, av, out_p, tu) : zint_mul(e, pv_f, av, bv, out_p, tu);
    };

    // P0 = W(0), Pinf = W(inf)
    zint P0{}, Pinf{};
    status st = mul_pt(A.c[0], B.c[0], P0);
    if (!st.ok()) return st;
    st = mul_pt(A.c[deg - 1u], B.c[deg - 1u], Pinf);
    if (!st.ok()) return st;

    // Symmetric pairs (+t, -t) for t = 1 .. deg - 2
    zint Pp[4]{}, Pm[4]{};
    const uint32_t npairs = deg - 2u;  // 1 (deg=3), 2 (deg=4), 3 (deg=5)
    for (uint32_t t = 1u; t <= npairs; ++t) {
        frame_scope psc(e.stack);
        zint ap{}, am{}, bp{}, bm{};
        zpoly_eval_pm(e.stack, A, deg, t, ap, am);
        if (!is_sqr) zpoly_eval_pm(e.stack, B, deg, t, bp, bm);
        st = mul_pt(ap, is_sqr ? ap : bp, Pp[t]);
        if (!st.ok()) return st;
        st = mul_pt(am, is_sqr ? am : bm, Pm[t]);
        if (!st.ok()) return st;
    }

    // Extra positive point t_extra = deg - 1 (2 for deg=3, 3 for deg=4, 4 for deg=5)
    zint Pex{};
    {
        frame_scope psc(e.stack);
        const zint aex = zpoly_eval_pos(e.stack, A, deg, deg - 1u);
        const zint bex = is_sqr ? aex : zpoly_eval_pos(e.stack, B, deg, deg - 1u);
        st = mul_pt(aex, bex, Pex);
        if (!st.ok()) return st;
    }

    // Exact linear-time integer interpolation in e.stack, copying final W[0..2*deg-2] into w_dst.
    zint res[2 * kMaxDegree]{};
    if (deg == 3u) {
        res[0] = P0;
        res[4] = Pinf;
        const zint E1 = zint_divexact_u64(e.stack, zint_add(e.stack, Pp[1], Pm[1]), 2u);
        res[2] = zint_sub(e.stack, zint_sub(e.stack, E1, res[0]), res[4]);
        const zint O1 = zint_divexact_u64(e.stack, zint_sub(e.stack, Pp[1], Pm[1]), 2u);
        const zint ev2 = zint_add(e.stack, res[0],
                                  zint_add(e.stack, zint_mul_u64(e.stack, res[2], 4u),
                                           zint_mul_u64(e.stack, res[4], 16u)));
        const zint O2 = zint_divexact_u64(e.stack, zint_sub(e.stack, Pex, ev2), 2u);
        res[3] = zint_divexact_u64(e.stack, zint_sub(e.stack, O2, O1), 3u);
        res[1] = zint_sub(e.stack, O1, res[3]);
    } else if (deg == 4u) {
        res[0] = P0;
        res[6] = Pinf;
        const zint E1 = zint_divexact_u64(e.stack, zint_add(e.stack, Pp[1], Pm[1]), 2u);
        const zint E2 = zint_divexact_u64(e.stack, zint_add(e.stack, Pp[2], Pm[2]), 2u);
        const zint e1 = zint_sub(e.stack, zint_sub(e.stack, E1, res[0]), res[6]);
        const zint e2_num = zint_sub(e.stack, zint_sub(e.stack, E2, res[0]), zint_mul_u64(e.stack, res[6], 64u));
        const zint e2 = zint_divexact_u64(e.stack, e2_num, 4u);
        res[4] = zint_divexact_u64(e.stack, zint_sub(e.stack, e2, e1), 3u);
        res[2] = zint_sub(e.stack, e1, res[4]);

        const zint O1 = zint_divexact_u64(e.stack, zint_sub(e.stack, Pp[1], Pm[1]), 2u);
        const zint O2 = zint_divexact_u64(e.stack, zint_sub(e.stack, Pp[2], Pm[2]), 4u);
        const zint ev3 = zint_add(e.stack,
                                  zint_add(e.stack, res[0], zint_mul_u64(e.stack, res[2], 9u)),
                                  zint_add(e.stack, zint_mul_u64(e.stack, res[4], 81u),
                                           zint_mul_u64(e.stack, res[6], 729u)));
        const zint O3 = zint_divexact_u64(e.stack, zint_sub(e.stack, Pex, ev3), 3u);
        const zint a1 = zint_divexact_u64(e.stack, zint_sub(e.stack, O2, O1), 3u);
        const zint a2 = zint_divexact_u64(e.stack, zint_sub(e.stack, O3, O2), 5u);
        res[5] = zint_divexact_u64(e.stack, zint_sub(e.stack, a2, a1), 8u);
        res[3] = zint_sub(e.stack, a1, zint_mul_u64(e.stack, res[5], 5u));
        res[1] = zint_sub(e.stack, zint_sub(e.stack, O1, res[3]), res[5]);
    } else {
        // deg == 5 (9-point Toom)
        res[0] = P0;
        res[8] = Pinf;
        const zint E1 = zint_divexact_u64(e.stack, zint_add(e.stack, Pp[1], Pm[1]), 2u);
        const zint E2 = zint_divexact_u64(e.stack, zint_add(e.stack, Pp[2], Pm[2]), 2u);
        const zint E3 = zint_divexact_u64(e.stack, zint_add(e.stack, Pp[3], Pm[3]), 2u);
        const zint e1 = zint_sub(e.stack, zint_sub(e.stack, E1, res[0]), res[8]);
        const zint e2 = zint_divexact_u64(
            e.stack, zint_sub(e.stack, zint_sub(e.stack, E2, res[0]), zint_mul_u64(e.stack, res[8], 256u)), 4u);
        const zint e3 = zint_divexact_u64(
            e.stack, zint_sub(e.stack, zint_sub(e.stack, E3, res[0]), zint_mul_u64(e.stack, res[8], 6561u)), 9u);
        const zint d12 = zint_divexact_u64(e.stack, zint_sub(e.stack, e2, e1), 3u);
        const zint d23 = zint_divexact_u64(e.stack, zint_sub(e.stack, e3, e2), 5u);
        res[6] = zint_divexact_u64(e.stack, zint_sub(e.stack, d23, d12), 8u);
        res[4] = zint_sub(e.stack, d12, zint_mul_u64(e.stack, res[6], 5u));
        res[2] = zint_sub(e.stack, zint_sub(e.stack, e1, res[4]), res[6]);

        const zint O1 = zint_divexact_u64(e.stack, zint_sub(e.stack, Pp[1], Pm[1]), 2u);
        const zint O2 = zint_divexact_u64(e.stack, zint_sub(e.stack, Pp[2], Pm[2]), 4u);
        const zint O3 = zint_divexact_u64(e.stack, zint_sub(e.stack, Pp[3], Pm[3]), 6u);
        const zint ev4_a = zint_add(e.stack, res[0], zint_mul_u64(e.stack, res[2], 16u));
        const zint ev4_b = zint_add(e.stack, zint_mul_u64(e.stack, res[4], 256u),
                                    zint_mul_u64(e.stack, res[6], 4096u));
        const zint ev4 = zint_add(e.stack, zint_add(e.stack, ev4_a, ev4_b), zint_mul_u64(e.stack, res[8], 65536u));
        const zint O4 = zint_divexact_u64(e.stack, zint_sub(e.stack, Pex, ev4), 4u);

        const zint a1 = zint_divexact_u64(e.stack, zint_sub(e.stack, O2, O1), 3u);
        const zint a2 = zint_divexact_u64(e.stack, zint_sub(e.stack, O3, O2), 5u);
        const zint a3 = zint_divexact_u64(e.stack, zint_sub(e.stack, O4, O3), 7u);
        const zint b1 = zint_divexact_u64(e.stack, zint_sub(e.stack, a2, a1), 8u);
        const zint b2 = zint_divexact_u64(e.stack, zint_sub(e.stack, a3, a2), 12u);
        res[7] = zint_divexact_u64(e.stack, zint_sub(e.stack, b2, b1), 15u);
        res[5] = zint_sub(e.stack, b1, zint_mul_u64(e.stack, res[7], 14u));
        res[3] = zint_sub(e.stack, zint_sub(e.stack, a1, zint_mul_u64(e.stack, res[5], 5u)),
                          zint_mul_u64(e.stack, res[7], 21u));
        res[1] = zint_sub(e.stack, zint_sub(e.stack, zint_sub(e.stack, O1, res[3]), res[5]), res[7]);
    }

    for (uint32_t k = 0; k < 2u * deg - 1u; ++k) {
        W[k] = zint_alloc_copy(w_dst, res[k].w, res[k].n, res[k].neg);
    }
    return ok_status();
}

// Multiply polynomials A * B modulo monic `fhat[0..deg]` (and optionally modulo `bctx->M`),
// storing `deg` coefficients into `dst` (strictly disjoint from `e.stack`).
// Uses Toom evaluation-interpolation + unreduced monic fhat reduction + ONLY `deg` final Barrett reductions!
status zpoly_mul_mod_fhat(const exec &e, frame &dst, const zpoly &A, const zpoly &B, const zint *fhat, uint32_t deg,
                          const barrett_ctx *bctx, zpoly &out, const plan::tuning &tu) noexcept {
    SBN4_REQUIRE(&dst != &e.stack, "zpoly_mul_mod_fhat: dst and e.stack must be disjoint");
    frame_scope sc(e.stack);

    size_t max_a = 1, max_b = 1, max_fh = 1;
    for (uint32_t i = 0; i < deg; ++i) {
        if (A.c[i].n > max_a) max_a = A.c[i].n;
        if (B.c[i].n > max_b) max_b = B.c[i].n;
        if (fhat[i].n > max_fh) max_fh = fhat[i].n;
    }
    const uint32_t nW = 2u * deg - 1u;
    const size_t w_limbs = max_a + max_b + size_t(deg) * (max_fh + 2u) + 32u;
    core::limb *w_buf = e.stack.take<core::limb>(size_t(nW) * w_limbs);

    zint W[2 * kMaxDegree]{};
    {
        frame_scope rsc(e.stack);
        const size_t raw_bytes = size_t(nW) * (max_a + max_b + 8u) * sizeof(core::limb) + 4096u;
        frame raw_f = e.stack.sub(raw_bytes);
        zint raw_W[2 * kMaxDegree]{};
        const status st = zpoly_mul_raw_toom(e, raw_f, A, B, deg, raw_W, tu);
        if (!st.ok()) return st;
        for (uint32_t k = 0; k < nW; ++k) {
            core::limb *slot = w_buf + size_t(k) * w_limbs;
            SBN4_INVARIANT(raw_W[k].n <= w_limbs, "zpoly_mul_mod_fhat: raw product fits w_limbs");
            if (raw_W[k].n) std::memcpy(slot, raw_W[k].w, raw_W[k].n * sizeof(core::limb));
            W[k] = {slot, raw_W[k].n, raw_W[k].neg};
        }
    }

    // Reduce W[k] for k = 2*deg - 2 down to deg using monic fhat WITHOUT inner modular divisions!
    // Each step updates fixed-capacity slots in `w_buf` so stack usage stays O(1) across the loop.
    for (uint32_t k = nW; k-- > deg;) {
        if (W[k].is_zero()) continue;
        const zint wk = W[k];
        const uint32_t sh = k - deg;
        for (uint32_t j = 0; j < deg; ++j) {
            if (fhat[j].is_zero()) continue;
            frame_scope tsc(e.stack);
            zint term{};
            if (fhat[j].n == 1u) {
                term = zint_mul_u64(e.stack, wk, fhat[j].w[0]);
                if (fhat[j].neg && term.n) term.neg = !term.neg;
            } else {
                const status st = zint_mul(e, e.stack, wk, fhat[j], term, tu);
                if (!st.ok()) return st;
            }
            const zint diff = zint_sub(e.stack, W[sh + j], term);
            core::limb *slot = w_buf + size_t(sh + j) * w_limbs;
            SBN4_INVARIANT(diff.n <= w_limbs, "zpoly_mul_mod_fhat: fhat-reduced coeff fits w_limbs");
            if (diff.n) std::memcpy(slot, diff.w, diff.n * sizeof(core::limb));
            W[sh + j] = {slot, diff.n, diff.neg};
        }
        W[k] = {};
    }

    // Copy final reduced coefficients into caller's `dst` frame (at most `deg` Barrett reductions!)
    for (uint32_t i = 0; i < deg; ++i) {
        if (bctx && bctx->m > 0) {
            const status st = zint_mod_barrett(e, dst, W[i], *bctx, out.c[i], tu);
            if (!st.ok()) return st;
        } else {
            out.c[i] = zint_alloc_copy(dst, W[i].w, W[i].n, W[i].neg);
        }
    }
    return ok_status();
}

// Balanced binary product tree of rational norms |G(a, b)| (or p for free rels) into `dst` (disjoint from `we.stack`).
// Uses recursive `exec_fork` across `we.team` for full multi-core utilization at every tree level!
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

    const frame::mark m_dst = dst.save();
    zint left{}, right{};
    if (we.team.t && we.team.width >= 2u && (hi - lo) >= 64u && dst.room() >= 131072u && we.stack.room() >= 131072u) {
        const unsigned split = we.team.width >> 1;
        const size_t mid = lo + ((hi - lo) * size_t(split)) / size_t(we.team.width);
        const size_t d_avail = dst.room();
        const size_t d0 = ((d_avail * size_t(split)) / size_t(we.team.width)) & ~size_t(63u);
        const size_t d1 = (d_avail - d0) & ~size_t(63u);
        const size_t w_avail = we.stack.room();
        const size_t w0 = ((w_avail * size_t(split)) / size_t(we.team.width)) & ~size_t(63u);
        const size_t w1 = (w_avail - w0) & ~size_t(63u);

        struct rat_fork_ctx {
            const gnfs_poly *P;
            const gnfs_rel_rec *rels;
            const uint32_t *idx;
            const plan::tuning *tu;
            size_t lo[2], hi[2];
            frame dst_part[2];
            zint res[2];
            status st[2];
        } fctx{&P, rels, idx, &tu, {lo, mid}, {mid, hi}, {dst.sub(d0), dst.sub(d1)}, {}, {ok_status(), ok_status()}};

        auto run_part = [](void *p, unsigned part, const exec &pe) noexcept {
            auto &c = *static_cast<rat_fork_ctx *>(p);
            c.st[part] = rat_product_tree(pe, c.dst_part[part], *c.P, c.rels, c.idx, c.lo[part], c.hi[part],
                                          c.res[part], *c.tu);
        };
        exec_fork(we, split, w0, w1, run_part, &fctx);
        if (!fctx.st[0].ok()) return fctx.st[0];
        if (!fctx.st[1].ok()) return fctx.st[1];
        left = fctx.res[0];
        right = fctx.res[1];
    } else {
        const size_t mid = lo + ((hi - lo) >> 1);
        status st = rat_product_tree(we, dst, P, rels, idx, lo, mid, left, tu);
        if (!st.ok()) return st;
        st = rat_product_tree(we, dst, P, rels, idx, mid, hi, right, tu);
        if (!st.ok()) return st;
    }

    frame_scope wsc(we.stack);
    zint prod{};
    const status st = zint_mul(we, we.stack, left, right, prod, tu);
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

    const frame::mark m_dst = dst.save();
    zpoly left{}, right{};
    if (we.team.t && we.team.width >= 2u && (hi - lo) >= 64u && dst.room() >= 262144u && we.stack.room() >= 262144u) {
        const unsigned split = we.team.width >> 1;
        const size_t mid = lo + ((hi - lo) * size_t(split)) / size_t(we.team.width);
        const size_t d_avail = dst.room();
        const size_t d0 = ((d_avail * size_t(split)) / size_t(we.team.width)) & ~size_t(63u);
        const size_t d1 = (d_avail - d0) & ~size_t(63u);
        const size_t w_avail = we.stack.room();
        const size_t w0 = ((w_avail * size_t(split)) / size_t(we.team.width)) & ~size_t(63u);
        const size_t w1 = (w_avail - w0) & ~size_t(63u);

        struct alg_fork_ctx {
            const gnfs_poly *P;
            const zint *fhat;
            const gnfs_rel_rec *rels;
            const uint32_t *idx;
            const plan::tuning *tu;
            size_t lo[2], hi[2];
            frame dst_part[2];
            zpoly res[2];
            status st[2];
        } fctx{&P, fhat, rels, idx, &tu, {lo, mid}, {mid, hi}, {dst.sub(d0), dst.sub(d1)}, {}, {ok_status(), ok_status()}};

        auto run_part = [](void *p, unsigned part, const exec &pe) noexcept {
            auto &c = *static_cast<alg_fork_ctx *>(p);
            c.st[part] = alg_product_tree(pe, c.dst_part[part], *c.P, c.fhat, c.rels, c.idx, c.lo[part], c.hi[part],
                                          c.res[part], *c.tu);
        };
        exec_fork(we, split, w0, w1, run_part, &fctx);
        if (!fctx.st[0].ok()) return fctx.st[0];
        if (!fctx.st[1].ok()) return fctx.st[1];
        left = fctx.res[0];
        right = fctx.res[1];
    } else {
        const size_t mid = lo + ((hi - lo) >> 1);
        status st = alg_product_tree(we, dst, P, fhat, rels, idx, lo, mid, left, tu);
        if (!st.ok()) return st;
        st = alg_product_tree(we, dst, P, fhat, rels, idx, mid, hi, right, tu);
        if (!st.ok()) return st;
    }

    frame_scope wsc(we.stack);
    size_t ml = 1, mr = 1;
    for (uint32_t i = 0; i < P.deg; ++i) {
        if (left.c[i].n > ml) ml = left.c[i].n;
        if (right.c[i].n > mr) mr = right.c[i].n;
    }
    const size_t tmp_bytes = (ml + mr + 64u) * sizeof(core::limb) * size_t(P.deg) * 2u + 4096u;
    frame tmp_out = we.stack.sub(tmp_bytes);
    zpoly prod{};
    const status st = zpoly_mul_mod_fhat(we, tmp_out, left, right, fhat, P.deg, nullptr, prod, tu);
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
    // Empirically calibrated from exact binary-searched hard-minimum sqrt frames (c60..rsa110, deg=4..5):
    //   - beta_bits/rel scales gently as <= 12 + 3*nm (16.8 on c60/4L, 20.8 on rsa100/6L, 23.1 on rsa110/6L, 26.6 on c135/7L)
    //   - hard peak frame is ~8.0..9.7 B/(beta_bit*deg) across 45% out_f (A, M_tower, A_mod, beta) + 55% work_f (Toom/NTT48)
    //   - quoting 16 B/(beta_bit*deg) on top of the conservative bit model guarantees >= 2.1x..3.8x headroom at all scales.
    const size_t r = max_dep_rels > 64u ? max_dep_rels : 64u;
    const size_t est_beta_bits = 12u + 3u * (nm > 2u ? nm : 2u);
    const size_t beta_limbs = (r * est_beta_bits + 63u) / 64u + 64u;
    const size_t base = beta_limbs * sizeof(core::limb) * size_t(deg) * 128u;
    return base + r * sizeof(uint32_t) + nm * 64u + (8u << 20);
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
        const status st = zpoly_mul_mod_fhat(we, out_f, fhat_prime, fhat_prime, fhat_z, deg, nullptr, fhat_prime_sq, tu);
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
        const frame::mark m_alg = out_f.save();
        zpoly raw_alg{};
        st = alg_product_tree(we, out_f, P, fhat_z, rels, dep_idx, 0, n_dep, raw_alg, tu);
        if (!st.ok()) return st;

        zpoly A{};
        {
            frame_scope wsc(work_f);
            size_t max_r = 1;
            for (uint32_t i = 0; i < deg; ++i)
                if (raw_alg.c[i].n > max_r) max_r = raw_alg.c[i].n;
            const size_t a_tmp_bytes = (max_r + 128u) * sizeof(core::limb) * size_t(deg) * 2u + 4096u;
            frame a_tmp = work_f.sub(a_tmp_bytes);
            zpoly A_tmp{};
            st = zpoly_mul_mod_fhat(we, a_tmp, raw_alg, fhat_prime_sq, fhat_z, deg, nullptr, A_tmp, tu);
            if (!st.ok()) return st;
            out_f.rewind(m_alg);
            for (uint32_t i = 0; i < deg; ++i) A.c[i] = zint_alloc_copy(out_f, A_tmp.c[i].w, A_tmp.c[i].n, A_tmp.c[i].neg);
        }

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
        // Step 4: Truncated-precision p-adic Newton lift + Karp-Markstein direct square root
        //   - Truncated exponent chain E[0]=1 .. E[L]=ceil(target_bits / log2(p)) avoids 1.0..2.0x precision overshoot!
        //   - Top-down remainder tower A_mod[L] -> A_mod[0] computes A mod M[k] in O(1) total reductions (not L!).
        //   - Half-precision Newton steps k = 0..L-2 lift y_k -> y_{k+1} using exact Barrett div & half-size D_hi.
        //   - Karp-Markstein final step L-1 -> L computes beta directly with ZERO full-size M[L] poly multiplies!
        // --------------------------------------------------------------------
        constexpr uint32_t kMaxLift = 32u;
        const size_t target_bits = beta_bits + 4u;
        const double p_bits = std::log2(double(p_inert)) - 1e-9;
        size_t E_target = size_t(std::ceil(double(target_bits) / p_bits)) + 1u;
        if (E_target < 1u) E_target = 1u;

        // Build backwards chain E[k-1] = ceil(E[k] / 2) so 2*E[k-1] - E[k] in {0, 1}
        size_t rev_E[kMaxLift]{};
        uint32_t L = 0;
        rev_E[0] = E_target;
        while (rev_E[L] > 1u && L + 1u < kMaxLift) {
            rev_E[L + 1u] = (rev_E[L] + 1u) >> 1;
            ++L;
        }
        size_t E_chain[kMaxLift]{};
        for (uint32_t k = 0; k <= L; ++k) E_chain[k] = rev_E[L - k];
        if (stats) stats->lift_steps = L;

        // Build modulus tower M[0..L] and Barrett reciprocals Bctx[0..L] in `out_f`
        zint M_tower[kMaxLift]{};
        barrett_ctx Bctx[kMaxLift]{};
        core::limb p_w = p_inert;
        M_tower[0] = zint_alloc_copy(out_f, &p_w, 1, false);
        st = barrett_init(we, out_f, M_tower[0].w, M_tower[0].n, Bctx[0], tu);
        if (!st.ok()) return st;
        for (uint32_t k = 0; k < L; ++k) {
            const bool odd_step = (E_chain[k + 1u] != 2u * E_chain[k]);
            if (!odd_step) {
                st = zint_sqr(we, out_f, M_tower[k], M_tower[k + 1u], tu);
                if (!st.ok()) return st;
            } else {
                frame_scope wsc(work_f);
                zint sq{};
                st = zint_sqr(we, work_f, M_tower[k], sq, tu);
                if (!st.ok()) return st;
                M_tower[k + 1u] = zint_divexact_u64(out_f, sq, p_inert);
            }
            st = barrett_init(we, out_f, M_tower[k + 1u].w, M_tower[k + 1u].n, Bctx[k + 1u], tu);
            if (!st.ok()) return st;
        }

        // Top-down remainder tower A_mod[L] -> A_mod[0] in `out_f`
        zpoly A_mod[kMaxLift]{};
        for (uint32_t i = 0; i < deg; ++i) {
            st = zint_mod_barrett(we, out_f, A.c[i], Bctx[L], A_mod[L].c[i], tu);
            if (!st.ok()) return st;
        }
        for (uint32_t k = L; k-- > 0;) {
            for (uint32_t i = 0; i < deg; ++i) {
                st = zint_mod_barrett(we, out_f, A_mod[k + 1u].c[i], Bctx[k], A_mod[k].c[i], tu);
                if (!st.ok()) return st;
            }
        }

        const frame::mark m_y_base = out_f.save();
        zpoly y_cur{};
        for (uint32_t i = 0; i < deg; ++i) {
            const uint64_t v = F.M.from(y0_fpd.a[i]);
            if (v) y_cur.c[i] = zint_alloc_copy(out_f, &v, 1, false);
        }

        // Half-precision Newton steps k = 0 .. L - 2 (lifting y_cur from mod M[k] to mod M[k+1])
        core::limb one_w = 1;
        const zint one_z{&one_w, 1, false};
        for (uint32_t k = 0; k + 1u < L; ++k) {
            frame_scope wsc(work_f);
            const zint &M_lo = M_tower[k];
            const zint &M_hi = M_tower[k + 1u];
            const bool odd_step = (E_chain[k + 1u] != 2u * E_chain[k]);

            const size_t step_out_need = (8u * size_t(deg) + 8u) * (M_hi.n + 4u) * sizeof(core::limb) + 16384u;
            const size_t step_out_cap = (work_f.room() * 2u / 5u) & ~size_t(63u);
            const size_t step_out_bytes = step_out_need < step_out_cap ? step_out_need : step_out_cap;
            frame step_out = work_f.sub(step_out_bytes);

            zpoly Y2{};
            st = zpoly_mul_mod_fhat(we, step_out, y_cur, y_cur, fhat_z, deg, &Bctx[k + 1u], Y2, tu);
            if (!st.ok()) return st;

            zpoly T{};
            st = zpoly_mul_mod_fhat(we, step_out, A_mod[k + 1u], Y2, fhat_z, deg, &Bctx[k + 1u], T, tu);
            if (!st.ok()) return st;

            // E = (1 - T) mod M_hi (exact multiple of M_lo), then E_hi = E / M_lo in [0, M_gap)
            zpoly E_hi{};
            for (uint32_t i = 0; i < deg; ++i) {
                zint ei{};
                if (i == 0u) {
                    if (T.c[0].n == 1u && T.c[0].w[0] == 1u) {
                        ei = {};
                    } else if (T.c[0].is_zero()) {
                        ei = one_z;
                    } else {
                        const zint mp1 = zint_add(step_out, M_hi, one_z);
                        ei = zint_sub(step_out, mp1, T.c[0]);
                    }
                } else if (!T.c[i].is_zero()) {
                    ei = zint_sub(step_out, M_hi, T.c[i]);
                }
                if (!ei.is_zero()) {
                    st = zint_divexact_barrett(we, step_out, ei, Bctx[k], E_hi.c[i], tu);
                    if (!st.ok()) return st;
                }
            }

            // Half-precision D_hi = y_cur * E_hi mod (fhat, M_lo)
            zpoly D_hi{};
            st = zpoly_mul_mod_fhat(we, step_out, y_cur, E_hi, fhat_z, deg, &Bctx[k], D_hi, tu);
            if (!st.ok()) return st;

            zint M_gap = M_lo;
            if (odd_step) M_gap = zint_divexact_u64(step_out, M_lo, p_inert);

            zpoly y_tmp{};
            for (uint32_t i = 0; i < deg; ++i) {
                zint h = zint_halve_mod_odd(step_out, D_hi.c[i], M_lo.w, M_lo.n);
                if (odd_step && !h.is_zero()) {
                    zint hr{};
                    st = zint_mod_pos(we, step_out, h, M_gap.w, M_gap.n, hr, tu);
                    if (!st.ok()) return st;
                    h = hr;
                }
                if (h.is_zero()) {
                    y_tmp.c[i] = y_cur.c[i];
                } else {
                    zint mh{};
                    st = zint_mul(we, step_out, M_lo, h, mh, tu);
                    if (!st.ok()) return st;
                    y_tmp.c[i] = zint_add(step_out, y_cur.c[i], mh);
                }
            }

            // Overwrite y_cur compactly at m_y_base in out_f
            out_f.rewind(m_y_base);
            for (uint32_t i = 0; i < deg; ++i) {
                y_cur.c[i] = zint_alloc_copy(out_f, y_tmp.c[i].w, y_tmp.c[i].n, false);
            }
        }

        // Final step: Karp-Markstein direct square root beta mod (fhat, M[L])
        const zint &M_cur = M_tower[L];
        zpoly beta{};
        if (L == 0u) {
            st = zpoly_mul_mod_fhat(we, out_f, A_mod[0], y_cur, fhat_z, deg, &Bctx[0], beta, tu);
            if (!st.ok()) return st;
        } else {
            frame_scope wsc(work_f);
            const zint &M_lo = M_tower[L - 1u];
            const zint &M_hi = M_tower[L];
            const bool odd_step = (E_chain[L] != 2u * E_chain[L - 1u]);

            const size_t step_out_need = (7u * size_t(deg) + 8u) * (M_hi.n + 4u) * sizeof(core::limb) + 16384u;
            const size_t step_out_cap = (work_f.room() * 2u / 5u) & ~size_t(63u);
            const size_t step_out_bytes = step_out_need < step_out_cap ? step_out_need : step_out_cap;
            frame step_out = work_f.sub(step_out_bytes);

            // 1. Half-size beta0 = A_mod[L-1] * y_{L-1} mod (fhat, M_lo)
            zpoly beta0{};
            st = zpoly_mul_mod_fhat(we, step_out, A_mod[L - 1u], y_cur, fhat_z, deg, &Bctx[L - 1u], beta0, tu);
            if (!st.ok()) return st;

            // 2. Half-size-input squaring B0_sq = beta0^2 mod (fhat, M_hi)
            zpoly B0_sq{};
            st = zpoly_mul_mod_fhat(we, step_out, beta0, beta0, fhat_z, deg, &Bctx[L], B0_sq, tu);
            if (!st.ok()) return st;

            // 3. R = (A_mod[L] - B0_sq) mod M_hi (exact multiple of M_lo), R_hi = R / M_lo in [0, M_gap)
            zpoly R_hi{};
            for (uint32_t i = 0; i < deg; ++i) {
                zint ri{};
                const int cmp = zint_cmp_abs(A_mod[L].c[i], B0_sq.c[i]);
                if (cmp > 0) {
                    ri = zint_sub(step_out, A_mod[L].c[i], B0_sq.c[i]);
                } else if (cmp < 0) {
                    const zint dpos = zint_sub(step_out, B0_sq.c[i], A_mod[L].c[i]);
                    ri = zint_sub(step_out, M_hi, dpos);
                }
                if (!ri.is_zero()) {
                    st = zint_divexact_barrett(we, step_out, ri, Bctx[L - 1u], R_hi.c[i], tu);
                    if (!st.ok()) return st;
                }
            }

            // 4. Half-size C = y_{L-1} * R_hi mod (fhat, M_lo), H = C / 2 mod M_gap
            zpoly C{};
            st = zpoly_mul_mod_fhat(we, step_out, y_cur, R_hi, fhat_z, deg, &Bctx[L - 1u], C, tu);
            if (!st.ok()) return st;

            zint M_gap = M_lo;
            if (odd_step) M_gap = zint_divexact_u64(step_out, M_lo, p_inert);

            // 5. beta = beta0 + M_lo * H in [0, M_hi) — copy directly into out_f (reclaiming y_cur!)
            out_f.rewind(m_y_base);
            for (uint32_t i = 0; i < deg; ++i) {
                zint h = zint_halve_mod_odd(step_out, C.c[i], M_lo.w, M_lo.n);
                if (odd_step && !h.is_zero()) {
                    zint hr{};
                    st = zint_mod_pos(we, step_out, h, M_gap.w, M_gap.n, hr, tu);
                    if (!st.ok()) return st;
                    h = hr;
                }
                if (h.is_zero()) {
                    beta.c[i] = zint_alloc_copy(out_f, beta0.c[i].w, beta0.c[i].n, false);
                } else {
                    zint mh{};
                    st = zint_mul(we, step_out, M_lo, h, mh, tu);
                    if (!st.ok()) return st;
                    beta.c[i] = zint_add(out_f, beta0.c[i], mh);
                }
            }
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
