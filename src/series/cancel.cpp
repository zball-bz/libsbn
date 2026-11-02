// SPDX-License-Identifier: LGPL-3.0-or-later
// Common factors cancelled in the lower tree (series/cancel.hpp).
#include "series/cancel.hpp"
#include "common/check.hpp"
#include "core/bdiv.hpp"
#include <algorithm>
#include <cstring>
#include <numeric>

namespace sbn4::series {

namespace {

constexpr uint64_t align64(uint64_t n) noexcept { return (n + 63) & ~uint64_t(63); }
using i128 = __int128;

// the odd primes up to n at most (pi(n) - 1 < 1.26 n / ln n for n >= 17; the small ones counted)
uint64_t odd_primes_upper(uint64_t n) noexcept {
    if (n < 17) return 6;
    double l = 0;
    for (uint64_t x = n; x > 1; x >>= 1) l += 1;
    return uint64_t(1.26 * double(n) / ((l - 1) * 0.6931471805599453)) + 1;
}

}  // namespace

struct cancel_feed {
    const cancel_plan *p;
    const cancel_tables *t;
    sieve::poly_cursor *cur[cancel_max_groups];
    sieve::poly_chunk ch[cancel_max_groups];
    bool have[cancel_max_groups];
};

bool cancel_query(const series_facts &F, uint64_t k0, uint64_t k1, uint32_t span, cancel_plan &p) noexcept {
    std::memset(&p, 0, sizeof p);
    const series_term &t = F.term;
    if (!series_cancels(F) || k0 < F.factored || k1 < k0 + cancel_min_terms || span < 2) return false;
    // the tracked primes' bound: max |a c d + b c - a e| over Q's factors a k + b, R's c j + e, 1 <= d < 2 span (linear
    // in d: its ends), none where it vanishes inside
    i128 B = 2;
    const i128 dmax = 2 * i128(span) - 1;
    for (unsigned i = 0; i < t.Q.nf; ++i)
        for (unsigned j = 0; j < t.R.nf; ++j) {
            const i128 a = t.Q.f[i].alpha, b = t.Q.f[i].beta, c = t.R.f[j].alpha, e = t.R.f[j].beta;
            const i128 s = a * c, r = b * c - a * e, x1 = s + r, x2 = s * dmax + r;
            if ((x1 <= 0 && x2 >= 0) || (x1 >= 0 && x2 <= 0)) {   // a zero for some real d in [1, dmax]: an integer one?
                if (r % s == 0 && -r / s >= 1 && -r / s <= dmax) return false;
            }
            B = std::max({B, x1 < 0 ? -x1 : x1, x2 < 0 ? -x2 : x2});
        }
    if (B > i128(cancel_max_bound)) return false;
    p.bound = uint64_t(B);
    uint64_t sieve_bound = p.bound;
    p.q_nf = t.Q.nf, p.r_nf = t.R.nf;
    for (unsigned i = 0; i < t.Q.nf; ++i) p.q_power[i] = t.Q.f[i].power;
    for (unsigned i = 0; i < t.R.nf; ++i) p.r_power[i] = t.R.f[i].power;
    uint32_t extra = 0;   // the constants' primes above the bound
    for (unsigned i = 0; i < t.Q.nc; ++i)
        if (t.Q.c[i].p != 2) p.q_c[p.q_nc++] = t.Q.c[i];
    for (unsigned i = 0; i < t.R.nc; ++i)
        if (t.R.c[i].p != 2) p.r_c[p.r_nc++] = t.R.c[i];
    for (unsigned i = 0; i < p.q_nc; ++i) extra += p.q_c[i].p > p.bound, sieve_bound = std::max(sieve_bound, p.q_c[i].p);
    for (unsigned i = 0; i < p.r_nc; ++i) extra += p.r_c[i].p > p.bound, sieve_bound = std::max(sieve_bound, p.r_c[i].p);
    if (sieve_bound > cancel_max_bound) return false;
    p.sieve_bound = sieve_bound;
    // the distinct forms, each primitive (a common factor of alpha and beta would be the constant's)
    sieve::poly_form forms[2 * max_factors];
    unsigned nforms = 0;
    auto form_of = [&](const linear_factor &f) -> int {
        const uint64_t b = f.beta < 0 ? uint64_t(-(f.beta + 1)) + 1 : uint64_t(f.beta);
        if (std::gcd(f.alpha, b) != 1) return -1;
        for (unsigned i = 0; i < nforms; ++i)
            if (forms[i].c[1] == int64_t(f.alpha) && forms[i].c[0] == f.beta) return int(i);
        forms[nforms] = sieve::linear_form(int64_t(f.alpha), f.beta);
        return int(nforms++);
    };
    int qi[max_factors], ri[max_factors];
    for (unsigned i = 0; i < t.Q.nf; ++i)
        if ((qi[i] = form_of(t.Q.f[i])) < 0) return false;
    for (unsigned i = 0; i < t.R.nf; ++i)
        if ((ri[i] = form_of(t.R.f[i])) < 0) return false;
    p.groups = (nforms + sieve::poly_max_forms - 1) / sieve::poly_max_forms;
    SBN4_INVARIANT(p.groups <= cancel_max_groups, "cancel: the forms' groups");
    for (unsigned i = 0; i < t.Q.nf; ++i)
        p.q_group[i] = uint8_t(unsigned(qi[i]) / sieve::poly_max_forms), p.q_form[i] = uint8_t(unsigned(qi[i]) % sieve::poly_max_forms);
    for (unsigned i = 0; i < t.R.nf; ++i)
        p.r_group[i] = uint8_t(unsigned(ri[i]) / sieve::poly_max_forms), p.r_form[i] = uint8_t(unsigned(ri[i]) % sieve::poly_max_forms);
    for (unsigned i = 0; i < t.Q.nf; ++i) p.form_q[p.q_group[i]][p.q_form[i]] += t.Q.f[i].power;
    for (unsigned i = 0; i < t.R.nf; ++i) p.form_r[p.r_group[i]][p.r_form[i]] += t.R.f[i].power;
    p.k0 = k0, p.k1 = k1, p.span = span;
    uint64_t roots = 0;
    for (unsigned g = 0; g < p.groups; ++g) {
        const unsigned first = g * sieve::poly_max_forms, count = std::min(nforms - first, sieve::poly_max_forms);
        const sieve::poly_sieve_spec spec{forms + first, count, k0, k1, sieve_bound};
        if (!sieve::poly_sieve_query(spec, sieve::poly_sieve_limits{}, p.sp[g]).ok()) return false;
        roots += align64(p.sp[g].table_bytes);
        p.prepare_bytes = std::max(p.prepare_bytes, p.sp[g].prepare_bytes);
        p.feed_bytes += align64(p.sp[g].cursor_bytes);
    }
    uint32_t ql = p.q_nc, rl = p.r_nc;
    for (unsigned i = 0; i < t.Q.nf; ++i) ql += p.sp[p.q_group[i]].cap + 1;
    for (unsigned i = 0; i < t.R.nf; ++i) rl += p.sp[p.r_group[i]].cap + 1;
    p.list = std::max(ql, rl);
    if (p.list > cancel_max_list) return false;
    p.primes = (uint32_t(odd_primes_upper(p.bound)) + extra + 31) & ~31u;   // whole vectors of 32 lanes
    if (p.primes >= 0xffff || p.primes / 32 > cancel_max_blocks) return false;
    const uint64_t odd = sieve_bound / 2 + 1;   // the index by (p - 3) / 2 for odd p <= sieve_bound
    p.table_bytes = roots + align64(4ull * p.primes) + align64(2 * odd);
    p.prepare_bytes = std::max(p.prepare_bytes, align64(p.bound / 2 + 2) + 64);   // the odd numbers' sieve
    p.feed_bytes += align64(sizeof(cancel_feed));
    return true;
}

cancel_tables cancel_prepare(const cancel_plan &p, const exec &e, void *storage) noexcept {
    cancel_tables r{};
    auto *at = static_cast<uint8_t *>(storage);
    for (unsigned g = 0; g < p.groups; ++g) {
        r.r[g] = sieve::poly_sieve_prepare(p.sp[g], exec{e.stack}, at);
        at += align64(p.sp[g].table_bytes);
    }
    auto *prime = reinterpret_cast<uint32_t *>(at);
    at += align64(4ull * p.primes);
    auto *index = reinterpret_cast<uint16_t *>(at);
    std::memset(index, 0xff, 2 * (p.sieve_bound / 2 + 1));
    // the odd primes up to the bound: Eratosthenes on the odd numbers (composite[i]: 2 i + 3)
    frame_scope scope(e.stack);
    const uint64_t m = p.bound >= 3 ? (p.bound - 3) / 2 + 1 : 0;
    auto *composite = static_cast<uint8_t *>(e.stack.take(m + 1, 64));
    std::memset(composite, 0, m + 1);
    uint32_t n = 0;
    for (uint64_t i = 0; i < m; ++i) {
        if (composite[i]) continue;
        const uint64_t q = 2 * i + 3;
        SBN4_INVARIANT(n < p.primes, "cancel: the tracked primes' room");
        index[i] = uint16_t(n), prime[n++] = uint32_t(q);
        for (uint64_t j = (q * q - 3) / 2; j < m; j += q) composite[j] = 1;
    }
    auto constant = [&](uint64_t q) {
        if (q <= p.bound || index[(q - 3) / 2] != 0xffff) return;
        SBN4_INVARIANT(n < p.primes, "cancel: the tracked primes' room");
        index[(q - 3) / 2] = uint16_t(n), prime[n++] = uint32_t(q);
    };
    for (unsigned i = 0; i < p.q_nc; ++i) constant(p.q_c[i].p);
    for (unsigned i = 0; i < p.r_nc; ++i) constant(p.r_c[i].p);
    for (uint32_t i = n; i < p.primes; ++i) prime[i] = 1;   // unused slots: a factor of 1
    r.prime = prime, r.index = index;
    for (unsigned i = 0; i < p.q_nc; ++i) r.qc_idx[r.qc] = index[(p.q_c[i].p - 3) / 2], r.qc_exp[r.qc++] = uint16_t(p.q_c[i].e);
    for (unsigned i = 0; i < p.r_nc; ++i) r.rc_idx[r.rc] = index[(p.r_c[i].p - 3) / 2], r.rc_exp[r.rc++] = uint16_t(p.r_c[i].e);
    return r;
}

cancel_feed *cancel_open(const cancel_plan &p, const cancel_tables &t, uint64_t from, uint64_t to, void *storage) noexcept {
    SBN4_REQUIRE(p.k0 <= from && from < to && to <= p.k1, "cancel_open: terms within the plan's");
    auto *at = static_cast<uint8_t *>(storage);
    auto *f = reinterpret_cast<cancel_feed *>(at);
    at += align64(sizeof(cancel_feed));
    f->p = &p, f->t = &t;
    for (unsigned g = 0; g < p.groups; ++g) {
        f->cur[g] = sieve::poly_cursor_open(p.sp[g], t.r[g], from, to, at);
        f->have[g] = false;
        at += align64(p.sp[g].cursor_bytes);
    }
    return f;
}

namespace {

const sieve::poly_chunk &chunk_at(cancel_feed *f, unsigned g, uint64_t k) noexcept {
    sieve::poly_chunk &c = f->ch[g];
    while (!f->have[g] || k >= c.k + c.terms) {
        f->have[g] = sieve::poly_cursor_next(f->cur[g], c);
        SBN4_INVARIANT(f->have[g], "cancel: a feed read past its terms");
    }
    SBN4_INVARIANT(k >= c.k, "cancel: a feed read in increasing order");
    return c;
}

}  // namespace

void cancel_lists(cancel_feed *f, uint64_t k, uint16_t *qi, uint16_t *qe, unsigned *nq, uint16_t *ri, uint16_t *re,
                  unsigned *nr) noexcept {
    const cancel_plan &p = *f->p;
    const cancel_tables &t = *f->t;
    const uint16_t *index = t.index;
    const uint64_t lim = p.sieve_bound;
    unsigned a = t.qc, b = t.rc;
    for (unsigned i = 0; i < a; ++i) qi[i] = t.qc_idx[i], qe[i] = t.qc_exp[i];
    for (unsigned i = 0; i < b; ++i) ri[i] = t.rc_idx[i], re[i] = t.rc_exp[i];
    for (unsigned g = 0; g < p.groups; ++g) {
        const sieve::poly_chunk &c = chunk_at(f, g, k);
        const uint32_t j = uint32_t(k - c.k), forms = c.forms, rb = c.record_bytes, prime_at = (9 + c.cap + 3) & ~3u;
        const uint8_t *rec = c.records + uint64_t(j) * forms * rb;
        for (uint32_t form = 0; form < forms; ++form, rec += rb) {
            const uint32_t pq = p.form_q[g][form], pr = p.form_r[g][form];
            const unsigned m = rec[8];
            for (unsigned s = 0; s < m; ++s) {
                uint32_t pr32;
                std::memcpy(&pr32, rec + prime_at + 4 * s, 4);
                if (pr32 == 2) continue;
                const uint16_t x = index[(pr32 - 3) / 2];
                if (x == 0xffff) continue;
                const uint16_t e = rec[9 + s];
                if (pq) qi[a] = x, qe[a++] = uint16_t(e * pq);
                if (pr) ri[b] = x, re[b++] = uint16_t(e * pr);
            }
            uint64_t cof;
            std::memcpy(&cof, rec, 8);
            if (cof > 1 && cof <= lim) {   // a prime: every prime up to the sieve's bound was divided out
                const uint16_t x = index[(cof - 3) / 2];
                if (x != 0xffff) {
                    if (pq) qi[a] = x, qe[a++] = uint16_t(pq);
                    if (pr) ri[b] = x, re[b++] = uint16_t(pr);
                }
            }
        }
    }
    *nq = a, *nr = b;
}

uint64_t cancel_div(core::limb *u, uint64_t n, const core::limb *g, uint64_t m) noexcept {
    while (m && !g[m - 1]) --m;
    SBN4_REQUIRE(m >= 1 && m <= n && (g[0] & 1), "cancel_div: an odd divisor within the dividend");
    if (m == 1) return cancel_divexact(u, n, g[0]);
    const uint64_t h = n - m + 1;
    if (m <= core::bdiv_u52_bn) core::bdiv_q_u52(u, h, g, m);
    else core::bdiv_q_school(u, u, g, m, h, core::binvert_limb(g[0]));
    uint64_t r = h;
    while (r && !u[r - 1]) --r;
    for (uint64_t i = r; i < n; ++i) u[i] = 0;
    return r;
}

uint64_t cancel_expand(core::limb *g, const uint32_t *prime, const uint16_t *e, uint32_t n, const uint64_t *blocks) noexcept {
    g[0] = 1;
    uint64_t gn = 1;
    core::limb w = 1;
    auto flush = [&] {
        if (w == 1) return;
        const core::limb c = core::mul_1(g, g, gn, w);
        if (c) g[gn++] = c;
        w = 1;
    };
    for (uint32_t b0 = 0; b0 < n / 32; b0 += 64)
        for (uint64_t m = blocks[b0 / 64]; m; m &= m - 1) {
            const uint32_t b = b0 + unsigned(__builtin_ctzll(m));
            for (uint32_t i = 32 * b; i < 32 * b + 32; i += 4) {   // four exponents at a time: most are zero
                uint64_t q;
                std::memcpy(&q, e + i, 8);
                if (!q) continue;
                for (uint32_t j = i; j < i + 4; ++j)
                    for (uint32_t k = e[j]; k; --k) {
                        if (w > UINT64_MAX / prime[j]) flush();
                        w *= prime[j];
                    }
            }
        }
    flush();
    return gn;
}

}  // namespace sbn4::series
