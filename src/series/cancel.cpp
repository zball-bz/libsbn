// SPDX-License-Identifier: LGPL-3.0-or-later
// Common factors cancelled in the lower tree (series/cancel.hpp).
#include "series/cancel.hpp"
#include "common/check.hpp"
#include "core/bdiv.hpp"
#include <algorithm>
#include <cstring>
#include <immintrin.h>
#include <numeric>

namespace sbn4::series {

namespace {

using i128 = __int128;
using u128 = unsigned __int128;

constexpr uint64_t align64(uint64_t n) noexcept { return (n + 63) & ~uint64_t(63); }

bool odd_prime(uint64_t n) noexcept {
    if (n < 3 || !(n & 1)) return false;
    for (uint64_t d = 3; d * d <= n; d += 2)
        if (n % d == 0) return false;
    return true;
}
// x^-1 mod m (m >= 2, gcd(x, m) = 1)
uint64_t inverse_mod(uint64_t x, uint64_t m) noexcept {
    int64_t a = int64_t(x % m), b = int64_t(m), u = 1, v = 0;
    while (b) {
        const int64_t q = a / b;
        a -= q * b, std::swap(a, b);
        u -= q * v, std::swap(u, v);
    }
    return uint64_t((u % int64_t(m) + int64_t(m)) % int64_t(m));
}
// The progressions in order, lane by lane: each form's prime powers p^t up to the cap and its largest value, a side's
// powers taken while the lane's exponent a term (the constant's included) stays within the budget (the rows' bytes, the
// vectors' uint16 over a node's rows): fn(form, m, power, side). Past the budget the higher powers are left out (an
// under-count).
template <class Fn> void each_progression(const cancel_plan &p, Fn fn) noexcept {
    const uint32_t budget = std::min<uint32_t>(255, 65535 / std::max<uint32_t>(p.rows, 1));
    for (uint32_t l = 0; l < p.primes; ++l) {
        uint32_t used[2] = {p.qconst[l], p.rconst[l]};
        for (uint32_t f = 0; f < p.nforms; ++f) {
            if (!(p.alpha[f] % p.prime[l])) continue;   // p | alpha: p divides no value (the form is primitive)
            for (uint64_t m = p.prime[l]; m <= cancel_power_cap && m <= p.largest[f]; m *= p.prime[l])
                for (unsigned side = 0; side < 2; ++side) {
                    const uint32_t power = side ? p.pr[f] : p.pq[f];
                    if (!power || used[side] + power > budget) continue;
                    used[side] += power;
                    fn(f, l, m, power, side);
                }
        }
    }
}

}  // namespace

struct cancel_feed {
    const cancel_plan *p;
    const cancel_prog *prog;
    uint64_t pos;
    uint32_t *next;   // per progression: its next hit's offset from pos
};

bool cancel_query(const series_facts &F, uint64_t k0, uint64_t k1, uint32_t span, cancel_plan &p) noexcept {
    std::memset(&p, 0, sizeof p);
    const series_term &t = F.term;
    if (!series_cancels(F) || k0 < F.factored || k1 < k0 + cancel_min_terms || span < 2) return false;
    // the cancelling primes' bound: max |a c d + b c - a e| over Q's factors a k + b, R's c j + e, 1 <= d < 2 span
    // (linear in d: its ends); a pair where it vanishes for some d leaves every prime open
    i128 B = 2;
    bool open = false;
    const i128 dmax = 2 * i128(span) - 1;
    for (unsigned i = 0; i < t.Q.nf; ++i)
        for (unsigned j = 0; j < t.R.nf; ++j) {
            const i128 a = t.Q.f[i].alpha, b = t.Q.f[i].beta, c = t.R.f[j].alpha, e = t.R.f[j].beta;
            const i128 s = a * c, r = b * c - a * e, x1 = s + r, x2 = s * dmax + r;
            if (((x1 <= 0 && x2 >= 0) || (x1 >= 0 && x2 <= 0)) && r % s == 0 && -r / s >= 1 && -r / s <= dmax) open = true;
            B = std::max({B, x1 < 0 ? -x1 : x1, x2 < 0 ? -x2 : x2});
        }
    p.bound = open ? UINT64_MAX : uint64_t(std::min<i128>(B, i128(UINT64_MAX)));
    // the lanes: the constants' odd primes, then the odd primes in order up to the bound
    auto add = [&](uint64_t q) {
        if (q > UINT32_MAX) return;
        for (uint32_t i = 0; i < p.primes; ++i)
            if (p.prime[i] == q) return;
        if (p.primes < cancel_lanes) p.prime[p.primes++] = uint32_t(q);
    };
    for (unsigned i = 0; i < t.Q.nc; ++i)
        if (t.Q.c[i].p != 2) add(t.Q.c[i].p);
    for (unsigned i = 0; i < t.R.nc; ++i)
        if (t.R.c[i].p != 2) add(t.R.c[i].p);
    for (uint64_t q = 3; p.primes < cancel_lanes && q <= p.bound; q += 2)
        if (odd_prime(q)) add(q);
    if (!p.primes) return false;
    p.lanes = (p.primes + 31) & ~31u;
    for (uint32_t i = p.primes; i < p.lanes; ++i) p.prime[i] = 1;
    auto lane_of = [&](uint64_t q) -> int {
        for (uint32_t i = 0; i < p.primes; ++i)
            if (p.prime[i] == q) return int(i);
        return -1;
    };
    for (unsigned i = 0; i < t.Q.nc; ++i)
        if (const int l = t.Q.c[i].p == 2 ? -1 : lane_of(t.Q.c[i].p); l >= 0) p.qconst[l] = uint16_t(p.qconst[l] + t.Q.c[i].e);
    for (unsigned i = 0; i < t.R.nc; ++i)
        if (const int l = t.R.c[i].p == 2 ? -1 : lane_of(t.R.c[i].p); l >= 0) p.rconst[l] = uint16_t(p.rconst[l] + t.R.c[i].e);
    // the forms: Q's and R's distinct linear factors, primitive ones (a common factor of alpha and beta would be the
    // constant's: such a form is left out, an under-count)
    auto form = [&](const linear_factor &f, bool q) {
        const uint64_t b = f.beta < 0 ? uint64_t(-(f.beta + 1)) + 1 : uint64_t(f.beta);
        if (std::gcd(f.alpha, b) != 1) return;
        uint32_t i = 0;
        while (i < p.nforms && !(p.alpha[i] == f.alpha && p.beta[i] == f.beta)) ++i;
        if (i == p.nforms) {
            p.alpha[i] = f.alpha, p.beta[i] = f.beta, ++p.nforms;
            const u128 v = u128(f.alpha) * (k1 - 1) + (f.beta < 0 ? 0 : uint64_t(f.beta));
            p.largest[i] = v >> 64 ? UINT64_MAX : uint64_t(v);
        }
        const uint32_t e = (q ? p.pq[i] : p.pr[i]) + f.power;
        (q ? p.pq[i] : p.pr[i]) = uint8_t(std::min<uint32_t>(e, 255));
    };
    for (unsigned i = 0; i < t.Q.nf; ++i) form(t.Q.f[i], true);
    for (unsigned i = 0; i < t.R.nf; ++i) form(t.R.f[i], false);
    p.k0 = k0, p.k1 = k1, p.span = span, p.rows = 2 * span;
    const uint32_t budget = std::min<uint32_t>(255, 65535 / p.rows);
    for (uint32_t l = 0; l < p.primes; ++l)   // a constant past the budget: not tracked
        if (p.qconst[l] > budget || p.rconst[l] > budget) p.qconst[l] = p.rconst[l] = 0;
    each_progression(p, [&](uint32_t, uint32_t, uint64_t, uint32_t, unsigned) { ++p.progressions; });
    p.table_bytes = align64(uint64_t(p.progressions) * sizeof(cancel_prog) + 8);
    p.feed_bytes = align64(sizeof(cancel_feed)) + align64(4ull * p.progressions + 8);
    return true;
}

const cancel_prog *cancel_prepare(const cancel_plan &p, void *storage) noexcept {
    auto *out = static_cast<cancel_prog *>(storage);
    uint32_t n = 0;
    each_progression(p, [&](uint32_t f, uint32_t l, uint64_t m, uint32_t power, unsigned side) {
        const uint64_t bm = uint64_t(((p.beta[f] % int64_t(m)) + int64_t(m)) % int64_t(m));
        const uint64_t r = uint64_t((u128((m - bm) % m) * inverse_mod(p.alpha[f], m)) % m);
        out[n++] = {uint32_t(m), uint32_t(r), uint16_t(l), uint8_t(power), uint8_t(side)};
    });
    SBN4_INVARIANT(n == p.progressions, "cancel: the progressions' count");
    return out;
}

cancel_feed *cancel_open(const cancel_plan &p, const cancel_prog *prog, uint64_t from, void *storage) noexcept {
    SBN4_REQUIRE(p.k0 <= from && from <= p.k1, "cancel_open: a start within the plan's terms");
    auto *f = static_cast<cancel_feed *>(storage);
    f->p = &p, f->prog = prog, f->pos = from;
    f->next = reinterpret_cast<uint32_t *>(static_cast<uint8_t *>(storage) + align64(sizeof(cancel_feed)));
    for (uint32_t i = 0; i < p.progressions; ++i) {
        const uint64_t m = prog[i].m;
        f->next[i] = uint32_t((prog[i].root + m - from % m) % m);
    }
    return f;
}

void cancel_rows(cancel_feed *f, uint32_t n, uint8_t *eq, uint8_t *er) noexcept {
    const cancel_plan &p = *f->p;
    SBN4_REQUIRE(n <= p.rows && f->pos + n <= p.k1, "cancel_rows: a run within the plan's");
    const size_t L = p.lanes;
    std::memset(eq, 0, size_t(n) * L);
    std::memset(er, 0, size_t(n) * L);
    const cancel_prog *g = f->prog;
    uint32_t *next = f->next;
    for (uint32_t i = 0; i < p.progressions; ++i) {
        uint8_t *base = (g[i].side ? er : eq) + g[i].lane;
        const uint32_t m = g[i].m, power = g[i].power;
        uint32_t j = next[i];
        for (; j < n; j += m) base[size_t(j) * L] = uint8_t(base[size_t(j) * L] + power);
        next[i] = j - n;
    }
    f->pos += n;
}

void cancel_chain(const cancel_plan &p, const uint8_t *eq, const uint8_t *er, uint32_t n, uint32_t skip, uint16_t *u,
                  uint16_t *d, uint16_t *g) noexcept {
    const size_t L = p.lanes;
    for (size_t b = 0; b < L; b += 32) {
        const __m512i qc = _mm512_loadu_si512(p.qconst + b), rc = _mm512_loadu_si512(p.rconst + b);
        __m512i U = _mm512_setzero_si512(), D = U, G = U;
        for (uint32_t j = 0; j < n; ++j) {
            __m512i q = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(eq + j * L + b)));
            __m512i r = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(er + j * L + b)));
            if (j >= skip) q = _mm512_add_epi16(q, qc), r = _mm512_add_epi16(r, rc);
            const __m512i c = _mm512_min_epu16(U, q);   // the first term: U = 0, no cancellation
            U = _mm512_add_epi16(_mm512_sub_epi16(U, c), r);
            D = _mm512_sub_epi16(_mm512_add_epi16(D, q), c);
            G = _mm512_add_epi16(G, c);
        }
        _mm512_storeu_si512(u + b, U), _mm512_storeu_si512(d + b, D), _mm512_storeu_si512(g + b, G);
    }
}

bool cancel_merge(uint32_t lanes, const uint16_t *ul, const uint16_t *dl, const uint16_t *ur, const uint16_t *dr,
                  uint16_t *u, uint16_t *d, uint16_t *g) noexcept {
    __mmask32 any = 0;
    for (size_t b = 0; b < lanes; b += 32) {
        const __m512i UL = _mm512_loadu_si512(ul + b), DL = _mm512_loadu_si512(dl + b), UR = _mm512_loadu_si512(ur + b),
                      DR = _mm512_loadu_si512(dr + b);
        const __m512i c = _mm512_min_epu16(UL, DR);
        _mm512_storeu_si512(u + b, _mm512_add_epi16(_mm512_sub_epi16(UL, c), UR));
        _mm512_storeu_si512(d + b, _mm512_sub_epi16(_mm512_add_epi16(DL, DR), c));
        _mm512_storeu_si512(g + b, c);
        any |= _mm512_test_epi16_mask(c, c);
    }
    return any != 0;
}

uint64_t cancel_expand(core::limb *out, const cancel_plan &p, const uint16_t *g) noexcept {
    out[0] = 1;
    uint64_t n = 1;
    core::limb w = 1;
    auto flush = [&] {
        if (w == 1) return;
        const core::limb c = core::mul_1(out, out, n, w);
        if (c) out[n++] = c;
        w = 1;
    };
    for (size_t b = 0; b < p.lanes; b += 32) {
        const __m512i c = _mm512_loadu_si512(g + b);
        for (uint32_t m = _mm512_test_epi16_mask(c, c); m; m &= m - 1) {
            const size_t l = b + unsigned(__builtin_ctz(m));
            const core::limb q = p.prime[l];
            for (uint32_t e = g[l]; e; --e) {
                if (w > UINT64_MAX / q) flush();
                w *= q;
            }
        }
    }
    flush();
    return n;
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

}  // namespace sbn4::series
