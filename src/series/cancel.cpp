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
// powers taken while the lane's exponent a term (the constant's included) stays within a row's byte: fn(form, m,
// power, side). Past it the higher powers are left out (an under-count). (The vectors add with saturation: a clamped
// U or D is an under-count too, and min(U, D) stays a valid cancellation.)
template <class Fn> void each_progression(const cancel_plan &p, Fn fn) noexcept {
    const uint32_t budget = 255;
    for (uint32_t l = 0; l < p.lanes; ++l) {
        if (p.prime[l] < 3) continue;
        uint32_t used[2] = {l < p.w16 ? p.qconst[l] : 0u, l < p.w16 ? p.rconst[l] : 0u};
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

bool cancel_query(const series_facts &F, uint64_t k0, uint64_t k1, uint32_t span, unsigned vectors,
                  cancel_plan &p) noexcept {
    std::memset(&p, 0, sizeof p);
    const series_term &t = F.term;
    if (!series_cancels(F) || k0 < F.factored || k1 < k0 + cancel_min_terms || span < 2 || !vectors) return false;
    vectors = std::min(vectors, cancel_max_vectors);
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
    p.rows = 2 * span;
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
    // the candidates: the constants' odd primes, then the odd primes in order up to the bound
    uint32_t cand[cancel_lanes], nc = 0, nconst = 0;
    auto add = [&](uint64_t q) {
        if (q > UINT32_MAX) return;
        for (uint32_t i = 0; i < nc; ++i)
            if (cand[i] == q) return;
        if (nc < cancel_lanes) cand[nc++] = uint32_t(q);
    };
    for (unsigned i = 0; i < t.Q.nc; ++i)
        if (t.Q.c[i].p != 2) add(t.Q.c[i].p);
    for (unsigned i = 0; i < t.R.nc; ++i)
        if (t.R.c[i].p != 2) add(t.R.c[i].p);
    nconst = nc;
    const uint32_t most = 64 * vectors;   // all narrow
    for (uint64_t q = 3; nc < most && q <= p.bound; q += 2)
        if (odd_prime(q)) add(q);
    if (!nc) return false;
    // wide: the constants and the primes whose expected exponent sum over a node's rows reaches cancel_wide_sum (a
    // prefix: it falls with p); groups of 32 wide and 64 narrow lanes within cancel_max_vectors
    uint32_t sq = 0, sr = 0;
    for (uint32_t f = 0; f < p.nforms; ++f) sq += p.pq[f], sr += p.pr[f];
    uint32_t wide = nconst;
    while (wide < nc && uint64_t(p.rows) * std::max(sq, sr) >= uint64_t(cancel_wide_sum) * (cand[wide] - 1)) ++wide;
    const uint32_t n16 = std::min<uint32_t>(vectors, (wide + 31) / 32);
    const uint32_t in16 = std::min(nc, 32 * n16), rest = nc - in16;   // a wide group's lanes all used
    const uint32_t n8 = std::min<uint32_t>(vectors - n16, (rest + 63) / 64);
    p.w16 = 32 * n16, p.w8 = 64 * n8, p.lanes = p.w16 + p.w8, p.vec_bytes = 2 * p.w16 + p.w8;
    for (uint32_t i = 0; i < p.lanes; ++i) p.prime[i] = 1;
    for (uint32_t i = 0; i < in16; ++i) p.prime[i] = cand[i];
    for (uint32_t i = 0; i < std::min(rest, p.w8); ++i) p.prime[p.w16 + i] = cand[in16 + i];
    p.primes = in16 + std::min(rest, p.w8);
    auto lane_of = [&](uint64_t q) -> int {
        for (uint32_t i = 0; i < p.w16; ++i)
            if (p.prime[i] == q) return int(i);
        return -1;
    };
    for (unsigned i = 0; i < t.Q.nc; ++i)
        if (const int l = t.Q.c[i].p == 2 ? -1 : lane_of(t.Q.c[i].p); l >= 0) p.qconst[l] = uint16_t(p.qconst[l] + t.Q.c[i].e);
    for (unsigned i = 0; i < t.R.nc; ++i)
        if (const int l = t.R.c[i].p == 2 ? -1 : lane_of(t.R.c[i].p); l >= 0) p.rconst[l] = uint16_t(p.rconst[l] + t.R.c[i].e);
    for (uint32_t l = 0; l < p.lanes; ++l) {   // (unused lanes: prime 1, exponent 0, never expanded)
        uint64_t x = 1;
        uint8_t e = 0;
        if (p.prime[l] > 1)
            while (x <= UINT64_MAX / p.prime[l]) x *= p.prime[l], ++e;
        p.word_power[l] = x, p.word_exp[l] = e ? e : 1;
    }
    p.k0 = k0, p.k1 = k1, p.span = span;
    for (uint32_t l = 0; l < p.w16; ++l)   // a constant past a row's byte: not tracked
        if (p.qconst[l] > 255 || p.rconst[l] > 255) p.qconst[l] = p.rconst[l] = 0;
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

void cancel_chain(const cancel_plan &p, const uint8_t *eq, const uint8_t *er, uint32_t n, uint32_t skip, uint8_t *u,
                  uint8_t *d, uint8_t *g) noexcept {
    const size_t L = p.lanes;
    for (size_t b = 0; b < p.w16; b += 32) {   // the wide lanes: uint16
        const __m512i qc = _mm512_loadu_si512(p.qconst + b), rc = _mm512_loadu_si512(p.rconst + b);
        __m512i U = _mm512_setzero_si512(), D = U, G = U;
        for (uint32_t j = 0; j < n; ++j) {
            __m512i q = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(eq + j * L + b)));
            __m512i r = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(er + j * L + b)));
            if (j >= skip) q = _mm512_add_epi16(q, qc), r = _mm512_add_epi16(r, rc);   // (within 2 x 255)
            const __m512i c = _mm512_min_epu16(U, q);   // the first term: U = 0, no cancellation
            U = _mm512_adds_epu16(_mm512_sub_epi16(U, c), r);
            D = _mm512_sub_epi16(_mm512_adds_epu16(D, q), c);   // (D + q >= q >= c)
            G = _mm512_adds_epu16(G, c);
        }
        _mm512_store_si512(u + 2 * b, U), _mm512_store_si512(d + 2 * b, D), _mm512_store_si512(g + 2 * b, G);
    }
    const size_t o = 2 * size_t(p.w16);
    for (size_t b = 0; b < p.w8; b += 64) {   // the narrow lanes: uint8
        __m512i U = _mm512_setzero_si512(), D = U, G = U;
        for (uint32_t j = 0; j < n; ++j) {
            const __m512i q = _mm512_loadu_si512(eq + j * L + p.w16 + b), r = _mm512_loadu_si512(er + j * L + p.w16 + b);
            const __m512i c = _mm512_min_epu8(U, q);
            U = _mm512_adds_epu8(_mm512_sub_epi8(U, c), r);
            D = _mm512_sub_epi8(_mm512_adds_epu8(D, q), c);
            G = _mm512_adds_epu8(G, c);
        }
        _mm512_store_si512(u + o + b, U), _mm512_store_si512(d + o + b, D), _mm512_store_si512(g + o + b, G);
    }
}

bool cancel_merge(const cancel_plan &p, const uint8_t *ul, const uint8_t *dl, const uint8_t *ur, const uint8_t *dr,
                  uint8_t *u, uint8_t *d, uint8_t *g) noexcept {
    __mmask64 any = 0;
    const size_t o = 2 * size_t(p.w16);
    for (size_t b = 0; b < o; b += 64) {
        const __m512i UL = _mm512_load_si512(ul + b), DL = _mm512_load_si512(dl + b), UR = _mm512_load_si512(ur + b),
                      DR = _mm512_load_si512(dr + b);
        const __m512i c = _mm512_min_epu16(UL, DR);
        _mm512_store_si512(u + b, _mm512_adds_epu16(_mm512_sub_epi16(UL, c), UR));
        _mm512_store_si512(d + b, _mm512_sub_epi16(_mm512_adds_epu16(DL, DR), c));   // (DL + DR >= DR >= c)
        _mm512_store_si512(g + b, c);
        any |= _mm512_test_epi16_mask(c, c);
    }
    for (size_t b = o; b < p.vec_bytes; b += 64) {
        const __m512i UL = _mm512_load_si512(ul + b), DL = _mm512_load_si512(dl + b), UR = _mm512_load_si512(ur + b),
                      DR = _mm512_load_si512(dr + b);
        const __m512i c = _mm512_min_epu8(UL, DR);
        _mm512_store_si512(u + b, _mm512_adds_epu8(_mm512_sub_epi8(UL, c), UR));
        _mm512_store_si512(d + b, _mm512_sub_epi8(_mm512_adds_epu8(DL, DR), c));
        _mm512_store_si512(g + b, c);
        any |= _mm512_test_epi8_mask(c, c);
    }
    return any != 0;
}

bool cancel_any(const cancel_plan &p, const uint8_t *g) noexcept {
    __m512i o = _mm512_setzero_si512();
    for (size_t b = 0; b < p.vec_bytes; b += 64) o = _mm512_or_si512(o, _mm512_load_si512(g + b));
    return _mm512_test_epi8_mask(o, o) != 0;
}

namespace {
// cancel_expand's factors: full words in (the current factor's first one stored, the rest by mul_1), a new factor
// where it has cancel_chunk_limbs; out of line (a word in at most one a prime's powers, the scan's word in a register)
struct expansion {
    core::limb *f;   // the current factor
    uint64_t n;      // its limbs (0: none yet)
    unsigned k;      // the factors before it
    uint32_t *len;
    [[gnu::noinline]] void flush(core::limb w) noexcept {
        if (n >= cancel_chunk_limbs && k + 1 < cancel_max_chunks) len[k++] = uint32_t(n), f += n, n = 0;
        if (!n) {
            f[0] = w, n = 1;
        } else {
            const core::limb c = core::mul_1(f, f, n, w);
            if (c) f[n++] = c;
        }
    }
};
// w *= x, the full word out first where the product overflows
[[gnu::always_inline]] inline void expand_put(expansion &x, core::limb &w, core::limb v) noexcept {
    core::limb r;
    if (__builtin_mul_overflow(w, v, &r)) [[unlikely]] x.flush(w), r = v;
    w = r;
}
// prime^e as word_power^(e / word_exp) and a binary power of the rest (below word_power: no overflow)
[[gnu::always_inline]] inline void expand_power(expansion &x, core::limb &w, const cancel_plan &p, size_t l,
                                                uint32_t e) noexcept {
    if (e >= p.word_exp[l]) [[unlikely]]
        for (; e >= p.word_exp[l]; e -= p.word_exp[l]) expand_put(x, w, p.word_power[l]);
    if (!e) return;
    core::limb v = p.prime[l];
    if (e > 1) {
        core::limb y = v;
        v = 1;
        for (;;) {
            if (e & 1) v *= y;
            if (!(e >>= 1)) break;
            y *= y;
        }
    }
    expand_put(x, w, v);
}
}  // namespace

unsigned cancel_expand(core::limb *out, const cancel_plan &p, const uint8_t *g, uint32_t *len) noexcept {
    expansion x{out, 0, 0, len};
    core::limb w = 1;
    for (size_t b = 0; b < p.w16; b += 32) {
        const __m512i c = _mm512_load_si512(g + 2 * b);
        for (uint32_t m = _mm512_test_epi16_mask(c, c); m; m &= m - 1) {
            const size_t l = b + unsigned(__builtin_ctz(m));
            uint16_t e;
            std::memcpy(&e, g + 2 * l, 2);
            expand_power(x, w, p, l, e);
        }
    }
    const size_t o = 2 * size_t(p.w16);
    for (size_t b = 0; b < p.w8; b += 64) {
        const __m512i c = _mm512_load_si512(g + o + b);
        for (uint64_t m = _mm512_test_epi8_mask(c, c); m; m &= m - 1) {
            const size_t l = b + unsigned(__builtin_ctzll(m));
            expand_power(x, w, p, p.w16 + l, g[o + l]);
        }
    }
    if (w != 1 || !x.n) x.flush(w);
    len[x.k] = uint32_t(x.n);
    return x.k + 1;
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

namespace {
// Limbs [i, e) of the chains u[0 .. K), cancel_divexact's step each; the borrows in locals (registers) for the stretch.
template <unsigned K>
void divexact_stretch(core::limb *const *u, uint64_t i, uint64_t e, core::limb *borrow, core::limb d,
                      core::limb inv) noexcept {
    core::limb b[K];
    for (unsigned j = 0; j < K; ++j) b[j] = borrow[j];
    for (; i < e; ++i)
#pragma clang loop unroll(full)
        for (unsigned j = 0; j < K; ++j) {
            const core::limb s = u[j][i], x = s - b[j], q = x * inv;
            u[j][i] = q;
            b[j] = core::limb((unsigned __int128)q * d >> 64) + (s < b[j]);
        }
    for (unsigned j = 0; j < K; ++j) borrow[j] = b[j];
}

// Hensel's division by a divisor of BN limbs in registers (b[0 .. BN), odd; inv = b0^-1 mod B), K chains interleaved:
// each chain's window w = r[i .. i + BN) and the borrow beta still owed to r[i + BN] (the next dividend limb, x); a step
// q = w0 inv, r -= q b B^i (w0 - lo(q b0) = 0 exactly), the window one limb up. The chain's path is q -> hi(q b0) +
// lo(q b1) -> w1 - that -> the next q (about 9 cycles a limb); the rest of q b runs beside it.
template <int BN>
struct hensel_chain {
    core::limb *u;
    uint64_t n;   // the dividend's limbs; quotient limbs n - BN + 1
    core::limb w[BN], beta;
};

template <int BN>
[[gnu::always_inline]] inline void hensel_step(core::limb *u, uint64_t n, core::limb (&w)[BN], core::limb &beta,
                                               uint64_t i, const core::limb (&b)[BN], core::limb inv) noexcept {
    const core::limb x = i + BN < n ? u[i + BN] : 0;
    const core::limb q = w[0] * inv;
    core::limb p[BN + 1];
    unsigned __int128 t = (unsigned __int128)q * b[0];
    core::limb carry = core::limb(t >> 64);
#pragma clang loop unroll(full)
    for (int j = 1; j < BN; ++j) {
        t = (unsigned __int128)q * b[j] + carry;
        p[j] = core::limb(t), carry = core::limb(t >> 64);
    }
    p[BN] = carry;
    core::limb bor = 0;
#pragma clang loop unroll(full)
    for (int j = 1; j < BN; ++j) {
        const core::limb d = w[j] - p[j], d2 = d - bor;
        bor = core::limb(w[j] < p[j]) + core::limb(d < bor);
        w[j - 1] = d2;
    }
    const core::limb y = x - beta, d = y - p[BN], d2 = d - bor;
    beta = core::limb(x < beta) + core::limb(y < p[BN]) + core::limb(d < bor);
    w[BN - 1] = d2;
    u[i] = q;
}

// Quotient limbs [i, e) of the chains s[0 .. K), their windows in locals (registers) for the stretch.
template <int BN, int K>
void hensel_stretch(hensel_chain<BN> *s, uint64_t i, uint64_t e, const core::limb (&b)[BN], core::limb inv) noexcept {
    core::limb w[K][BN], beta[K];
    for (int k = 0; k < K; ++k) {
        for (int j = 0; j < BN; ++j) w[k][j] = s[k].w[j];
        beta[k] = s[k].beta;
    }
    for (; i < e; ++i)
#pragma clang loop unroll(full)
        for (int k = 0; k < K; ++k) hensel_step<BN>(s[k].u, s[k].n, w[k], beta[k], i, b, inv);
    for (int k = 0; k < K; ++k) {
        for (int j = 0; j < BN; ++j) s[k].w[j] = w[k][j];
        s[k].beta = beta[k];
    }
}

// v[0 .. w) (increasing len, each >= BN) /= g[0 .. BN) in place, the quotients' h = len - BN + 1 limbs (the rest left).
template <int BN>
void hensel_small(core::limb *const *v, const uint64_t *len, unsigned w, const core::limb *g) noexcept {
    core::limb b[BN];
    for (int j = 0; j < BN; ++j) b[j] = g[j];
    const core::limb inv = core::binvert_limb(b[0]);
    hensel_chain<BN> s[3];
    for (unsigned k = 0; k < w; ++k) {
        s[k].u = v[k], s[k].n = len[k], s[k].beta = 0;
        for (int j = 0; j < BN; ++j) s[k].w[j] = v[k][j];
    }
    uint64_t i = 0;
    unsigned j = 0;
    if (w == 3) hensel_stretch<BN, 3>(s, 0, len[0] - BN + 1, b, inv), i = len[0] - BN + 1, j = 1;
    if (w - j == 2) hensel_stretch<BN, 2>(s + j, i, len[j] - BN + 1, b, inv), i = len[j] - BN + 1, ++j;
    if (w - j == 1) hensel_stretch<BN, 1>(s + j, i, len[j] - BN + 1, b, inv);
}
}  // namespace

void cancel_div_many(core::limb *const *u, uint64_t *n, unsigned k, const core::limb *g, uint64_t m) noexcept {
    SBN4_REQUIRE(k <= 3, "cancel_div_many: three values at most");
    while (m && !g[m - 1]) --m;
    SBN4_REQUIRE(m >= 1 && (g[0] & 1), "cancel_div_many: an odd divisor");
    unsigned o[3], w = 0;   // the nonzero values by increasing length
    for (unsigned j = 0; j < k; ++j)
        if (n[j]) {
            SBN4_REQUIRE(m <= n[j], "cancel_div_many: a divisor within each dividend");
            unsigned at = w++;
            for (; at && n[o[at - 1]] > n[j]; --at) o[at] = o[at - 1];
            o[at] = j;
        }
    if (!w) return;
    core::limb *v[3];
    uint64_t len[3];
    for (unsigned j = 0; j < w; ++j) v[j] = u[o[j]], len[j] = n[o[j]];
    if (m == 1) {
        const core::limb d = g[0], inv = core::binvert_limb(d);
        core::limb borrow[3] = {};
        uint64_t i = 0;
        unsigned j = 0;
        if (w == 3) divexact_stretch<3>(v, 0, len[0], borrow, d, inv), i = len[0], j = 1;
        if (w - j == 2) divexact_stretch<2>(v + j, i, len[j], borrow + j, d, inv), i = len[j], ++j;
        if (w - j == 1) divexact_stretch<1>(v + j, i, len[j], borrow + j, d, inv);
        for (unsigned j = 0; j < w; ++j) {
            uint64_t r = len[j];
            while (r && !v[j][r - 1]) --r;
            n[o[j]] = r;
        }
        return;
    }
    size_t h[3];
    for (unsigned j = 0; j < w; ++j) h[j] = size_t(len[j] - m + 1);
    if (m <= cancel_small_bn) {
        switch (m) {
        case 2: hensel_small<2>(v, len, w, g); break;
        case 3: hensel_small<3>(v, len, w, g); break;
        case 4: hensel_small<4>(v, len, w, g); break;
        case 5: hensel_small<5>(v, len, w, g); break;
        case 6: hensel_small<6>(v, len, w, g); break;
        case 7: hensel_small<7>(v, len, w, g); break;
        default: hensel_small<8>(v, len, w, g); break;
        }
    } else if (m <= core::bdiv_u52_bn) core::bdiv_q_u52_many(v, h, w, g, m);
    else
        for (unsigned j = 0; j < w; ++j) core::bdiv_q_school(v[j], v[j], g, m, h[j], core::binvert_limb(g[0]));
    for (unsigned j = 0; j < w; ++j) {
        uint64_t r = h[j];
        while (r && !v[j][r - 1]) --r;
        for (uint64_t x = r; x < len[j]; ++x) v[j][x] = 0;
        n[o[j]] = r;
    }
}

}  // namespace sbn4::series
