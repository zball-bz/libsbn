// SPDX-License-Identifier: LGPL-3.0-or-later
// The word-matrix rows (core/gcd/rows.hpp): libsbn v3's AVX-512 IFMA kernels (src/kernels/x86v4ifma/gcd_small_core.hpp,
// gcd_ifma52.hpp, gcd_small.cpp), the u64 rows by a 64 x 63-bit product per limb in two halves (lo, hi) of 128 bits,
// the persistent u52 rows by fused signed IFMA rows.
#include "core/gcd/rows.hpp"
#include "common/check.hpp"
#include "common/algo.hpp"
#include <immintrin.h>

namespace sbn4::core::gcd {

namespace {

using V = __m512i;
using I = __int128;
struct product {
    V lo, hi;
};

// x c (x eight limbs, c < 2^64) by 52-bit IFMA digits: seven partial products.
inline product multiply52(V x, limb c) noexcept {
    const V mask = _mm512_set1_epi64((limb(1) << 52) - 1), zero = _mm512_setzero_si512();
    const V xl = _mm512_and_si512(x, mask), xh = _mm512_srli_epi64(x, 52);
    const V cl = _mm512_set1_epi64(c & ((limb(1) << 52) - 1));
    V l = _mm512_madd52lo_epu64(zero, xl, cl), h = _mm512_madd52hi_epu64(zero, xl, cl);
    V mid = _mm512_madd52lo_epu64(h, xh, cl), high = _mm512_madd52hi_epu64(zero, xh, cl);
    const V ch = _mm512_set1_epi64(c >> 52);
    mid = _mm512_madd52lo_epu64(mid, xl, ch);
    high = _mm512_madd52hi_epu64(high, xl, ch);
    high = _mm512_madd52lo_epu64(high, xh, ch);
    return {_mm512_or_si512(l, _mm512_slli_epi64(mid, 52)),
            _mm512_add_epi64(_mm512_srli_epi64(mid, 12), _mm512_slli_epi64(high, 40))};
}

// The same for c < 2^52: four partial products.
inline product multiply52_narrow(V x, limb c) noexcept {
    const V zero = _mm512_setzero_si512(), cv = _mm512_set1_epi64(c), xh = _mm512_srli_epi64(x, 52);
    const V lo = _mm512_madd52lo_epu64(zero, x, cv), hi = _mm512_madd52hi_epu64(zero, x, cv);
    const V middle = _mm512_madd52lo_epu64(hi, xh, cv), high = _mm512_madd52hi_epu64(zero, xh, cv);
    return {_mm512_or_si512(lo, _mm512_slli_epi64(middle, 52)),
            _mm512_add_epi64(_mm512_srli_epi64(middle, 12), _mm512_slli_epi64(high, 40))};
}

// x c (c < 2^63) by 32-bit halves with pre-broadcasted halves and pre-shifted xh: four vpmuludq.
inline product multiply32_pre(V x, V xh, V lo, V hi, V mask) noexcept {
    const V p00 = _mm512_mul_epu32(x, lo), p10 = _mm512_mul_epu32(xh, lo), p01 = _mm512_mul_epu32(x, hi),
            p11 = _mm512_mul_epu32(xh, hi);
    const V mid = _mm512_add_epi64(_mm512_add_epi64(_mm512_srli_epi64(p00, 32), _mm512_and_si512(p10, mask)), p01);
    return {_mm512_or_si512(_mm512_and_si512(p00, mask), _mm512_slli_epi64(mid, 32)),
            _mm512_add_epi64(_mm512_add_epi64(p11, _mm512_srli_epi64(p10, 32)), _mm512_srli_epi64(mid, 32))};
}

inline product difference(product a, product b) noexcept {
    const V l = _mm512_sub_epi64(a.lo, b.lo);
    const auto borrow = _mm512_cmplt_epu64_mask(a.lo, b.lo);
    const V h = _mm512_sub_epi64(a.hi, b.hi);
    return {l, _mm512_mask_sub_epi64(h, borrow, h, _mm512_set1_epi64(1))};
}

inline limb last_lane(V v) noexcept { return limb(_mm_extract_epi64(_mm512_extracti64x2_epi64(v, 3), 1)); }

// Eight signed 128-bit digits (lo, hi) to limbs: each digit's carry into the next is signed. Away from limbs 0 and all
// ones a +-1 correction does not chain; a block with such a limb takes the exact scalar stitch.
inline V carry_signed(product d, V &carry) noexcept {
    const V zero = _mm512_setzero_si512(), one = _mm512_set1_epi64(1);
    const V prev = _mm512_alignr_epi64(d.hi, carry, 7);
    V v = _mm512_add_epi64(d.lo, prev);
    const auto plus = _mm512_cmplt_epu64_mask(v, d.lo), minus = _mm512_cmplt_epi64_mask(prev, zero);
    const V e = _mm512_sub_epi64(_mm512_maskz_mov_epi64(plus, one), _mm512_maskz_mov_epi64(minus, one));
    const auto edge = _mm512_cmpeq_epi64_mask(v, zero) | _mm512_cmpeq_epi64_mask(v, _mm512_set1_epi64(-1));
    if (__builtin_expect(!edge, 1)) {
        v = _mm512_add_epi64(v, _mm512_alignr_epi64(e, zero, 7));
        carry = _mm512_add_epi64(d.hi, e);
        return v;
    }
    alignas(64) limb lo[8], hh[8];
    _mm512_store_si512(lo, d.lo);
    _mm512_store_si512(hh, d.hi);
    I c = int64_t(last_lane(carry));
    for (unsigned j = 0; j < 8; ++j) {
        const I t = I(lo[j]) + c;
        lo[j] = limb(t);
        c = I(int64_t(hh[j])) + (t >> 64);
    }
    carry = _mm512_set1_epi64(limb(c));
    return _mm512_load_si512(lo);
}

[[gnu::always_inline]] inline void reduce_scalar_pass(limb *a, limb *b, size_t n, const word_matrix &m, size_t j,
                                                  I &ca, I &cb) noexcept {
    for (; j < n; ++j) {
        const limb x = a[j], y = b[j];
        const I v = I(x) * m.u[1][1] - I(y) * m.u[0][1] + ca;
        const I w = I(y) * m.u[0][0] - I(x) * m.u[1][0] + cb;
        a[j] = limb(v);
        b[j] = limb(w);
        ca = v >> 64;
        cb = w >> 64;
    }
}

size_t reduce_scalar(limb *a, limb *b, size_t n, const word_matrix &m, size_t j, I ca, I cb) noexcept {
    reduce_scalar_pass(a, b, n, m, j, ca, cb);
    SBN4_INVARIANT(!ca && !cb, "gcd rows: a reduction's rows stay nonnegative");
    return n - unsigned((a[n - 1] | b[n - 1]) == 0);
}

[[gnu::always_inline]] inline void reduce_vector32_body(limb *a, limb *b, size_t n, const word_matrix &m, size_t &j,
                                                    V &va, V &vb) noexcept {
    const V mask = _mm512_set1_epi64(0xffffffffu);
    const V l00 = _mm512_set1_epi64(uint32_t(m.u[0][0])), h00 = _mm512_set1_epi64(m.u[0][0] >> 32);
    const V l01 = _mm512_set1_epi64(uint32_t(m.u[0][1])), h01 = _mm512_set1_epi64(m.u[0][1] >> 32);
    const V l10 = _mm512_set1_epi64(uint32_t(m.u[1][0])), h10 = _mm512_set1_epi64(m.u[1][0] >> 32);
    const V l11 = _mm512_set1_epi64(uint32_t(m.u[1][1])), h11 = _mm512_set1_epi64(m.u[1][1] >> 32);
    for (; j + 8 <= n; j += 8) {
        const V x = _mm512_loadu_si512(a + j), y = _mm512_loadu_si512(b + j);
        const V xh = _mm512_srli_epi64(x, 32), yh = _mm512_srli_epi64(y, 32);
        const auto v = difference(multiply32_pre(x, xh, l11, h11, mask), multiply32_pre(y, yh, l01, h01, mask));
        const auto w = difference(multiply32_pre(y, yh, l00, h00, mask), multiply32_pre(x, xh, l10, h10, mask));
        const V ra = carry_signed(v, va), rb = carry_signed(w, vb);
        _mm512_storeu_si512(a + j, ra);
        _mm512_storeu_si512(b + j, rb);
    }
}

template <row_split S>
size_t reduce_vector(limb *a, limb *b, size_t n, const word_matrix &m) noexcept {
    V va = _mm512_setzero_si512(), vb = va;
    size_t j = 0;
    if constexpr (S == row_split::half32) {
        reduce_vector32_body(a, b, n, m, j, va, vb);
    } else {
        for (; j + 8 <= n; j += 8) {
            const V x = _mm512_loadu_si512(a + j), y = _mm512_loadu_si512(b + j);
            const auto v = difference(multiply52(x, m.u[1][1]), multiply52(y, m.u[0][1]));
            const auto w = difference(multiply52(y, m.u[0][0]), multiply52(x, m.u[1][0]));
            const V ra = carry_signed(v, va), rb = carry_signed(w, vb);
            _mm512_storeu_si512(a + j, ra);
            _mm512_storeu_si512(b + j, rb);
        }
    }
    return reduce_scalar(a, b, n, m, j, I(int64_t(last_lane(va))), I(int64_t(last_lane(vb))));
}

// The positive rows: unsigned 128-bit digits.
inline product unsigned_sum(product a, product b) noexcept {
    const V lo = _mm512_add_epi64(a.lo, b.lo), hi = _mm512_add_epi64(a.hi, b.hi);
    return {lo, _mm512_mask_add_epi64(hi, _mm512_cmplt_epu64_mask(lo, a.lo), hi, _mm512_set1_epi64(1))};
}

inline V carry_unsigned(product a, V &carry) noexcept {
    const V zero = _mm512_setzero_si512(), one = _mm512_set1_epi64(1);
    const V previous = _mm512_alignr_epi64(a.hi, carry, 7);
    const V out = _mm512_add_epi64(a.lo, previous);
    const V correction = _mm512_maskz_mov_epi64(_mm512_cmplt_epu64_mask(out, a.lo), one);
    if (__builtin_expect(!_mm512_cmpeq_epi64_mask(out, _mm512_set1_epi64(-1)), 1)) {
        carry = _mm512_add_epi64(a.hi, correction);
        return _mm512_add_epi64(out, _mm512_alignr_epi64(correction, zero, 7));
    }
    alignas(64) limb lo[8], hi[8];
    _mm512_store_si512(lo, a.lo);
    _mm512_store_si512(hi, a.hi);
    limb c = last_lane(carry);
    for (unsigned i = 0; i < 8; ++i) {
        const u128 t = u128(lo[i]) + c;
        lo[i] = limb(t);
        c = hi[i] + limb(t >> 64);
    }
    carry = _mm512_set1_epi64(c);
    return _mm512_load_si512(lo);
}

void compose_scalar(limb *x, limb *y, size_t n, const word_matrix &m, size_t j, limb vx, limb vy) noexcept {
    for (; j < n; ++j) {
        const limb a = x[j], b = y[j];
        const u128 s = u128(a) * m.u[0][0] + u128(b) * m.u[1][0] + vx;
        const u128 t = u128(a) * m.u[0][1] + u128(b) * m.u[1][1] + vy;
        x[j] = limb(s);
        y[j] = limb(t);
        vx = limb(s >> 64);
        vy = limb(t >> 64);
    }
    SBN4_INVARIANT(!vx && !vy, "gcd rows: a composed row fits its room");
}

void compose_vector32(limb *x, limb *y, size_t n, const word_matrix &m) noexcept {
    const V mask = _mm512_set1_epi64(0xffffffffu);
    const V l00 = _mm512_set1_epi64(uint32_t(m.u[0][0])), h00 = _mm512_set1_epi64(m.u[0][0] >> 32);
    const V l01 = _mm512_set1_epi64(uint32_t(m.u[0][1])), h01 = _mm512_set1_epi64(m.u[0][1] >> 32);
    const V l10 = _mm512_set1_epi64(uint32_t(m.u[1][0])), h10 = _mm512_set1_epi64(m.u[1][0] >> 32);
    const V l11 = _mm512_set1_epi64(uint32_t(m.u[1][1])), h11 = _mm512_set1_epi64(m.u[1][1] >> 32);
    V cx = _mm512_setzero_si512(), cy = cx;
    size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const V a = _mm512_loadu_si512(x + j), b = _mm512_loadu_si512(y + j);
        const V ah = _mm512_srli_epi64(a, 32), bh = _mm512_srli_epi64(b, 32);
        const auto px = unsigned_sum(multiply32_pre(a, ah, l00, h00, mask), multiply32_pre(b, bh, l10, h10, mask));
        const auto py = unsigned_sum(multiply32_pre(a, ah, l01, h01, mask), multiply32_pre(b, bh, l11, h11, mask));
        _mm512_storeu_si512(x + j, carry_unsigned(px, cx));
        _mm512_storeu_si512(y + j, carry_unsigned(py, cy));
    }
    compose_scalar(x, y, n, m, j, last_lane(cx), last_lane(cy));
}

template <class Mul>
void compose_vector(limb *x, limb *y, size_t n, const word_matrix &m, Mul mul) noexcept {
    V cx = _mm512_setzero_si512(), cy = cx;
    size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const V a = _mm512_loadu_si512(x + j), b = _mm512_loadu_si512(y + j);
        const auto px = unsigned_sum(mul(a, m.u[0][0]), mul(b, m.u[1][0]));
        const auto py = unsigned_sum(mul(a, m.u[0][1]), mul(b, m.u[1][1]));
        _mm512_storeu_si512(x + j, carry_unsigned(px, cx));
        _mm512_storeu_si512(y + j, carry_unsigned(py, cy));
    }
    compose_scalar(x, y, n, m, j, last_lane(cx), last_lane(cy));
}

// The persistent u52 rows: c x - d y = c x + e y - [d != 0] 2^52 y with e = (-d) mod 2^52 (x, y digits below 2^52),
// the low sum redundant (up to 2 (2^52 - 1)) until the carry pass.
inline product difference52(V x, V y, V c, V neg, __mmask8 nonzero) noexcept {
    const V zero = _mm512_setzero_si512();
    const V lo = _mm512_madd52lo_epu64(_mm512_madd52lo_epu64(zero, x, c), y, neg);
    const V hi = _mm512_madd52hi_epu64(_mm512_madd52hi_epu64(zero, x, c), y, neg);
    return {lo, _mm512_mask_sub_epi64(hi, nonzero, hi, y)};
}

constexpr limb mask52 = (limb(1) << 52) - 1;

// Eight signed redundant digits to digits below 2^52; only the carry's last lane lives across blocks. When every
// corrected digit fits (an unsigned compare also catches a negative one) no provisional carry changed; else the exact
// scalar pass.
inline V carry52(V lo, V hi, V &state) noexcept {
    const V zero = _mm512_setzero_si512(), mask = _mm512_set1_epi64(mask52);
    const V t = _mm512_add_epi64(lo, _mm512_alignr_epi64(hi, state, 7));
    const V q = _mm512_srai_epi64(t, 52), r = _mm512_and_si512(t, mask);
    const V candidate = _mm512_add_epi64(r, _mm512_alignr_epi64(q, zero, 7));
    if (!_mm512_cmpgt_epu64_mask(candidate, mask)) {
        state = _mm512_add_epi64(hi, q);
        return candidate;
    }
    alignas(64) int64_t l[8], h[8];
    alignas(64) limb out[8];
    _mm512_store_si512(l, lo);
    _mm512_store_si512(h, hi);
    I c = int64_t(last_lane(state));
    for (unsigned i = 0; i < 8; ++i) {
        const I v = I(l[i]) + c;
        out[i] = limb(v) & mask52;
        c = I(h[i]) + (v >> 52);
    }
    state = _mm512_set1_epi64(limb(c));
    return _mm512_load_si512(out);
}

size_t reduce52_scalar(limb *a, limb *b, size_t n, const word_matrix &m, size_t j, I ca, I cb) noexcept {
    for (; j < n; ++j) {
        const limb x = a[j], y = b[j];
        const I u = I(x) * m.u[1][1] - I(y) * m.u[0][1] + ca, v = I(y) * m.u[0][0] - I(x) * m.u[1][0] + cb;
        a[j] = limb(u) & mask52;
        b[j] = limb(v) & mask52;
        ca = u >> 52;
        cb = v >> 52;
    }
    SBN4_INVARIANT(!ca && !cb, "gcd rows: a reduction's u52 rows stay nonnegative");
    while (n && (a[n - 1] | b[n - 1]) == 0)
        --n;
    return n;
}

}  // namespace

size_t rows_reduce(limb *a, limb *b, size_t n, const word_matrix &m, row_split split) noexcept {
    SBN4_REQUIRE(n >= 1 && !((m.u[0][0] | m.u[0][1] | m.u[1][0] | m.u[1][1]) >> 63),
                 "rows_reduce: n >= 1, entries below 2^63");
    switch (split) {
    case row_split::ifma52:
        return reduce_vector<row_split::ifma52>(a, b, n, m);
    case row_split::half32:
        return reduce_vector<row_split::half32>(a, b, n, m);
    default:
        return reduce_scalar(a, b, n, m, 0, 0, 0);
    }
}

void rows_reduce_stripe(limb *a, limb *b, size_t n, const word_matrix &m, int64_t &ca_out, int64_t &cb_out) noexcept {
    SBN4_REQUIRE(n >= 1 && !((m.u[0][0] | m.u[0][1] | m.u[1][0] | m.u[1][1]) >> 63),
                 "rows_reduce_stripe: n >= 1, entries below 2^63");
    size_t j = 0;
    I ca = 0, cb = 0;
    if (n >= rows_half_from) {
        V va = _mm512_setzero_si512(), vb = va;
        reduce_vector32_body(a, b, n, m, j, va, vb);
        ca = I(int64_t(last_lane(va)));
        cb = I(int64_t(last_lane(vb)));
    }
    reduce_scalar_pass(a, b, n, m, j, ca, cb);
    ca_out = int64_t(ca);
    cb_out = int64_t(cb);
}

void rows_compose(limb *x, limb *y, size_t n, const word_matrix &m, row_split split) noexcept {
    SBN4_REQUIRE(n >= 1 && !((m.u[0][0] | m.u[0][1] | m.u[1][0] | m.u[1][1]) >> 63),
                 "rows_compose: n >= 1, entries below 2^63");
    if (split == row_split::half32)
        compose_vector32(x, y, n, m);
    else if (split == row_split::ifma52 && !((m.u[0][0] | m.u[0][1] | m.u[1][0] | m.u[1][1]) >> 52))
        compose_vector(x, y, n, m, [](V v, limb c) { return multiply52_narrow(v, c); });
    else if (split == row_split::ifma52)
        compose_vector(x, y, n, m, [](V v, limb c) { return multiply52(v, c); });
    else
        compose_scalar(x, y, n, m, 0, 0, 0);
}

size_t rows_reduce52(limb *a, limb *b, size_t n, const word_matrix &m) noexcept {
    const limb largest = sbn4::algo::max({m.u[0][0], m.u[0][1], m.u[1][0], m.u[1][1]});
    SBN4_REQUIRE(n >= 1 && largest < (limb(1) << 63), "rows_reduce52: n >= 1, entries below 2^63");
    // A final unusually large quotient can widen the matrix past 52 bits even though the usual head stop leaves about
    // 76 bits; it is exact, only not a 52-bit coefficient.
    if (largest > mask52)
        return reduce52_scalar(a, b, n, m, 0, 0, 0);
    const V c00 = _mm512_set1_epi64(m.u[0][0]), c11 = _mm512_set1_epi64(m.u[1][1]);
    const V neg01 = _mm512_set1_epi64((-m.u[0][1]) & mask52), neg10 = _mm512_set1_epi64((-m.u[1][0]) & mask52);
    const __mmask8 has01 = m.u[0][1] ? 255 : 0, has10 = m.u[1][0] ? 255 : 0;
    V va = _mm512_setzero_si512(), vb = va;
    size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const V a0 = _mm512_loadu_si512(a + j), b0 = _mm512_loadu_si512(b + j);
        const auto v = difference52(a0, b0, c11, neg01, has01), w = difference52(b0, a0, c00, neg10, has10);
        const V x = carry52(v.lo, v.hi, va), y = carry52(w.lo, w.hi, vb);
        _mm512_storeu_si512(a + j, x);
        _mm512_storeu_si512(b + j, y);
    }
    return reduce52_scalar(a, b, n, m, j, I(int64_t(last_lane(va))), I(int64_t(last_lane(vb))));
}

}  // namespace sbn4::core::gcd
