// SPDX-License-Identifier: LGPL-3.0-or-later
// Scalar schoolbook product and square (S tier). Ported from libsbn v3
// src/core/x86_64/word.cpp. The generic row loop (mul_1 first, then addmul_2 rows) is
// adapted from libsbn's scalar.h, itself a port of GNU MP's generic mul_basecase; its
// notice is kept in src/core/scalar-donor-notice.txt.
#include "common/machine.hpp"
#include "core/word.hpp"
#include "core/x86_64/gen/mulfull.hpp"
#include <array>
#include <cstring>
#include <utility>

extern "C" {
void sbn4_sqr_2(uint64_t *, const uint64_t *);
void sbn4_sqr_3(uint64_t *, const uint64_t *);
void sbn4_sqr_4(uint64_t *, const uint64_t *);
void sbn4_sqr_5(uint64_t *, const uint64_t *);
void sbn4_sqr_6(uint64_t *, const uint64_t *);
void sbn4_sqr_7(uint64_t *, const uint64_t *);
void sbn4_sqr_8(uint64_t *, const uint64_t *);
void sbn4_sqr_9(uint64_t *, const uint64_t *);
void sbn4_sqr_10(uint64_t *, const uint64_t *);
void sbn4_sqr_11(uint64_t *, const uint64_t *);
void sbn4_sqr_12(uint64_t *, const uint64_t *);
void sbn4_sqr_13(uint64_t *, const uint64_t *);
void sbn4_sqr_14(uint64_t *, const uint64_t *);
void sbn4_sqr_15(uint64_t *, const uint64_t *);
void sbn4_sqr_16(uint64_t *, const uint64_t *);
// The middle product's register-window rows (tools/generate_mulmid_basecase.py): window L = 1..8, bn >= 3.
void sbn4_mulmid_rows_1(uint64_t *, const uint64_t *, const uint64_t *, uint64_t);
void sbn4_mulmid_rows_2(uint64_t *, const uint64_t *, const uint64_t *, uint64_t);
void sbn4_mulmid_rows_3(uint64_t *, const uint64_t *, const uint64_t *, uint64_t);
void sbn4_mulmid_rows_4(uint64_t *, const uint64_t *, const uint64_t *, uint64_t);
void sbn4_mulmid_rows_5(uint64_t *, const uint64_t *, const uint64_t *, uint64_t);
void sbn4_mulmid_rows_6(uint64_t *, const uint64_t *, const uint64_t *, uint64_t);
void sbn4_mulmid_rows_7(uint64_t *, const uint64_t *, const uint64_t *, uint64_t);
void sbn4_mulmid_rows_8(uint64_t *, const uint64_t *, const uint64_t *, uint64_t);
// Windows from 9 limbs, bn >= 3: register blocks of 8 with exact carries between them.
void sbn4_mulmid_wide(uint64_t *, const uint64_t *, const uint64_t *, uint64_t, uint64_t);
}

namespace sbn4::core {

namespace {

using u128 = unsigned __int128;

// a (n limbs) times a 2-limb b: two ordinary carry chains interleaved so A is read once
// and no partial result is read back. Each 128-bit sum is at most 2^128 - 1.
void mul2_stream(limb *r, const limb *a, size_t n, const limb *b) noexcept {
    const limb b0 = b[0], b1 = b[1];
    limb previous = a[0];
    const u128 first = u128(previous) * b0;
    r[0] = limb(first);
    u128 previous_high = u128(previous) * b1;
    limb ca = limb(first >> 64), cb = 0;
#pragma clang loop unroll_count(4)
    for (size_t i = 1; i < n; ++i) {
        const limb current = a[i];
        const u128 low = u128(current) * b0 + ca;
        const u128 high = previous_high + limb(low) + cb;
        previous_high = u128(current) * b1;
        ca = limb(low >> 64);
        cb = limb(high >> 64);
        r[i] = limb(high);
    }
    const u128 last = previous_high + ca + cb;
    r[n] = limb(last);
    r[n + 1] = limb(last >> 64);
}

// Products of at most 8 x 8 limbs: an <= 4 v3's L0 register-column kernels (generated,
// src/core/x86_64/gen/mulfull.hpp), one out-of-line instance per shape an >= bn; an = 5..8 one
// row kernel per an looped over bn (src/core/x86_64/mul_rows.S, the same rows with a loop).
// mulspeed SMALL (2026-10-18): 14.8 / 23.7 cycles at n = 3 / 4 against 22.2 / 33.7 for the
// memory-row kernels; bh session mul-v4_size: the looped rows cost 10-15 % at an <= 4 and
// 3-7 % at 5..8 against one L0 instance per shape (36 instances, 17 KB).
template <int na, int nb> void fixed_mul(limb *r, const limb *a, const limb *b, size_t) { l0::mul<na, nb>(r, a, b); }
constexpr mul_small_fn rows_kernels[4] = {sbn4_mul_rows_5, sbn4_mul_rows_6, sbn4_mul_rows_7, sbn4_mul_rows_8};
template <int I> constexpr mul_small_fn small_entry() {
    constexpr int an = I / 8 + 1, bn = I % 8 + 1;
    if constexpr (bn > an) return nullptr;
    else if constexpr (an <= 4) return fixed_mul<an, bn>;
    else return rows_kernels[an - 5];
}
template <int... I> constexpr auto small_table(std::integer_sequence<int, I...>) {
    return std::array<mul_small_fn, sizeof...(I)>{small_entry<I>()...};
}

// Squares of 1..12 limbs: 1 by one 128-bit product; 2, 3 GNU MP's small cases
// (src/core/x86_64/sqr_2_3.s); 4..12 register-column cross rows, then one doubling pass
// (src/core/x86_64/sqr_small.S, generated; 6..12 one shared kernel). bh session sqr-v4_loop
// (2026-10-20, through plan::mul): 0.85 / 0.89 / 0.96 / 0.92x at 2..3 / 4..5 / 6..8 / 9..12 limbs
// of v3's L0 and memory-column squares they replace, 11.1 KB -> 4.9 KB. The route sends squares
// from 13 limbs to u52; longer ones here take the product kernels.
void sqr_1(limb *r, const limb *a) { l0::sqr_u128<1>(r, a); }
using mulmid_rows_fn = void (*)(uint64_t *, const uint64_t *, const uint64_t *, uint64_t);
constexpr mulmid_rows_fn mulmid_rows[8] = {sbn4_mulmid_rows_1, sbn4_mulmid_rows_2, sbn4_mulmid_rows_3, sbn4_mulmid_rows_4,
                                           sbn4_mulmid_rows_5, sbn4_mulmid_rows_6, sbn4_mulmid_rows_7, sbn4_mulmid_rows_8};
using sqr_fn = void (*)(uint64_t *, const uint64_t *);
constexpr sqr_fn sqr_kernels[8] = {sbn4_sqr_9,  sbn4_sqr_10, sbn4_sqr_11, sbn4_sqr_12,
                                   sbn4_sqr_13, sbn4_sqr_14, sbn4_sqr_15, sbn4_sqr_16};

}  // namespace

constinit const std::array<mul_small_fn, 64> mul_small = small_table(std::make_integer_sequence<int, 64>{});
constinit const std::array<sqr_fixed_fn, 8> sqr_fixed = {sqr_1,      sbn4_sqr_2, sbn4_sqr_3, sbn4_sqr_4,
                                                         sbn4_sqr_5, sbn4_sqr_6, sbn4_sqr_7, sbn4_sqr_8};

void mul_basecase(limb *r, const limb *a, size_t an, const limb *b, size_t bn) noexcept {
    SBN4_REQUIRE(an >= 1 && bn >= 1, "mul_basecase lengths >= 1");
    SBN4_REQUIRE(disjoint_limbs(r, an + bn, a, an) && disjoint_limbs(r, an + bn, b, bn), "mul_basecase: r apart from a and b");
    if (an == 1 && bn == 1) {
        const u128 p = u128(a[0]) * b[0];
        r[0] = limb(p);
        r[1] = limb(p >> 64);
        return;
    }
    if (an <= 8 && bn <= 8) {
        if (an < bn) {
            std::swap(a, b);
            std::swap(an, bn);
        }
        mul_small[small_index(an, bn)](r, a, b, bn);
        return;
    }
    if (an <= 16 && bn <= 16) {
        sbn4_mul_basecase_le16(r, a, an, b, bn);
        return;
    }
    if (an < bn) {
        const limb *t = a;
        a = b;
        b = t;
        const size_t m = an;
        an = bn;
        bn = m;
    }
    // v3 measured mul2_stream ahead of the addmul_2 row only for long a.
    if (bn == 2 && an >= 8192) {
        mul2_stream(r, a, an, b);
        return;
    }
    const long n = long(an);
    r[an] = sbn4_mul_1(r, a, n, b[0]);
    ++r;
    ++b;
    --bn;
    while (bn >= 2) {
        r[an + 1] = sbn4_addmul_2(r, a, n, b);
        r += 2;
        b += 2;
        bn -= 2;
    }
    if (bn) r[an] = sbn4_addmul_1(r, a, n, b[0]);
}

void mulmid_basecase(limb *r, const limb *a, size_t an, const limb *b, size_t bn) noexcept {
    SBN4_REQUIRE(an >= bn && bn >= 1, "mulmid_basecase an >= bn >= 1");
    SBN4_REQUIRE(disjoint_limbs(r, an - bn + 1, a, an) && disjoint_limbs(r, an - bn + 1, b, bn),
                 "mulmid_basecase: r apart from a and b");
    // The pairs a_i b_j with s <= i + j < an, s = lo - g, lo = bn - 1 (the window's bottom), g = min(2, lo) guard
    // limbs: row j lies at positions [k0, len + g) of the extended range (the guards, then r), k0 = max(0, j - s),
    // from a[i0], i0 = max(0, s - j); its part in r is len limbs for every j. Carries past the top are dropped
    // (mod B^len); the guards only pass theirs up, so the pairs below s are all that is missing: less than
    // bn (B - 1) < B^2 in units of B^s, at most 1 in the window.
    const size_t lo = bn - 1, len = an - lo, g = lo < 2 ? lo : 2, s = lo - g;
    if (bn == 1) {   // a * b0 mod B^an
        (void)mul_1(r, a, an, b[0]);
        return;
    }
    if (bn >= 3) {   // the frame (two guards and the window) in registers for every row, in blocks of 8 from 9 limbs
        if (len <= 8) mulmid_rows[len - 1](r, a, b, bn);
        else sbn4_mulmid_wide(r, a, b, bn, len);
        return;
    }
    if (an <= 16) {   // bn = 2: the whole product by the small and 16-limb kernels, then the window: exact
        limb t[32];
        if (an <= 8) mul_small[small_index(an, 2)](t, a, b, 2);
        else mul_basecase(t, a, an, b, bn);
        for (size_t j = 0; j < len; ++j) {   // at most 15 limbs; the empty asm keeps it from becoming a memcpy call
            SBN4_OPAQUE(j);
            r[j] = t[j + 1];
        }
        return;
    }
    limb guard[2] = {0, 0};
    for (size_t j = 0; j < bn; ++j) {
        const size_t k0 = j > s ? j - s : 0, i0 = j > s ? 0 : s - j, ng = k0 < g ? g - k0 : 0;
        const limb carry = ng ? addmul_1(guard + k0, a + i0, ng, b[j]) : 0;
        if (j == 0) mul_1(r, a + i0 + ng, len, b[j], carry);
        else addmul_1(r, a + i0 + ng, len, b[j], carry);
    }
}

void sqr_basecase(limb *r, const limb *a, size_t n) noexcept {
    SBN4_REQUIRE(n >= 1, "sqr_basecase length >= 1");
    SBN4_REQUIRE(disjoint_limbs(r, 2 * n, a, n), "sqr_basecase: r apart from a");
    if (n <= 8) {
        sqr_fixed[n - 1](r, a);
        return;
    }
    if (n <= 16) {
        sqr_kernels[n - 9](r, a);
        return;
    }
    mul_basecase(r, a, n, a, n);
}

}  // namespace sbn4::core
