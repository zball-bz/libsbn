// SPDX-License-Identifier: LGPL-3.0-or-later
// Scalar schoolbook product and square (S tier). Ported from libsbn v3
// src/core/x86_64/word.cpp. The generic row loop (mul_1 first, then addmul_2 rows) is
// adapted from libsbn's scalar.h, itself a port of GNU MP's generic mul_basecase; its
// notice is kept in src/core/scalar-donor-notice.txt.
#include "core/word.hpp"
#include <cstring>

extern "C" {
void sbn4_sqr_basecase_2(uint64_t *, const uint64_t *);
void sbn4_sqr_basecase_3(uint64_t *, const uint64_t *);
void sbn4_sqr_basecase_4(uint64_t *, const uint64_t *);
void sbn4_sqr_basecase_5(uint64_t *, const uint64_t *);
void sbn4_sqr_basecase_6(uint64_t *, const uint64_t *);
void sbn4_sqr_basecase_7(uint64_t *, const uint64_t *);
void sbn4_sqr_basecase_8(uint64_t *, const uint64_t *);
void sbn4_sqr_basecase_9(uint64_t *, const uint64_t *);
void sbn4_sqr_basecase_10(uint64_t *, const uint64_t *);
void sbn4_sqr_basecase_11(uint64_t *, const uint64_t *);
void sbn4_sqr_basecase_12(uint64_t *, const uint64_t *);
void sbn4_sqr_basecase_13(uint64_t *, const uint64_t *);
void sbn4_sqr_basecase_14(uint64_t *, const uint64_t *);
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

using sqr_fn = void (*)(uint64_t *, const uint64_t *);
constexpr sqr_fn sqr_kernels[13] = {
    sbn4_sqr_basecase_2,  sbn4_sqr_basecase_3,  sbn4_sqr_basecase_4,  sbn4_sqr_basecase_5,
    sbn4_sqr_basecase_6,  sbn4_sqr_basecase_7,  sbn4_sqr_basecase_8,  sbn4_sqr_basecase_9,
    sbn4_sqr_basecase_10, sbn4_sqr_basecase_11, sbn4_sqr_basecase_12, sbn4_sqr_basecase_13,
    sbn4_sqr_basecase_14};

}  // namespace

void mul_basecase(limb *r, const limb *a, size_t an, const limb *b, size_t bn) noexcept {
    SBN4_REQUIRE(an >= 1 && bn >= 1, "mul_basecase lengths >= 1");
    if (an == 1 && bn == 1) {
        const u128 p = u128(a[0]) * b[0];
        r[0] = limb(p);
        r[1] = limb(p >> 64);
        return;
    }
    if (an <= 6 && bn <= 6) {
        sbn4_mul_basecase_le6(r, a, an, b, bn);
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

void sqr_basecase(limb *r, const limb *a, size_t n) noexcept {
    SBN4_REQUIRE(n >= 1, "sqr_basecase length >= 1");
    if (n == 1) {
        const u128 p = u128(a[0]) * a[0];
        r[0] = limb(p);
        r[1] = limb(p >> 64);
        return;
    }
    if (n <= 14) {
        sqr_kernels[n - 2](r, a);
        return;
    }
    mul_basecase(r, a, n, a, n);
}

}  // namespace sbn4::core
