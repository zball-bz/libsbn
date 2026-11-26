// SPDX-License-Identifier: LGPL-3.0-or-later
// Portable implementation of fixed-width scalar Montgomery arithmetic up to 16 limbs (1024 bits).
#include "core/mont/mont.hpp"
#include "core/bdiv.hpp"
#include <cstring>

namespace sbn4::core::mont {

int cmp(const limb *a, const limb *b, size_t n) noexcept {
    for (size_t i = n; i-- > 0;)
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}

bool is_zero(const limb *a, size_t n) noexcept {
    limb o = 0;
    for (size_t i = 0; i < n; ++i) o |= a[i];
    return o == 0;
}

void init(ctx &C, const limb *m, size_t n) noexcept {
    SBN4_REQUIRE(n >= 1 && n <= max_limbs && m[n - 1] != 0 && (m[0] & 1) && (n > 1 || m[0] > 1),
                 "core::mont::init: odd M > 1, 1 <= n <= max_limbs, top limb nonzero");
    C.n = n;
    for (size_t i = 0; i < n; ++i) C.m[i] = m[i];
    for (size_t i = n; i < max_limbs; ++i) C.m[i] = 0;
    C.inv = limb(0) - core::binvert_limb(m[0]);

    // C.one = 2^(64*n) mod M division-free: start from 2^bits - M in (0, M), then double lz times mod M.
    const unsigned lz = unsigned(__builtin_clzll(m[n - 1]));
    limb zeros[max_limbs] = {};
    core::sub_n(C.one, zeros, m, n);
    if (lz > 0) C.one[n - 1] &= (limb(1) << (64 - lz)) - 1;
    for (unsigned i = 0; i < lz; ++i) add(C, C.one, C.one, C.one);
    for (size_t i = n; i < max_limbs; ++i) C.one[i] = 0;

    // C.r2 = 2^(128*n) mod M = Mont(2^(64*n)): raise Mont(2) to E = 64 * n by squaring + doubling.
    limb x[max_limbs];
    add(C, x, C.one, C.one);
    const unsigned E = unsigned(64 * n);
    for (int i = 30 - __builtin_clz(E); i >= 0; --i) {
        sqr(C, x, x);
        if ((E >> i) & 1u) add(C, x, x, x);
    }
    for (size_t i = 0; i < n; ++i) C.r2[i] = x[i];
    for (size_t i = n; i < max_limbs; ++i) C.r2[i] = 0;
}

void add(const ctx &C, limb *r, const limb *a, const limb *b) noexcept {
    const size_t n = C.n;
    const limb cy = core::add_n(r, a, b, n);
    if (cy || cmp(r, C.m, n) >= 0) core::sub_n(r, r, C.m, n);
}

void sub(const ctx &C, limb *r, const limb *a, const limb *b) noexcept {
    const size_t n = C.n;
    const limb br = core::sub_n(r, a, b, n);
    if (br) core::add_n(r, r, C.m, n);
}

void neg(const ctx &C, limb *r, const limb *a) noexcept {
    const size_t n = C.n;
    if (is_zero(a, n)) {
        for (size_t i = 0; i < n; ++i) r[i] = 0;
        return;
    }
    core::sub_n(r, C.m, a, n);
}

void halve(const ctx &C, limb *r, const limb *a) noexcept {
    const size_t n = C.n;
    limb cy = 0;
    if (a[0] & 1) {
        cy = core::add_n(r, a, C.m, n);
    } else if (r != a) {
        for (size_t i = 0; i < n; ++i) r[i] = a[i];
    }
    for (size_t i = 0; i + 1 < n; ++i) r[i] = (r[i] >> 1) | (r[i + 1] << 63);
    r[n - 1] = (r[n - 1] >> 1) | (cy << 63);
}

void mul(const ctx &C, limb *r, const limb *a, const limb *b) noexcept {
    kernel::mul_cios(r, a, b, C.m, C.inv, C.n);
}

void sqr(const ctx &C, limb *r, const limb *a) noexcept {
    const size_t n = C.n;
    if (n == 1) {
        kernel::mul_cios(r, a, a, C.m, C.inv, 1);
        return;
    }
    limb t[2 * max_limbs];
    core::sqr_basecase(t, a, n);
    kernel::redc(r, t, C.m, C.inv, n);
}

void redc(const ctx &C, limb *r, limb *t) noexcept {
    kernel::redc(r, t, C.m, C.inv, C.n);
}

void to(const ctx &C, limb *r, const limb *a) noexcept {
    kernel::mul_cios(r, a, C.r2, C.m, C.inv, C.n);
}

void from(const ctx &C, limb *r, const limb *a) noexcept {
    const size_t n = C.n;
    limb t[2 * max_limbs];
    for (size_t i = 0; i < n; ++i) t[i] = a[i];
    for (size_t i = n; i < 2 * n; ++i) t[i] = 0;
    kernel::redc(r, t, C.m, C.inv, n);
}

void pow(const ctx &C, limb *r, const limb *a_mont, const limb *e, size_t en) noexcept {
    const size_t n = C.n;
    while (en > 0 && e[en - 1] == 0) --en;
    if (en == 0) {
        for (size_t i = 0; i < n; ++i) r[i] = C.one[i];
        return;
    }
    limb tbl[16][max_limbs];
    for (size_t i = 0; i < n; ++i) tbl[0][i] = C.one[i], tbl[1][i] = a_mont[i];
    mul(C, tbl[2], tbl[1], tbl[1]);
    for (unsigned k = 3; k < 16; ++k) mul(C, tbl[k], tbl[k - 1], tbl[1]);

    const limb top_w = e[en - 1];
    unsigned nib = (63u - unsigned(__builtin_clzll(top_w))) / 4u;
    limb acc[max_limbs];
    const unsigned init_dig = unsigned((top_w >> (4u * nib)) & 0xfu);
    for (size_t i = 0; i < n; ++i) acc[i] = tbl[init_dig][i];

    for (size_t wi = en; wi-- > 0;) {
        const limb w = e[wi];
        const unsigned start_nib = (wi == en - 1) ? nib : 16u;
        for (unsigned k = start_nib; k-- > 0;) {
            sqr(C, acc, acc);
            sqr(C, acc, acc);
            sqr(C, acc, acc);
            sqr(C, acc, acc);
            const unsigned d = unsigned((w >> (4u * k)) & 0xfu);
            if (d) mul(C, acc, acc, tbl[d]);
        }
    }
    for (size_t i = 0; i < n; ++i) r[i] = acc[i];
}

}  // namespace sbn4::core::mont
