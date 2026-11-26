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
    const size_t ebits = 64 * (en - 1) + size_t(64 - unsigned(__builtin_clzll(e[en - 1])));
    const unsigned w = ebits < 8 ? 1 : ebits < 24 ? 2 : ebits < 64 ? 3 : ebits < 192 ? 4 : 5;
    limb tbl[16][max_limbs];
    for (size_t i = 0; i < n; ++i) tbl[0][i] = a_mont[i];
    if (w > 1) {
        limb a2[max_limbs];
        sqr(C, a2, tbl[0]);
        const unsigned num_odd = 1u << (w - 1);
        for (unsigned k = 1; k < num_odd; ++k) mul(C, tbl[k], tbl[k - 1], a2);
    }

    auto bit = [&](size_t idx) noexcept -> unsigned { return unsigned((e[idx >> 6] >> (idx & 63)) & 1ull); };
    ptrdiff_t i = ptrdiff_t(ebits) - 1;
    limb acc[max_limbs];
    bool init_acc = false;
    while (i >= 0) {
        if (bit(size_t(i)) == 0) {
            sqr(C, acc, acc);
            --i;
            continue;
        }
        ptrdiff_t lo = i - ptrdiff_t(w) + 1;
        if (lo < 0) lo = 0;
        while (bit(size_t(lo)) == 0) ++lo;
        unsigned val = 0;
        for (ptrdiff_t k = i; k >= lo; --k) val = (val << 1) | bit(size_t(k));
        const ptrdiff_t win_len = i - lo + 1;
        if (!init_acc) {
            const unsigned idx = val >> 1;
            for (size_t j = 0; j < n; ++j) acc[j] = tbl[idx][j];
            init_acc = true;
        } else {
            for (ptrdiff_t s = 0; s < win_len; ++s) sqr(C, acc, acc);
            mul(C, acc, acc, tbl[val >> 1]);
        }
        i = lo - 1;
    }
    for (size_t j = 0; j < n; ++j) r[j] = acc[j];
}

}  // namespace sbn4::core::mont
