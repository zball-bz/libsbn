// SPDX-License-Identifier: LGPL-3.0-or-later
// Portable implementation of fixed-width scalar Montgomery arithmetic up to 16 limbs (1024 bits).
#include "core/mont/mont.hpp"
#include "core/bdiv.hpp"
#include "core/div_school.hpp"
#include "core/div_word.hpp"
#include <cstring>

namespace sbn4::core::mont {
namespace {

using u128 = unsigned __int128;

inline void mul1_inline(limb *r, const limb *a, const limb *b, const limb *m, limb inv) noexcept {
    const u128 p = u128(a[0]) * b[0];
    const limb q = limb(p) * inv;
    const u128 s = p + u128(q) * m[0];
    const limb cy = limb(s < p);
    const limb hi = limb(s >> 64);
    r[0] = (cy || hi >= m[0]) ? limb(hi - m[0]) : hi;
}

template <size_t N>
[[gnu::noinline]] void pow_fixed(const ctx &C, limb *r, const limb *a_mont, const limb *e, size_t en) noexcept {
    const size_t ebits = 64 * (en - 1) + size_t(64 - unsigned(__builtin_clzll(e[en - 1])));
    const unsigned w = ebits < 8 ? 1 : ebits < 24 ? 2 : ebits < 64 ? 3 : ebits < 192 ? 4 : 5;
    limb tbl[16][N];
    for (size_t i = 0; i < N; ++i) tbl[0][i] = a_mont[i];

    auto do_mul = [&](limb *dst, const limb *x, const limb *y) noexcept {
        if constexpr (N == 1) mul1_inline(dst, x, y, C.m, C.inv);
        else if constexpr (N == 2) sbn4_mont_mul_2(dst, x, y, C.m, C.inv);
        else if constexpr (N == 3) sbn4_mont_mul_3(dst, x, y, C.m, C.inv);
        else if constexpr (N == 4) sbn4_mont_mul_4(dst, x, y, C.m, C.inv);
        else if constexpr (N == 5) sbn4_mont_mul_5(dst, x, y, C.m, C.inv);
        else if constexpr (N == 6) sbn4_mont_mul_6(dst, x, y, C.m, C.inv);
        else if constexpr (N == 7) sbn4_mont_mul_7(dst, x, y, C.m, C.inv);
        else if constexpr (N == 8) sbn4_mont_mul_8(dst, x, y, C.m, C.inv);
        else kernel::mul_cios(dst, x, y, C.m, C.inv, N);
    };
    auto do_sqr = [&](limb *dst, const limb *x) noexcept {
        if constexpr (N == 1) mul1_inline(dst, x, x, C.m, C.inv);
        else if constexpr (N == 2) sbn4_mont_sqr_2(dst, x, C.m, C.inv);
        else if constexpr (N == 3) sbn4_mont_sqr_3(dst, x, C.m, C.inv);
        else if constexpr (N == 4) sbn4_mont_sqr_4(dst, x, C.m, C.inv);
        else if constexpr (N >= 5 && N <= 8) {
            limb t[2 * N];
            core::sqr_fixed[N - 1](t, x);
            if constexpr (N == 5) sbn4_mont_redc_5(dst, t, C.m, C.inv);
            else if constexpr (N == 6) sbn4_mont_redc_6(dst, t, C.m, C.inv);
            else if constexpr (N == 7) sbn4_mont_redc_7(dst, t, C.m, C.inv);
            else sbn4_mont_redc_8(dst, t, C.m, C.inv);
        } else {
            limb t[2 * N];
            core::sqr_basecase(t, x, N);
            kernel::redc(dst, t, C.m, C.inv, N);
        }
    };

    if (w > 1) {
        limb a2[N];
        do_sqr(a2, tbl[0]);
        const unsigned num_odd = 1u << (w - 1);
        for (unsigned k = 1; k < num_odd; ++k) do_mul(tbl[k], tbl[k - 1], a2);
    }

    auto bit = [&](size_t idx) noexcept -> unsigned { return unsigned((e[idx >> 6] >> (idx & 63)) & 1ull); };
    ptrdiff_t i = ptrdiff_t(ebits) - 1;
    limb acc[N];
    bool init_acc = false;
    while (i >= 0) {
        if (bit(size_t(i)) == 0) {
            do_sqr(acc, acc);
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
            for (size_t j = 0; j < N; ++j) acc[j] = tbl[idx][j];
            init_acc = true;
        } else {
            for (ptrdiff_t s = 0; s < win_len; ++s) do_sqr(acc, acc);
            do_mul(acc, acc, tbl[val >> 1]);
        }
        i = lo - 1;
    }
    for (size_t j = 0; j < N; ++j) r[j] = acc[j];
}

}  // namespace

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

void init(ctx &C, const limb *m, size_t n, bool need_r2) noexcept {
    SBN4_REQUIRE(n >= 1 && n <= max_limbs && m[n - 1] != 0 && (m[0] & 1) && (n > 1 || m[0] > 1),
                 "core::mont::init: odd M > 1, 1 <= n <= max_limbs, top limb nonzero");
    C.n = n;
    for (size_t i = 0; i < n; ++i) C.m[i] = m[i];
    for (size_t i = n; i < max_limbs; ++i) C.m[i] = 0;
    C.inv = limb(0) - core::binvert_limb(m[0]);

    if (n == 1) {
        const limb one0 = (limb(0) - m[0]) % m[0];
        C.one[0] = one0;
        for (size_t i = 1; i < max_limbs; ++i) C.one[i] = 0;
        if (need_r2) {
            const unsigned clz = unsigned(__builtin_clzll(m[0]));
            const limb dn = m[0] << clz;
            const limb rec = core::divword::reciprocal_2by1(dn);
            limb r_out = 0;
            (void)core::divword::div_2by1(r_out, one0 << clz, 0, dn, rec);
            C.r2[0] = r_out >> clz;
        } else {
            C.r2[0] = 0;
        }
        for (size_t i = 1; i < max_limbs; ++i) C.r2[i] = 0;
        return;
    }

    const unsigned lz = unsigned(__builtin_clzll(m[n - 1]));
    if (n >= 3 && (lz > 4 || need_r2)) {
        limb zeros[max_limbs]{};
        limb q[max_limbs]{};
        limb work[4 * max_limbs]{};
        if (lz <= 4) {
            core::sub_n(C.one, zeros, m, n);
            if (lz > 0) C.one[n - 1] &= (limb(1) << (64 - lz)) - 1;
            for (unsigned i = 0; i < lz; ++i) add(C, C.one, C.one, C.one);
        } else {
            std::memset(C.one, 0, n * sizeof(limb));
            C.one[0] = 1;
            core::div_school(q, C.one, zeros, n, m, n, work);
        }
        for (size_t i = n; i < max_limbs; ++i) C.one[i] = 0;
        if (need_r2) {
            std::memcpy(C.r2, C.one, n * sizeof(limb));
            core::div_school(q, C.r2, zeros, n, m, n, work);
            for (size_t i = n; i < max_limbs; ++i) C.r2[i] = 0;
        } else {
            for (size_t i = 0; i < max_limbs; ++i) C.r2[i] = 0;
        }
        return;
    }

    // n == 2 or (n >= 3 && lz <= 4 && !need_r2)
    limb zeros[max_limbs]{};
    core::sub_n(C.one, zeros, m, n);
    if (lz > 0) C.one[n - 1] &= (limb(1) << (64 - lz)) - 1;
    for (unsigned i = 0; i < lz; ++i) add(C, C.one, C.one, C.one);
    for (size_t i = n; i < max_limbs; ++i) C.one[i] = 0;

    if (!need_r2) {
        for (size_t i = 0; i < max_limbs; ++i) C.r2[i] = 0;
        return;
    }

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
    kernel::sqr_mont(r, a, C.m, C.inv, C.n);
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
    switch (n) {
    case 1: pow_fixed<1>(C, r, a_mont, e, en); return;
    case 2: pow_fixed<2>(C, r, a_mont, e, en); return;
    case 3: pow_fixed<3>(C, r, a_mont, e, en); return;
    case 4: pow_fixed<4>(C, r, a_mont, e, en); return;
    case 5: pow_fixed<5>(C, r, a_mont, e, en); return;
    case 6: pow_fixed<6>(C, r, a_mont, e, en); return;
    case 7: pow_fixed<7>(C, r, a_mont, e, en); return;
    case 8: pow_fixed<8>(C, r, a_mont, e, en); return;
    default: break;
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
