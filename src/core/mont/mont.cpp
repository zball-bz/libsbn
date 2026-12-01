// SPDX-License-Identifier: LGPL-3.0-or-later
// Fixed-width scalar Montgomery arithmetic up to 16 limbs (1024 bits), zero heap allocation.
#include "core/mont/mont.hpp"
#include "core/bdiv.hpp"
#include "core/div_school.hpp"
#include "core/div_word.hpp"
#include "core/u52/u52.hpp"
#include <cstring>

namespace sbn4::core::mont {
namespace {

using u128 = unsigned __int128;

[[gnu::always_inline]] inline void mul1_inline(limb *r, const limb *a, const limb *b, const limb *m,
                                               limb inv) noexcept {
    const u128 p = u128(a[0]) * b[0];
    const limb q = limb(p) * inv;
    const u128 s = p + u128(q) * m[0];
    const limb cy = limb(s < p);
    const limb hi = limb(s >> 64);
    r[0] = (cy || hi >= m[0]) ? limb(hi - m[0]) : hi;
}

template <size_t N>
[[gnu::always_inline]] inline void mont_mul_n(limb *dst, const limb *x, const limb *y, const limb *m,
                                              limb inv) noexcept {
    if constexpr (N == 1) mul1_inline(dst, x, y, m, inv);
    else if constexpr (N == 3) sbn4_mont_mul_3(dst, x, y, m, inv);
    else if constexpr (N == 4) sbn4_mont_mul_4(dst, x, y, m, inv);
    else if constexpr (N == 5) sbn4_mont_mul_5(dst, x, y, m, inv);
    else if constexpr (N == 6) sbn4_mont_mul_6(dst, x, y, m, inv);
    else if constexpr (N == 7) sbn4_mont_mul_7(dst, x, y, m, inv);
    else if constexpr (N == 8) sbn4_mont_mul_8(dst, x, y, m, inv);
    else if constexpr (N == 9) sbn4_mont_mul_9(dst, x, y, m, inv);
    else if constexpr (N == 10) sbn4_mont_mul_10(dst, x, y, m, inv);
    else if constexpr (N == 11) sbn4_mont_mul_11(dst, x, y, m, inv);
    else if constexpr (N == 12) sbn4_mont_mul_12(dst, x, y, m, inv);
    else {
        limb t[2 * N];
        core::mul_u52(t, x, N, y, N);
        if constexpr (N == 13) sbn4_mont_redc_13(dst, t, m, inv);
        else if constexpr (N == 14) sbn4_mont_redc_14(dst, t, m, inv);
        else if constexpr (N == 15) sbn4_mont_redc_15(dst, t, m, inv);
        else sbn4_mont_redc_16(dst, t, m, inv);
    }
}

template <size_t N>
[[gnu::always_inline]] inline void mont_sqr_n(limb *dst, const limb *x, const limb *m, limb inv) noexcept {
    if constexpr (N == 1) mul1_inline(dst, x, x, m, inv);
    else if constexpr (N == 3) sbn4_mont_sqr_3(dst, x, m, inv);
    else if constexpr (N == 4) sbn4_mont_sqr_4(dst, x, m, inv);
    else {
        limb t[2 * N];
        if constexpr (N <= 8) core::sqr_fixed[N - 1](t, x);
        else if constexpr (N == 9) sbn4_sqr_9(t, x);
        else if constexpr (N == 10) sbn4_sqr_10(t, x);
        else if constexpr (N == 11) sbn4_sqr_11(t, x);
        else if constexpr (N == 12) sbn4_sqr_12(t, x);
        else if constexpr (N == 13) sbn4_sqr_13(t, x);
        else if constexpr (N == 14) sbn4_sqr_14(t, x);
        else if constexpr (N == 15) sbn4_sqr_15(t, x);
        else sbn4_sqr_16(t, x);

        if constexpr (N == 5) sbn4_mont_redc_5(dst, t, m, inv);
        else if constexpr (N == 6) sbn4_mont_redc_6(dst, t, m, inv);
        else if constexpr (N == 7) sbn4_mont_redc_7(dst, t, m, inv);
        else if constexpr (N == 8) sbn4_mont_redc_8(dst, t, m, inv);
        else if constexpr (N == 9) sbn4_mont_redc_9(dst, t, m, inv);
        else if constexpr (N == 10) sbn4_mont_redc_10(dst, t, m, inv);
        else if constexpr (N == 11) sbn4_mont_redc_11(dst, t, m, inv);
        else if constexpr (N == 12) sbn4_mont_redc_12(dst, t, m, inv);
        else if constexpr (N == 13) sbn4_mont_redc_13(dst, t, m, inv);
        else if constexpr (N == 14) sbn4_mont_redc_14(dst, t, m, inv);
        else if constexpr (N == 15) sbn4_mont_redc_15(dst, t, m, inv);
        else sbn4_mont_redc_16(dst, t, m, inv);
    }
}

template <size_t N>
[[gnu::noinline]] void pow_fixed(const ctx &C, limb *r, const limb *a_mont, const limb *e, size_t en) noexcept {
    static_assert(N == 1 || (N >= 3 && N <= max_limbs));
    const size_t ebits = 64 * (en - 1) + size_t(64 - unsigned(__builtin_clzll(e[en - 1])));
    const unsigned w = ebits < 8 ? 1 : ebits < 24 ? 2 : ebits < 64 ? 3 : ebits < 192 ? 4 : 5;
    limb tbl[16][N];
    for (size_t i = 0; i < N; ++i) tbl[0][i] = a_mont[i];

    if (w > 1) {
        limb a2[N];
        mont_sqr_n<N>(a2, tbl[0], C.m, C.inv);
        const unsigned num_odd = 1u << (w - 1);
        for (unsigned k = 1; k < num_odd; ++k) mont_mul_n<N>(tbl[k], tbl[k - 1], a2, C.m, C.inv);
    }

    auto get_bits = [&](size_t lo, unsigned len) noexcept -> unsigned {
        const size_t wi = lo >> 6;
        const unsigned sh = unsigned(lo & 63);
        uint64_t v = e[wi] >> sh;
        if (sh + len > 64 && wi + 1 < en) v |= e[wi + 1] << (64 - sh);
        return unsigned(v) & ((1u << len) - 1u);
    };

    ptrdiff_t i = ptrdiff_t(ebits) - 1;
    limb acc[N];
    bool init_acc = false;
    while (i >= 0) {
        if (((e[size_t(i) >> 6] >> (size_t(i) & 63)) & 1ull) == 0) {
            mont_sqr_n<N>(acc, acc, C.m, C.inv);
            --i;
            continue;
        }
        ptrdiff_t lo = i - ptrdiff_t(w) + 1;
        if (lo < 0) lo = 0;
        const unsigned raw_len = unsigned(i - lo + 1);
        const unsigned raw = get_bits(size_t(lo), raw_len);
        const unsigned tz = unsigned(__builtin_ctz(raw));
        const unsigned val = raw >> tz;
        const unsigned win_len = raw_len - tz;
        if (!init_acc) {
            const unsigned idx = val >> 1;
            for (size_t j = 0; j < N; ++j) acc[j] = tbl[idx][j];
            init_acc = true;
        } else {
            for (unsigned s = 0; s < win_len; ++s) mont_sqr_n<N>(acc, acc, C.m, C.inv);
            mont_mul_n<N>(acc, acc, tbl[val >> 1], C.m, C.inv);
        }
        i = lo + ptrdiff_t(tz) - 1;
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

    if (n == 2) {
        const limb m0 = m[0], m1 = m[1];
        const unsigned lz = unsigned(__builtin_clzll(m1));
        if (lz == 0) {
            const u128 M = (u128(m1) << 64) | m0;
            const u128 one_u = u128(0) - M;
            const limb o0 = limb(one_u), o1 = limb(one_u >> 64);
            C.one[0] = o0;
            C.one[1] = o1;
            for (size_t i = 2; i < max_limbs; ++i) C.one[i] = 0;
            if (need_r2) {
                const limb v = core::divword::reciprocal_3by2(m1, m0);
                limb r1 = o1, r0 = o0;
                (void)core::divword::div_3by2(r1, r0, r1, r0, 0, m1, m0, v);
                (void)core::divword::div_3by2(r1, r0, r1, r0, 0, m1, m0, v);
                C.r2[0] = r0;
                C.r2[1] = r1;
                for (size_t i = 2; i < max_limbs; ++i) C.r2[i] = 0;
            } else {
                for (size_t i = 0; i < max_limbs; ++i) C.r2[i] = 0;
            }
            return;
        }
        const limb d1 = (m1 << lz) | (m0 >> (64 - lz));
        const limb d0 = m0 << lz;
        const limb v = core::divword::reciprocal_3by2(d1, d0);
        limb r1 = 0, r0 = 0;
        (void)core::divword::div_3by2(r1, r0, limb(1) << lz, 0, 0, d1, d0, v);
        C.one[0] = (r0 >> lz) | (r1 << (64 - lz));
        C.one[1] = r1 >> lz;
        for (size_t i = 2; i < max_limbs; ++i) C.one[i] = 0;
        if (need_r2) {
            (void)core::divword::div_3by2(r1, r0, r1, r0, 0, d1, d0, v);
            (void)core::divword::div_3by2(r1, r0, r1, r0, 0, d1, d0, v);
            C.r2[0] = (r0 >> lz) | (r1 << (64 - lz));
            C.r2[1] = r1 >> lz;
            for (size_t i = 2; i < max_limbs; ++i) C.r2[i] = 0;
        } else {
            for (size_t i = 0; i < max_limbs; ++i) C.r2[i] = 0;
        }
        return;
    }

    const unsigned lz = unsigned(__builtin_clzll(m[n - 1]));
    if (lz > 4 || need_r2) {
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

    // n >= 3 && lz <= 4 && !need_r2
    limb zeros[max_limbs]{};
    core::sub_n(C.one, zeros, m, n);
    if (lz > 0) C.one[n - 1] &= (limb(1) << (64 - lz)) - 1;
    for (unsigned i = 0; i < lz; ++i) add(C, C.one, C.one, C.one);
    for (size_t i = n; i < max_limbs; ++i) C.one[i] = 0;
    for (size_t i = 0; i < max_limbs; ++i) C.r2[i] = 0;
}

void add(const ctx &C, limb *r, const limb *a, const limb *b) noexcept {
    const size_t n = C.n;
    if (n == 1) {
        const limb av = a[0], bv = b[0], mv = C.m[0];
        const limb s = av + bv;
        const bool cy = s < av;
        r[0] = (cy || s >= mv) ? limb(s - mv) : s;
        return;
    }
    if (n == 2) {
        const u128 A = (u128(a[1]) << 64) | a[0];
        const u128 B = (u128(b[1]) << 64) | b[0];
        const u128 M = (u128(C.m[1]) << 64) | C.m[0];
        const u128 S = A + B;
        const bool cy = S < A;
        const u128 R = (cy || S >= M) ? (S - M) : S;
        r[0] = limb(R);
        r[1] = limb(R >> 64);
        return;
    }
    const limb cy = core::add_n(r, a, b, n);
    if (cy || cmp(r, C.m, n) >= 0) core::sub_n(r, r, C.m, n);
}

void sub(const ctx &C, limb *r, const limb *a, const limb *b) noexcept {
    const size_t n = C.n;
    if (n == 1) {
        const limb av = a[0], bv = b[0], mv = C.m[0];
        const limb d = av - bv;
        r[0] = av < bv ? limb(d + mv) : d;
        return;
    }
    if (n == 2) {
        const u128 A = (u128(a[1]) << 64) | a[0];
        const u128 B = (u128(b[1]) << 64) | b[0];
        const u128 M = (u128(C.m[1]) << 64) | C.m[0];
        const u128 D = A - B;
        const u128 R = A < B ? (D + M) : D;
        r[0] = limb(R);
        r[1] = limb(R >> 64);
        return;
    }
    const limb br = core::sub_n(r, a, b, n);
    if (br) core::add_n(r, r, C.m, n);
}

void neg(const ctx &C, limb *r, const limb *a) noexcept {
    const size_t n = C.n;
    if (n == 1) {
        r[0] = a[0] ? limb(C.m[0] - a[0]) : 0;
        return;
    }
    if (n == 2) {
        const u128 A = (u128(a[1]) << 64) | a[0];
        if (A == 0) {
            r[0] = 0;
            r[1] = 0;
            return;
        }
        const u128 M = (u128(C.m[1]) << 64) | C.m[0];
        const u128 D = M - A;
        r[0] = limb(D);
        r[1] = limb(D >> 64);
        return;
    }
    if (is_zero(a, n)) {
        for (size_t i = 0; i < n; ++i) r[i] = 0;
        return;
    }
    core::sub_n(r, C.m, a, n);
}

void halve(const ctx &C, limb *r, const limb *a) noexcept {
    const size_t n = C.n;
    if (n == 1) {
        const limb av = a[0];
        const limb s = (av & 1) ? limb(av + C.m[0]) : av;
        const limb cy = (av & 1) && s < av;
        r[0] = (s >> 1) | (cy << 63);
        return;
    }
    if (n == 2) {
        const u128 A = (u128(a[1]) << 64) | a[0];
        const u128 M = (u128(C.m[1]) << 64) | C.m[0];
        const bool odd = (a[0] & 1) != 0;
        const u128 S = odd ? (A + M) : A;
        const limb cy = odd && S < A;
        const u128 R = (S >> 1) | (u128(cy) << 127);
        r[0] = limb(R);
        r[1] = limb(R >> 64);
        return;
    }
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
    if (n == 1) {
        const limb q = a[0] * C.inv;
        const u128 s = u128(a[0]) + u128(q) * C.m[0];
        const limb hi = limb(s >> 64);
        r[0] = hi >= C.m[0] ? limb(hi - C.m[0]) : hi;
        return;
    }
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
    case 2: kernel::pow_mont_2(r, a_mont, e, en, C.m, C.inv); return;
    case 3: pow_fixed<3>(C, r, a_mont, e, en); return;
    case 4: pow_fixed<4>(C, r, a_mont, e, en); return;
    case 5: pow_fixed<5>(C, r, a_mont, e, en); return;
    case 6: pow_fixed<6>(C, r, a_mont, e, en); return;
    case 7: pow_fixed<7>(C, r, a_mont, e, en); return;
    case 8: pow_fixed<8>(C, r, a_mont, e, en); return;
    case 9: pow_fixed<9>(C, r, a_mont, e, en); return;
    case 10: pow_fixed<10>(C, r, a_mont, e, en); return;
    case 11: pow_fixed<11>(C, r, a_mont, e, en); return;
    case 12: pow_fixed<12>(C, r, a_mont, e, en); return;
    case 13: pow_fixed<13>(C, r, a_mont, e, en); return;
    case 14: pow_fixed<14>(C, r, a_mont, e, en); return;
    case 15: pow_fixed<15>(C, r, a_mont, e, en); return;
    case 16: pow_fixed<16>(C, r, a_mont, e, en); return;
    default: SBN4_INVARIANT(false, "core::mont::pow: n in [1, 16]");
    }
}

}  // namespace sbn4::core::mont
