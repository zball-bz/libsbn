// SPDX-License-Identifier: LGPL-3.0-or-later
// The per-lane constants of the 8-lane Montgomery rings (nt/lanes.hpp; docs/design/factor.md 3.2), shared by the
// kernel (nt/avx512/lanes.hpp) and the portable reference: each lane l has its own odd modulus n_l below 2^(52 D)
// (lazy rings: below 2^(52 D - 2)), D = 1 or 2 digits of 52 bits, R = 2^(52 D). Digits are lane-major per digit:
// x.d[j][l] is digit j of lane l. Unused lanes take n = 1 (every value 0).
#pragma once
#include "nt/word.hpp"
#include <cstdint>

namespace sbn4::nt {

inline constexpr uint64_t digit_mask = (uint64_t(1) << 52) - 1;

template <unsigned D>
struct lane_moduli {
    static_assert(D == 1 || D == 2);
    uint64_t n[D][8];     // n's digits
    uint64_t N[D][8];     // what add and sub reduce by: n (strict rings), 2 n (lazy rings: values in [0, 2 n))
    uint64_t ninv[8];     // -n^-1 mod 2^52
    uint64_t one[D][8];   // R mod n: 1 in Montgomery form
};

// R mod n for odd n < R = 2^(52 D): the quotient's double estimate (within 5 of floor(R / n) for n >= 2^50: two
// roundings of 2^-53 on a quotient below 2^54), the remainder from it corrected by whole n; small n (dummy lanes) by
// division
template <unsigned D>
inline u128 r_mod(u128 n) noexcept {
    if (n == 1) return 0;
    if (D == 1 || n >> 50 == 0) {
        if (D == 1) {
            const uint64_t m = uint64_t(n), q = uint64_t(0x1p52 / double(m));
            int64_t r = int64_t((uint64_t(1) << 52) - q * m);
            while (r < 0) r += int64_t(m);
            while (r >= int64_t(m)) r -= int64_t(m);
            return u128(r);
        }
        return (u128(1) << 104) % n;
    }
    using i128 = __int128;
    const uint64_t q = uint64_t(0x1p104 / double(n));
    i128 r = i128(u128(1) << 104) - i128(u128(q) * n);
    while (r < 0) r += i128(n);
    while (r >= i128(n)) r -= i128(n);
    return u128(r);
}

// n[0 .. 8) odd, below 2^(52 D) (Lazy: 2^(52 D - 2)); false (and nothing set) otherwise
template <unsigned D, bool Lazy>
bool lane_setup(const u128 *n, lane_moduli<D> &c) noexcept {
    constexpr unsigned bits = 52 * D - (Lazy ? 2 : 0);
    for (unsigned l = 0; l < 8; ++l)
        if (!(n[l] & 1) || (n[l] >> bits)) return false;
    for (unsigned l = 0; l < 8; ++l) {
        const u128 m = n[l], twice = Lazy ? 2 * m : m;
        const u128 one = r_mod<D>(m);
        for (unsigned j = 0; j < D; ++j) {
            c.n[j][l] = uint64_t(m >> (52 * j)) & digit_mask;
            c.N[j][l] = uint64_t(twice >> (52 * j)) & digit_mask;
            c.one[j][l] = uint64_t(one >> (52 * j)) & digit_mask;
        }
        c.ninv[l] = (uint64_t(0) - binvert(uint64_t(m))) & digit_mask;
    }
    return true;
}

// every lane modulo the same odd n below 2^(52 D) (Lazy: 2^(52 D - 2)): one lane's constants, copied; inv = n^-1 mod
// 2^64 when the caller has it (its low 52 bits are n^-1 mod 2^52), else 0 (computed here)
template <unsigned D, bool Lazy>
bool lane_setup_same(u128 n, lane_moduli<D> &c, uint64_t inv = 0) noexcept {
    constexpr unsigned bits = 52 * D - (Lazy ? 2 : 0);
    if (!(n & 1) || (n >> bits)) return false;
    const u128 twice = Lazy ? 2 * n : n;
    const u128 one = r_mod<D>(n);
    const uint64_t ninv = (uint64_t(0) - (inv ? inv : binvert(uint64_t(n)))) & digit_mask;
    for (unsigned l = 0; l < 8; ++l) {
        for (unsigned j = 0; j < D; ++j) {
            c.n[j][l] = uint64_t(n >> (52 * j)) & digit_mask;
            c.N[j][l] = uint64_t(twice >> (52 * j)) & digit_mask;
            c.one[j][l] = uint64_t(one >> (52 * j)) & digit_mask;
        }
        c.ninv[l] = ninv;
    }
    return true;
}

// R^2 mod n for R = 2^(52 D) from n's 64-bit Montgomery constants (n < 2^64; M.r2 = 2^128 mod n): mul(x, y) = x y
// 2^-64, so 2^104 = mul(2^128, 2^40) and 2^208 = mul(mul(2^128, 2^128), mul(2^128, 2^16)); three products instead of
// the ring's squarings
template <unsigned D>
inline uint64_t r_squared_mont(const mont64 &M) noexcept {
    if constexpr (D == 1) {
        return M.mul(M.r2, M.n >> 40 ? uint64_t(1) << 40 : (uint64_t(1) << 40) % M.n);   // 2^104
    } else {
        return M.mul(M.mul(M.r2, M.r2), M.mul(M.r2, uint64_t(1) << 16));   // 2^192 2^80 2^-64
    }
}

// R^2 mod n in every lane, canonical: 2^(52 D) in Montgomery form, from 2 = one + one by squarings and doublings
// (left to right over the bits of 52 D); the ring's own operations, so the kernel and the reference agree.
template <class Ring>
typename Ring::value ring_r_squared(const Ring &r) noexcept {
    constexpr unsigned E = 52 * Ring::digits;
    typename Ring::value x = r.add(r.one, r.one);
    for (int i = 30 - __builtin_clz(E); i >= 0; --i) {
        x = r.sqr(x);
        if (E >> i & 1) x = r.add(x, x);
    }
    return r.canonical(x);
}

}  // namespace sbn4::nt
