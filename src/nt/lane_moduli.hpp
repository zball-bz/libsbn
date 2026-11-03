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

// n[0 .. 8) odd, below 2^(52 D) (Lazy: 2^(52 D - 2)); false (and nothing set) otherwise
template <unsigned D, bool Lazy>
bool lane_setup(const u128 *n, lane_moduli<D> &c) noexcept {
    constexpr unsigned bits = 52 * D - (Lazy ? 2 : 0);
    for (unsigned l = 0; l < 8; ++l)
        if (!(n[l] & 1) || (n[l] >> bits)) return false;
    for (unsigned l = 0; l < 8; ++l) {
        const u128 m = n[l], twice = Lazy ? 2 * m : m;
        const u128 one = D == 1 ? u128((uint64_t(1) << 52) % uint64_t(m)) : (u128(1) << 104) % m;
        for (unsigned j = 0; j < D; ++j) {
            c.n[j][l] = uint64_t(m >> (52 * j)) & digit_mask;
            c.N[j][l] = uint64_t(twice >> (52 * j)) & digit_mask;
            c.one[j][l] = uint64_t(one >> (52 * j)) & digit_mask;
        }
        c.ninv[l] = (uint64_t(0) - binvert(uint64_t(m))) & digit_mask;
    }
    return true;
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
