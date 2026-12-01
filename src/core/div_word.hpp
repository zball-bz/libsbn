// SPDX-License-Identifier: LGPL-3.0-or-later
// Word division steps with a precomputed reciprocal (N. Moller, T. Granlund, "Improved division by invariant
// integers", IEEE Trans. Computers 60 (2011), algorithms 4, 5, 6; own code): the one- and two-limb divisors
// (core/div_short.hpp) and the schoolbook's quotient limbs (core/div_school.hpp).
#pragma once
#include <array>
#include <cstdint>

namespace sbn4::core::divword {

using limb = uint64_t;
using u128 = unsigned __int128;

inline limb hi(u128 x) noexcept { return limb(x >> 64); }

namespace detail {
constexpr std::array<uint16_t, 256> make_recip_table() noexcept {
    std::array<uint16_t, 256> t{};
    for (unsigned i = 0; i < 256; ++i) t[i] = uint16_t(((1u << 19) - 3u * (1u << 8)) / (256u + i));
    return t;
}
inline constexpr auto recip_table = make_recip_table();
}  // namespace detail

// v = floor((B^2 - 1) / d) - B, d normalized (its top bit set); Moller-Granlund 2011 Algorithm 2 (no __udivti3).
inline limb reciprocal_2by1(limb d) noexcept {
    const limb d0 = d & 1;
    const limb d9 = d >> 55;
    const limb d40 = (d >> 24) + 1;
    const limb d63 = (d >> 1) + d0;
    const limb v0 = detail::recip_table[d9 - 256];
    const limb v1 = (v0 << 11) - ((v0 * v0 * d40) >> 40) - 1;
    const limb v2 = (v1 << 13) + ((v1 * ((limb(1) << 60) - v1 * d40)) >> 47);
    const limb e = (limb(0) - v2 * d63) + ((v2 >> 1) & (limb(0) - d0));
    const limb v3 = (v2 << 31) + limb((u128(v2) * e) >> 65);
    const u128 rem = ((u128(~d) << 64) | ~limb(0)) - u128(v3) * d;
    return v3 + limb(rem >= d);
}

// v = floor((B^3 - 1) / (d1 B + d0)) - B, d1 normalized (Moller-Granlund algorithm 6).
inline limb reciprocal_3by2(limb d1, limb d0) noexcept {
    limb v = reciprocal_2by1(d1), p = d1 * v + d0;
    if (p < d0) {
        --v;
        if (p >= d1) --v, p -= d1;
        p -= d1;
    }
    const u128 t = u128(v) * d0;
    const limb t1 = hi(t), t0 = limb(t);
    p += t1;
    if (p < t1) {
        --v;
        if (p > d1 || (p == d1 && t0 >= d0)) --v;
    }
    return v;
}

// The quotient limb of (u1 B + u0) / d and r its remainder: d normalized, v its reciprocal, u1 < d (algorithm 4).
inline limb div_2by1(limb &r, limb u1, limb u0, limb d, limb v) noexcept {
    const u128 p = u128(v) * u1 + ((u128(u1 + 1) << 64) | u0);
    limb q = hi(p), x = u0 - q * d;
    const limb m = -limb(x > limb(p));
    q += m;
    x += m & d;
    if (x >= d) [[unlikely]] ++q, x -= d;
    r = x;
    return q;
}

// The quotient limb of (u2 B^2 + u1 B + u0) / D and (r1, r0) its remainder: D = d1 B + d0 normalized, v its 3/2
// reciprocal, u2 B + u1 < D (algorithm 5).
inline limb div_3by2(limb &r1, limb &r0, limb u2, limb u1, limb u0, limb d1, limb d0, limb v) noexcept {
    const u128 p = u128(v) * u2 + ((u128(u2) << 64) | u1), D = (u128(d1) << 64) | d0;
    limb q = hi(p);
    u128 x = ((u128(u1 - q * d1) << 64) | u0) - u128(d0) * q - D;
    ++q;
    const limb m = -limb(hi(x) >= limb(p));
    q += m;
    x += ((u128(d1 & m) << 64) | (d0 & m));
    if (x >= D) [[unlikely]] ++q, x -= D;
    r1 = hi(x), r0 = limb(x);
    return q;
}

}  // namespace sbn4::core::divword
