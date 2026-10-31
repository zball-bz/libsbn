/* jacobi_2.c

   THE FUNCTIONS IN THIS FILE ARE INTERNAL WITH MUTABLE INTERFACES.  IT IS ONLY
   SAFE TO REACH THEM THROUGH DOCUMENTED INTERFACES.  IN FACT, IT IS ALMOST
   GUARANTEED THAT THEY'LL CHANGE OR DISAPPEAR IN A FUTURE GNU MP RELEASE.

Copyright 1996, 1998, 2000-2004, 2008, 2010 Free Software Foundation, Inc.

This file is part of the GNU MP Library.

The GNU MP Library is free software; you can redistribute it and/or modify
it under the terms of either:

  * the GNU Lesser General Public License as published by the Free
    Software Foundation; either version 3 of the License, or (at your
    option) any later version.

or

  * the GNU General Public License as published by the Free Software
    Foundation; either version 2 of the License, or (at your option) any
    later version.

or both in parallel, as here.

The GNU MP Library is distributed in the hope that it will be useful, but
WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
for more details.

You should have received copies of the GNU General Public License and the
GNU Lesser General Public License along with the GNU MP Library.  If not,
see https://www.gnu.org/licenses/.  */

// The Jacobi symbol's word kernels and quotient state (docs/design/gcd.md section 5), through libsbn v3
// (src/kernels/x86v4ifma/jacobi_word.hpp, src/gcd/jacobi_state.hpp):
// - the one- and two-word terminals: the half-odd binary representation of GNU MP jacobi_2 methods 1 and 2 (the
//   generic width and the narrowing to one word are libsbn's);
// - jacobi_state: N. Moller's quotient-direction automaton (arXiv:1907.07795; libsbn's own code): the sign parity, both
//   complete operands mod 4 and the last reduction's direction, fed every committed quotient of the Euclidean
//   reduction (its low two bits), never a truncated head's low bits.
#pragma once
#include "core/gcd/odd.hpp"
#include <array>
#include <cstdint>

namespace sbn4::core::gcd {

struct jacobi_state {
    unsigned bits;  // bit 0 sign parity, bits 1-2 a mod 4, bits 3-4 b mod 4, bit 5 the last direction (1 at start)

    static constexpr unsigned transition(unsigned s, unsigned d, unsigned q) noexcept {
        unsigned e = s & 1, a = (s >> 1) & 3, b = (s >> 3) & 3, old = s >> 5;
        if (old != d && (a & b & 1))
            e ^= ((a - 1) * (b - 1) / 4) & 1;
        if (d) {
            if (b == 2)
                e ^= (q * (a - 1) / 2 + q * (q - 1) / 2) & 1;
            a = (a - q * b) & 3;
        } else {
            if (a == 2)
                e ^= (q * (b - 1) / 2 + q * (q - 1) / 2) & 1;
            b = (b - q * a) & 3;
        }
        return e | (a << 1) | (b << 3) | (d << 5);
    }
    // The state for the pair (a, b) with the symbol's sign parity `sign`.
    static constexpr jacobi_state initial(uint64_t a, uint64_t b, unsigned sign = 0) noexcept {
        return {sign | ((unsigned(a) & 3) << 1) | ((unsigned(b) & 3) << 3) | 32};
    }
    // a -= q b (d = 1) or b -= q a (d = 0).
    void operator()(unsigned d, uint64_t q) noexcept;
    // Which operand of the reduced pair is the numerator (the other the odd denominator).
    bool numerator_is_a() const noexcept { return bits & 32 ? bool(bits & 8) : !(bits & 2); }
    int sign() const noexcept { return 1 - 2 * int(bits & 1); }
};

inline constexpr auto jacobi_transitions = [] {
    std::array<uint8_t, 512> t{};
    for (unsigned s = 0; s < 64; ++s)
        for (unsigned d = 0; d < 2; ++d)
            for (unsigned q = 0; q < 4; ++q)
                t[(s << 3) | (d << 2) | q] = uint8_t(jacobi_state::transition(s, d, q));
    return t;
}();

inline void jacobi_state::operator()(unsigned d, uint64_t q) noexcept {
    bits = jacobi_transitions[(bits << 3) | (d << 2) | (q & 3)];
}

// The observer the Lehmer and Euclidean steps feed (core/gcd/head.hpp).
struct jacobi_observer {
    jacobi_state *s;
    void operator()(unsigned d, uint64_t q) const noexcept { (*s)(d, q); }
};

namespace detail {

template <class T>
inline unsigned jacobi_zeros(T a) noexcept {
    if constexpr (sizeof(T) == 8)
        return unsigned(__builtin_ctzll(a));
    else
        return uint64_t(a) ? unsigned(__builtin_ctzll(uint64_t(a))) : 64 + unsigned(__builtin_ctzll(uint64_t(a >> 64)));
}

// a, b denote the odd integers 2a + 1, 2b + 1 (below 2^(width - 1), so the difference's sign bit is a full-width swap
// mask); e the sign parity so far.
template <class T>
inline int jacobi_half(T a, T b, unsigned e) noexcept {
    if (!a || !b)
        return 1 - 2 * int(e & 1);
    do {
        if (a == b)
            return 0;
        if constexpr (sizeof(T) > 8)
            if (!((a | b) >> 63))
                return jacobi_half(uint64_t(a), uint64_t(b), e);
        const T delta = a - b, mask = T(0) - (delta >> (8 * sizeof(T) - 1));
        e ^= unsigned(mask & a & b);
        b += delta & mask;
        const unsigned shift = jacobi_zeros(delta) + 1;
        e ^= shift & unsigned(b ^ (b >> 1));
        a = ((delta ^ mask) - mask) >> shift;
    } while (a);
    return 1 - 2 * int(e & 1);
}

inline unsigned __int128 strip128(unsigned __int128 a, uint64_t b, unsigned &e) noexcept {
    const uint64_t lo = uint64_t(a), hi = uint64_t(a >> 64);
    unsigned shift;
    if (lo) {
        shift = unsigned(__builtin_ctzll(lo));
        a >>= shift;
    } else {
        shift = unsigned(__builtin_ctzll(hi));
        a = hi >> shift;
    }
    e ^= shift & unsigned((b >> 1) ^ (b >> 2));
    return a;
}

}  // namespace detail

// (a/b), b odd (one word).
inline int jacobi_word(uint64_t a, uint64_t b) noexcept {
    if (!a)
        return b == 1;
    const unsigned shift = detail::jacobi_zeros(a);
    const unsigned e = shift & unsigned((b >> 1) ^ (b >> 2));
    return detail::jacobi_half((a >> shift) >> 1, b >> 1, e);
}

// (a/b), b odd (two words): GMP jacobi_2's directional binary reduction while both have a high word (a nonzero low
// word bounds the shift below 64), then one word.
inline int jacobi_2(unsigned __int128 a, unsigned __int128 b) noexcept {
    using detail::strip128;
    if (!a)
        return b == 1;
    if (b == 1)
        return 1;
    unsigned e = 0;
    a = strip128(a, uint64_t(b), e);
    while ((a >> 64) && (b >> 64)) {
        while ((a >> 64) > (b >> 64))
            a = strip128(a - b, uint64_t(b), e);
        if ((a >> 64) == (b >> 64)) {
            if (a == b)
                return 0;
            if (uint64_t(a) < uint64_t(b)) {
                e ^= unsigned(a & b) >> 1;
                auto t = a;
                a = b;
                b = t;
            }
            a = strip128(a - b, uint64_t(b), e);
            break;
        }
        e ^= unsigned(a & b) >> 1;
        auto t = a;
        a = b;
        b = t;
    }
    if (b >> 64) {
        e ^= unsigned(a & b) >> 1;
        auto t = a;
        a = b;
        b = t;
    }
    const uint64_t den = uint64_t(b);
    if (den == 1)
        return 1 - 2 * int(e & 1);
    if (a >> 64) {
        const uint64_t words[2]{uint64_t(a), uint64_t(a >> 64)};
        a = odd_residue(words, 2, den);
        e ^= unsigned(den) >> 1;
    }
    return (1 - 2 * int(e & 1)) * jacobi_word(uint64_t(a), den);
}

}  // namespace sbn4::core::gcd
