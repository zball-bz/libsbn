// SPDX-License-Identifier: LGPL-3.0-or-later
// Division by a one- or two-limb divisor (core/div_short.hpp).
#include "core/div_short.hpp"
#include "common/check.hpp"

namespace sbn4::core {

namespace {

using u128 = unsigned __int128;

inline limb hi(u128 x) noexcept { return limb(x >> 64); }

// v = floor((B^2 - 1) / d) - B, d normalized (its top bit set).
limb reciprocal_2by1(limb d) noexcept { return limb(((u128(~d) << 64) | ~limb(0)) / d); }

// v = floor((B^3 - 1) / (d1 B + d0)) - B, d1 normalized (Moller-Granlund algorithm 6).
limb reciprocal_3by2(limb d1, limb d0) noexcept {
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

// The normalized divisor (shifted left by c bits) and its reciprocal.
struct divisor {
    limb d1, d0, v;   // one limb: d0 and its 2/1 reciprocal (d1 unused)
    unsigned c;
    size_t dn;
};

// One quotient limb: the remainder (r1, r0) (r0 alone for one limb, DN = 1) and the next shifted dividend limb u.
template <size_t DN> inline limb step(const divisor &D, limb &r1, limb &r0, limb u) noexcept {
    if constexpr (DN == 1) return div_2by1(r0, r0, u, D.d0, D.v);
    else return div_3by2(r1, r0, r1, r0, u, D.d1, D.d0, D.v);
}

// (a b) mod D, a and b remainders (below D).
inline void mulmod(const divisor &D, limb &a1, limb &a0, limb b1, limb b0) noexcept {
    if (D.dn == 1) {
        const u128 p = u128(a0) * b0;
        (void)div_2by1(a0, hi(p), limb(p), D.d0, D.v);
        return;
    }
    // the four-limb product, its top two limbs below D, then two 3/2 steps
    const u128 ll = u128(a0) * b0, lh = u128(a0) * b1, hl = u128(a1) * b0, hh = u128(a1) * b1;
    const u128 mid = u128(hi(ll)) + limb(lh) + limb(hl);
    const limb p0 = limb(ll), p1 = limb(mid);
    const u128 top = hh + hi(lh) + hi(hl) + hi(mid);
    limb s1, s0;
    (void)div_3by2(s1, s0, hi(top), limb(top), p1, D.d1, D.d0, D.v);
    (void)div_3by2(a1, a0, s1, s0, p0, D.d1, D.d0, D.v);
}

// The zero tail q[0 .. s) from the remainder (r1, r0), in J chains: chain j takes the S = s / J limbs
// below position s - j S from its remainder r B^(jS) mod D; the last one goes on to position 0 and leaves the remainder.
template <size_t J, size_t DN> void zero_chains(const divisor &D, limb *q, size_t s, limb &r1, limb &r0) noexcept {
    const size_t S = s / J;
    limb c1[J], c0[J];
    c1[0] = r1, c0[0] = r0;
    // X = B^S mod D (B mod D: one limb, the 2/1 remainder of B; two limbs, B itself), by squaring from the top bit
    limb x1 = 0, x0 = 1, b1, b0;
    if (D.dn == 1) {
        b1 = 0;
        (void)div_2by1(b0, 1, 0, D.d0, D.v);
    } else {
        b1 = 1, b0 = 0;
    }
    for (int bit = 63 - __builtin_clzll(S); bit >= 0; --bit) {
        mulmod(D, x1, x0, x1, x0);
        if ((S >> bit) & 1) mulmod(D, x1, x0, b1, b0);
    }
    for (size_t j = 1; j < J; ++j) c1[j] = c1[j - 1], c0[j] = c0[j - 1], mulmod(D, c1[j], c0[j], x1, x0);
    limb *top = q + s;
    for (size_t i = 1; i <= S; ++i) {
#pragma clang loop unroll(full)
        for (size_t j = 0; j < J; ++j) top[-ptrdiff_t(j * S + i)] = step<DN>(D, c1[j], c0[j], 0);
    }
    r1 = c1[J - 1], r0 = c0[J - 1];
    for (size_t i = s - J * S; i-- > 0;) q[i] = step<DN>(D, r1, r0, 0);
}

// The quotient of the shifted dividend (core/div_short.hpp div_short), the remainder (r1, r0) shifted by D.c.
template <size_t DN> void run(const divisor &D, limb *q, limb &r1, limb &r0, const limb *n, size_t nn, size_t s) noexcept {
    const unsigned c = D.c, cc = 64 - c;   // shifts by cc only where c > 0
    // the dividend shifted by c: its top bits join the remainder, each limb takes the next one's
    if (nn && c) r0 |= n[nn - 1] >> cc;
    for (size_t i = nn; i-- > 0;) q[s + i] = step<DN>(D, r1, r0, c && i ? n[i] << c | n[i - 1] >> cc : n[i] << c);
    if (s >= (DN == 1 ? div_short_chains_min1 : div_short_chains_min2)) zero_chains<DN == 1 ? div_short_chains1 : div_short_chains2, DN>(D, q, s, r1, r0);
    else
        for (size_t i = s; i-- > 0;) q[i] = step<DN>(D, r1, r0, 0);
}

}  // namespace

void div_short(limb *q, limb *r, const limb *n, size_t nn, size_t s, const limb *d, size_t dn) noexcept {
    SBN4_REQUIRE((dn == 1 || dn == 2) && d[dn - 1] != 0, "div_short: a one- or two-limb divisor");
    divisor D{};
    D.dn = dn;
    D.c = unsigned(__builtin_clzll(d[dn - 1]));
    const unsigned c = D.c, cc = 64 - c;   // shifts by cc only where c > 0
    limb r1 = 0, r0;
    if (dn == 1) {
        SBN4_REQUIRE(r[0] < d[0], "div_short: the remainder in below the divisor");
        D.d0 = d[0] << c;
        D.v = reciprocal_2by1(D.d0);
        r0 = r[0] << c;
    } else {
        SBN4_REQUIRE(r[1] < d[1] || (r[1] == d[1] && r[0] < d[0]), "div_short: the remainder in below the divisor");
        D.d1 = c ? d[1] << c | d[0] >> cc : d[1];
        D.d0 = d[0] << c;
        D.v = reciprocal_3by2(D.d1, D.d0);
        r1 = c ? r[1] << c | r[0] >> cc : r[1];
        r0 = r[0] << c;
    }
    if (dn == 1) run<1>(D, q, r1, r0, n, nn, s);
    else run<2>(D, q, r1, r0, n, nn, s);
    if (dn == 1) {
        r[0] = r0 >> c;
    } else {
        r[0] = c ? r0 >> c | r1 << cc : r0;
        r[1] = r1 >> c;
    }
}

}  // namespace sbn4::core
