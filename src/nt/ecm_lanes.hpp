// SPDX-License-Identifier: LGPL-3.0-or-later
// ECM on the 8-lane rings (nt/lanes.hpp; docs/design/factor.md 3.5, 4.4): x-only arithmetic on Montgomery curves
// B y^2 = x^3 + (A / C) x^2 + x in projective (X : Z), every lane its own curve modulo the same n; the curve enters
// as (A24 : C24) = (A + 2 C : 4 C), so no inversion is needed (one product more per doubling than an affine a24).
//   xdbl: [2]P, 4M + 2S (Costello and Smith): X = C24 (X - Z)^2 (X + Z)^2, Z = 4XZ (C24 (X - Z)^2 + A24 4XZ) with
//     4XZ = (X + Z)^2 - (X - Z)^2;
//   xadd: P + Q from P - Q = (X1 : Z1), 4M + 2S: U = (X2 - Z2)(X3 + Z3), W = (X2 + Z2)(X3 - Z3), X = Z1 (U + W)^2,
//     Z = X1 (U - W)^2;
//   ladder: [k]P for k given by its bits (top first), (R0, R1) = ([m]P, [m + 1]P) with difference P;
//   suyama: the curve and point of Suyama's parametrization for sigma per lane: u = sigma^2 - 5, v = 4 sigma,
//     (X : Z) = (u^3 : v^3), (A + 2) / 4 = (v - u)^3 (3 u + v) / (16 u^3 v) as (A24 : C24).
// V vectors run interleaved (independent curves, for the pipelines).
#pragma once
#include "nt/lanes.hpp"
#include "nt/prime_lanes.hpp"
#include <cstdint>

namespace sbn4::nt {

template <class Ring>
struct xpoint {
    typename Ring::value X, Z;
};

template <class Ring>
[[gnu::always_inline]] inline xpoint<Ring> xdbl(const Ring &r, const xpoint<Ring> &P, const typename Ring::value &A24,
                                                 const typename Ring::value &C24) noexcept {
    const auto s2 = r.sqr(r.add(P.X, P.Z)), d2 = r.sqr(r.sub(P.X, P.Z));
    const auto t = r.sub(s2, d2), cd = r.mul(C24, d2);
    return {r.mul(cd, s2), r.mul(t, r.add(cd, r.mul(A24, t)))};
}

template <class Ring>
[[gnu::always_inline]] inline xpoint<Ring> xadd(const Ring &r, const xpoint<Ring> &P2, const xpoint<Ring> &P3,
                                                 const xpoint<Ring> &D) noexcept {
    const auto u = r.mul(r.sub(P2.X, P2.Z), r.add(P3.X, P3.Z)), w = r.mul(r.add(P2.X, P2.Z), r.sub(P3.X, P3.Z));
    return {r.mul(D.Z, r.sqr(r.add(u, w))), r.mul(D.X, r.sqr(r.sub(u, w)))};
}

// [k]P for k = bits[0 .. nbits) (64-bit words, little-endian), k >= 1; R0 and R1 = [k]P, [k + 1]P
template <class Ring, unsigned V>
void ladder(const Ring &r, xpoint<Ring> (&R0)[V], xpoint<Ring> (&R1)[V], const xpoint<Ring> (&P)[V],
            const typename Ring::value (&A24)[V], const typename Ring::value (&C24)[V], const uint64_t *k,
            unsigned nbits) noexcept {
    for (unsigned v = 0; v < V; ++v) R0[v] = P[v], R1[v] = xdbl(r, P[v], A24[v], C24[v]);
    for (int i = int(nbits) - 2; i >= 0; --i) {
        const bool bit = k[i >> 6] >> (i & 63) & 1;
        for (unsigned v = 0; v < V; ++v) {
            const xpoint<Ring> s = xadd(r, R0[v], R1[v], P[v]);
            if (bit) R1[v] = xdbl(r, R1[v], A24[v], C24[v]), R0[v] = s;
            else R0[v] = xdbl(r, R0[v], A24[v], C24[v]), R1[v] = s;
        }
    }
}

template <class Ring>
void suyama(const Ring &r, const uint32_t (&sigma)[8], xpoint<Ring> &P, typename Ring::value &A24,
            typename Ring::value &C24) noexcept {
    uint32_t five[8], four_s[8];
    for (unsigned l = 0; l < 8; ++l) five[l] = 5, four_s[l] = 4 * sigma[l];
    const auto s = small_multiple(r, sigma), u = r.sub(r.sqr(s), small_multiple(r, five, 3)),
               v = small_multiple(r, four_s);
    const auto u3 = r.mul(r.sqr(u), u), v3 = r.mul(r.sqr(v), v), vu = r.sub(v, u);
    P = {u3, v3};
    A24 = r.mul(r.mul(r.sqr(vu), vu), r.add(r.add(r.add(u, u), u), v));
    auto c = r.mul(u3, v);   // 16 u^3 v
    for (int i = 0; i < 4; ++i) c = r.add(c, c);
    C24 = c;
}

}  // namespace sbn4::nt
