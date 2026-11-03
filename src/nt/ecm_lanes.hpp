// SPDX-License-Identifier: LGPL-3.0-or-later
// ECM on the 8-lane rings (nt/lanes.hpp; docs/design/factor.md 3.5, 4.4): x-only arithmetic on Montgomery curves
// B y^2 = x^3 + (A / C) x^2 + x in projective (X : Z), every lane its own curve modulo the same n; the curve enters
// as (A24 : C24) = (A + 2 C : 4 C), so no inversion is needed (one product more per doubling than an affine a24).
//   xdbl: [2]P, 4M + 2S (Costello and Smith): X = C24 (X - Z)^2 (X + Z)^2, Z = 4XZ (C24 (X - Z)^2 + A24 4XZ) with
//     4XZ = (X + Z)^2 - (X - Z)^2;
//   xadd: P + Q from P - Q = (X1 : Z1), 4M + 2S: U = (X2 - Z2)(X3 + Z3), W = (X2 + Z2)(X3 - Z3), X = Z1 (U + W)^2,
//     Z = X1 (U - W)^2;
//   ladder: [k]P for k given by its bits (top first), (R0, R1) = ([m]P, [m + 1]P) with difference P;
//   prac: [p]P for an odd prime p by Montgomery's PRAC chain (0.75 of the ladder's operations, tools/nt/gen_ecm_tables.py);
//   suyama: the curve and point of Suyama's parametrization for sigma per lane: u = sigma^2 - 5, v = 4 sigma,
//     (X : Z) = (u^3 : v^3), (A + 2) / 4 = (v - u)^3 (3 u + v) / (16 u^3 v) as (A24 : C24) (the ring with R^2 mod n:
//     sigma enters by one product, not by doublings of one).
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

// [n]A in place for an odd prime n by Montgomery's PRAC chain from the start r (nt/gen/ecm_tables.hpp): points A, B,
// C = A - B, n = d a + e b; each step one of nine rules (the first that applies), every addition's difference known
// (tools/nt/gen_ecm_tables.py checks every chain).
template <class Ring, unsigned V>
void prac(const Ring &r, xpoint<Ring> (&A)[V], unsigned n, unsigned r0, const typename Ring::value (&A24)[V],
          const typename Ring::value (&C24)[V]) noexcept {
    xpoint<Ring> B[V], C[V], T[V], T2[V];
    unsigned d = n - r0, e = 2 * r0 - n;
    for (unsigned v = 0; v < V; ++v) B[v] = A[v], C[v] = A[v], A[v] = xdbl(r, A[v], A24[v], C24[v]);
    while (d != e) {
        if (d < e) {
            const unsigned t = d;
            d = e, e = t;
            for (unsigned v = 0; v < V; ++v) {
                const xpoint<Ring> s = A[v];
                A[v] = B[v], B[v] = s;
            }
        }
        if (4 * d <= 5 * e && (d + e) % 3 == 0) {   // 1
            const unsigned t = (2 * d - e) / 3;
            e = (2 * e - d) / 3, d = t;
            for (unsigned v = 0; v < V; ++v) {
                T[v] = xadd(r, A[v], B[v], C[v]);
                T2[v] = xadd(r, T[v], A[v], B[v]);
                B[v] = xadd(r, B[v], T[v], A[v]);
                A[v] = T2[v];
            }
        } else if (4 * d <= 5 * e && (d - e) % 6 == 0) {   // 2
            d = (d - e) / 2;
            for (unsigned v = 0; v < V; ++v) B[v] = xadd(r, A[v], B[v], C[v]), A[v] = xdbl(r, A[v], A24[v], C24[v]);
        } else if (d <= 4 * e) {   // 3
            d -= e;
            for (unsigned v = 0; v < V; ++v) T[v] = xadd(r, B[v], A[v], C[v]), C[v] = B[v], B[v] = T[v];
        } else if ((d + e) % 2 == 0) {   // 4
            d = (d - e) / 2;
            for (unsigned v = 0; v < V; ++v) B[v] = xadd(r, B[v], A[v], C[v]), A[v] = xdbl(r, A[v], A24[v], C24[v]);
        } else if (d % 2 == 0) {   // 5
            d /= 2;
            for (unsigned v = 0; v < V; ++v) C[v] = xadd(r, C[v], A[v], B[v]), A[v] = xdbl(r, A[v], A24[v], C24[v]);
        } else if (d % 3 == 0) {   // 6
            d = d / 3 - e;
            for (unsigned v = 0; v < V; ++v) {
                T[v] = xdbl(r, A[v], A24[v], C24[v]);
                T2[v] = xadd(r, A[v], B[v], C[v]);
                A[v] = xadd(r, T[v], A[v], A[v]);
                T[v] = xadd(r, T[v], T2[v], C[v]);
                C[v] = B[v], B[v] = T[v];
            }
        } else if ((d + e) % 3 == 0) {   // 7
            d = (d - 2 * e) / 3;
            for (unsigned v = 0; v < V; ++v) {
                T[v] = xadd(r, A[v], B[v], C[v]);
                B[v] = xadd(r, T[v], A[v], B[v]);
                T[v] = xdbl(r, A[v], A24[v], C24[v]);
                A[v] = xadd(r, A[v], T[v], A[v]);
            }
        } else if ((d - e) % 3 == 0) {   // 8
            d = (d - e) / 3;
            for (unsigned v = 0; v < V; ++v) {
                T[v] = xadd(r, A[v], B[v], C[v]);
                C[v] = xadd(r, C[v], A[v], B[v]);
                B[v] = T[v];
                T[v] = xdbl(r, A[v], A24[v], C24[v]);
                A[v] = xadd(r, A[v], T[v], A[v]);
            }
        } else {   // 9: e even
            e /= 2;
            for (unsigned v = 0; v < V; ++v) C[v] = xadd(r, C[v], B[v], A[v]), B[v] = xdbl(r, B[v], A24[v], C24[v]);
        }
    }
    for (unsigned v = 0; v < V; ++v) A[v] = xadd(r, A[v], B[v], C[v]);
}

template <class Ring>
void suyama(const Ring &r, const uint32_t (&sigma)[8], xpoint<Ring> &P, typename Ring::value &A24,
            typename Ring::value &C24) noexcept {
    // sigma into Montgomery form by one product with R^2 mod n (the ring needs it), 4 sigma by two doublings
    uint64_t raw[Ring::digits * 8] = {};
    uint32_t five[8];
    for (unsigned l = 0; l < 8; ++l) raw[l] = sigma[l], five[l] = 5;
    const auto s = r.to(Ring::load(raw)), s2 = r.add(s, s);
    const auto u = r.sub(r.sqr(s), small_multiple(r, five, 3)), v = r.add(s2, s2);
    const auto u3 = r.mul(r.sqr(u), u), v3 = r.mul(r.sqr(v), v), vu = r.sub(v, u);
    P = {u3, v3};
    A24 = r.mul(r.mul(r.sqr(vu), vu), r.add(r.add(r.add(u, u), u), v));
    auto c = r.mul(u3, v);   // 16 u^3 v
    for (int i = 0; i < 4; ++i) c = r.add(c, c);
    C24 = c;
}

}  // namespace sbn4::nt
