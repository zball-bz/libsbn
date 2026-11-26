// SPDX-License-Identifier: LGPL-3.0-or-later
// ECM on the 8-lane rings (nt/lanes.hpp; docs/design/factor.md 3.5, 4.4): x-only arithmetic on Montgomery curves
// B y^2 = x^3 + (A / C) x^2 + x in projective (X : Z), every lane its own curve modulo the same n; the curve enters
// as (A24 : C24) = (A + 2 C : 4 C), so no inversion is needed (one product more per doubling than an affine a24).
//   xdbl: [2]P:
//     * projective (A24 : C24), 4M + 2S: X = C24 (X - Z)^2 (X + Z)^2, Z = 4XZ (C24 (X - Z)^2 + A24 4XZ);
//     * affine a24 = A24 / C24, 3M + 2S: X = (X - Z)^2 (X + Z)^2, Z = 4XZ ((X - Z)^2 + a24 4XZ);
//   xadd: P + Q from P - Q = (X1 : Z1), 4M + 2S: U = (X2 - Z2)(X3 + Z3), W = (X2 + Z2)(X3 - Z3), X = Z1 (U + W)^2,
//     Z = X1 (U - W)^2;
//   ladder / ladder_c: [k]P for k given by its bits (top first), (R0, R1) = ([m]P, [m + 1]P) with difference P;
//   prac / prac_c: [p]P for an odd prime p by Montgomery's PRAC chain (0.75 of the ladder's operations);
//   suyama: the curve and point of Suyama's parametrization for sigma per lane;
//   invmod_odd / batch_inv_8 / batch_inv_array / batch_inv_lanes_time: binary extended GCD modular inverse and
//     Montgomery's trick batched inversion helpers.
// V vectors run interleaved (independent curves, for the pipelines).
#pragma once
#include "nt/lanes.hpp"
#include "nt/prime_lanes.hpp"
#include <cstdint>
#include <type_traits>

namespace sbn4::nt {

// gcd(u, v), binary: shift computed from difference while min taken (branchless loop body)
inline uint64_t gcd64(uint64_t u, uint64_t v) noexcept {
    if (!u) return v;
    if (!v) return u;
    const unsigned shift = unsigned(__builtin_ctzll(u | v));
    u >>= __builtin_ctzll(u);
    unsigned vz = unsigned(__builtin_ctzll(v));
    for (;;) {
        v >>= vz;
        const uint64_t d = v - u;
        if (!d) break;
        vz = unsigned(__builtin_ctzll(d));
        const uint64_t lo = v < u ? v : u;
        v = v < u ? u - v : d;
        u = lo;
    }
    return u << shift;
}

// gcd(a, n) for odd n: 128-bit steps until both fit a word
inline u128 gcd_word(u128 a, u128 n) noexcept {
    if (n >> 64 == 0) return gcd64(uint64_t(a), uint64_t(n));
    if (!a) return n;
    a >>= ctz128(a);
    while (a >> 64 || n >> 64) {   // both odd
        if (a > n) {
            const u128 t = a;
            a = n, n = t;
        }
        n -= a;
        if (!n) return a;
        n >>= ctz128(n);
    }
    return gcd64(uint64_t(a), uint64_t(n));
}

// Binary extended GCD modular inverse for odd n > 1 and a < n: returns g = gcd(a, n), setting inv = a^-1 mod n when
// g == 1. Overflow-safe halving: (x & 1) ? ((x >> 1) + (n >> 1) + 1) : (x >> 1) works up to n < 2^64 / 2^128.
inline uint64_t invmod_odd64(uint64_t a, uint64_t n, uint64_t &inv) noexcept {
    if (n <= 1 || !(n & 1)) return inv = 0, n;
    if (!a) return inv = 0, n;
    uint64_t u = a, v = n, x1 = 1, x2 = 0;
    const uint64_t n_half_ceil = (n >> 1) + 1;
    for (;;) {
        while (!(u & 1)) {
            u >>= 1;
            x1 = (x1 >> 1) + ((x1 & 1) ? n_half_ceil : 0);
        }
        if (u == 1) return inv = x1, 1;
        while (!(v & 1)) {
            v >>= 1;
            x2 = (x2 >> 1) + ((x2 & 1) ? n_half_ceil : 0);
        }
        if (v == 1) return inv = x2, 1;
        if (u == v) return u;
        if (u > v) {
            u -= v;
            x1 = x1 >= x2 ? x1 - x2 : x1 + (n - x2);
        } else {
            v -= u;
            x2 = x2 >= x1 ? x2 - x1 : x2 + (n - x1);
        }
    }
}

inline u128 invmod_odd(u128 a, u128 n, u128 &inv) noexcept {
    if (n >> 64 == 0) {
        uint64_t i64 = 0;
        const uint64_t g = invmod_odd64(uint64_t(a), uint64_t(n), i64);
        inv = i64;
        return g;
    }
    if (!(n & 1)) return inv = 0, n;
    if (!a) return inv = 0, n;
    u128 u = a, v = n, x1 = 1, x2 = 0;
    const u128 n_half_ceil = (n >> 1) + 1;
    for (;;) {
        while (!(u & 1)) {
            u >>= 1;
            x1 = (x1 >> 1) + ((x1 & 1) ? n_half_ceil : 0);
        }
        if (u == 1) return inv = x1, 1;
        while (!(v & 1)) {
            v >>= 1;
            x2 = (x2 >> 1) + ((x2 & 1) ? n_half_ceil : 0);
        }
        if (v == 1) return inv = x2, 1;
        if (u == v) return u;
        if (u > v) {
            u -= v;
            x1 = x1 >= x2 ? x1 - x2 : x1 + (n - x2);
        } else {
            v -= u;
            x2 = x2 >= x1 ? x2 - x1 : x2 + (n - x1);
        }
    }
}

template <class Ring>
struct xpoint {
    typename Ring::value X, Z;
};

template <class Ring>
struct curve_proj {
    typename Ring::value A24, C24;
};

template <class Ring>
struct curve_aff {
    typename Ring::value a24;
};

template <class Ring>
[[gnu::always_inline]] inline xpoint<Ring> xdbl(const Ring &r, const xpoint<Ring> &P, const typename Ring::value &A24,
                                                 const typename Ring::value &C24) noexcept {
    const auto s2 = r.sqr(r.add(P.X, P.Z)), d2 = r.sqr(r.sub(P.X, P.Z));
    const auto t = r.sub(s2, d2), cd = r.mul(C24, d2);
    return {r.mul(cd, s2), r.mul(t, r.add(cd, r.mul(A24, t)))};
}

template <class Ring>
[[gnu::always_inline]] inline xpoint<Ring> xdbl(const Ring &r, const xpoint<Ring> &P,
                                                 const curve_proj<Ring> &C) noexcept {
    return xdbl(r, P, C.A24, C.C24);
}

template <class Ring>
[[gnu::always_inline]] inline xpoint<Ring> xdbl(const Ring &r, const xpoint<Ring> &P,
                                                 const curve_aff<Ring> &C) noexcept {
    const auto s2 = r.sqr(r.add(P.X, P.Z)), d2 = r.sqr(r.sub(P.X, P.Z));
    const auto t = r.sub(s2, d2);
    return {r.mul(s2, d2), r.mul(t, r.add(d2, r.mul(C.a24, t)))};
}

template <class Ring>
[[gnu::always_inline]] inline xpoint<Ring> xadd(const Ring &r, const xpoint<Ring> &P2, const xpoint<Ring> &P3,
                                                 const xpoint<Ring> &D) noexcept {
    const auto u = r.mul(r.sub(P2.X, P2.Z), r.add(P3.X, P3.Z)), w = r.mul(r.add(P2.X, P2.Z), r.sub(P3.X, P3.Z));
    return {r.mul(D.Z, r.sqr(r.add(u, w))), r.mul(D.X, r.sqr(r.sub(u, w)))};
}

template <class Ring>
struct same_ring_ref {
    const Ring &r;
    [[gnu::always_inline]] const Ring &operator[](unsigned) const noexcept { return r; }
};

// [k]P for k = bits[0 .. nbits) (64-bit words, little-endian), k >= 1; R0 and R1 = [k]P, [k + 1]P
template <class Rings, unsigned V, class Curve>
void ladder_m(const Rings &rs, xpoint<typename std::remove_cvref_t<decltype(rs[0])>> (&R0)[V],
              xpoint<typename std::remove_cvref_t<decltype(rs[0])>> (&R1)[V],
              const xpoint<typename std::remove_cvref_t<decltype(rs[0])>> (&P)[V], const Curve (&C)[V],
              const uint64_t *k, unsigned nbits) noexcept {
    for (unsigned v = 0; v < V; ++v) R0[v] = P[v], R1[v] = xdbl(rs[v], P[v], C[v]);
    for (int i = int(nbits) - 2; i >= 0; --i) {
        const bool bit = k[i >> 6] >> (i & 63) & 1;
        for (unsigned v = 0; v < V; ++v) {
            const auto &r = rs[v];
            const auto s = xadd(r, R0[v], R1[v], P[v]);
            if (bit) R1[v] = xdbl(r, R1[v], C[v]), R0[v] = s;
            else R0[v] = xdbl(r, R0[v], C[v]), R1[v] = s;
        }
    }
}

template <class Ring, unsigned V, class Curve>
void ladder_c(const Ring &r, xpoint<Ring> (&R0)[V], xpoint<Ring> (&R1)[V], const xpoint<Ring> (&P)[V],
              const Curve (&C)[V], const uint64_t *k, unsigned nbits) noexcept {
    ladder_m(same_ring_ref<Ring>{r}, R0, R1, P, C, k, nbits);
}

template <class Ring, unsigned V>
void ladder(const Ring &r, xpoint<Ring> (&R0)[V], xpoint<Ring> (&R1)[V], const xpoint<Ring> (&P)[V],
            const typename Ring::value (&A24)[V], const typename Ring::value (&C24)[V], const uint64_t *k,
            unsigned nbits) noexcept {
    curve_proj<Ring> C[V];
    for (unsigned v = 0; v < V; ++v) C[v] = {A24[v], C24[v]};
    ladder_c(r, R0, R1, P, C, k, nbits);
}

// [n]A in place for an odd prime n by Montgomery's PRAC chain from the start r0 (nt/gen/ecm_tables.hpp): points A, B,
// C = A - B, n = d a + e b; each step one of nine rules (the first that applies), every addition's difference known
// (tools/nt/gen_ecm_tables.py checks every chain).
template <class Rings, unsigned V, class Curve>
void prac_m(const Rings &rs, xpoint<typename std::remove_cvref_t<decltype(rs[0])>> (&A)[V], unsigned n, unsigned r0,
            const Curve (&curve)[V]) noexcept {
    using Ring = std::remove_cvref_t<decltype(rs[0])>;
    xpoint<Ring> B[V], C[V], T[V], T2[V];
    unsigned d = n - r0, e = 2 * r0 - n;
    for (unsigned v = 0; v < V; ++v) B[v] = A[v], C[v] = A[v], A[v] = xdbl(rs[v], A[v], curve[v]);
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
                const auto &r = rs[v];
                T[v] = xadd(r, A[v], B[v], C[v]);
                T2[v] = xadd(r, T[v], A[v], B[v]);
                B[v] = xadd(r, B[v], T[v], A[v]);
                A[v] = T2[v];
            }
        } else if (4 * d <= 5 * e && (d - e) % 6 == 0) {   // 2
            d = (d - e) / 2;
            for (unsigned v = 0; v < V; ++v) B[v] = xadd(rs[v], A[v], B[v], C[v]), A[v] = xdbl(rs[v], A[v], curve[v]);
        } else if (d <= 4 * e) {   // 3
            d -= e;
            for (unsigned v = 0; v < V; ++v) T[v] = xadd(rs[v], B[v], A[v], C[v]), C[v] = B[v], B[v] = T[v];
        } else if ((d + e) % 2 == 0) {   // 4
            d = (d - e) / 2;
            for (unsigned v = 0; v < V; ++v) B[v] = xadd(rs[v], B[v], A[v], C[v]), A[v] = xdbl(rs[v], A[v], curve[v]);
        } else if (d % 2 == 0) {   // 5
            d /= 2;
            for (unsigned v = 0; v < V; ++v) C[v] = xadd(rs[v], C[v], A[v], B[v]), A[v] = xdbl(rs[v], A[v], curve[v]);
        } else if (d % 3 == 0) {   // 6
            d = d / 3 - e;
            for (unsigned v = 0; v < V; ++v) {
                const auto &r = rs[v];
                T[v] = xdbl(r, A[v], curve[v]);
                T2[v] = xadd(r, A[v], B[v], C[v]);
                A[v] = xadd(r, T[v], A[v], A[v]);
                T[v] = xadd(r, T[v], T2[v], C[v]);
                C[v] = B[v], B[v] = T[v];
            }
        } else if ((d + e) % 3 == 0) {   // 7
            d = (d - 2 * e) / 3;
            for (unsigned v = 0; v < V; ++v) {
                const auto &r = rs[v];
                T[v] = xadd(r, A[v], B[v], C[v]);
                B[v] = xadd(r, T[v], A[v], B[v]);
                T[v] = xdbl(r, A[v], curve[v]);
                A[v] = xadd(r, A[v], T[v], A[v]);
            }
        } else if ((d - e) % 3 == 0) {   // 8
            d = (d - e) / 3;
            for (unsigned v = 0; v < V; ++v) {
                const auto &r = rs[v];
                T[v] = xadd(r, A[v], B[v], C[v]);
                C[v] = xadd(r, C[v], A[v], B[v]);
                B[v] = T[v];
                T[v] = xdbl(r, A[v], curve[v]);
                A[v] = xadd(r, A[v], T[v], A[v]);
            }
        } else {   // 9: e even
            e /= 2;
            for (unsigned v = 0; v < V; ++v) C[v] = xadd(rs[v], C[v], B[v], A[v]), B[v] = xdbl(rs[v], B[v], curve[v]);
        }
    }
    for (unsigned v = 0; v < V; ++v) A[v] = xadd(rs[v], A[v], B[v], C[v]);
}

template <class Ring, unsigned V, class Curve>
void prac_c(const Ring &r, xpoint<Ring> (&A)[V], unsigned n, unsigned r0, const Curve (&curve)[V]) noexcept {
    prac_m(same_ring_ref<Ring>{r}, A, n, r0, curve);
}

template <class Ring, unsigned V>
void prac(const Ring &r, xpoint<Ring> (&A)[V], unsigned n, unsigned r0, const typename Ring::value (&A24)[V],
          const typename Ring::value (&C24)[V]) noexcept {
    curve_proj<Ring> C[V];
    for (unsigned v = 0; v < V; ++v) C[v] = {A24[v], C24[v]};
    prac_c(r, A, n, r0, C);
}

// Batch-invert all 8 lanes of z modulo the shared odd modulus n > 1 (requires r.r2 initialized). Returns true with
// inv_out[l] = z[l]^-1 mod n on success; returns false on gcd != 1 with factor_out in (1, n) if found, else 0.
template <class Ring>
bool batch_inv_8(const Ring &r, const typename Ring::value &z, u128 n, typename Ring::value &inv_out,
                 u128 &factor_out) noexcept {
    using value = typename Ring::value;
    const value a_s1 = Ring::template rotate<1>(z);
    const value b = r.mul(z, a_s1);
    const value b_s2 = Ring::template rotate<2>(b);
    const value c = r.mul(b, b_s2);
    const value c_s4 = Ring::template rotate<4>(c);
    const value d = r.mul(c, c_s4);
    uint64_t pd[Ring::digits * 8];
    Ring::store(r.from(d), pd);
    u128 prod = 0;
    for (unsigned j = 0; j < Ring::digits; ++j) prod |= u128(pd[8 * j]) << (52 * j);
    u128 inv_plain = 0;
    const u128 g = invmod_odd(prod, n, inv_plain);
    if (g != 1) {
        if (g < n) return factor_out = g, false;
        uint64_t zd[Ring::digits * 8];
        Ring::store(r.canonical(z), zd);
        for (unsigned l = 0; l < 8; ++l) {
            u128 vl = 0;
            for (unsigned j = 0; j < Ring::digits; ++j) vl |= u128(zd[8 * j + l]) << (52 * j);
            const u128 h = gcd_word(vl, n);
            if (h != 1 && h != n) return factor_out = h, false;
        }
        return factor_out = 0, false;
    }
    uint64_t id[Ring::digits * 8];
    for (unsigned j = 0; j < Ring::digits; ++j) {
        const uint64_t dig = uint64_t(inv_plain >> (52 * j)) & digit_mask;
        for (unsigned l = 0; l < 8; ++l) id[8 * j + l] = dig;
    }
    const value w = r.to(Ring::load(id));
    const value w3 = r.mul(w, c_s4);
    const value w3_s = Ring::select(0x44, Ring::template rotate<6>(w3), w3);
    const value b_partner = Ring::select(0x44, Ring::template rotate<6>(b), b_s2);
    const value w2 = r.mul(w3_s, b_partner);
    const value w2_s = Ring::select(0xaa, Ring::template rotate<7>(w2), w2);
    const value a_partner = Ring::select(0xaa, Ring::template rotate<7>(z), a_s1);
    inv_out = r.mul(w2_s, a_partner);
    return true;
}

// Batch-invert K vectors z[0 .. K - 1] (K in [1, 64]) modulo the shared odd modulus n > 1 via 1 invmod_odd +
// Montgomery's trick across both K and the 8 lanes. May alias z and inv_out only if K == 1; generally keep distinct.
template <class Ring>
bool batch_inv_array(const Ring &r, const typename Ring::value *z, unsigned K, u128 n, typename Ring::value *inv_out,
                     u128 &factor_out) noexcept {
    using value = typename Ring::value;
    value pref[64];
    pref[0] = z[0];
    for (unsigned i = 1; i < K; ++i) pref[i] = r.mul(pref[i - 1], z[i]);
    value inv_acc;
    if (!batch_inv_8(r, pref[K - 1], n, inv_acc, factor_out)) {
        if (factor_out != 0) return false;
        for (unsigned i = 0; i < K; ++i) {
            uint64_t zd[Ring::digits * 8];
            Ring::store(r.canonical(z[i]), zd);
            for (unsigned l = 0; l < 8; ++l) {
                u128 vl = 0;
                for (unsigned j = 0; j < Ring::digits; ++j) vl |= u128(zd[8 * j + l]) << (52 * j);
                const u128 h = gcd_word(vl, n);
                if (h != 1 && h != n) return factor_out = h, false;
            }
        }
        return false;
    }
    for (unsigned i = K - 1; i >= 1; --i) {
        inv_out[i] = r.mul(inv_acc, pref[i - 1]);
        inv_acc = r.mul(inv_acc, z[i]);
    }
    inv_out[0] = inv_acc;
    return true;
}

// Time-axis batch inversion across K vectors z[0 .. K - 1] (K in [1, 64]) modulo per-lane odd moduli mod[0 .. 7].
// Only active lanes (bit l of valid_mask set, mod[l] > 1) are inverted; any lane hitting gcd != 1 clears its bit in
// valid_mask and records a nontrivial factor in factors[l]. Returns true iff any lane remains valid.
template <class Ring>
bool batch_inv_lanes_time(const Ring &r, const typename Ring::value *z, unsigned K, const u128 (&mod)[8],
                          typename Ring::value *inv_out, u128 (&factors)[8], uint8_t &valid_mask) noexcept {
    using value = typename Ring::value;
    if (!valid_mask) return false;
    value pref[64];
    pref[0] = z[0];
    for (unsigned i = 1; i < K; ++i) pref[i] = r.mul(pref[i - 1], z[i]);
    uint64_t pd[Ring::digits * 8];
    Ring::store(r.from(pref[K - 1]), pd);
    uint64_t id[Ring::digits * 8] = {};
    for (unsigned l = 0; l < 8; ++l) {
        if (!(valid_mask >> l & 1)) continue;
        u128 prod = 0;
        for (unsigned j = 0; j < Ring::digits; ++j) prod |= u128(pd[8 * j + l]) << (52 * j);
        u128 inv_l = 0;
        const u128 g = invmod_odd(prod, mod[l], inv_l);
        if (g == 1) {
            for (unsigned j = 0; j < Ring::digits; ++j) id[8 * j + l] = uint64_t(inv_l >> (52 * j)) & digit_mask;
        } else {
            valid_mask &= uint8_t(~(1u << l));
            if (g < mod[l]) {
                factors[l] = g;
            } else {
                for (unsigned i = 0; i < K; ++i) {
                    uint64_t zd[Ring::digits * 8];
                    Ring::store(r.canonical(z[i]), zd);
                    u128 vl = 0;
                    for (unsigned j = 0; j < Ring::digits; ++j) vl |= u128(zd[8 * j + l]) << (52 * j);
                    const u128 h = gcd_word(vl, mod[l]);
                    if (h != 1 && h != mod[l]) {
                        factors[l] = h;
                        break;
                    }
                }
            }
        }
    }
    if (!valid_mask) return false;
    value inv_acc = r.to(Ring::load(id));
    for (unsigned i = K - 1; i >= 1; --i) {
        inv_out[i] = r.mul(inv_acc, pref[i - 1]);
        inv_acc = r.mul(inv_acc, z[i]);
    }
    inv_out[0] = inv_acc;
    return true;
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
