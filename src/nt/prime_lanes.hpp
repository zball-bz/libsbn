// SPDX-License-Identifier: LGPL-3.0-or-later
// Primality tests on the 8-lane rings (nt/lanes.hpp; docs/design/factor.md 4.2), for any ring with the contract (the
// kernel or the portable reference):
//   sprp_same: every lane modulo the same n, lane l of vector v to its own base; the exponent's bits are common, so
//     a set bit costs one product more and a clear one nothing (V vectors interleave: two D = 2 vectors take one
//     chain's latency);
//   sprp_lanes: lane l modulo its own n_l to its own base, its own d_l and s_l: every bit squares and multiplies, a
//     select keeps the product where lane l's bit is set; the s phase runs to the longest s_l;
//   lucas_same: the extra strong Lucas test (Q = 1, V only: Mo and Jones, Grantham) modulo one n in every lane, P in
//     each lane: n + 1 = d 2^s, (V_d, V_{d+1}) by the ladder V_{2k} = V_k^2 - 2, V_{2k+1} = V_k V_{k+1} - P from
//     (V_0, V_1) = (2, P); n passes when U_d = 0 (for Q = 1, D U_d = 2 V_{d+1} - P V_d) and V_d = +-2, or
//     V_{d 2^r} = 0 for some 0 <= r < s - 1. With D = P^2 - 4 and (D / n) = -1 this and base-2 Miller-Rabin are
//     Baillie-PSW.
//   sprp_lucas_same: interleaved single-vector Miller-Rabin (8 bases in b) and extra-strong Lucas ladder modulo one n,
//     sharing the squaring loop latency so Lucas costs almost zero extra time when chains are latency-bound.
// Bases and P are in Montgomery form; results are masks, bit 8 v + l for lane l of vector v.
#pragma once
#include "nt/lanes.hpp"
#include <cstdint>

namespace sbn4::nt {

// the index of n's top bit (n > 0)
constexpr unsigned top_bit(u128 n) noexcept {
    return n >> 64 ? 127 - unsigned(__builtin_clzll(uint64_t(n >> 64))) : 63 - unsigned(__builtin_clzll(uint64_t(n)));
}

// b[l] R mod n per lane for small b[l] < 2^bits: doublings and additions of one (no R^2 mod n needed)
template <class Ring>
typename Ring::value small_multiple(const Ring &r, const uint32_t (&b)[8], unsigned bits = 32) noexcept {
    typename Ring::value x = Ring::zero();
    for (int i = int(bits) - 1; i >= 0; --i) {
        uint8_t m = 0;
        for (unsigned l = 0; l < 8; ++l) m |= uint8_t((b[l] >> i) & 1) << l;
        x = r.add(x, x);
        if (m) x = Ring::select(m, r.add(x, r.one), x);
    }
    return x;
}

template <class Ring, unsigned V>
uint32_t sprp_same(const Ring &r, const typename Ring::value (&b)[V], u128 d, unsigned s) noexcept {
    static_assert(V >= 1 && V <= 4);
    using value = typename Ring::value;
    constexpr uint32_t all = V == 4 ? ~uint32_t(0) : (uint32_t(1) << (8 * V)) - 1;
    value x[V];
    for (unsigned v = 0; v < V; ++v) x[v] = b[v];
    for (int i = int(top_bit(d)) - 1; i >= 0; --i) {
        for (unsigned v = 0; v < V; ++v) x[v] = r.sqr(x[v]);
        if (d >> i & 1)
            for (unsigned v = 0; v < V; ++v) x[v] = r.mul(x[v], b[v]);
    }
    const value m1 = r.sub(Ring::zero(), r.one);
    uint32_t pass = 0;
    for (unsigned v = 0; v < V; ++v) pass |= uint32_t(r.equal(x[v], r.one) | r.equal(x[v], m1)) << (8 * v);
    for (unsigned k = 1; k < s && pass != all; ++k) {
        uint32_t ones = 0;
        for (unsigned v = 0; v < V; ++v) {
            x[v] = r.sqr(x[v]);
            pass |= uint32_t(r.equal(x[v], m1)) << (8 * v);
            ones |= uint32_t(r.equal(x[v], r.one)) << (8 * v);
        }
        if (ones & ~pass) break;   // a nontrivial square root of 1: composite
    }
    return pass;
}

// m[i] = bit i of d[l] for the 8 lanes l (bit l of m[i]), i < 128: one 8 x 8 bit transpose per byte column (rows
// the lanes' bytes; three rounds of masked swaps)
inline void exponent_masks(const u128 (&d)[8], uint8_t (&m)[128]) noexcept {
    for (unsigned j = 0; j < 16; ++j) {
        uint64_t x = 0;
        for (unsigned l = 0; l < 8; ++l) x |= uint64_t(uint8_t(d[l] >> (8 * j))) << (8 * l);
        uint64_t t = (x ^ (x >> 7)) & 0x00aa00aa00aa00aaull;
        x ^= t ^ (t << 7);
        t = (x ^ (x >> 14)) & 0x0000cccc0000ccccull;
        x ^= t ^ (t << 14);
        t = (x ^ (x >> 28)) & 0x00000000f0f0f0f0ull;
        x ^= t ^ (t << 28);
        for (unsigned k = 0; k < 8; ++k) m[8 * j + k] = uint8_t(x >> (8 * k));
    }
}

// V vectors, each with its own ring (moduli n[v][l]), base b[v] (Montgomery form), d[v][l] odd with n - 1 = d 2^s
template <class Ring, unsigned V>
uint32_t sprp_lanes(const Ring (&r)[V], const typename Ring::value (&b)[V], const u128 (&d)[V][8],
                    const uint8_t (&s)[V][8]) noexcept {
    static_assert(V >= 1 && V <= 4);
    using value = typename Ring::value;
    value x[V];
    unsigned top = 0, smax = 0;
    for (unsigned v = 0; v < V; ++v) {
        x[v] = r[v].one;
        for (unsigned l = 0; l < 8; ++l) {
            if (d[v][l] && top_bit(d[v][l]) + 1 > top) top = top_bit(d[v][l]) + 1;
            if (s[v][l] > smax) smax = s[v][l];
        }
    }
    uint8_t bits[V][128];
    for (unsigned v = 0; v < V; ++v) exponent_masks(d[v], bits[v]);
    for (int i = int(top) - 1; i >= 0; --i) {
        for (unsigned v = 0; v < V; ++v) {
            const value y = r[v].sqr(x[v]);
            x[v] = Ring::select(bits[v][i], r[v].mul(y, b[v]), y);
        }
    }
    uint32_t pass = 0, live = 0;
    value m1[V];
    for (unsigned v = 0; v < V; ++v) {
        m1[v] = r[v].sub(Ring::zero(), r[v].one);
        pass |= uint32_t(r[v].equal(x[v], r[v].one) | r[v].equal(x[v], m1[v])) << (8 * v);
    }
    for (unsigned k = 1; k < smax; ++k) {
        for (unsigned v = 0; v < V; ++v) {
            uint8_t act = 0;   // lanes still squaring: k < s_l
            for (unsigned l = 0; l < 8; ++l) act |= uint8_t(k < s[v][l]) << l;
            live |= uint32_t(act) << (8 * v);
            x[v] = r[v].sqr(x[v]);
            pass |= uint32_t(r[v].equal(x[v], m1[v]) & act) << (8 * v);
        }
        if (!(live & ~pass)) break;
        live = 0;
    }
    return pass;
}

template <class Ring>
typename Ring::mask lucas_same(const Ring &r, const typename Ring::value &P, u128 d, unsigned s) noexcept {
    using value = typename Ring::value;
    const value two = r.add(r.one, r.one), minus_two = r.sub(Ring::zero(), two);
    value v0 = two, v1 = P;   // V_k, V_{k+1}
    for (int i = int(top_bit(d)); i >= 0; --i) {
        const value w = r.sub(r.mul(v0, v1), P);
        if (d >> i & 1) v1 = r.sub(r.sqr(v1), two), v0 = w;
        else v0 = r.sub(r.sqr(v0), two), v1 = w;
    }
    typename Ring::mask pass = r.equal(r.add(v1, v1), r.mul(P, v0)) & (r.equal(v0, two) | r.equal(v0, minus_two));
    for (unsigned k = 0; k + 1 < s; ++k) {
        pass |= r.is_zero(v0);
        v0 = r.sub(r.sqr(v0), two);
    }
    return pass;
}

// Interleaved 8-base Miller-Rabin (all 8 lanes in b) and extra-strong Lucas test (P replicated across lanes, tested on
// lane 0) modulo one n. Returns true iff all 8 bases pass strong probable prime AND lane 0 passes extra-strong Lucas.
template <class Ring>
bool sprp_lucas_same(const Ring &r, const typename Ring::value &b, const typename Ring::value &P, u128 d_mr,
                     unsigned s_mr, u128 d_lu, unsigned s_lu) noexcept {
    using value = typename Ring::value;
    const value two = r.add(r.one, r.one), minus_two = r.sub(Ring::zero(), two);
    const value m1 = r.sub(Ring::zero(), r.one);
    value x = b, v0 = two, v1 = P;
    const int top_mr = int(top_bit(d_mr)), top_lu = int(top_bit(d_lu));
    const int top = top_mr - 1 > top_lu ? top_mr - 1 : top_lu;
    for (int i = top; i >= 0; --i) {
        if (i < top_mr) x = r.sqr(x);
        const value w = i <= top_lu ? r.sub(r.mul(v0, v1), P) : v0;
        if (i < top_mr && (d_mr >> i & 1)) x = r.mul(x, b);
        if (i <= top_lu) {
            if (d_lu >> i & 1) v1 = r.sub(r.sqr(v1), two), v0 = w;
            else v0 = r.sub(r.sqr(v0), two), v1 = w;
        }
    }
    uint8_t pass_mr = r.equal(x, r.one) | r.equal(x, m1);
    for (unsigned k = 1; k < s_mr && pass_mr != 0xff; ++k) {
        x = r.sqr(x);
        pass_mr |= r.equal(x, m1);
        const uint8_t ones = r.equal(x, r.one);
        if (ones & ~pass_mr) return false;
    }
    if (pass_mr != 0xff) return false;
    uint8_t pass_lu = r.equal(r.add(v1, v1), r.mul(P, v0)) & (r.equal(v0, two) | r.equal(v0, minus_two));
    for (unsigned k = 0; k + 1 < s_lu && !(pass_lu & 1); ++k) {
        pass_lu |= r.is_zero(v0);
        v0 = r.sub(r.sqr(v0), two);
    }
    return (pass_lu & 1) != 0;
}

}  // namespace sbn4::nt
