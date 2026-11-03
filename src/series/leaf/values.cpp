// SPDX-License-Identifier: LGPL-3.0-or-later
// The leaves' values: the products' constants and powers of two, a leaf's value (P, Q, R at k), the words a leaf
// fits, the word multiply-add (word_mac).
#include "series/engine/internal.hpp"
#include "series/leaf/values.hpp"

namespace sbn4::series::engine {

// The constant of a product (odd part) as limbs into buf: returns the limbs
uint64_t constant_limbs(const struct product &x, limb *buf) noexcept {
    buf[0] = x.cofactor;
    uint64_t n = 1;
    for (unsigned i = 0; i < x.nc; ++i) {
        if (x.c[i].p == 2) continue;
        for (uint32_t k = 0; k < x.c[i].e; ++k) {
            buf[n] = core::mul_1(buf, buf, n, x.c[i].p);
            if (buf[n]) ++n;
        }
    }
    return n;
}
unsigned twos_of(const struct product &x) noexcept {
    for (unsigned i = 0; i < x.nc; ++i)
        if (x.c[i].p == 2) return x.c[i].e;
    return 0;
}
// The leaf value of product X at k (times |a(k)| for P), its sign and power of two separated, into v.p (room).
void leaf_value(const series_term &t, const struct product &X, bool is_p, uint64_t k, value &v) noexcept {
    v.n = constant_limbs(X, v.p);
    v.e2 = twos_of(X);
    v.neg = (X.sign0 + X.sign1 * (k & 1)) & 1;
    auto times = [&](u128 w) {   // v *= w (w >= 1)
        const limb lo = limb(w), hi = limb(w >> 64);
        if (!hi) {
            v.p[v.n] = core::mul_1(v.p, v.p, v.n, lo);
            ++v.n;
        } else {   // a copy above the value in its room (leaf_room: twice the longest leaf)
            limb *tmp = v.p + v.n + 2;
            std::memcpy(tmp, v.p, v.n * 8);
            v.p[v.n] = core::mul_1(v.p, tmp, v.n, lo);
            v.p[v.n + 1] = 0;
            v.p[v.n + 1] = core::addmul_1(v.p + 1, tmp, v.n, hi);
            v.n += 2;
        }
        while (v.n > 1 && !v.p[v.n - 1]) --v.n;
    };
    for (unsigned i = 0; i < X.nf; ++i) {
        const linear_factor &f = X.f[i];
        const u128 base = u128(f.alpha) * k;
        const u128 w = f.beta < 0 ? base - (u128(uint64_t(-(f.beta + 1))) + 1) : base + uint64_t(f.beta);
        for (uint32_t e = 0; e < f.power; ++e) times(w);
    }
    if (is_p) {
        // a(k) by Horner, signed, on a few limbs (|a(k)| < 2^(67 + 63 deg) for k < 2^62)
        limb A[max_a_degree + 3];
        uint64_t an = 0;
        bool aneg = false;
        for (int i = int(t.a_degree); i >= 0; --i) {
            if (an) {
                const limb c = core::mul_1(A, A, an, k);
                if (c) A[an++] = c;
                while (an && !A[an - 1]) --an;
            }
            const int64_t ci = t.a[i];
            const limb m = ci < 0 ? limb(-(ci + 1)) + 1 : limb(ci);
            const bool s = ci < 0;
            if (!m) continue;
            if (!an) A[an++] = m, aneg = s;
            else if (aneg == s) {
                if (core::add_1(A, an, m)) A[an++] = 1;
            } else if (an > 1 || A[0] >= m) {
                core::sub_1(A, an, m);
                while (an && !A[an - 1]) --an;
            } else
                A[0] = m - A[0], aneg = s;
        }
        if (!an) {
            v.n = 0, v.e2 = 0, v.neg = 0;
            return;
        }
        if (aneg) v.neg ^= 1;
        if (an <= 2) times(u128(A[0]) | (an > 1 ? u128(A[1]) << 64 : 0));
        else {   // v *= A: v's copy above it in its room (leaf_room)
            limb *tmp = v.p + v.n + 2;
            std::memcpy(tmp, v.p, v.n * 8);
            if (v.n >= an) core::mul_basecase(v.p, tmp, v.n, A, an);
            else core::mul_basecase(v.p, A, an, tmp, v.n);
            v.n += an;
            while (v.n > 1 && !v.p[v.n - 1]) --v.n;
        }
    }
    // strip the trailing zeros into the exponent
    uint64_t z = 0;
    while (!v.p[z]) ++z;
    const unsigned b = unsigned(__builtin_ctzll(v.p[z]));
    if (z || b) {
        for (uint64_t i = 0; i + z < v.n; ++i)
            v.p[i] = b ? (v.p[i + z] >> b) | (i + z + 1 < v.n ? v.p[i + z + 1] << (64 - b) : 0) : v.p[i + z];
        v.n -= z;
        v.e2 += int64_t(64 * z + b);
        while (v.n && !v.p[v.n - 1]) --v.n;
    }
}
// limbs a leaf value can take: the constant, factors below 2^128, |a(k)| below 2^127; twice that (a copy above the
// value while a 128-bit factor multiplies it)
uint64_t leaf_room(const series_facts &F) noexcept {
    const series_term &t = F.term;
    uint64_t bits = 0;
    const unsigned cb[3] = {F.bits_cp, F.bits_cq, F.bits_cr};
    unsigned i = 0;
    for (const struct product *x : {&t.P, &t.Q, &t.R}) {
        uint64_t b = cb[i++] + (x == &t.P ? a_bits(t) : 0);
        for (unsigned j = 0; j < x->nf; ++j) b += 128ull * x->f[j].power;
        bits = std::max(bits, b);
    }
    return 2 * (bits / 64 + 3) + 4;
}
// r[0 .. m) = |x| d +- |y| w over m limbs (m > max(xn, yn) + 1), the sign by the larger magnitude: returns its sign
uint32_t word_mac(limb *r, uint64_t m, const limb *x, uint64_t xn, uint32_t xs, limb d, const limb *y, uint64_t yn,
                  uint32_t ys, limb w) noexcept {
    for (uint64_t i = 0; i < m; ++i) r[i] = 0;
    if (xn) r[xn] = core::mul_1(r, x, xn, d);
    if (!yn || !w) return xn ? xs : 0;
    if (!xn || xs == ys) {
        const limb c = core::addmul_1(r, y, yn, w);
        core::add_1(r + yn, m - yn, c);
        return xn ? xs : ys;
    }
    const limb bw = core::submul_1(r, y, yn, w);
    if (core::sub_1(r + yn, m - yn, bw)) {   // below zero: the magnitude, y's sign
        for (uint64_t i = 0; i < m; ++i) r[i] = ~r[i];
        core::add_1(r, m, 1);
        return ys;
    }
    return xs;
}

}  // namespace sbn4::series::engine

namespace sbn4::series {

using namespace engine;

bool series_words_fit(const series_facts &F, uint64_t b) noexcept {
    const ctx c(F, series_tree{}, nullptr, 1);
    return F.kind != recipe::binary && words_fit(c, b);
}

}  // namespace sbn4::series
