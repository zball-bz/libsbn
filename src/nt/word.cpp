// SPDX-License-Identifier: LGPL-3.0-or-later
// Word arithmetic for the sieves (sieve/word.hpp).
#include "nt/word.hpp"
#include "common/algo.hpp"
#include <utility>

namespace sbn4::nt {

uint64_t sqrtmod(uint64_t a, uint64_t p) noexcept {
    a %= p;
    if (a == 0 || p == 2) return a;
    if (powmod(a, (p - 1) / 2, p) != 1) return UINT64_MAX;
    if (p % 4 == 3) return powmod(a, (p + 1) / 4, p);
    // p - 1 = q 2^s, z a non-residue
    uint64_t q = p - 1;
    unsigned s = 0;
    while (!(q & 1)) q >>= 1, ++s;
    uint64_t z = 2;
    while (powmod(z, (p - 1) / 2, p) != p - 1) ++z;
    uint64_t m = s, c = powmod(z, q, p), t = powmod(a, q, p), r = powmod(a, (q + 1) / 2, p);
    while (t != 1) {
        uint64_t i = 0, t2 = t;
        while (t2 != 1) t2 = mulmod(t2, t2, p), ++i;
        uint64_t b = c;
        for (uint64_t k = 0; k + i + 1 < m; ++k) b = mulmod(b, b, p);
        m = i, c = mulmod(b, b, p), t = mulmod(t, c, p), r = mulmod(r, b, p);
    }
    return r;
}

uint64_t sqrtmod32(uint64_t a, const barrett32 &F) noexcept {
    // one exponentiation for p = 3 mod 4 and p = 5 mod 8 (Atkin), then the square checked; Tonelli and Shanks
    // otherwise with the residue test taken from a^q
    const uint64_t p = F.p;
    a = F.reduce(a);
    if (a == 0 || p == 2) return a;
    if (p % 4 == 3) {
        const uint64_t r = F.pow(a, (p + 1) / 4);
        return F.mul(r, r) == a ? r : UINT64_MAX;
    }
    if (p % 8 == 5) {
        const uint64_t a2 = F.add(a, a), v = F.pow(a2, (p - 5) / 8), i = F.mul(a2, F.mul(v, v));
        const uint64_t r = F.mul(F.mul(a, v), F.sub(i, 1));
        return F.mul(r, r) == a ? r : UINT64_MAX;
    }
    uint64_t q = p - 1;
    unsigned s = 0;
    while (!(q & 1)) q >>= 1, ++s;
    const uint64_t x = F.pow(a, (q - 1) / 2);
    uint64_t r = F.mul(a, x), t = F.mul(r, x);   // a^((q + 1) / 2), a^q
    uint64_t t2 = t;
    for (unsigned k = 1; k < s; ++k) t2 = F.mul(t2, t2);
    if (t2 != 1) return UINT64_MAX;   // a^((p - 1) / 2) = -1
    uint64_t z = 2;
    while (F.pow(z, (p - 1) / 2) != p - 1) ++z;
    uint64_t m = s, c = F.pow(z, q);
    while (t != 1) {
        uint64_t i = 0;
        t2 = t;
        while (t2 != 1) t2 = F.mul(t2, t2), ++i;
        uint64_t b = c;
        for (uint64_t k = 0; k + i + 1 < m; ++k) b = F.mul(b, b);
        m = i, c = F.mul(b, b), t = F.mul(t, c), r = F.mul(r, b);
    }
    return r;
}

namespace {

// Polynomials of degree < 9 modulo a prime p < 2^32.
struct pm {
    uint64_t c[9] = {};
    int deg = -1;   // -1: zero
    void trim() noexcept {
        while (deg >= 0 && c[deg] == 0) --deg;
    }
};

struct field {
    barrett32 F;
    uint64_t mul(uint64_t a, uint64_t b) const noexcept { return F.mul(a, b); }
    uint64_t sub(uint64_t a, uint64_t b) const noexcept { return F.sub(a, b); }
    uint64_t inv(uint64_t a) const noexcept { return invmod(a, F.p); }   // Euclid: measured faster than Fermat here

    void monic(pm &f) const noexcept {
        const uint64_t l = inv(f.c[f.deg]);
        for (int i = 0; i <= f.deg; ++i) f.c[i] = mul(f.c[i], l);
    }
    // a mod f for monic f
    void reduce(pm &a, const pm &f) const noexcept {
        for (int i = a.deg; i >= f.deg; --i) {
            const uint64_t t = a.c[i];
            if (!t) continue;
            for (int j = 0; j <= f.deg; ++j) a.c[i - f.deg + j] = sub(a.c[i - f.deg + j], mul(t, f.c[j]));
        }
        if (a.deg >= f.deg) a.deg = f.deg - 1;
        a.trim();
    }
    pm mulmod(const pm &a, const pm &b, const pm &f) const noexcept {
        pm r;
        if (a.deg < 0 || b.deg < 0) return r;
        r.deg = a.deg + b.deg;
        for (int i = 0; i <= a.deg; ++i)
            for (int j = 0; j <= b.deg; ++j) r.c[i + j] = F.add(r.c[i + j], mul(a.c[i], b.c[j]));
        reduce(r, f);
        return r;
    }
    pm powmod(pm b, uint64_t e, const pm &f) const noexcept {
        pm r;
        r.c[0] = 1, r.deg = 0;
        reduce(b, f);
        for (; e; e >>= 1) {
            if (e & 1) r = mulmod(r, b, f);
            if (e > 1) b = mulmod(b, b, f);
        }
        return r;
    }
    // monic gcd (the zero polynomial when both are zero)
    pm gcd(pm a, pm b) const noexcept {
        while (b.deg >= 0) {
            monic(b);
            reduce(a, b);      // a mod b
            std::swap(a, b);   // (a, b) <- (b, a mod b)
        }
        if (a.deg >= 0) monic(a);
        return a;
    }
    // a / b for b | a (b monic)
    pm divexact(pm a, const pm &b) const noexcept {
        pm q;
        q.deg = a.deg - b.deg;
        for (int i = a.deg; i >= b.deg; --i) {
            const uint64_t t = a.c[i];
            q.c[i - b.deg] = t;
            if (!t) continue;
            for (int j = 0; j <= b.deg; ++j) a.c[i - b.deg + j] = sub(a.c[i - b.deg + j], mul(t, b.c[j]));
        }
        q.trim();
        return q;
    }
    // the roots of a monic g, a product of distinct linear factors
    void split(const pm &g, uint32_t *roots, unsigned &n) const noexcept {
        const uint64_t p = F.p;
        if (g.deg <= 0) return;
        if (g.deg == 1) {
            roots[n++] = uint32_t(sub(0, g.c[0]));
            return;
        }
        for (uint64_t a = 1;; ++a) {
            pm xa;
            xa.c[0] = a % p, xa.c[1] = 1, xa.deg = 1;
            pm h = powmod(xa, (p - 1) / 2, g);
            if (h.deg < 0) continue;
            h.c[0] = sub(h.c[0], 1);
            h.trim();
            const pm s = gcd(g, h);
            if (s.deg > 0 && s.deg < g.deg) {
                split(s, roots, n);
                split(divexact(g, s), roots, n);
                return;
            }
        }
    }
};

}  // namespace

unsigned poly_roots_mod(const int64_t *c, unsigned degree, uint64_t p, uint32_t *roots) noexcept {
    pm f;
    for (unsigned i = 0; i <= degree; ++i) f.c[i] = smod(c[i], p);
    f.deg = int(degree);
    f.trim();
    if (f.deg <= 0) return 0;   // a nonzero constant
    const field Fd{barrett32(p)};
    const barrett32 &F = Fd.F;
    unsigned n = 0;
    if (f.deg == 1) {
        roots[n++] = uint32_t(F.mul(F.sub(0, f.c[0]), Fd.inv(f.c[1])));
        return n;
    }
    if (p < 128) {   // by evaluation
        for (uint64_t x = 0; x < p; ++x) {
            uint64_t v = 0;
            for (int i = f.deg; i >= 0; --i) v = (v * x + f.c[i]) % p;
            if (!v) roots[n++] = uint32_t(x);
        }
        return n;
    }
    if (f.deg == 2) {   // (-b +- sqrt(b^2 - 4 a c)) / (2 a), p odd
        const uint64_t a = f.c[2], b = f.c[1], c0 = f.c[0];
        const uint64_t disc = F.sub(F.mul(b, b), F.mul(F.mul(4 % p, a), c0));
        const uint64_t r = sqrtmod32(disc, F);
        if (r == UINT64_MAX) return 0;
        const uint64_t i2a = Fd.inv(F.mul(2, a));
        const uint64_t x0 = F.mul(F.sub(r, b), i2a), x1 = F.mul(F.sub(F.sub(0, r), b), i2a);
        if (x0 == x1) {
            roots[n++] = uint32_t(x0);
        } else {
            roots[n++] = uint32_t(sbn4::algo::min(x0, x1));
            roots[n++] = uint32_t(sbn4::algo::max(x0, x1));
        }
        return n;
    }
    Fd.monic(f);
    // g = gcd(f, x^p - x): the product of the distinct linear factors
    pm x;
    x.c[1] = 1, x.deg = 1;
    pm h = Fd.powmod(x, p, f);
    h.c[1] = F.sub(h.c[1], 1);
    if (h.deg < 1) h.deg = 1;
    h.trim();
    const pm g = h.deg < 0 ? f : Fd.gcd(f, h);
    Fd.split(g, roots, n);
    for (unsigned i = 1; i < n; ++i)   // increasing
        for (unsigned j = i; j > 0 && roots[j - 1] > roots[j]; --j) std::swap(roots[j], roots[j - 1]);
    return n;
}

}  // namespace sbn4::nt
