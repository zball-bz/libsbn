// SPDX-License-Identifier: LGPL-3.0-or-later
// Word arithmetic for the sieves and modular roots (nt/word.hpp, docs/design/sieve.md section 3).
#include "nt/word.hpp"
#include "common/algo.hpp"
#include "nt/factor.hpp"
#include <utility>

namespace sbn4::nt {

// Unsigned modular inverse a^-1 mod m for any m >= 2 (up to 2^64 - 1) and gcd(a, m) = 1.
uint64_t invmod_u64(uint64_t a, uint64_t m) noexcept {
    if (m <= 1) return 0;
    uint64_t r0 = m, r1 = a % m, u0 = 0, u1 = 1;
    bool odd_step = false;
    while (r1 > 1) {
        const uint64_t q = r0 / r1, r2 = r0 - q * r1, u2 = u0 + q * u1;
        r0 = r1, r1 = r2, u0 = u1, u1 = u2, odd_step = !odd_step;
    }
    if (r1 != 1) return 0;
    return odd_step ? (m - u1) : u1;
}

namespace {

uint64_t cipolla_sqrt(const mont64 &M, uint64_t a, uint64_t am) noexcept {
    const uint64_t p = M.n;
    uint64_t t0 = 1;
    uint64_t w_plain = 0;
    for (;; ++t0) {
        w_plain = uint64_t((u128(t0) * t0 + p - a) % p);
        if (w_plain != 0 && jacobi(w_plain, p) == -1) break;
    }
    const uint64_t w = M.to(w_plain);
    struct fp2 {
        uint64_t x, y;
    };
    auto mul2 = [&](const fp2 &u, const fp2 &v) noexcept -> fp2 {
        const uint64_t xx = M.mul(u.x, v.x), yy = M.mul(u.y, v.y);
        const uint64_t xy = M.mul(u.x, v.y), yx = M.mul(u.y, v.x);
        return {M.add(xx, M.mul(w, yy)), M.add(xy, yx)};
    };
    fp2 res{M.one, 0}, base{M.to(t0), M.one};
    uint64_t e = (p >> 1) + 1;
    for (; e; e >>= 1) {
        if (e & 1) res = mul2(res, base);
        if (e > 1) base = mul2(base, base);
    }
    return (res.y == 0 && M.sqr(res.x) == am) ? M.from(res.x) : UINT64_MAX;
}

struct bsgs_entry {
    uint64_t v;
    uint32_t idx;
};

[[gnu::noinline]] uint64_t amm_prime_root(const mont64 &M, uint64_t am, uint64_t r, uint64_t m, unsigned s,
                                          bool *unsupported) noexcept {
    const uint64_t p = M.n;
    if (r > 1000000ull) {
        if (unsupported) *unsupported = true;
        return UINT64_MAX;
    }
    if (M.pow(am, (p - 1) / r) != M.one) return UINT64_MAX;
    uint64_t z = 2;
    while (M.pow(M.to(z), (p - 1) / r) == M.one) ++z;
    uint64_t c = M.pow(M.to(z), m);
    uint64_t wr = c;
    for (unsigned u = 1; u < s; ++u) wr = M.pow(wr, r);

    const uint64_t inv_m = invmod_u64(m % r, r), l = r - inv_m;
    const uint64_t k = uint64_t((u128(l) * m + 1) / r);
    uint64_t x = M.pow(am, k);
    uint64_t h = M.pow(M.pow(am, m), l);

    uint64_t B_step = 1;
    while (B_step * B_step < r) ++B_step;
    bsgs_entry tab[1024];
    uint64_t cur = M.one;
    for (uint64_t b = 0; b < B_step; ++b) {
        tab[b] = {cur, uint32_t(b)};
        cur = M.mul(cur, wr);
    }
    sbn4::algo::sort(tab, tab + B_step, [](const bsgs_entry &u, const bsgs_entry &v) {
        return u.v != v.v ? u.v < v.v : u.idx < v.idx;
    });
    const uint64_t giant = M.pow(wr, r - B_step);

    unsigned t = s;
    while (h != M.one) {
        unsigned i = 0;
        uint64_t d = h, prev = h;
        while (d != M.one) {
            prev = d;
            d = M.pow(d, r);
            ++i;
            if (i >= t) return UINT64_MAX;
        }
        uint64_t gamma = prev, e_log = 0;
        bool matched = false;
        for (uint64_t ig = 0; ig <= B_step; ++ig) {
            const auto *it = sbn4::algo::lower_bound(tab, tab + B_step, gamma, [](const bsgs_entry &u, uint64_t key) {
                return u.v < key;
            });
            if (it != tab + B_step && it->v == gamma) {
                e_log = ig * B_step + it->idx;
                matched = true;
                break;
            }
            gamma = M.mul(gamma, giant);
        }
        if (!matched || e_log == 0 || e_log >= r) return UINT64_MAX;
        const uint64_t j = r - e_log;
        uint64_t b = c;
        for (unsigned u = 0; u + i + 1 < t; ++u) b = M.pow(b, r);
        const uint64_t br = M.pow(b, r);
        x = M.mul(x, M.pow(b, j));
        h = M.mul(h, M.pow(br, j));
        c = br;
        t = i;
    }
    return M.pow(x, r) == am ? M.from(x) : UINT64_MAX;
}

}  // namespace

uint64_t sqrtmod(uint64_t a, uint64_t p) noexcept {
    if (p < 2) return UINT64_MAX;
    a %= p;
    if (a == 0 || p == 2) return a;
    if (!(p & 1)) return UINT64_MAX;
    if (jacobi(a, p) != 1) return UINT64_MAX;
    const mont64 M(p);
    const uint64_t am = M.to(a);
    if ((p & 3) == 3) {
        const uint64_t r = M.pow(am, (p >> 2) + 1);
        return M.sqr(r) == am ? M.from(r) : UINT64_MAX;
    }
    if ((p & 7) == 5) {
        const uint64_t a2 = M.add(am, am), v = M.pow(a2, (p - 5) >> 3), i = M.mul(a2, M.sqr(v));
        const uint64_t r = M.mul(M.mul(am, v), M.sub(i, M.one));
        return M.sqr(r) == am ? M.from(r) : UINT64_MAX;
    }
    uint64_t q = p - 1;
    unsigned s = 0;
    while (!(q & 1)) q >>= 1, ++s;
    if (s > 24) return cipolla_sqrt(M, a, am);
    uint64_t z = 2;
    while (jacobi(z, p) != -1) ++z;
    uint64_t m = s, c = M.pow(M.to(z), q), t = M.pow(am, q), r = M.pow(am, (q + 1) >> 1);
    while (t != M.one) {
        uint64_t i = 0, t2 = t;
        while (t2 != M.one) t2 = M.sqr(t2), ++i;
        uint64_t b = c;
        for (uint64_t k = 0; k + i + 1 < m; ++k) b = M.sqr(b);
        m = i, c = M.sqr(b), t = M.mul(t, c), r = M.mul(r, b);
    }
    return M.sqr(r) == am ? M.from(r) : UINT64_MAX;
}

uint64_t cbrtmod(uint64_t a, uint64_t p) noexcept {
    if (p < 2) return UINT64_MAX;
    a %= p;
    if (a == 0 || p <= 3) return a;
    if (!(p & 1)) return UINT64_MAX;
    const mont64 M(p);
    const uint64_t am = M.to(a);
    if (p % 3 == 2) {
        const uint64_t r = M.pow(am, uint64_t((2 * u128(p) - 1) / 3));
        return M.mul(M.sqr(r), r) == am ? M.from(r) : UINT64_MAX;
    }
    if (p % 9 == 7) {
        const uint64_t r = M.pow(am, (p + 2) / 9);
        return M.mul(M.sqr(r), r) == am ? M.from(r) : UINT64_MAX;
    }
    if (p % 9 == 4) {
        const uint64_t r = M.pow(am, uint64_t((2 * u128(p) + 1) / 9));
        return M.mul(M.sqr(r), r) == am ? M.from(r) : UINT64_MAX;
    }
    if (M.pow(am, (p - 1) / 3) != M.one) return UINT64_MAX;
    uint64_t m = p - 1;
    unsigned s = 0;
    while (m % 3 == 0) m /= 3, ++s;
    uint64_t z = 2;
    while (M.pow(M.to(z), (p - 1) / 3) == M.one) ++z;
    auto cube = [&](uint64_t v) noexcept { return M.mul(M.sqr(v), v); };
    uint64_t c = M.pow(M.to(z), m), w3 = c;
    for (unsigned u = 1; u < s; ++u) w3 = cube(w3);

    const uint64_t l = (m % 3 == 1) ? 2 : 1;
    const uint64_t k = uint64_t((u128(l) * m + 1) / 3);
    uint64_t x = M.pow(am, k);
    uint64_t b = M.pow(am, m);
    uint64_t h = (l == 2) ? M.sqr(b) : b;

    unsigned t = s;
    while (h != M.one) {
        unsigned i = 0;
        uint64_t d = h, prev = h;
        while (d != M.one) {
            prev = d;
            d = cube(d);
            ++i;
            if (i >= t) return UINT64_MAX;
        }
        uint64_t bs = c;
        for (unsigned u = 0; u + i + 1 < t; ++u) bs = cube(bs);
        const uint64_t b3 = cube(bs);
        if (prev == w3) {
            x = M.mul(x, M.sqr(bs));
            h = M.mul(h, M.sqr(b3));
        } else {
            x = M.mul(x, bs);
            h = M.mul(h, b3);
        }
        c = b3;
        t = i;
    }
    return cube(x) == am ? M.from(x) : UINT64_MAX;
}

uint64_t rootmod(uint64_t a, uint64_t k, uint64_t p, bool *unsupported) noexcept {
    if (unsupported) *unsupported = false;
    if (p < 2 || k == 0) return UINT64_MAX;
    a %= p;
    if (p == 2 || k == 1 || a == 0) return a;
    if (!(p & 1)) return UINT64_MAX;
    const mont64 M(p);
    const uint64_t g = uint64_t(gcd(u128(k), u128(p - 1)));
    const uint64_t kg = k / g, pg = (p - 1) / g;
    if (M.pow(M.to(a), pg) != M.one) return UINT64_MAX;
    uint64_t cur = a;
    if (g == 1 || pg > 1) {
        const uint64_t u = (pg == 1) ? 1 : invmod_u64(kg % pg, pg);
        if (u == 0) return UINT64_MAX;
        if (u != 1) cur = M.from(M.pow(M.to(a), u));
    }
    word_factor wf[word_factor_max];
    const unsigned nf = factor_word(g, wf);
    for (unsigned fi = 0; fi < nf; ++fi) {
        const uint64_t r = uint64_t(wf[fi].p);
        for (uint32_t e = 0; e < wf[fi].e; ++e) {
            if (r == 2) {
                cur = sqrtmod(cur, p);
            } else if (r == 3) {
                cur = cbrtmod(cur, p);
            } else {
                uint64_t m = p - 1;
                unsigned s = 0;
                while (m % r == 0) m /= r, ++s;
                const uint64_t cm = M.to(cur);
                if (s == 1) {
                    const uint64_t inv_r = invmod_u64(r % m, m);
                    const uint64_t rt = M.pow(cm, inv_r);
                    cur = (M.pow(rt, r) == cm) ? M.from(rt) : UINT64_MAX;
                } else {
                    cur = amm_prime_root(M, cm, r, m, s, unsupported);
                }
            }
            if (cur == UINT64_MAX) return UINT64_MAX;
        }
    }
    return M.from(M.pow(M.to(cur), k)) == a ? cur : UINT64_MAX;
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
