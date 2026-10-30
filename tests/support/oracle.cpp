// SPDX-License-Identifier: LGPL-3.0-or-later
#include "oracle.hpp"
#include <cstring>
#include <initializer_list>
#include <utility>
#include <vector>

namespace oracle {

using u128 = unsigned __int128;

uint64_t add_n(uint64_t *r, const uint64_t *a, const uint64_t *b, size_t n, uint64_t c) {
    for (size_t i = 0; i < n; ++i) {
        const u128 t = u128(a[i]) + b[i] + c;
        r[i] = uint64_t(t);
        c = uint64_t(t >> 64);
    }
    return c;
}

uint64_t sub_n(uint64_t *r, const uint64_t *a, const uint64_t *b, size_t n, uint64_t c) {
    for (size_t i = 0; i < n; ++i) {
        const u128 t = u128(a[i]) - b[i] - c;
        r[i] = uint64_t(t);
        c = uint64_t(t >> 64) ? 1 : 0;
    }
    return c;
}

uint64_t mul_1(uint64_t *r, const uint64_t *a, size_t n, uint64_t b, uint64_t c, bool accumulate) {
    for (size_t i = 0; i < n; ++i) {
        const u128 t = u128(a[i]) * b + c + (accumulate ? r[i] : 0);
        r[i] = uint64_t(t);
        c = uint64_t(t >> 64);
    }
    return c;
}

uint64_t submul_1(uint64_t *r, const uint64_t *a, size_t n, uint64_t b, uint64_t c) {
    // Subtract the product limb by limb: borrow = high(a_i*b + c + borrow-in) + (r_i < low).
    for (size_t i = 0; i < n; ++i) {
        const u128 t = u128(a[i]) * b + c;
        const uint64_t lo = uint64_t(t);
        c = uint64_t(t >> 64) + (r[i] < lo);
        r[i] -= lo;
    }
    return c;
}

void mul(uint64_t *r, const uint64_t *a, size_t an, const uint64_t *b, size_t bn) {
    std::memset(r, 0, (an + bn) * sizeof(uint64_t));
    for (size_t i = 0; i < an; ++i) {
        uint64_t carry = 0;
        for (size_t j = 0; j < bn; ++j) {
            const u128 t = u128(a[i]) * b[j] + r[i + j] + carry;
            r[i + j] = uint64_t(t);
            carry = uint64_t(t >> 64);
        }
        r[i + bn] = carry;
    }
}

namespace {

uint64_t mulmod(uint64_t x, uint64_t y, uint64_t p) { return uint64_t(u128(x) * y % p); }

uint64_t powmod(uint64_t x, uint64_t e, uint64_t p) {
    uint64_t r = 1;
    for (; e; e >>= 1, x = mulmod(x, x, p))
        if (e & 1) r = mulmod(r, x, p);
    return r;
}

bool is_prime(uint64_t n) {
    if (n < 2) return false;
    for (uint64_t q : {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37})
        if (n % q == 0) return n == q;
    uint64_t d = n - 1;
    unsigned s = 0;
    while (!(d & 1)) d >>= 1, ++s;
    for (uint64_t a : {2, 325, 9375, 28178, 450775, 9780504, 1795265022}) {
        uint64_t x = powmod(a % n, d, n);
        if (x == 0 || x == 1 || x == n - 1) continue;
        bool composite = true;
        for (unsigned i = 1; i < s && composite; ++i) {
            x = mulmod(x, x, n);
            if (x == n - 1) composite = false;
        }
        if (composite) return false;
    }
    return true;
}

uint64_t splitmix(uint64_t &state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

}  // namespace

uint64_t random_prime61(uint64_t &state) {
    for (;;) {
        const uint64_t c = (splitmix(state) >> 4) | (uint64_t(1) << 60) | 1;
        if (is_prime(c)) return c;
    }
}

uint64_t mod_words(const uint64_t *a, size_t n, uint64_t p) {
    uint64_t r = 0;
    for (size_t i = n; i-- > 0;) r = uint64_t(((u128(r) << 64) | a[i]) % p);
    return r;
}

bool product_matches(const uint64_t *a, size_t an, const uint64_t *b, size_t bn, const uint64_t *r,
                     size_t rn, unsigned primes, uint64_t &state) {
    for (size_t i = an + bn; i < rn; ++i)
        if (r[i]) return false;
    for (unsigned k = 0; k < primes; ++k) {
        const uint64_t p = random_prime61(state);
        if (mulmod(mod_words(a, an, p), mod_words(b, bn, p), p) != mod_words(r, rn, p)) return false;
    }
    return true;
}

namespace {

// Montgomery arithmetic modulo P = 29 * 2^57 + 1 (generator 3), R = 2^64.
constexpr uint64_t P = 29ull * (1ull << 57) + 1;
constexpr uint64_t inv_p_neg() {   // -P^-1 mod 2^64 by Newton iteration
    uint64_t x = 1;
    for (int i = 0; i < 6; ++i) x *= 2 - P * x;
    return 0 - x;
}
constexpr uint64_t PN = inv_p_neg();
uint64_t mont(u128 t) {
    const uint64_t m = uint64_t(t) * PN;
    const u128 u = (t + u128(m) * P) >> 64;
    return uint64_t(u >= P ? u - P : u);
}
uint64_t to_mont(uint64_t x) { return uint64_t((u128(x) << 64) % P); }
uint64_t mmul(uint64_t a, uint64_t b) { return mont(u128(a) * b); }
uint64_t madd(uint64_t a, uint64_t b) { const uint64_t c = a + b; return c >= P ? c - P : c; }
uint64_t msub(uint64_t a, uint64_t b) { return a >= b ? a - b : a + P - b; }
uint64_t mpow(uint64_t base_m, uint64_t e) {   // base in Montgomery form
    uint64_t r = to_mont(1);
    for (; e; e >>= 1, base_m = mmul(base_m, base_m))
        if (e & 1) r = mmul(r, base_m);
    return r;
}

void ntt(std::vector<uint64_t> &a, bool inverse) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    const uint64_t g = to_mont(3);
    for (size_t len = 2; len <= n; len <<= 1) {
        uint64_t w = mpow(g, (P - 1) / len);
        if (inverse) w = mpow(w, len - 1);
        for (size_t i = 0; i < n; i += len) {
            uint64_t x = to_mont(1);
            for (size_t j = 0; j < len / 2; ++j) {
                const uint64_t u = a[i + j], v = mmul(a[i + j + len / 2], x);
                a[i + j] = madd(u, v);
                a[i + j + len / 2] = msub(u, v);
                x = mmul(x, w);
            }
        }
    }
    if (inverse) {
        const uint64_t ninv = mpow(to_mont(n % P), P - 2);
        for (auto &x : a) x = mmul(x, ninv);
    }
}

}  // namespace

void convolve(const int64_t *a, size_t na, const int64_t *b, size_t nb, int64_t *out) {
    if (!na || !nb) return;
    size_t n = 1;
    while (n < na + nb - 1) n <<= 1;
    std::vector<uint64_t> x(n, 0), y(n, 0);
    auto load = [](int64_t v) { return to_mont(v < 0 ? P - uint64_t(-v) : uint64_t(v)); };
    for (size_t i = 0; i < na; ++i) x[i] = load(a[i]);
    for (size_t i = 0; i < nb; ++i) y[i] = load(b[i]);
    ntt(x, false);
    ntt(y, false);
    for (size_t i = 0; i < n; ++i) x[i] = mmul(x[i], y[i]);
    ntt(x, true);
    for (size_t k = 0; k < na + nb - 1; ++k) {
        const uint64_t v = mont(x[k]);   // out of Montgomery form
        out[k] = v > P / 2 ? -int64_t(P - v) : int64_t(v);
    }
}

namespace {

struct num {
    std::vector<uint64_t> w;   // little endian, no top zeros
    void trim() { while (!w.empty() && !w.back()) w.pop_back(); }
    bool zero() const { return w.empty(); }
};

num make(const uint64_t *a, size_t n) {
    num x{std::vector<uint64_t>(a, a + n)};
    x.trim();
    return x;
}

int cmp(const num &a, const num &b) {
    if (a.w.size() != b.w.size()) return a.w.size() > b.w.size() ? 1 : -1;
    for (size_t i = a.w.size(); i-- > 0;)
        if (a.w[i] != b.w[i]) return a.w[i] > b.w[i] ? 1 : -1;
    return 0;
}

void sub_in(num &a, const num &b) {   // a -= b, a >= b
    uint64_t c = 0;
    for (size_t i = 0; i < a.w.size(); ++i) {
        const uint64_t y = i < b.w.size() ? b.w[i] : 0;
        const uint64_t t = a.w[i] - y - c;
        c = (a.w[i] < y) || (a.w[i] - y < c);
        a.w[i] = t;
    }
    a.trim();
}

size_t low_zero_bits(const num &a) {
    size_t i = 0;
    while (!a.w[i]) ++i;
    return 64 * i + size_t(__builtin_ctzll(a.w[i]));
}

void shift_down(num &a, size_t bits) {
    const size_t q = bits / 64;
    const unsigned r = bits % 64;
    a.w.erase(a.w.begin(), a.w.begin() + long(q));
    if (r)
        for (size_t i = 0; i < a.w.size(); ++i)
            a.w[i] = (a.w[i] >> r) | (i + 1 < a.w.size() ? a.w[i + 1] << (64 - r) : 0);
    a.trim();
}

}  // namespace

size_t gcd(uint64_t *g, const uint64_t *ap, size_t an, const uint64_t *bp, size_t bn) {
    num a = make(ap, an), b = make(bp, bn);
    if (a.zero() || b.zero()) {
        const num &v = a.zero() ? b : a;
        for (size_t i = 0; i < v.w.size(); ++i) g[i] = v.w[i];
        return v.w.size();
    }
    const size_t za = low_zero_bits(a), zb = low_zero_bits(b), common = za < zb ? za : zb;
    shift_down(a, za);
    shift_down(b, zb);
    for (;;) {   // both odd
        const int c = cmp(a, b);
        if (!c) break;
        if (c < 0) std::swap(a, b);
        sub_in(a, b);
        shift_down(a, low_zero_bits(a));
    }
    // g = a << common
    const size_t q = common / 64;
    const unsigned r = common % 64;
    for (size_t i = 0; i < q; ++i) g[i] = 0;
    uint64_t carry = 0;
    size_t n = q;
    for (size_t i = 0; i < a.w.size(); ++i) {
        g[n++] = r ? (a.w[i] << r) | carry : a.w[i];
        carry = r ? a.w[i] >> (64 - r) : 0;
    }
    if (carry) g[n++] = carry;
    return n;
}

int jacobi(const uint64_t *ap, size_t an, const uint64_t *np, size_t nn) {
    num a = make(ap, an), n = make(np, nn);
    int result = 1;
    for (;;) {
        if (a.zero()) return n.w.size() == 1 && n.w[0] == 1 ? result : 0;
        const size_t z = low_zero_bits(a);
        if ((z & 1) && ((n.w[0] & 7) == 3 || (n.w[0] & 7) == 5)) result = -result;
        shift_down(a, z);
        if (cmp(a, n) < 0) {
            std::swap(a, n);
            if ((a.w[0] & 3) == 3 && (n.w[0] & 3) == 3) result = -result;
        }
        sub_in(a, n);
    }
}

}  // namespace oracle
