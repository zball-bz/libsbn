// SPDX-License-Identifier: LGPL-3.0-or-later
// Number theory on words (docs/design/layout.md 4.1; the sieves' arithmetic, docs/design/sieve.md section 3): the 2-adic inverse and exact division by it
// (Granlund and Montgomery), divisibility by one multiplication more; residues modulo a word modulus: products,
// powers, inverses, square roots (Tonelli and Shanks); the distinct roots of a small integer polynomial modulo a prime
// (Cantor and Zassenhaus).
#pragma once
#include <cstdint>

namespace sbn4::nt {

using u128 = unsigned __int128;

// x^-1 mod 2^64 for odd x: 5 bits from (3x) xor 2, then Newton's x' = x (2 - a x) four times (10, 20, 40, 80 bits).
constexpr uint64_t binvert(uint64_t a) noexcept {
    uint64_t x = (3 * a) ^ 2;
    x *= 2 - a * x;
    x *= 2 - a * x;
    x *= 2 - a * x;
    x *= 2 - a * x;
    return x;
}

// For odd l with inv = binvert(l): q = x * inv is x / l when l | x; l | x exactly when q * l < 2^64 (otherwise
// q * l = x + m 2^64 with m >= 1).
[[gnu::always_inline]] constexpr bool divides(uint64_t x, uint64_t l, uint64_t inv, uint64_t &q) noexcept {
    q = x * inv;
    return uint64_t((u128(q) * l) >> 64) == 0;
}

// floor(sqrt(n))
inline uint64_t isqrt(uint64_t n) noexcept {
    uint64_t r = uint64_t(__builtin_sqrt(double(n)));
    while (r && u128(r) * r > n) --r;
    while (u128(r + 1) * (r + 1) <= n) ++r;
    return r;
}

constexpr uint64_t mulmod(uint64_t a, uint64_t b, uint64_t m) noexcept { return uint64_t(u128(a) * b % m); }

constexpr uint64_t powmod(uint64_t a, uint64_t e, uint64_t m) noexcept {
    uint64_t r = 1 % m;
    for (a %= m; e; e >>= 1, a = mulmod(a, a, m))
        if (e & 1) r = mulmod(r, a, m);
    return r;
}

// n prime: trial division by the primes to 37, then Miller-Rabin to the bases 2 .. 37 (deterministic below
// 3.19e23, Sorenson and Webster's psi_12; every uint64_t is below it).
constexpr bool is_prime(uint64_t n) noexcept {
    if (n < 2) return false;
    constexpr uint64_t bases[12] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t q : bases)
        if (n % q == 0) return n == q;
    uint64_t d = n - 1;
    unsigned s = 0;
    while (!(d & 1)) d >>= 1, ++s;
    for (uint64_t a : bases) {
        uint64_t x = powmod(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (unsigned r = 1; r < s && composite; ++r)
            if ((x = mulmod(x, x, n)) == n - 1) composite = false;
        if (composite) return false;
    }
    return true;
}

// a^-1 mod m for gcd(a, m) = 1, m < 2^63 (extended Euclid); 0 when a is not invertible.
constexpr uint64_t invmod(uint64_t a, uint64_t m) noexcept {
    int64_t t = 0, nt = 1;
    uint64_t r = m, nr = a % m;
    while (nr) {
        const uint64_t q = r / nr;
        const int64_t tt = t - int64_t(q) * nt;
        t = nt, nt = tt;
        const uint64_t rr = r - q * nr;
        r = nr, nr = rr;
    }
    if (r != 1) return 0;
    return t < 0 ? uint64_t(t + int64_t(m)) : uint64_t(t);
}

// x mod m of a signed x
constexpr uint64_t smod(int64_t x, uint64_t m) noexcept {
    return x >= 0 ? uint64_t(x) % m : (m - (uint64_t(-(x + 1)) + 1) % m) % m;
}

// Residues modulo p < 2^32 by Barrett's reduction: m = floor((2^64 - 1) / p), q = mulhi(x, m) is floor(x / p) or one
// less (x m / 2^64 > x / p - 1), so x - q p < 2 p needs one subtraction at most.
struct barrett32 {
    uint64_t p, m;
    constexpr explicit barrett32(uint64_t modulus) noexcept : p(modulus), m(~uint64_t(0) / modulus) {}
    constexpr uint64_t reduce(uint64_t x) const noexcept {
        const uint64_t q = uint64_t((u128(x) * m) >> 64);
        uint64_t r = x - q * p;
        return r >= p ? r - p : r;
    }
    constexpr uint64_t mul(uint64_t a, uint64_t b) const noexcept { return reduce(a * b); }   // a, b < p
    constexpr uint64_t add(uint64_t a, uint64_t b) const noexcept { const uint64_t s = a + b; return s >= p ? s - p : s; }
    constexpr uint64_t sub(uint64_t a, uint64_t b) const noexcept { return a >= b ? a - b : a + p - b; }
    constexpr uint64_t pow(uint64_t a, uint64_t e) const noexcept {
        uint64_t r = 1 % p;
        for (; e; e >>= 1, a = mul(a, a))
            if (e & 1) r = mul(r, a);
        return r;
    }
};

// A square root of a modulo the odd prime p < 2^63 (Tonelli and Shanks), or UINT64_MAX when a is a non-residue.
uint64_t sqrtmod(uint64_t a, uint64_t p) noexcept;

// The same for p < 2^32 by Barrett's reduction.
uint64_t sqrtmod32(uint64_t a, const barrett32 &F) noexcept;

// The distinct roots modulo the prime p < 2^32 of c[0] + c[1] x + ... + c[degree] x^degree (degree <= 4, not every
// coefficient divisible by p), increasing, into roots[0 .. ); returns how many (at most degree). Small p by
// evaluation, linear ones by the inverse, quadratic ones by the discriminant's square root, others by gcd(f, x^p - x)
// split with gcd(., (x + a)^((p - 1) / 2) - 1) (Cantor and Zassenhaus); residues by Barrett's reduction.
unsigned poly_roots_mod(const int64_t *c, unsigned degree, uint64_t p, uint32_t *roots) noexcept;

}  // namespace sbn4::nt
