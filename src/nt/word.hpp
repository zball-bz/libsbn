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

// Montgomery arithmetic modulo an odd n < 2^64, R = 2^64 (docs/design/factor.md 3): values in Montgomery form x R mod
// n, in [0, n). REDC by the positive inverse (Hurchalla): m = t mod R times n^-1, t - m n's low word is zero, so the
// result is t's high word less m n's, plus n when that borrows: one comparison, any odd n.
struct mont64 {
    uint64_t n, inv, one, r2;   // n, n^-1 mod 2^64, R mod n, R^2 mod n
    constexpr explicit mont64(uint64_t odd) noexcept
        : n(odd), inv(binvert(odd)), one((uint64_t(0) - odd) % odd), r2(uint64_t(u128(one) * one % odd)) {}
    // t / R mod n for t < n R
    [[gnu::always_inline]] constexpr uint64_t redc(u128 t) const noexcept {
        const uint64_t m = uint64_t(t) * inv, mh = uint64_t((u128(m) * n) >> 64), th = uint64_t(t >> 64);
        return th >= mh ? th - mh : th - mh + n;
    }
    [[gnu::always_inline]] constexpr uint64_t mul(uint64_t a, uint64_t b) const noexcept { return redc(u128(a) * b); }
    [[gnu::always_inline]] constexpr uint64_t sqr(uint64_t a) const noexcept { return redc(u128(a) * a); }
    constexpr uint64_t add(uint64_t a, uint64_t b) const noexcept {
        const uint64_t t = n - b;
        return a >= t ? a - t : a + b;
    }
    constexpr uint64_t sub(uint64_t a, uint64_t b) const noexcept { return a >= b ? a - b : a - b + n; }
    constexpr uint64_t to(uint64_t a) const noexcept { return mul(a % n, r2); }   // any a
    constexpr uint64_t from(uint64_t a) const noexcept { return redc(a); }
    constexpr uint64_t minus_one() const noexcept { return n - one; }
    // x^e (both in Montgomery form; e >= 1), left to right
    constexpr uint64_t pow(uint64_t x, uint64_t e) const noexcept {
        uint64_t r = x;
        for (int i = 62 - __builtin_clzll(e | 1); i >= 0; --i) {
            r = sqr(r);
            if (e >> i & 1) r = mul(r, x);
        }
        return e ? r : one;
    }
};

constexpr uint64_t powmod(uint64_t a, uint64_t e, uint64_t m) noexcept {
    if (m & 1 && m > 1) {   // Montgomery
        const mont64 M(m);
        return e ? M.from(M.pow(M.to(a), e)) : 1;
    }
    uint64_t r = 1 % m;
    for (a %= m; e; e >>= 1, a = mulmod(a, a, m))
        if (e & 1) r = mulmod(r, a, m);
    return r;
}

// n odd > every base a[i] a strong probable prime to all K bases, n - 1 = d 2^s with d odd: the K powers a^d share
// d's bits, so they run as K independent chains (the multiplier's throughput, not one chain's latency, bounds them);
// a[0] = 2 multiplies by doubling.
template <unsigned K>
constexpr bool strong_probable_prime(const mont64 &M, const uint64_t (&a)[K], uint64_t d, unsigned s) noexcept {
    static_assert(K >= 1);
    uint64_t x[K], b[K];
    for (unsigned i = 0; i < K; ++i) b[i] = M.to(a[i]), x[i] = b[i];
    for (int j = 62 - __builtin_clzll(d); j >= 0; --j) {
        for (unsigned i = 0; i < K; ++i) x[i] = M.sqr(x[i]);
        if (d >> j & 1) {
            x[0] = a[0] == 2 ? M.add(x[0], x[0]) : M.mul(x[0], b[0]);
            for (unsigned i = 1; i < K; ++i) x[i] = M.mul(x[i], b[i]);
        }
    }
    const uint64_t one = M.one, m1 = M.minus_one();
    bool pass[K];
    bool all = true;
    for (unsigned i = 0; i < K; ++i) all &= pass[i] = x[i] == one || x[i] == m1;
    for (unsigned r = 1; r < s && !all; ++r) {
        all = true;
        for (unsigned i = 0; i < K; ++i) {
            if (pass[i]) continue;
            x[i] = M.sqr(x[i]);
            if (x[i] == one) return false;   // a nontrivial square root of 1
            all &= pass[i] = x[i] == m1;
        }
    }
    return all;
}

// The bases of is_prime's set after 2 for odd n >= 2047 (n - 1 = d 2^s), interleaved
constexpr bool sprp_rest(const mont64 &M, uint64_t d, unsigned s) noexcept {
    const uint64_t n = M.n;
    if (n < 1373653) return strong_probable_prime<1>(M, {3}, d, s);
    if (n < 25326001) return strong_probable_prime<2>(M, {3, 5}, d, s);
    if (n < 4759123141ull) return strong_probable_prime<2>(M, {7, 61}, d, s);
    if (n < 2152302898747ull) return strong_probable_prime<4>(M, {3, 5, 7, 11}, d, s);
    if (n < 3474749660383ull) return strong_probable_prime<5>(M, {3, 5, 7, 11, 13}, d, s);
    return strong_probable_prime<6>(M, {325, 9375, 28178, 450775, 9780504, 1795265022}, d, s);
}

// n prime: trial division by the primes to 37, then Miller-Rabin to a base set that is deterministic below a bound
// (docs/design/factor.md 4): the first t primes below psi_t, the least strong pseudoprime to all of them (OEIS A014233:
// psi_1 = 2047, psi_2 = 1373653, psi_3 = 25326001, psi_5 = 2152302898747, psi_6 = 3474749660383); 2, 7, 61 below
// 4759123141 (Jaeschke), every 32-bit n; Sinclair's seven bases 2, 325, 9375, 28178, 450775, 9780504, 1795265022 for
// every uint64_t (all below n there).
// Order (measured, bench/runs/2026-11-03_factor): base 2 alone first, then the others as one interleaved pass: most
// composites stop after one chain's latency (64-bit after trial division 0.47x of all bases at once), primes pay a
// second pass (1.38x). likely_prime runs every base in one pass: the better order when more than about 0.34 (32-bit),
// 0.49 (40-bit), 0.58 (64-bit) of the n reaching Miller-Rabin are prime, such as factors split off a composite;
// random odd n that pass trial division are prime with probability about 9.4 / bits.
// is_prime's Miller-Rabin for odd n >= 41^2 without a prime factor to 37, from its Montgomery constants M (built once
// by the caller: factor_word's parts share them with rho and ECM)
constexpr bool is_prime_mont(const mont64 &M, bool likely_prime = false) noexcept {
    const uint64_t n = M.n;
    uint64_t d = n - 1;
    unsigned s = 0;
    while (!(d & 1)) d >>= 1, ++s;
    if (n < 2047) return strong_probable_prime<1>(M, {2}, d, s);
    if (likely_prime) {
        if (n < 1373653) return strong_probable_prime<2>(M, {2, 3}, d, s);
        if (n < 25326001) return strong_probable_prime<3>(M, {2, 3, 5}, d, s);
        if (n < 4759123141ull) return strong_probable_prime<3>(M, {2, 7, 61}, d, s);
        if (n < 2152302898747ull) return strong_probable_prime<5>(M, {2, 3, 5, 7, 11}, d, s);
        if (n < 3474749660383ull) return strong_probable_prime<6>(M, {2, 3, 5, 7, 11, 13}, d, s);
        return strong_probable_prime<7>(M, {2, 325, 9375, 28178, 450775, 9780504, 1795265022}, d, s);
    }
    if (!strong_probable_prime<1>(M, {2}, d, s)) return false;
    return sprp_rest(M, d, s);
}

constexpr bool is_prime(uint64_t n, bool likely_prime = false) noexcept {
    if (n < 2) return false;
    constexpr uint64_t small[12] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t q : small)
        if (n % q == 0) return n == q;
    if (n < 41 * 41) return true;
    return is_prime_mont(mont64(n), likely_prime);
}

// The Jacobi symbol (a / n) for odd n (binary algorithm: (2 / n) = -1 for n = 3, 5 mod 8, reciprocity flips the sign
// when both are 3 mod 4).
constexpr int jacobi(uint64_t a, uint64_t n) noexcept {
    int t = 1;
    a %= n;
    while (a) {
        const unsigned z = unsigned(__builtin_ctzll(a));
        a >>= z;
        if ((z & 1) && ((n & 7) == 3 || (n & 7) == 5)) t = -t;
        if ((a & 3) == 3 && (n & 3) == 3) t = -t;
        const uint64_t r = n % a;
        n = a, a = r;
    }
    return n == 1 ? t : 0;
}
// (a / n) for odd n < 2^128 and a < 2^64: a's twos by (2 / n), then reciprocity to (n mod a' / a')
constexpr int jacobi(uint64_t a, u128 n) noexcept {
    if (n >> 64 == 0) return jacobi(a, uint64_t(n));
    if (!a) return 0;
    int t = 1;
    const unsigned z = unsigned(__builtin_ctzll(a));
    a >>= z;
    if ((z & 1) && ((n & 7) == 3 || (n & 7) == 5)) t = -t;
    if ((a & 3) == 3 && (n & 3) == 3) t = -t;
    return a == 1 ? t : t * jacobi(uint64_t(n % a), a);
}

// The Kronecker symbol (a / n) for any signed 64-bit integers a, n (n may be 0, negative, or even).
constexpr int kronecker(int64_t a, int64_t n) noexcept {
    const uint64_t au = a < 0 ? uint64_t(0) - uint64_t(a) : uint64_t(a);
    uint64_t nu = n < 0 ? uint64_t(0) - uint64_t(n) : uint64_t(n);
    if (nu == 0) return au == 1 ? 1 : 0;
    if (au == 0) return nu == 1 ? 1 : 0;
    int t = 1;
    const unsigned v = unsigned(__builtin_ctzll(nu));
    if (v) {
        if (!(au & 1)) return 0;
        if ((v & 1) && ((au & 7) == 3 || (au & 7) == 5)) t = -t;
        nu >>= v;
    }
    if (n < 0 && a < 0) t = -t;
    if (nu == 1) return t;
    if (a < 0 && (nu & 2)) t = -t;
    return t * jacobi(au, nu);
}

// trailing zeros of x > 0
constexpr unsigned ctz128(u128 x) noexcept {
    return uint64_t(x) ? unsigned(__builtin_ctzll(uint64_t(x))) : 64 + unsigned(__builtin_ctzll(uint64_t(x >> 64)));
}

// gcd(a, b) (binary: Stein)
constexpr u128 gcd(u128 a, u128 b) noexcept {
    if (!a) return b;
    if (!b) return a;
    const unsigned z = ctz128(a | b);
    a >>= ctz128(a);
    do {
        b >>= ctz128(b);
        if (a > b) {
            const u128 t = a;
            a = b, b = t;
        }
        b -= a;
    } while (b);
    return a << z;
}

// floor(sqrt(n)) for n < 2^104 (the double's root is within one of it)
inline uint64_t isqrt(u128 n) noexcept {
    uint64_t r = uint64_t(__builtin_sqrt(double(n)));
    while (r && u128(r) * r > n) --r;
    while (u128(r + 1) * (r + 1) <= n) ++r;
    return r;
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

// a^-1 mod m for any uint64_t m >= 2 (up to 2^64 - 1) and gcd(a, m) = 1; 0 when m <= 1 or not invertible.
uint64_t invmod_u64(uint64_t a, uint64_t m) noexcept;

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

// A square root of a modulo the prime p < 2^64 (Tonelli-Shanks and Cipolla for high 2-adic valuation), or UINT64_MAX
// when a is a non-residue.
uint64_t sqrtmod(uint64_t a, uint64_t p) noexcept;

// The same for p < 2^32 by Barrett's reduction.
uint64_t sqrtmod32(uint64_t a, const barrett32 &F) noexcept;

// A cube root of a modulo the prime p < 2^64 (p = 2, 4, 7 mod 9 fast paths and AMM otherwise), or UINT64_MAX when
// a is a cubic non-residue.
uint64_t cbrtmod(uint64_t a, uint64_t p) noexcept;

// A k-th root x in [0, p) with x^k = a (mod p) for prime p < 2^64 and k >= 1, or UINT64_MAX when none exists.
// If gcd(k, p - 1) has a prime factor r > 1000000 with r^2 | (p - 1), sets *unsupported = true (if non-null) and
// returns UINT64_MAX.
uint64_t rootmod(uint64_t a, uint64_t k, uint64_t p, bool *unsupported = nullptr) noexcept;

// The distinct roots modulo the prime p < 2^32 of c[0] + c[1] x + ... + c[degree] x^degree (degree <= 4, not every
// coefficient divisible by p), increasing, into roots[0 .. ); returns how many (at most degree). Small p by
// evaluation, linear ones by the inverse, quadratic ones by the discriminant's square root, others by gcd(f, x^p - x)
// split with gcd(., (x + a)^((p - 1) / 2) - 1) (Cantor and Zassenhaus); residues by Barrett's reduction.
unsigned poly_roots_mod(const int64_t *c, unsigned degree, uint64_t p, uint32_t *roots) noexcept;

}  // namespace sbn4::nt
