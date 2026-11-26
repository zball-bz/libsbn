// SPDX-License-Identifier: LGPL-3.0-or-later
// Word number theory for the factorization (docs/design/factor.md 3, 4): mont64 (Montgomery form, products, squares,
// sums, differences, powers) against u128 remainders for odd moduli of every size to 2^64 - 1; powmod for odd and even
// moduli; is_prime in both orders (base 2 first, every base at once) against a sieve below 2^21 and against an
// independent Miller-Rabin (the first twelve prime bases, deterministic below psi_12 > 2^64, on remainders) on random
// numbers of every bit length; the least strong pseudoprimes psi_1 .. psi_11 to the first t prime bases and Jaeschke's
// 4759123141 for 2, 7, 61 (factors and pseudoprimality checked), base-2 strong pseudoprimes, Carmichael numbers
// (Chernick's (6k+1)(12k+1)(18k+1)), products p (2p - 1), prime squares and products of two 32-bit primes; the largest
// primes below 2^32, 2^63 and 2^64 and the composites above them.
#include "nt/word.hpp"
#include "support/gate.hpp"
#include <vector>

using namespace sbn4::nt;

namespace {

uint64_t ref_mul(uint64_t a, uint64_t b, uint64_t m) { return uint64_t(u128(a) * b % m); }
uint64_t ref_pow(uint64_t a, uint64_t e, uint64_t m) {
    uint64_t r = 1 % m;
    for (a %= m; e; e >>= 1, a = ref_mul(a, a, m))
        if (e & 1) r = ref_mul(r, a, m);
    return r;
}
// deterministic for n < psi_12 > 2^64 (the first twelve prime bases), independent of the library's base sets
bool ref_prime(uint64_t n) {
    if (n < 2) return false;
    for (uint64_t q : {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37})
        if (n % q == 0) return n == q;
    uint64_t d = n - 1;
    unsigned s = 0;
    while (!(d & 1)) d >>= 1, ++s;
    for (uint64_t a : {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37}) {
        uint64_t x = ref_pow(a, d, n);
        if (x == 0 || x == 1 || x == n - 1) continue;
        bool composite = true;
        for (unsigned i = 1; i < s && composite; ++i)
            if ((x = ref_mul(x, x, n)) == n - 1) composite = false;
        if (composite) return false;
    }
    return true;
}
bool ref_sprp(uint64_t n, uint64_t a) {   // n odd > a
    uint64_t d = n - 1;
    unsigned s = 0;
    while (!(d & 1)) d >>= 1, ++s;
    uint64_t x = ref_pow(a, d, n);
    if (x == 1 || x == n - 1) return true;
    for (unsigned i = 1; i < s; ++i)
        if ((x = ref_mul(x, x, n)) == n - 1) return true;
    return false;
}

uint64_t bits(gate::rng &g, unsigned b) {   // uniform with exactly b bits (b >= 1)
    const uint64_t top = uint64_t(1) << (b - 1);
    return b == 64 ? g() | top : top | (g() & (top - 1));
}

static_assert(is_prime(18446744073709551557ull) && !is_prime(18446744073709551615ull) && is_prime(2) && !is_prime(1) &&
              is_prime(18446744073709551557ull, true) && !is_prime(3825123056546413051ull, true));

}  // namespace

int main() {
    const double t0 = gate::seconds();
    gate::rng g(0xfac7'0001);

    // mont64 against u128 remainders
    {
        std::vector<uint64_t> mods = {3, 5, 7, 9, 15, 255, 257, 65535, 65537, (uint64_t(1) << 32) - 1,
                                      (uint64_t(1) << 32) + 1, (uint64_t(1) << 63) - 1, (uint64_t(1) << 63) + 1,
                                      ~uint64_t(0), ~uint64_t(0) - 2, 18446744073709551557ull};
        for (unsigned b = 2; b <= 64; ++b)
            for (int i = 0; i < 12; ++i) mods.push_back(bits(g, b) | 1);
        bool ok = true;
        for (uint64_t n : mods) {
            const mont64 M(n);
            ok = ok && n * M.inv == 1 && M.one == ref_pow(2, 64, n) && M.r2 == ref_mul(M.one, M.one, n);
            for (int i = 0; i < 64; ++i) {
                const uint64_t a = i < 4 ? (i < 2 ? i : n - 1 - (i - 2)) : g() % n, b = i & 1 ? n - 1 : g() % n;
                const uint64_t x = M.to(a), y = M.to(b), raw = g();
                ok = ok && x < n && y < n && M.from(x) == a && M.to(raw) == ref_mul(raw % n, M.one, n);
                ok = ok && M.from(M.mul(x, y)) == ref_mul(a, b, n) && M.from(M.sqr(x)) == ref_mul(a, a, n);
                ok = ok && M.from(M.add(x, y)) == uint64_t((u128(a) + b) % n);
                ok = ok && M.from(M.sub(x, y)) == uint64_t((u128(a) + n - b) % n);
                ok = ok && M.mul(x, y) < n && M.add(x, y) < n && M.sub(x, y) < n;
                const uint64_t e = i < 3 ? uint64_t(i) : i < 6 ? ~uint64_t(0) - uint64_t(i - 3) : g() >> (g() & 63);
                ok = ok && M.from(M.pow(x, e)) == ref_pow(a, e, n);
            }
            ok = ok && M.from(M.minus_one()) == n - 1;
        }
        CHECK(ok);
        // powmod: Montgomery for odd moduli > 1, remainders otherwise
        ok = true;
        for (int i = 0; i < 4000; ++i) {
            const uint64_t m = i < 3 ? uint64_t(i + 1) : bits(g, 1 + unsigned(g.below(64))), a = g(),
                           e = i & 7 ? g() >> (g() & 63) : uint64_t(i & 8 ? 1 : 0);
            ok = ok && powmod(a, e, m) == ref_pow(a, e, m);
        }
        CHECK(ok);
    }

    // is_prime against a sieve below 2^21
    {
        const uint32_t N = 1u << 21;
        std::vector<uint8_t> comp(N, 0);
        comp[0] = comp[1] = 1;
        for (uint32_t p = 2; p * p < N; ++p)
            if (!comp[p])
                for (uint32_t q = p * p; q < N; q += p) comp[q] = 1;
        bool ok = true;
        for (uint32_t n = 0; n < N; ++n) ok = ok && is_prime(n) == !comp[n] && is_prime(n, true) == !comp[n];
        CHECK(ok);
    }

    // random numbers of every bit length and random primes against Sinclair's bases
    {
        bool ok = true;
        unsigned primes = 0;
        for (unsigned b = 22; b <= 64; ++b)
            for (int i = 0; i < 3000; ++i) {
                const uint64_t n = bits(g, b) | 1;
                const bool p = ref_prime(n);
                primes += p;
                ok = ok && is_prime(n) == p && is_prime(n, true) == p;
            }
        for (int i = 0; i < 20000; ++i) {
            const uint64_t n = g();
            const bool p = ref_prime(n);
            ok = ok && is_prime(n) == p && is_prime(n, true) == p;
        }
        CHECK(ok && primes > 2000);
    }

    // the least strong pseudoprimes to the first t prime bases, with their factors
    {
        struct psp { uint64_t n; unsigned t; std::vector<uint64_t> f; };
        const psp list[] = {
            {2047ull, 1, {23, 89}},
            {1373653ull, 2, {829, 1657}},
            {25326001ull, 3, {2251, 11251}},
            {3215031751ull, 4, {151, 751, 28351}},
            {2152302898747ull, 5, {6763, 10627, 29947}},
            {3474749660383ull, 6, {1303, 16927, 157543}},
            {341550071728321ull, 8, {10670053, 32010157}},
            {3825123056546413051ull, 11, {149491, 747451, 34233211}},
        };
        const uint64_t base[12] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
        bool ok = true;
        for (const psp &x : list) {
            uint64_t prod = 1;
            for (uint64_t f : x.f) prod *= f, ok = ok && ref_prime(f);
            ok = ok && prod == x.n && !is_prime(x.n) && !is_prime(x.n, true) && !ref_prime(x.n);
            for (unsigned i = 0; i < x.t; ++i) ok = ok && ref_sprp(x.n, base[i]);
            ok = ok && !ref_sprp(x.n, base[x.t]);
        }
        // base-2 strong pseudoprimes and Carmichael numbers
        for (uint64_t n : {2047ull, 3277ull, 4033ull, 4681ull, 8321ull, 15841ull, 29341ull, 42799ull, 49141ull,
                           52633ull, 65281ull, 74665ull, 80581ull, 85489ull, 88357ull, 90751ull, 561ull, 1105ull,
                           1729ull, 2465ull, 2821ull, 6601ull, 8911ull, 41041ull, 825265ull, 321197185ull})
            ok = ok && !is_prime(n) && !is_prime(n, true);
        // Jaeschke's bound for 2, 7, 61: 4759123141 = 48781 * 97561 is a strong pseudoprime to all three
        ok = ok && 48781ull * 97561 == 4759123141ull && ref_sprp(4759123141ull, 2) && ref_sprp(4759123141ull, 7) &&
             ref_sprp(4759123141ull, 61) && !is_prime(4759123141ull) && !is_prime(4759123141ull, true);
        unsigned chernick = 0;
        for (uint64_t k = 1;; ++k) {   // (6k+1)(12k+1)(18k+1) < 2^64: k below about 2.4e5
            const u128 a = 6 * k + 1, b = 12 * k + 1, c = 18 * k + 1, n = a * b * c;
            if (n >> 64) break;
            if (ref_prime(uint64_t(a)) && ref_prime(uint64_t(b)) && ref_prime(uint64_t(c)))
                ++chernick, ok = ok && !is_prime(uint64_t(n)) && !is_prime(uint64_t(n), true);
        }
        // p (2p - 1) with both prime (often strong pseudoprimes to base 2), prime squares, two 32-bit primes
        unsigned pairs = 0;
        for (int i = 0; i < 400000 && pairs < 400; ++i) {
            const uint64_t p = bits(g, 20 + unsigned(g.below(12))) | 1, q = 2 * p - 1;
            if (!ref_prime(p) || !ref_prime(q)) continue;
            ++pairs, ok = ok && !is_prime(p * q) && !is_prime(p * q, true);
        }
        unsigned squares = 0, two = 0;
        for (int i = 0; i < 200000 && (squares < 300 || two < 300); ++i) {
            const uint64_t p = bits(g, 32) | 1, q = bits(g, 32) | 1;
            const bool pp = ref_prime(p), qp = ref_prime(q);
            if (pp) ++squares, ok = ok && !is_prime(p * p) && !is_prime(p * p, true);
            if (pp && qp) ++two, ok = ok && !is_prime(p * q) && !is_prime(p * q, true);
        }
        CHECK(ok && chernick > 20 && pairs == 400 && squares >= 300 && two >= 300);
        // the largest primes below 2^32, 2^63, 2^64, and their neighbours
        CHECK(is_prime(4294967291ull) && is_prime(9223372036854775783ull) && is_prime(18446744073709551557ull) &&
              is_prime(4294967291ull, true) && is_prime(9223372036854775783ull, true) &&
              is_prime(18446744073709551557ull, true));
        bool none = true;
        for (uint64_t n = 4294967292ull; n < (uint64_t(1) << 32); ++n) none = none && !is_prime(n) && !is_prime(n, true);
        for (uint64_t n = 9223372036854775784ull; n < (uint64_t(1) << 63); ++n)
            none = none && !is_prime(n) && !is_prime(n, true);
        for (uint64_t n = 18446744073709551558ull; n; ++n) none = none && !is_prime(n) && !is_prime(n, true);
        CHECK(none);
    }

    // kronecker(int64_t, int64_t) exhaustively on [-64, 64] x [-64, 64] plus edges
    {
        auto ref_kron_prime = [](int64_t a, int64_t p) {
            if (p == 2) return (a & 1) == 0 ? 0 : (((a & 7) == 3 || (a & 7) == 5) ? -1 : 1);
            int64_t r = a % p;
            if (r < 0) r += p;
            if (r == 0) return 0;
            const uint64_t e = ref_pow(uint64_t(r), uint64_t((p - 1) / 2), uint64_t(p));
            return e == 1 ? 1 : -1;
        };
        auto ref_kron = [&](int64_t a, int64_t n) -> int {
            if (n == 0) return (a == 1 || a == -1) ? 1 : 0;
            if (a == 0) return (n == 1 || n == -1) ? 1 : 0;
            int s = 1;
            uint64_t nu = n < 0 ? uint64_t(0) - uint64_t(n) : uint64_t(n);
            if (n < 0 && a < 0) s = -s;
            while ((nu & 1) == 0) s *= ref_kron_prime(a, 2), nu >>= 1;
            for (uint64_t p = 3; p * p <= nu; p += 2) {
                while (nu % p == 0) s *= ref_kron_prime(a, int64_t(p)), nu /= p;
            }
            if (nu > 1) s *= ref_kron_prime(a, int64_t(nu));
            return s;
        };
        bool ok = true;
        for (int64_t a = -64; a <= 64; ++a)
            for (int64_t n = -64; n <= 64; ++n) ok = ok && kronecker(a, n) == ref_kron(a, n);
        ok = ok && kronecker(INT64_MIN, -1) == -1 && kronecker(INT64_MIN, 1) == 1 && kronecker(INT64_MIN, 2) == 0;
        ok = ok && kronecker(INT64_MAX, INT64_MIN) == kronecker(INT64_MAX, -1) * 1;   // |-1| * (INT64_MAX / 2)^63
        CHECK(ok);
    }

    // sqrtmod, cbrtmod, rootmod on primes across all congruence classes, Proth primes (Cipolla), 2^64 edges, BSGS
    {
        bool ok = true;
        // Small primes exhaustive verification for sqrtmod, cbrtmod, rootmod
        for (uint64_t p : {2ull, 3ull, 5ull, 7ull, 13ull, 17ull, 19ull, 29ull, 31ull, 37ull, 73ull, 97ull, 109ull}) {
            std::vector<bool> is_sq(p, false), is_cb(p, false);
            for (uint64_t x = 0; x < p; ++x) is_sq[x * x % p] = true, is_cb[(x * x % p) * x % p] = true;
            for (uint64_t a = 0; a < p; ++a) {
                const uint64_t r2 = sqrtmod(a, p);
                ok = ok && (is_sq[a] ? (r2 < p && r2 * r2 % p == a) : (r2 == UINT64_MAX));
                const uint64_t r3 = cbrtmod(a, p);
                ok = ok && (is_cb[a] ? (r3 < p && ((r3 * r3 % p) * r3 % p) == a) : (r3 == UINT64_MAX));
            }
            for (uint64_t k :
                 {uint64_t(1), uint64_t(2), uint64_t(3), uint64_t(4), uint64_t(5), uint64_t(6), uint64_t(12), p - 1}) {
                std::vector<bool> is_rk(p, false);
                for (uint64_t x = 0; x < p; ++x) is_rk[ref_pow(x, k, p)] = true;
                for (uint64_t a = 0; a < p; ++a) {
                    bool unsup = false;
                    const uint64_t rk = rootmod(a, k, p, &unsup);
                    ok = ok && !unsup && (is_rk[a] ? (rk < p && ref_pow(rk, k, p) == a) : (rk == UINT64_MAX));
                }
            }
        }
        // Large primes including Cipolla s > 24 (NTT primes & Proth primes), p % 9 == 1 with 3^s | p-1, and 64-bit primes
        const std::vector<uint64_t> big_primes = {
            998244353ull,               // 119 * 2^23 + 1
            2013265921ull,              // 15 * 2^27 + 1 (Cipolla s=27)
            4179340454199820289ull,     // 29 * 2^57 + 1 (Cipolla s=57, p % 9 == 1)
            1945555039024054273ull,     // 27 * 2^56 + 1 (both s=56 and 3^3 | p-1)
            1000000000000000003ull,     // ~1e18
            9223372036854775783ull,     // < 2^63
            18446744073709551557ull,    // largest prime < 2^64 (p % 3 == 1, p % 4 == 1)
            18446744073709551533ull,    // large 64-bit prime
        };
        for (uint64_t p : big_primes) {
            for (int i = 0; i < 16; ++i) {
                const uint64_t x = g() % p;
                const uint64_t sq = ref_mul(x, x, p);
                const uint64_t r2 = sqrtmod(sq, p);
                ok = ok && r2 < p && ref_mul(r2, r2, p) == sq;
                const uint64_t cb = ref_mul(sq, x, p);
                const uint64_t r3 = cbrtmod(cb, p);
                ok = ok && r3 < p && ref_mul(ref_mul(r3, r3, p), r3, p) == cb;
                for (uint64_t k : {5ull, 6ull, 7ull, 12ull, 30ull}) {
                    const uint64_t ak = ref_pow(x, k, p);
                    bool unsup = false;
                    const uint64_t rk = rootmod(ak, k, p, &unsup);
                    ok = ok && !unsup && rk < p && ref_pow(rk, k, p) == ak;
                }
            }
            // Non-residues for p > 2
            unsigned nr2 = 0;
            for (uint64_t c = 2; nr2 < 5 && c < 100; ++c) {
                if (jacobi(c, p) == -1) ++nr2, ok = ok && sqrtmod(c, p) == UINT64_MAX && rootmod(c, 2, p) == UINT64_MAX;
            }
            if ((p - 1) % 3 == 0) {
                unsigned nr3 = 0;
                for (uint64_t c = 2; nr3 < 3 && c < 200; ++c) {
                    if (ref_pow(c, (p - 1) / 3, p) != 1)
                        ++nr3, ok = ok && cbrtmod(c, p) == UINT64_MAX && rootmod(c, 3, p) == UINT64_MAX;
                }
            }
        }
        // Explicitly test AMM with BSGS for r >= 5 and s >= 2 (e.g. r=101, r^2*m + 1; r=1009, r^2*m + 1)
        for (uint64_t r : {5ull, 7ull, 101ull, 1009ull}) {
            uint64_t p = 1;
            for (uint64_t m = 2;; m += 2) {
                if (m % r == 0) continue;
                const u128 cand = u128(r) * r * m + 1;
                if (cand >> 64) break;
                if (ref_prime(uint64_t(cand))) {
                    p = uint64_t(cand);
                    break;
                }
            }
            ok = ok && p > 1;
            for (int i = 0; i < 6; ++i) {
                const uint64_t x = g() % p, a = ref_pow(x, r, p);
                bool unsup = false;
                const uint64_t got = rootmod(a, r, p, &unsup);
                ok = ok && !unsup && got < p && ref_pow(got, r, p) == a;
            }
            uint64_t nonr = 2;
            while (ref_pow(nonr, (p - 1) / r, p) == 1) ++nonr;
            bool unsup = false;
            ok = ok && rootmod(nonr, r, p, &unsup) == UINT64_MAX && !unsup;
        }
        // Explicitly test unsupported threshold r > 1000000 with r^2 | (p - 1): e.g. r = 1000003
        {
            const uint64_t r = 1000003ull;
            uint64_t p = 0;
            for (uint64_t m = 2; m < 200; m += 2) {
                const uint64_t cand = r * r * m + 1;
                if (ref_prime(cand)) {
                    p = cand;
                    break;
                }
            }
            ok = ok && p > 0;
            bool unsup = false;
            const uint64_t res = rootmod(ref_pow(7, r, p), r, p, &unsup);
            ok = ok && unsup && res == UINT64_MAX;
        }
        CHECK(ok);
    }

    std::printf("factor_gate: mont64, powmod, is_prime, kronecker, sqrtmod/cbrtmod/rootmod; %.2f s\n",
                gate::seconds() - t0);
    return gate::finish("factor_gate");
}
