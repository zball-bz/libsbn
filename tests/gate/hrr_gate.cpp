// SPDX-License-Identifier: LGPL-3.0-or-later
// A_k(n) as a product of cosines (nt/hrr.hpp) against Selberg's sum (Whiteman 1956, Johansson 2012 eq. 2.1):
//   sqrt(3 / k) A_k(n) = sum over 0 <= l < 2k with (3 l^2 + l) / 2 = -n (mod k) of (-1)^l cos((6 l + 1) pi / 6k)
// in long double, for every k <= 1200 at n = 0..3, random 64-bit n and n near 10^20, 10^21 (128-bit), and random k to
// 10^6. Also the square roots modulo prime powers and the identity the rest's shortcut rests on,
// (1 - 24 n1) k2^2 = 1 - 24 n (mod k1) with n1 from eq. 2.9.
#include "nt/hrr.hpp"
#include "support/gate.hpp"
#include <cmath>
#include <initializer_list>
#include <numeric>

using namespace sbn4;
using namespace sbn4::nt;

static hrr_factors factor(uint64_t k) {
    hrr_factors f;
    for (uint64_t p = 2; p * p <= k; ++p)
        if (k % p == 0) {
            unsigned e = 0;
            while (k % p == 0) k /= p, ++e;
            f.p[f.count] = p, f.e[f.count++] = uint8_t(e);
        }
    if (k > 1) f.p[f.count] = k, f.e[f.count++] = 1;
    return f;
}

static long double selberg(uint64_t k, u128 n) {
    const uint64_t target = uint64_t((u128(k) - n % k) % k);   // -n mod k
    long double s = 0;
    uint64_t t = 0;   // (3 l^2 + l) / 2 mod k
    for (uint64_t l = 0; l < 2 * k; ++l) {
        if (t == target) {
            const long double c = cosl((6.0L * (long double)l + 1) * 3.14159265358979323846264338327950288L / (6.0L * (long double)k));
            s += (l & 1) ? -c : c;
        }
        t = (t + 3 * l + 2) % k;   // f(l + 1) - f(l) = 3 l + 2
    }
    return s;
}

static long double ours(const hrr_value &v) {
    if (!v.sign) return 0;
    long double x = v.sign * ldexpl(1.0L, int(v.twos)) * sqrtl((v.r3 ? 3.0L : 1.0L) / (v.r2 ? 2.0L : 1.0L));
    for (unsigned i = 0; i < v.count; ++i) {
        CHECK(v.angle[i].num > 0 && 2 * v.angle[i].num < v.angle[i].den && std::gcd(v.angle[i].num, v.angle[i].den) == 1);
        x *= cosl(3.14159265358979323846264338327950288L * (long double)v.angle[i].num / (long double)v.angle[i].den);
    }
    return x;
}

static void one(uint64_t k, u128 n) {
    const hrr_value v = hrr_eval(k, factor(k), n);
    const long double a = ours(v), b = selberg(k, n);
    const long double tol = 1e-12L * (2 + (long double)k);
    CHECK_MSG(fabsl(a - b) <= tol, "k %llu n %llu:%llu ours %.15Lg selberg %.15Lg", (unsigned long long)k,
              (unsigned long long)(n >> 64), (unsigned long long)n, a, b);
    if (!v.sign) CHECK_MSG(fabsl(b) <= tol, "k %llu: zero but selberg %.6Lg", (unsigned long long)k, b);
}

int main() {
    gate::rng r(0x9e3779b97f4a7c15ull);
    const u128 e20 = u128(10000000000ull) * 10000000000ull, e21 = e20 * 10;
    // every k to 1200 at small n, random n, and n near 10^20, 10^21
    for (uint64_t k = 1; k <= 1200; ++k) {
        for (u128 n : {u128(0), u128(1), u128(2), u128(3)}) one(k, n);
        one(k, r());
        one(k, e20 + r() % 1000);
        one(k, e21 - r() % 1000);
    }
    // random k to 10^6 (all shapes: 2^a, 3^b, prime powers above 3), random n
    for (int i = 0; i < 160; ++i) {
        uint64_t k = 1 + r() % 1000000;
        if (i % 8 == 1) k = (uint64_t(1) << (2 + r() % 12)) * (1 + 2 * (r() % 30));
        if (i % 8 == 2) k = 81 * 25 * 49 * (1 + r() % 4);
        if (i % 8 == 3) k = 3 * 5 * 7 * 11 * 13 * 17 * (1 + r() % 4);
        one(k, (u128(r()) << 64) | r());
    }
    // square roots modulo 2^j and p^l
    for (unsigned j = 3; j <= 62; ++j)
        for (int t = 0; t < 20; ++t) {
            const uint64_t mask = (uint64_t(1) << j) - 1, v = ((r() << 3) | 1) & mask;
            const uint64_t x = hrr_sqrt_2exp(v, j);
            CHECK(uint64_t(u128(x) * x) % (mask + 1) == v % (mask + 1));
        }
    for (uint64_t p : {uint64_t(5), uint64_t(7), uint64_t(11), uint64_t(13), uint64_t(97), uint64_t(65537)})
        for (unsigned l = 1; l <= 6; ++l) {
            uint64_t q = 1;
            for (unsigned i = 0; i < l; ++i) q = q > hrr_max_k / p ? 0 : q * p;
            if (!q) continue;   // within hrr_max_k only
            for (int t = 0; t < 20; ++t) {
                const uint64_t x0 = 1 + r() % (q - 1);
                if (x0 % p == 0) continue;
                const uint64_t v = uint64_t(u128(x0) * x0 % q);
                const uint64_t r0 = sqrtmod(v % p, p);
                const uint64_t x = hrr_sqrt_lift(r0, v, p, l, q);
                CHECK(uint64_t(u128(x) * x % q) == v);
            }
        }
    // (1 - 24 n1) k2^2 = 1 - 24 n (mod k1), n1 from eq. 2.9 (k1 a prime power above 3)
    static const uint8_t g24[24] = {24, 1, 2, 3, 4, 1, 6, 1, 8, 3, 2, 1, 12, 1, 2, 3, 8, 1, 6, 1, 4, 3, 2, 1};
    for (int t = 0; t < 4000; ++t) {
        const uint64_t ps[] = {5, 7, 11, 13, 17, 101, 997};
        const uint64_t p = ps[r() % 7];
        uint64_t k1 = p;
        for (unsigned l = r() % 3; l; --l) k1 *= p;
        uint64_t k2 = 1 + r() % 100000;
        while (std::gcd(k1, k2) != 1) ++k2;
        const u128 n = (u128(r()) << 8) ^ r();
        const uint64_t d1 = g24[k1 % 24], d2 = g24[k2 % 24], e = 24 / (d1 * d2);
        const uint64_t lhs = uint64_t(u128(k2) * k2 % k1 * d2 % k1 * e % k1);
        const uint64_t rhs = uint64_t((u128(d2 * e) * (n % k1) + (u128(k2) * k2 - 1) / d1 % k1) % k1);
        const uint64_t n1 = uint64_t(u128(rhs) * invmod(lhs, k1) % k1);
        const uint64_t a = uint64_t((u128(1) + u128(24) * (k1 - n1)) % k1 * (u128(k2) * k2 % k1) % k1);
        const uint64_t b = uint64_t((u128(1) + u128(24) * (k1 - n % k1)) % k1);
        CHECK(a == b);
    }
    // the roots' table (sqrt(1 - 24 n) mod p, one per prime: m_q = sqrt(1 - 24 n) (24 k / q)^-1): the same values as
    // without it, for every k to 3000 and random k to 2^20 (prime powers, 2- and 3-parts), n random and near 10^20; the
    // table filled in three slices (the ranks' way)
    {
        static uint32_t root[(uint64_t(1) << 20) / 2 + 1];
        const uint64_t pmax = uint64_t(1) << 20, entries = pmax / 2 + 1;
        for (u128 n : {u128(5), u128(r()), (u128(r()) << 64) | r(), e20 + 7}) {
            hrr_roots_fill(root, 0, entries / 3, n);
            hrr_roots_fill(root, entries / 3, 2 * entries / 3, n);
            hrr_roots_fill(root, 2 * entries / 3, entries, n);
            const hrr_roots R{root, pmax};
            auto same = [&](uint64_t k) {
                const hrr_factors f = factor(k);
                const hrr_value a = hrr_eval(k, f, n), b = hrr_eval(k, f, n, R);
                CHECK_MSG(a.sign == b.sign && a.twos == b.twos && a.r3 == b.r3 && a.r2 == b.r2 && a.count == b.count,
                          "k %llu: the table's shape differs", (unsigned long long)k);
                const long double va = ours(a), vb = ours(b);
                CHECK_MSG(fabsl(va - vb) <= 1e-15L * (1 + fabsl(va)), "k %llu: the table's value %.15Lg, without %.15Lg",
                          (unsigned long long)k, vb, va);
            };
            for (uint64_t k = 1; k <= 3000; ++k) same(k);
            for (int t = 0; t < 2000; ++t) {
                uint64_t k = 1 + r() % pmax;
                if (t % 4 == 1) k = (r() % 2 ? 9 : 4) * (1 + r() % 20000);
                if (t % 4 == 2) {   // (a square of a prime in the table)
                    const uint64_t ps[] = {5, 7, 11, 13, 97, 1009, 65537};
                    k = ps[r() % 7] * ps[r() % 7] * (1 + r() % 50);
                }
                same(k);
            }
        }
    }
    return gate::finish("hrr_gate");
}
