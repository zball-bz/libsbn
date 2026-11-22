// SPDX-License-Identifier: LGPL-3.0-or-later
// A_k(n) as a product of cosines (nt/hrr.hpp; docs/design/partitions.md 4.6).
#include "nt/hrr.hpp"
#include "common/algo.hpp"
namespace sbn4::nt {

namespace {

inline uint64_t mulm(uint64_t a, uint64_t b, uint64_t m) noexcept { return uint64_t(u128(a) * b % m); }

// cos(pi num / den) into v: num taken mod 2 den, folded into [0, den / 2] (cos(pi (2 - t)) = cos(pi t), cos(pi (1 - t))
// = -cos(pi t)); cos 0 = 1 adds nothing, cos(pi / 2) = 0 zeroes the value
void push_cos(hrr_value &v, __int128 num, uint64_t den) noexcept {
    const __int128 twice = __int128(den) * 2;
    __int128 t = num % twice;
    if (t < 0) t += twice;
    uint64_t a = uint64_t(t);
    if (a > den) a = 2 * den - a;
    if (2 * a > den) a = den - a, v.sign = -v.sign;
    if (2 * a == den) {
        v.sign = 0;
        return;
    }
    if (a == 0) return;
    const uint64_t g = sbn4::algo::gcd(a, den);
    v.angle[v.count++] = {a / g, den / g};
}

// the part q = 2^a (a >= 2) at n1 (mod q): (-1)^a (-1 / m) sin(pi m / 2q), (3 m)^2 = 1 - 24 n1 (mod 8 q)
void part2(hrr_value &v, unsigned a, uint64_t q, uint64_t n1) noexcept {
    const uint64_t M = 8 * q;
    const uint64_t v1 = uint64_t((u128(1) + u128(24) * (M - n1 % M)) % M);
    const uint64_t r = hrr_sqrt_2exp(v1, a + 3);
    const uint64_t m = mulm(r, invmod(3, M), M);
    if (a & 1) v.sign = -v.sign;
    if ((m & 3) == 3) v.sign = -v.sign;
    push_cos(v, __int128(q) - __int128(m), 2 * q);   // sin(pi m / 2q) = cos(pi (q - m) / 2q)
}

// the part q = 3^b at n1 (mod q): 2 (-1)^(b+1) (m / 3) sin(4 pi m / 3q), (8 m)^2 = 1 - 24 n1 (mod 3 q)
void part3(hrr_value &v, unsigned b, uint64_t q, uint64_t n1) noexcept {
    const uint64_t M = 3 * q;
    const uint64_t v1 = uint64_t((u128(1) + u128(24) * (M - n1 % M)) % M);
    const uint64_t r = hrr_sqrt_lift(1, v1, 3, b + 1, M);
    const uint64_t m = mulm(r, invmod(8, M), M);
    if (!(b & 1)) v.sign = -v.sign;   // (-1)^(b+1)
    if (m % 3 == 2) v.sign = -v.sign;
    ++v.twos;
    push_cos(v, __int128(3 * q) - __int128(8) * __int128(m), 6 * q);   // sin(4 pi m / 3q) = cos(pi (3q - 8m) / 6q)
}

}  // namespace

uint64_t hrr_sqrt_2exp(uint64_t v, unsigned j) noexcept {
    // x^2 = v (mod 2^i) for i = 3 (x = 1, v = 1 mod 8); the next bit: x + 2^(i-1) changes x^2 by 2^i (mod 2^(i+1))
    const u128 mask = (u128(1) << j) - 1;
    u128 x = 1;
    for (unsigned i = 3; i < j; ++i)
        if (((x * x - v) >> i) & 1) x += u128(1) << (i - 1);
    return uint64_t(x & mask);
}

uint64_t hrr_sqrt_lift(uint64_t r, uint64_t v, uint64_t p, unsigned l, uint64_t q) noexcept {
    // Newton modulo q: each step doubles the p-adic precision (p does not divide 2 r)
    v %= q;
    r %= q;
    for (unsigned prec = 1; prec < l; prec *= 2) {
        const uint64_t t = (mulm(r, r, q) + q - v) % q;
        r = (r + q - mulm(t, invmod(2 * r % q, q), q)) % q;
    }
    (void)p;
    return r;
}

void hrr_roots_fill(uint32_t *root, uint64_t lo, uint64_t hi, u128 n) noexcept {
    if (lo >= hi) return;
    for (uint64_t i = lo; i < hi; ++i) root[i] = 0;
    // composites marked (any nonzero), by the odd primes q with q^2 below the slice's top
    const uint64_t top = 2 * hi - 1;
    for (uint64_t q = 3; q * q <= top; q += 2) {
        bool prime = true;
        for (uint64_t d = 3; d * d <= q && prime; d += 2) prime = q % d != 0;
        if (!prime) continue;
        uint64_t m = sbn4::algo::max(q * q, ((2 * lo + 1 + q - 1) / q) * q);
        if (!(m & 1)) m += q;
        for (; m <= top; m += 2 * q) root[m >> 1] = 1;
    }
    for (uint64_t i = sbn4::algo::max<uint64_t>(lo, 2); i < hi; ++i) {   // (index 2: 5, the first prime past 3)
        if (root[i]) continue;
        const uint64_t p = 2 * i + 1;
        const uint64_t a = uint64_t((u128(1) + u128(24) * (p - uint64_t(n % p))) % p);   // 1 - 24 n (mod p)
        if (a == 0) {
            root[i] = hrr_root_div;
            continue;
        }
        const uint64_t r = sqrtmod(a, p);
        root[i] = r == UINT64_MAX ? hrr_root_none : uint32_t(r);
    }
}

hrr_value hrr_eval(uint64_t k, const hrr_factors &f, u128 n, const hrr_roots &R) noexcept {
    hrr_value v;
    v.sign = 1;
    v.r3 = k % 3 != 0;
    v.r2 = k % 4 == 2;
    if (k == 1) return v;
    unsigned i = 0;
    uint64_t K = k, N = uint64_t(n % k);
    // the 2-part (eqs. 2.7, 2.8, 2.9 with 8 | k1)
    if (f.count && f.p[0] == 2) {
        const unsigned a = f.e[0];
        const uint64_t q = uint64_t(1) << a, K2 = K >> a;
        ++i;
        if (a == 1) {
            const uint64_t s = (K2 % 16) * (K2 % 16) % 16;   // K2^2 mod 16: (K2^2 - 1) / 8 mod 2
            const uint64_t n1 = (N + 2 - (s - 1) / 8) & 1;
            if (n1) v.sign = -v.sign;   // A_2(n1) = (-1)^n1
            if (K2 > 1) N = mulm(uint64_t((u128(8) * N + 1) % K2), invmod(32 % K2, K2), K2);
        } else if (K2 == 1) {
            part2(v, a, q, N % q);
        } else if (a == 2) {
            const uint64_t s = (K2 % 32) * (K2 % 32) % 32;   // (K2^2 - 1) / 8 mod 4
            const uint64_t n1 = (N % 4 + 8 - 2 - (s - 1) / 8) % 4;   // K2^2 = 1 (mod 8): its inverse mod 4 is 1
            part2(v, a, q, n1);
            v.sign = -v.sign;   // eq. 2.8 as printed is off by -1 (Selberg's sum, tests/gate/hrr_gate.cpp; FLINT has it too)
            N = mulm(uint64_t((u128(8) * N + 5) % K2), invmod(128 % K2, K2), K2);
        } else {
            // 8 | k1: d1 = 8, d2 e = 3: 3 K2^2 n1 = 3 n + (K2^2 - 1) / 8 (mod q);
            // 4^a 8 e n2 = 8 e n + (4^a - 1) / d2 (mod K2), d2 = gcd(24, K2) in {1, 3}, e = 3 / d2
            const uint64_t c = uint64_t(u128(K2) * K2 % (8 * u128(q)));
            const uint64_t t = (c - 1) / 8 % q;
            const uint64_t n1 = mulm(uint64_t((u128(3) * (N % q) + t) % q), invmod(3 * (c % q) % q, q), q);
            part2(v, a, q, n1);
            const uint64_t d2 = K2 % 3 == 0 ? 3 : 1, e = 3 / d2;
            const u128 four = u128(1) << (2 * a);
            const uint64_t rhs = uint64_t((u128(8 * e) * (N % K2) + (four - 1) / d2 % K2) % K2);
            const uint64_t coef = uint64_t(four % K2 * (8 * e) % K2);
            N = mulm(rhs, invmod(coef, K2), K2);
        }
        K = K2;
    }
    // the 3-part (eq. 2.9: d1 = 3, d2 = 1, e = 8)
    if (K > 1 && i < f.count && f.p[i] == 3) {
        const unsigned b = f.e[i];
        uint64_t q = 1;
        for (unsigned j = 0; j < b; ++j) q *= 3;
        const uint64_t K3 = K / q;
        ++i;
        if (K3 == 1) {
            part3(v, b, q, N % q);
        } else {
            // K3^2 8 n1 = 8 n + (K3^2 - 1) / 3 (mod q); q^2 24 n2 = 24 n + q^2 - 1 (mod K3)
            const uint64_t c = uint64_t(u128(K3) * K3 % (3 * u128(q)));
            const uint64_t t = (c - 1) / 3 % q;
            const uint64_t n1 = mulm(uint64_t((u128(8) * (N % q) + t) % q), invmod(8 * (c % q) % q, q), q);
            part3(v, b, q, n1);
            const u128 q2 = u128(q) * q;
            const uint64_t rhs = uint64_t((u128(24) * (N % K3) + (q2 - 1) % K3) % K3);
            const uint64_t coef = uint64_t(q2 % K3 * 24 % K3);
            N = mulm(rhs, invmod(coef, K3), K3);
        }
        K = K3;
    }
    if (K == 1 || !v.sign) return v;
    // the rest, prime to 6: v'' = 1 - 24 N (mod K); each part q = p^l: m = sqrt(v'') (24 K / q)^-1 (mod q)
    const uint64_t vk = uint64_t((u128(1) + u128(24) * (K - N % K)) % K);
    for (; i < f.count; ++i) {
        const uint64_t p = f.p[i];
        const unsigned l = f.e[i];
        uint64_t q = p;
        for (unsigned j = 1; j < l; ++j) q *= p;
        if (R.root && p <= R.pmax) {   // (the table: m = sqrt(1 - 24 n) (24 k / q)^-1 mod q)
            const uint32_t t = R.root[p >> 1];
            if (t == hrr_root_div) {
                if (l > 1) return v.sign = 0, v.count = 0, v;
                v.sign *= jacobi(3, q);
                continue;
            }
            if (t == hrr_root_none) return v.sign = 0, v.count = 0, v;
            uint64_t r = t;
            if (l > 1) {
                const uint64_t v0 = uint64_t((u128(1) + u128(24) * (q - uint64_t(n % q))) % q);
                r = hrr_sqrt_lift(t, v0, p, l, q);
            }
            const uint64_t m = mulm(r, invmod(mulm(24 % q, (k / q) % q, q), q), q);
            v.sign *= jacobi(3, q);
            ++v.twos;
            push_cos(v, __int128(4) * __int128(m), q);
            if (!v.sign) break;
            continue;
        }
        const uint64_t vq = vk % q;
        if (vq % p == 0) {
            if (l > 1) return v.sign = 0, v.count = 0, v;
            v.sign *= jacobi(3, q);
            continue;
        }
        const uint64_t r0 = sqrtmod(vq % p, p);
        if (r0 == UINT64_MAX) return v.sign = 0, v.count = 0, v;
        const uint64_t r = l > 1 ? hrr_sqrt_lift(r0, vq, p, l, q) : r0;
        const uint64_t m = mulm(r, invmod(mulm(24 % q, (K / q) % q, q), q), q);
        v.sign *= jacobi(3, q);
        ++v.twos;
        push_cos(v, __int128(4) * __int128(m), q);
        if (!v.sign) break;
    }
    if (!v.sign) v.count = 0;
    return v;
}

}  // namespace sbn4::nt
