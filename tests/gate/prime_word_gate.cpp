// SPDX-License-Identifier: LGPL-3.0-or-later
// Word primality to 2^104 (nt/factor.hpp, nt/prime_lanes.hpp; docs/design/factor.md 4.2, 5), against references that
// share no code with the library: products modulo n by Horner's rule in 23-bit pieces and u128 remainders, the
// Lucas sequences by their doubling formulas (U and V with halving), Jacobi symbols as products of Euler's criterion
// over the factors. Checks: jacobi for small odd n against Legendre products, for two-prime n of 100 bits against
// both factors; isqrt; the extra strong Lucas test (the library's ladder on both rings) = the reference on every
// odd non-square n below 5e4, its composites starting 989, 3239, 5777, 10877 (OEIS A217719); sprp_same and
// sprp_lanes the same on the kernel and the portable ring; is_prime_word against deterministic Miller-Rabin to 13
// bases below psi_13 and Baillie-PSW above, on random n of 65 .. 104 bits, random primes, balanced semiprimes,
// Chernick Carmichael numbers, psi_12 and psi_13 (their factors checked), a strong pseudoprime to the first 17
// primes that only the Lucas test rejects, prime squares, n >= 2^104; the proof value; below 2^64 both orders and
// both paths (nt::is_prime; the base set in the lanes of one vector, one pass) against the reference, with
// pseudoprimes; is_prime_words (every rest mode) = is_prime_word on mixed arrays of every length to 200 (n below
// and above 2^64, strong pseudoprimes among them).
#include "nt/factor.hpp"
#include "nt/factor_tune.hpp"
#include "nt/prime_lanes.hpp"
#include "support/gate.hpp"
#include <vector>

using namespace sbn4::nt;
using u128 = unsigned __int128;

namespace {

u128 ref_mul(u128 a, u128 b, u128 n) {   // a, b < n < 2^104: r 2^23 + a b_i stays below 2^128
    if (n >> 64 == 0) return u128(uint64_t(a)) * uint64_t(b) % n;
    u128 r = 0;
    for (int i = 4; i >= 0; --i) r = ((r << 23) + a * ((b >> (23 * i)) & ((1u << 23) - 1))) % n;
    return r;
}
u128 ref_pow(u128 a, u128 e, u128 n) {
    u128 r = 1 % n;
    for (a %= n; e; e >>= 1, a = ref_mul(a, a, n))
        if (e & 1) r = ref_mul(r, a, n);
    return r;
}
bool ref_sprp(u128 n, u128 a) {   // n odd > a
    u128 d = n - 1;
    unsigned s = 0;
    while (!(d & 1)) d >>= 1, ++s;
    u128 x = ref_pow(a, d, n);
    if (x == 1 || x == n - 1) return true;
    for (unsigned i = 1; i < s; ++i)
        if ((x = ref_mul(x, x, n)) == n - 1) return true;
    return false;
}
bool ref_small_factor(u128 n) {
    for (u128 p = 2; p <= 53; ++p)
        if (n % p == 0 && n != p) return true;
    return false;
}
bool ref_mr13(u128 n) {   // deterministic below psi_13
    if (n < 2) return false;
    if (ref_small_factor(n)) return false;
    if (n < 59 * 59) return true;
    for (u128 a : {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41})
        if (!ref_sprp(n, a)) return false;
    return true;
}
int ref_jacobi(u128 a, u128 n) {   // textbook, on u128
    a %= n;
    int t = 1;
    while (a != 0) {
        while (!(a & 1)) {
            a >>= 1;
            const unsigned r = unsigned(n % 8);
            if (r == 3 || r == 5) t = -t;
        }
        const u128 tmp = a;
        a = n, n = tmp;
        if (a % 4 == 3 && n % 4 == 3) t = -t;
        a %= n;
    }
    return n == 1 ? t : 0;
}
// the extra strong Lucas test by U and V: U_2k = U_k V_k, V_2k = V_k^2 - 2, U_2k+1 = (P U_2k + V_2k) / 2,
// V_2k+1 = (D U_2k + P V_2k) / 2 (Q = 1), P the first of 3, 4, ... with ((P^2 - 4) / n) = -1
bool ref_lucas(u128 n, uint32_t &Pout) {
    uint64_t q = uint64_t(__builtin_sqrt(double(n)));
    while (u128(q) * q > n) --q;
    while (u128(q + 1) * (q + 1) <= n) ++q;
    if (u128(q) * q == n) return false;
    uint32_t P = 3;
    for (;; ++P) {
        const int j = ref_jacobi(u128(P) * P - 4, n);
        if (j == -1) break;
        if (j == 0) return false;
    }
    Pout = P;
    const u128 D = (u128(P) * P - 4) % n, inv2 = (n + 1) / 2;
    u128 d = n + 1;
    unsigned s = 0;
    while (!(d & 1)) d >>= 1, ++s;
    u128 U = 0, Vv = 2 % n;   // U_0, V_0
    for (int i = 127; i >= 0; --i) {
        if (!(d >> i)) continue;
        // double
        const u128 U2 = ref_mul(U, Vv, n), V2 = (ref_mul(Vv, Vv, n) + n - 2 % n) % n;
        U = U2, Vv = V2;
        if (d >> i & 1) {
            const u128 Un = ref_mul((ref_mul(P % n, U, n) + Vv) % n, inv2, n);
            const u128 Vn = ref_mul((ref_mul(D, U, n) + ref_mul(P % n, Vv, n)) % n, inv2, n);
            U = Un, Vv = Vn;
        }
    }
    if (U == 0 && (Vv == 2 % n || Vv == n - 2)) return true;
    for (unsigned r = 0; r + 1 < s; ++r) {
        if (Vv == 0) return true;
        Vv = (ref_mul(Vv, Vv, n) + n - 2) % n;
    }
    return false;
}
bool ref_bpsw(u128 n) {
    if (n < 2) return false;
    if (ref_small_factor(n)) return false;
    if (n < 59 * 59) return true;
    uint32_t P;
    return ref_sprp(n, 2) && ref_lucas(n, P);
}
bool ref_prime(u128 n) { return n < psi_13 ? ref_mr13(n) : ref_bpsw(n); }

u128 rnd_bits(gate::rng &g, unsigned b) {   // exactly b bits
    const u128 x = (u128(g()) << 64) | g();
    return b >= 128 ? x : (x & ((u128(1) << (b - 1)) - 1)) | (u128(1) << (b - 1));
}
u128 rnd_prime(gate::rng &g, unsigned b) {
    for (;;) {
        const u128 x = rnd_bits(g, b) | 1;
        if (ref_prime(x)) return x;
    }
}

// the library's extra strong Lucas on a ring for odd n < 2^50 (lane 0)
template <class Ring>
bool lib_lucas(u128 n, uint32_t P) {
    lane_moduli<1> c;
    lane_setup_same<1, true>(n, c);
    const Ring R(c, false);
    u128 e = n + 1;
    unsigned t = 0;
    while (!(e & 1)) e >>= 1, ++t;
    const uint32_t p8[8] = {P, P, P, P, P, P, P, P};
    return lucas_same(R, small_multiple(R, p8), e, t) & 1;
}

}  // namespace

static unsigned st_psp, st_car, st_primes, st_probable, st_words;

int main() {
    const double t0 = gate::seconds();
    gate::rng g(0xb95b'0003);

    // the reference product against plain u128 for operands below 2^64
    {
        bool ok = true;
        for (int i = 0; i < 2000; ++i) {
            const u128 n = rnd_bits(g, 2 + unsigned(g.below(63))) | 1, a = g() % n, b = g() % n;
            ok = ok && ref_mul(a, b, n) == u128(uint64_t(a)) * uint64_t(b) % n;
        }
        CHECK(ok);
    }
    // jacobi: small odd n against products of Legendre symbols (Euler's criterion over the factors)
    {
        bool ok = true;
        for (uint64_t n = 3; n < 600; n += 2)
            for (uint64_t a = 0; a < 400; ++a) {
                int want = 1;
                uint64_t m = n;
                for (uint64_t p = 3; p <= m; p += 2)
                    while (m % p == 0) {
                        m /= p;
                        const uint64_t e = uint64_t(ref_pow(a, (p - 1) / 2, p));
                        want *= e == 0 ? 0 : e == 1 ? 1 : -1;
                    }
                ok = ok && jacobi(a, n) == want && jacobi(a, u128(n)) == want && ref_jacobi(a, n) == want;
            }
        // two primes of about 50 bits: (a / pq) = (a / p)(a / q)
        for (int i = 0; i < 200; ++i) {
            const u128 p = rnd_prime(g, 50), q = rnd_prime(g, 51), n = p * q;
            const uint64_t a = g.below(100000);
            const auto leg = [&](u128 pr) { const u128 e = ref_pow(a, (pr - 1) / 2, pr); return e == 0 ? 0 : e == 1 ? 1 : -1; };
            ok = ok && jacobi(a, n) == leg(p) * leg(q);
        }
        CHECK(ok);
    }
    // isqrt
    {
        bool ok = true;
        for (int i = 0; i < 20000; ++i) {
            u128 x = rnd_bits(g, 1 + unsigned(g.below(104)));
            if (i % 3 == 0) {
                const uint64_t r = uint64_t(x >> 52) | 1;
                x = u128(r) * r - (i % 2);
            }
            const uint64_t r = isqrt(x);
            ok = ok && u128(r) * r <= x && u128(r + 1) * (r + 1) > x;
        }
        CHECK(ok);
    }
    // the extra strong Lucas test against the reference on every odd non-square n in [5, 5e4)
    {
        bool ok = true;
        std::vector<uint64_t> psp;
        for (uint64_t n = 5; n < 50000; n += 2) {
            uint32_t P = 0;
            const bool want = ref_lucas(n, P);
            if (!P) continue;   // a square or a factor in common with P^2 - 4: no test
            const bool got = lib_lucas<kernel::ring8<1, true>>(n, P), got2 = lib_lucas<portable::ring8<1, true>>(n, P);
            ok = ok && got == want && got2 == want;
            if (want && !ref_mr13(n)) psp.push_back(n);
        }
        CHECK(ok);
        st_psp = unsigned(psp.size());
        CHECK(psp.size() >= 8 && psp[0] == 989 && psp[1] == 3239 && psp[2] == 5777 && psp[3] == 10877);
    }
    // sprp_same and sprp_lanes: kernel = portable
    {
        bool ok = true;
        for (int t = 0; t < 60; ++t) {
            u128 mods[8];
            for (auto &m : mods) m = rnd_bits(g, 60 + unsigned(g.below(40))) | 1;
            lane_moduli<2> c;
            lane_setup<2, true>(mods, c);
            const kernel::ring8<2, true> K[2] = {kernel::ring8<2, true>(c, false), kernel::ring8<2, true>(c, false)};
            const portable::ring8<2, true> Pr[2] = {portable::ring8<2, true>(c, false), portable::ring8<2, true>(c, false)};
            uint32_t bl[8];
            for (auto &b : bl) b = 2 + uint32_t(g.below(1000));
            const kernel::ring8<2, true>::value kb[2] = {small_multiple(K[0], bl), small_multiple(K[1], bl)};
            const portable::ring8<2, true>::value pb[2] = {small_multiple(Pr[0], bl), small_multiple(Pr[1], bl)};
            u128 d[2][8];
            uint8_t s[2][8];
            for (unsigned l = 0; l < 8; ++l) {
                u128 x = mods[l] - 1;
                unsigned z = 0;
                while (!(x & 1)) x >>= 1, ++z;
                d[0][l] = d[1][l] = x, s[0][l] = s[1][l] = uint8_t(z);
            }
            const uint32_t mk = sprp_lanes(K, kb, d, s), mp = sprp_lanes(Pr, pb, d, s);
            uint32_t want = 0;
            for (unsigned l = 0; l < 8; ++l) want |= uint32_t(ref_sprp(mods[l], bl[l])) * 0x101u << l;
            ok = ok && mk == mp && mk == want;
            // one modulus in every lane
            lane_moduli<2> c1;
            lane_setup_same<2, true>(mods[0], c1);
            const kernel::ring8<2, true> K1(c1, false);
            const portable::ring8<2, true> P1(c1, false);
            const kernel::ring8<2, true>::value kb1[1] = {small_multiple(K1, bl)};
            const portable::ring8<2, true>::value pb1[1] = {small_multiple(P1, bl)};
            const uint32_t sk = sprp_same(K1, kb1, d[0][0], s[0][0]), sp = sprp_same(P1, pb1, d[0][0], s[0][0]);
            uint32_t want1 = 0;
            for (unsigned l = 0; l < 8; ++l) want1 |= uint32_t(ref_sprp(mods[0], bl[l])) << l;
            ok = ok && sk == sp && (sk == want1 || (sk & want1) == sk);   // the s phase may stop at a witness
            ok = ok && ((sk == 0xff) == (want1 == 0xff));
        }
        CHECK(ok);
    }
    // is_prime_word (both likely_prime false and true)
    {
        bool ok = true;
        unsigned primes = 0, probable = 0;
        for (unsigned b = 65; b <= 104; ++b)
            for (int i = 0; i < 40; ++i) {
                const u128 n = rnd_bits(g, b) | (i & 1 ? 1 : 0);
                proof how = proof::probable, how_l = proof::probable;
                const bool p = is_prime_word(n, &how, false), pl = is_prime_word(n, &how_l, true),
                           want = ref_prime(n);
                ok = ok && p == want && pl == want &&
                     how == (p && n >= psi_13 ? proof::probable : proof::proven) && how_l == how;
                primes += p, probable += how == proof::probable;
            }
        for (unsigned b = 65; b <= 104; b += 3) {   // random primes, balanced semiprimes, prime squares
            const u128 p = rnd_prime(g, b);
            proof how = proof::proven;
            ok = ok && is_prime_word(p, &how, false) && how == (p >= psi_13 ? proof::probable : proof::proven);
            ok = ok && is_prime_word(p, &how, true) && how == (p >= psi_13 ? proof::probable : proof::proven);
            const u128 q = rnd_prime(g, b / 2), r = rnd_prime(g, b - b / 2);
            ok = ok && !is_prime_word(q * r, &how, false) && how == proof::proven;
            ok = ok && !is_prime_word(q * r, &how, true) && how == proof::proven;
            const u128 h = rnd_prime(g, b / 2);
            ok = ok && !is_prime_word(h * h, &how, false) && how == proof::proven;
            ok = ok && !is_prime_word(h * h, &how, true) && how == proof::proven;
        }
        // Chernick Carmichael numbers (6k+1)(12k+1)(18k+1) between 2^64 and 2^104
        unsigned car = 0;
        for (int i = 0; i < 400000 && car < 30; ++i) {
            const u128 k = u128(g() >> (64 - 20 - g.below(13))) + 2400000;
            const u128 a = 6 * k + 1, b = 12 * k + 1, c = 18 * k + 1, n = a * b * c;
            if (n >> 104 || !(n >> 64)) continue;
            if (!ref_mr13(a) || !ref_mr13(b) || !ref_mr13(c)) continue;
            ++car, ok = ok && !is_prime_word(n, nullptr, false) && !is_prime_word(n, nullptr, true);
        }
        // psi_12 and psi_13 (strong pseudoprimes to the first 12 and 13 prime bases)
        proof how;
        const u128 psi_12 = (u128(17274) << 64) | 16800704772356552677ull;
        ok = ok && psi_12 == u128(399165290221ull) * 798330580441ull && psi_13 == u128(1287836182261ull) * 2575672364521ull;
        ok = ok && ref_mr13(399165290221ull) && ref_mr13(798330580441ull) && ref_mr13(1287836182261ull) &&
             ref_mr13(2575672364521ull);
        for (u128 a : {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37}) ok = ok && ref_sprp(psi_12, a) && ref_sprp(psi_13, a);
        ok = ok && !ref_sprp(psi_12, 41) && ref_sprp(psi_13, 41);
        ok = ok && !is_prime_word(psi_12, nullptr, false) && !is_prime_word(psi_12, nullptr, true) &&
             !is_prime_word(psi_13, nullptr, false) && !is_prime_word(psi_13, nullptr, true);
        // a strong pseudoprime to the first 17 primes (Sorenson and Webster's bound on psi_16, psi_17): only the
        // Lucas test rejects it, and the answer is proven
        const u128 sw17 = u128(564132928021909221ull) * 1000000000000ull + 14087501701ull;
        for (u128 a : {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59}) ok = ok && ref_sprp(sw17, a);
        uint32_t P;
        ok = ok && !ref_lucas(sw17, P) && !is_prime_word(sw17, &how, false) && how == proof::proven &&
             !is_prime_word(sw17, &how, true) && how == proof::proven;
        // outside the domain, below 2^64
        ok = ok && !is_prime_word(word_limit + 1, &how) && how == proof::composite_unfactored;
        for (int i = 0; i < 2000; ++i) {
            const uint64_t x = g() >> g.below(64);
            ok = ok && is_prime_word(x, &how) == is_prime(x) && how == proof::proven;
        }
        st_car = car, st_primes = primes, st_probable = probable;
        CHECK(ok && car >= 30 && primes > 30 && probable > 5);
    }
    // below 2^64 both orders and both paths (nt::is_prime; the base set in the lanes of one vector, one pass, on
    // one- and two-digit rings) and the entry from given Montgomery constants against the reference, with pseudoprimes
    {
        const uint64_t tricky64[] = {2047, 3277, 4033, 4681, 8321, 15841, 29341, 42799, 49141, 52633, 65281, 74665,
                                     80581, 1373653, 25326001, 3215031751ull, 2152302898747ull, 3474749660383ull,
                                     341550071728321ull, 3825123056546413051ull, 4759123141ull, 561, 1105, 1729, 41041,
                                     825265, 321197185, 9999999967ull, 18446744073709551557ull};
        bool ok = true;
        auto one = [&](uint64_t x) {
            const bool want = ref_prime(x);
            for (int likely = 0; likely < 2; ++likely)
                for (word_mr path : {word_mr::scalar, word_mr::lanes}) {
                    proof h = proof::probable;
                    ok = ok && is_prime_word_path(x, &h, likely != 0, path) == want && h == proof::proven;
                }
            proof h = proof::probable;
            ok = ok && is_prime_word(x, &h, true) == want && is_prime_word(x, &h, false) == want && h == proof::proven;
            // from given Montgomery constants (factor_word's parts): odd, above 59^2, no prime factor below 59
            bool small = x < 59 * 59 || !(x & 1);
            for (uint64_t q = 3; q < 59 && !small; q += 2) small = x % q == 0;
            if (!small)
                ok = ok && is_prime_word_mont(mont64(x), true) == want && is_prime_word_mont(mont64(x), false) == want;
        };
        for (uint64_t x : tricky64) one(x);
        for (uint64_t x = 0; x < 5000; ++x) one(x);
        for (unsigned b = 13; b <= 64; ++b)
            for (int i = 0; i < 60; ++i) {
                const uint64_t x = uint64_t(rnd_bits(g, b));
                one(x | 1), one(uint64_t(rnd_prime(g, b)));
            }
        CHECK(ok);
    }
    // is_prime_words = is_prime_word on mixed arrays, with strong pseudoprimes to base 2 and to the first t primes
    {
        const u128 tricky[] = {2047, 3277, 4033, 4681, 8321, 15841, 29341, 42799, 49141, 52633, 65281, 74665, 80581,
                               1373653, 25326001, 3215031751ull, 2152302898747ull, 3474749660383ull,
                               341550071728321ull, 3825123056546413051ull, 4759123141ull, 561, 1105, 1729, 41041,
                               (u128(17274) << 64) | 16800704772356552677ull, psi_13,
                               u128(564132928021909221ull) * 1000000000000ull + 14087501701ull};
        bool ok = true;
        for (unsigned len = 1; len <= 200; len += 1 + len / 8) {
            std::vector<u128> v(len);
            for (auto &x : v) {
                const unsigned kind = unsigned(g.below(6));
                const unsigned b = 1 + unsigned(g.below(104));
                x = kind == 0   ? rnd_prime(g, b < 2 ? 2 : b)
                    : kind == 1 ? u128(g.below(4000))
                    : kind == 2 && b > 4 ? rnd_prime(g, b / 2 + 1) * rnd_prime(g, b / 2 + 1)
                    : kind == 3 ? tricky[g.below(sizeof tricky / sizeof tricky[0])]
                                : rnd_bits(g, b);
                if (x >> 104) x >>= 1;
            }
            st_words += len;
            for (words_rest rest : {words_rest::automatic, words_rest::pairs, words_rest::scalar}) {
                std::vector<uint8_t> p(len);
                std::vector<proof> how(len);
                is_prime_words(v.data(), len, p.data(), how.data(), rest);
                for (unsigned i = 0; i < len; ++i) {
                    proof h;
                    const bool want = is_prime_word(v[i], &h);
                    ok = ok && p[i] == want && how[i] == h;
                }
            }
        }
        CHECK(ok);
    }
    std::printf("prime_word_gate: jacobi, isqrt, extra strong Lucas below 5e4 (%u pseudoprimes), sprp kernel = "
                "portable, is_prime_word to 2^104 against deterministic MR / BPSW references (%u primes, %u probable, "
                "%u Carmichael), is_prime_words on %u words; %.2f s\n",
                st_psp, st_primes, st_probable, st_car, st_words, gate::seconds() - t0);
    return gate::finish("prime_word_gate");
}
