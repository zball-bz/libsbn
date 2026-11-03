// SPDX-License-Identifier: LGPL-3.0-or-later
// factor_word and factor_words (nt/factor.hpp; docs/design/factor.md 4): trial division to 1021, Miller-Rabin /
// Baillie-PSW (is_prime_word), perfect powers, Pollard-Brent rho below rho_bits, ECM on the 8-lane rings above, the
// parts split again until every one is prime.
#include "nt/ecm_lanes.hpp"
#include "nt/factor.hpp"
#include "nt/prime_lanes.hpp"
#include <array>

namespace sbn4::nt {
namespace {

// ---- tables (computed at compile time) ----

constexpr unsigned td_bound = 1021;   // trial division to here: every later factor is above 1031

struct td_prime {
    u128 inv;            // p^-1 mod 2^128
    u128 lim;            // floor((2^128 - 1) / p): p | x exactly when x p^-1 mod 2^128 <= lim
    uint64_t lim64;      // floor((2^64 - 1) / p)
};
constexpr unsigned td_count = [] {
    unsigned c = 0;
    for (unsigned p = 3; p <= td_bound; p += 2) {
        bool q = true;
        for (unsigned d = 3; d * d <= p; d += 2) q = q && p % d;
        c += q;
    }
    return c;
}();
constexpr auto td_table = [] {
    std::array<td_prime, td_count> t{};
    unsigned c = 0;
    for (unsigned p = 3; p <= td_bound; p += 2) {
        bool q = true;
        for (unsigned d = 3; d * d <= p; d += 2) q = q && p % d;
        if (!q) continue;
        u128 x = p;   // Newton: x <- x (2 - p x), 3 bits to 192
        for (int i = 0; i < 6; ++i) x *= 2 - u128(p) * x;
        t[c++] = {x, ~u128(0) / p, ~uint64_t(0) / p};
    }
    return t;
}();
constexpr auto td_p = [] {
    std::array<uint16_t, td_count> t{};
    unsigned c = 0;
    for (unsigned p = 3; p <= td_bound; p += 2) {
        bool q = true;
        for (unsigned d = 3; d * d <= p; d += 2) q = q && p % d;
        if (q) t[c++] = uint16_t(p);
    }
    return t;
}();

// ECM classes by n's bit length: B1, B2 = 25 B1 (micro-ECM's sizes as the start; docs/design/factor.md 4.4)
constexpr unsigned ecm_classes = 8;
constexpr uint8_t ecm_bits[ecm_classes] = {52, 58, 64, 72, 80, 88, 96, 104};
constexpr uint16_t ecm_b1[ecm_classes] = {47, 70, 85, 125, 165, 205, 250, 300};
constexpr unsigned b2_ratio = 25;
constexpr unsigned b2_max = 300 * b2_ratio + 60;
constexpr unsigned babies = 8;
constexpr uint8_t baby[babies] = {1, 7, 11, 13, 17, 19, 23, 29};   // below 30, prime to 60
constexpr unsigned giant_max = b2_max / 60 + 2;

constexpr auto small_sieve = [] {
    std::array<bool, b2_max + 64> s{};
    for (unsigned i = 2; i < s.size(); ++i) s[i] = true;
    for (unsigned i = 2; i * i < s.size(); ++i)
        if (s[i])
            for (unsigned j = i * i; j < s.size(); j += i) s[j] = false;
    return s;
}();
constexpr bool small_is_prime(unsigned x) { return x < small_sieve.size() && small_sieve[x]; }

struct ecm_plan {
    uint64_t k[8];             // the stage-1 multiplier: the largest power of every prime up to B1
    uint16_t kbits;
    uint16_t j_lo, j_hi;       // giants 60 j for j in [j_lo, j_hi]
    uint8_t mask[giant_max];   // bit b: 60 j - baby[b] or 60 j + baby[b] a prime in (B1, B2] (index j - j_lo)
};
constexpr auto ecm_plans = [] {
    std::array<ecm_plan, ecm_classes> t{};
    for (unsigned c = 0; c < ecm_classes; ++c) {
        ecm_plan &e = t[c];
        const unsigned B1 = ecm_b1[c], B2 = B1 * b2_ratio;
        for (auto &w : e.k) w = 0;
        e.k[0] = 1;
        for (unsigned p = 2; p <= B1; ++p) {
            if (!small_is_prime(p)) continue;
            unsigned q = p;
            while (q * p <= B1) q *= p;
            uint64_t carry = 0;   // k *= q
            for (auto &w : e.k) {
                const u128 x = u128(w) * q + carry;
                w = uint64_t(x), carry = uint64_t(x >> 64);
            }
        }
        unsigned bits = 0;
        for (unsigned i = 0; i < 8; ++i)
            for (unsigned b = 0; b < 64; ++b)
                if (e.k[i] >> b & 1) bits = 64 * i + b + 1;
        e.kbits = uint16_t(bits);
        e.j_lo = uint16_t(B1 + 1 > 29 + 60 ? (B1 + 1 - 29 + 59) / 60 : 1);
        e.j_hi = uint16_t((B2 + 29) / 60);
        for (unsigned j = e.j_lo; j <= e.j_hi; ++j) {
            uint8_t m = 0;
            for (unsigned b = 0; b < babies; ++b) {
                const unsigned lo = 60 * j - baby[b], hi = 60 * j + baby[b];
                if ((lo > B1 && lo <= B2 && small_is_prime(lo)) || (hi > B1 && hi <= B2 && small_is_prime(hi)))
                    m |= uint8_t(1u << b);
            }
            e.mask[j - e.j_lo] = m;
        }
    }
    return t;
}();

// ---- small helpers ----

unsigned bit_length(u128 n) noexcept { return n ? top_bit(n) + 1 : 0; }

// x^k <= n (k >= 2, x < 2^64) without overflow
bool pow_le(uint64_t x, unsigned k, u128 n) noexcept {
    u128 p = 1;
    for (unsigned i = 0; i < k; ++i) {
        if (x && p > n / x) return false;
        p *= x;
    }
    return p <= n;
}
// floor(n^(1/k)), k >= 2
uint64_t iroot(u128 n, unsigned k) noexcept {
    if (k == 2) return isqrt(n);
    uint64_t r = uint64_t(__builtin_pow(double(n), 1.0 / double(k)));
    while (r && !pow_le(r, k, n)) --r;
    while (pow_le(r + 1, k, n)) ++r;
    return r;
}
u128 power(uint64_t x, unsigned k) noexcept {
    u128 p = 1;
    for (unsigned i = 0; i < k; ++i) p *= x;
    return p;
}
// n = m^k for a prime k <= 7 (every factor of n is above 1031, so k <= 10 and a prime k divides any exponent)
bool perfect_power(u128 n, u128 &m, unsigned &k) noexcept {
    constexpr unsigned exponents[4] = {2, 3, 5, 7};
    for (unsigned q : exponents) {
        if (q == 2) {   // squares: residues modulo 64, 63, 65, 11 first
            const unsigned a = unsigned(n & 63), b = unsigned(n % 63), c = unsigned(n % 65), d = unsigned(n % 11);
            constexpr uint64_t sq64 = [] { uint64_t s = 0; for (unsigned i = 0; i < 64; ++i) s |= uint64_t(1) << (i * i % 64); return s; }();
            constexpr uint64_t sq63 = [] { uint64_t s = 0; for (unsigned i = 0; i < 63; ++i) s |= uint64_t(1) << (i * i % 63); return s; }();
            constexpr u128 sq65 = [] { u128 s = 0; for (unsigned i = 0; i < 65; ++i) s |= u128(1) << (i * i % 65); return s; }();
            constexpr uint64_t sq11 = [] { uint64_t s = 0; for (unsigned i = 0; i < 11; ++i) s |= uint64_t(1) << (i * i % 11); return s; }();
            if (!(sq64 >> a & 1) || !(sq63 >> b & 1) || !(sq65 >> c & 1) || !(sq11 >> d & 1)) continue;
        }
        const uint64_t r = iroot(n, q);
        if (power(r, q) == n) {
            m = r, k = q;
            return true;
        }
    }
    return false;
}

// ---- Pollard-Brent rho on mont64 (n odd, composite, below 2^64) ----

uint64_t gcd64(uint64_t a, uint64_t b) noexcept {
    if (!a) return b;
    if (!b) return a;
    const unsigned z = unsigned(__builtin_ctzll(a | b));
    a >>= __builtin_ctzll(a);
    do {
        b >>= __builtin_ctzll(b);
        if (a > b) {
            const uint64_t t = a;
            a = b, b = t;
        }
        b -= a;
    } while (b);
    return a << z;
}

uint64_t rho(uint64_t n) noexcept {
    const mont64 M(n);
    for (uint64_t c = 1; c < 1000; ++c) {
        const uint64_t cm = M.to(c);
        auto f = [&](uint64_t x) { return M.add(M.sqr(x), cm); };
        uint64_t y = M.to(2), x = y, ys = y, q = M.one, g = 1;
        constexpr uint64_t m = 128;
        for (uint64_t r = 1; g == 1; r *= 2) {
            x = y;
            for (uint64_t i = 0; i < r; ++i) y = f(y);
            for (uint64_t k = 0; k < r && g == 1; k += m) {
                ys = y;
                const uint64_t steps = r - k < m ? r - k : m;
                for (uint64_t i = 0; i < steps; ++i) {
                    y = f(y);
                    q = M.mul(q, x > y ? x - y : y - x);
                }
                g = gcd64(q, n);
            }
        }
        if (g == n) {   // the product reached 0: back up to the first common factor
            do {
                ys = f(ys);
                g = gcd64(x > ys ? x - ys : ys - x, n);
            } while (g == 1);
        }
        if (g != n) return g;
    }
    return 0;
}

// ---- ECM ----

// the canonical lane values as integers
template <class Ring>
void lanes_of(const Ring &r, const typename Ring::value &x, u128 (&out)[8]) noexcept {
    uint64_t d[Ring::digits * 8];
    Ring::store(r.canonical(x), d);
    for (unsigned l = 0; l < 8; ++l) {
        u128 v = 0;
        for (unsigned j = 0; j < Ring::digits; ++j) v |= u128(d[8 * j + l]) << (52 * j);
        out[l] = v;
    }
}
// a factor of n in common with some lane of x (strictly between 1 and n), else 0
template <class Ring>
u128 lane_factor(const Ring &r, const typename Ring::value &x, u128 n) noexcept {
    u128 v[8];
    lanes_of(r, x, v);
    for (unsigned l = 0; l < 8; ++l) {
        const u128 g = gcd(v[l], n);
        if (g != 1 && g != n) return g;
    }
    return 0;
}

constexpr unsigned ecm_v = 2;          // vectors of curves interleaved
constexpr unsigned ecm_max_rounds = 4096;

template <unsigned D, bool Lazy>
u128 ecm(u128 n, const ecm_plan &e, uint32_t &sigma) noexcept {
    using Ring = ring8<D, Lazy>;
    using value = typename Ring::value;
    constexpr unsigned V = ecm_v;
    lane_moduli<D> c;
    lane_setup_same<D, Lazy>(n, c);
    const Ring r(c, false);
    for (unsigned round = 0; round < ecm_max_rounds; ++round) {
        xpoint<Ring> P[V], R0[V], R1[V];
        value A24[V], C24[V];
        for (unsigned v = 0; v < V; ++v) {
            uint32_t s[8];
            for (unsigned l = 0; l < 8; ++l) s[l] = sigma++;
            suyama(r, s, P[v], A24[v], C24[v]);
        }
        // stage 1: Q = [k]P
        ladder(r, R0, R1, P, A24, C24, e.k, e.kbits);
        for (unsigned v = 0; v < V; ++v)
            if (const u128 g = lane_factor(r, R0[v].Z, n)) return g;
        // stage 2: babies [i]Q for i prime to 60 below 30, giants [60 j]Q; prod over (j, i) of X_G Z_b - X_b Z_G
        xpoint<Ring> B[V][babies], G0[V], G1[V], S[V];
        value acc[V];
        for (unsigned v = 0; v < V; ++v) {
            const xpoint<Ring> Q = R0[v], Q2 = xdbl(r, Q, A24[v], C24[v]);
            xpoint<Ring> odd[15];   // [1]Q, [3]Q, ..., [29]Q
            odd[0] = Q, odd[1] = xadd(r, Q2, Q, Q);
            for (unsigned i = 2; i < 15; ++i) odd[i] = xadd(r, odd[i - 1], Q2, odd[i - 2]);
            for (unsigned b = 0; b < babies; ++b) B[v][b] = odd[baby[b] / 2];
            const xpoint<Ring> Q30 = xdbl(r, odd[7], A24[v], C24[v]);   // [30]Q = 2 [15]Q
            S[v] = xdbl(r, Q30, A24[v], C24[v]);                         // [60]Q
            acc[v] = r.one;
        }
        {
            uint64_t jk[1] = {e.j_lo};
            ladder(r, G0, G1, S, A24, C24, jk, unsigned(bit_length(e.j_lo)));
        }
        for (unsigned j = e.j_lo; j <= e.j_hi; ++j) {
            const uint8_t m = e.mask[j - e.j_lo];
            for (unsigned v = 0; v < V; ++v) {
                for (unsigned b = 0; b < babies; ++b)
                    if (m >> b & 1)
                        acc[v] = r.mul(acc[v], r.sub(r.mul(G0[v].X, B[v][b].Z), r.mul(B[v][b].X, G0[v].Z)));
                const xpoint<Ring> next = xadd(r, G1[v], S[v], G0[v]);   // [60 (j + 2)]Q: G1 + S, difference G0
                G0[v] = G1[v], G1[v] = next;
            }
        }
        for (unsigned v = 0; v < V; ++v)
            if (const u128 g = lane_factor(r, acc[v], n)) return g;
    }
    return 0;
}

unsigned ecm_class(u128 n) noexcept {
    const unsigned b = bit_length(n);
    unsigned c = 0;
    while (c + 1 < ecm_classes && b > ecm_bits[c]) ++c;
    return c;
}

constexpr unsigned rho_bits = 40;   // Pollard-Brent rho below 2^rho_bits, ECM above (to be measured)

// a factor of the odd composite n (no factor up to 1031, not a perfect power), strictly between 1 and n; 0 if none
// was found within the effort
u128 find_factor(u128 n) noexcept {
    if (bit_length(n) <= rho_bits) {
        if (const uint64_t g = rho(uint64_t(n))) return g;
    }
    const ecm_plan &e = ecm_plans[ecm_class(n)];
    uint32_t sigma = 11;
    if (n >> 50 == 0) return ecm<1, true>(n, e, sigma);
    if (n >> 52 == 0) return ecm<1, false>(n, e, sigma);
    if (n >> 102 == 0) return ecm<2, true>(n, e, sigma);
    return ecm<2, false>(n, e, sigma);
}

// ---- assembling the factorization ----

struct factors {
    word_factor f[40];
    unsigned k = 0;
    void add(u128 p, unsigned e, proof how) noexcept {
        for (unsigned i = 0; i < k; ++i)
            if (f[i].p == p) {
                f[i].e += e;
                return;
            }
        f[k++] = {p, e, how};
    }
};

// n > 1 odd without a factor up to td_bound, to the power e
void split(u128 n, unsigned e, factors &out, bool first) noexcept {
    proof how;
    if (n < u128(1031) * 1031 || is_prime_word(n, &how, !first)) {
        out.add(n, e, n < u128(1031) * 1031 ? proof::proven : how);
        return;
    }
    u128 m;
    unsigned k;
    if (perfect_power(n, m, k)) return split(m, e * k, out, false);
    const u128 d = find_factor(n);
    if (!d) {
        out.add(n, e, proof::composite_unfactored);
        return;
    }
    split(d, e, out, false);
    split(n / d, e, out, false);
}

}  // namespace

unsigned factor_word(u128 n, word_factor *out) noexcept {
    if (n == 0) return 0;
    if (n >= word_limit) {
        out[0] = {n, 1, proof::composite_unfactored};
        return 1;
    }
    factors F;
    if (const unsigned z = ctz128(n)) F.add(2, z, proof::proven), n >>= z;
    if (n >> 64 == 0) {
        uint64_t x = uint64_t(n);
        for (unsigned i = 0; i < td_count && x > 1; ++i) {
            const uint64_t p = td_p[i];
            if (p * p > x) break;
            const uint64_t inv = uint64_t(td_table[i].inv), lim = td_table[i].lim64;
            unsigned e = 0;
            for (uint64_t q; (q = x * inv) <= lim;) x = q, ++e;
            if (e) F.add(p, e, proof::proven);
        }
        n = x;
    } else {
        for (unsigned i = 0; i < td_count; ++i) {
            const td_prime &t = td_table[i];
            unsigned e = 0;
            for (u128 q; (q = n * t.inv) <= t.lim;) n = q, ++e;
            if (e) F.add(td_p[i], e, proof::proven);
            if (n >> 64 == 0) {   // continue in 64-bit words
                uint64_t x = uint64_t(n);
                for (++i; i < td_count && x > 1; ++i) {
                    const uint64_t p = td_p[i];
                    if (p * p > x) break;
                    const uint64_t inv = uint64_t(td_table[i].inv), lim = td_table[i].lim64;
                    unsigned e2 = 0;
                    for (uint64_t q; (q = x * inv) <= lim;) x = q, ++e2;
                    if (e2) F.add(p, e2, proof::proven);
                }
                n = x;
                break;
            }
        }
    }
    if (n > 1) split(n, 1, F, true);
    // ascending by prime (insertion sort; at most 22 distinct)
    for (unsigned i = 1; i < F.k; ++i)
        for (unsigned j = i; j > 0 && F.f[j - 1].p > F.f[j].p; --j) {
            const word_factor t = F.f[j];
            F.f[j] = F.f[j - 1], F.f[j - 1] = t;
        }
    for (unsigned i = 0; i < F.k; ++i) out[i] = F.f[i];
    return F.k;
}

void factor_words(const u128 *n, size_t count, word_factor *out, unsigned *counts) noexcept {
    for (size_t i = 0; i < count; ++i) counts[i] = factor_word(n[i], out + word_factor_max * i);
}

}  // namespace sbn4::nt
