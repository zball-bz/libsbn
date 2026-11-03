// SPDX-License-Identifier: LGPL-3.0-or-later
// factor_word and factor_words (nt/factor.hpp; docs/design/factor.md 4): trial division to 1021, Miller-Rabin /
// Baillie-PSW (is_prime_word), perfect powers, Pollard-Brent rho for small parts, ECM on the 8-lane rings for the
// rest (stage 1 by PRAC chains, stage 2 baby step giant step), the parts split again until every one is prime; the
// plans and switches in nt/factor_tune.hpp.
#include "nt/ecm_lanes.hpp"
#include "nt/factor.hpp"
#include "nt/factor_tune.hpp"
#include "nt/gen/ecm_tables.hpp"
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

// the 64-bit trial division in groups of 8 primes (nt/backend.hpp trial_mask8): lanes past the last prime hold
// inv = 1, lim = 0 (x <= 0 never holds for x >= 1)
constexpr unsigned td_groups = (td_count + 7) / 8;
struct td64_tables {
    alignas(64) uint64_t inv[td_groups][8];
    alignas(64) uint64_t lim[td_groups][8];
    uint64_t first_sq[td_groups];   // the square of each group's smallest prime
};
constexpr td64_tables td64 = [] {
    td64_tables t{};
    for (unsigned g = 0; g < td_groups; ++g) {
        for (unsigned l = 0; l < 8; ++l) {
            const unsigned i = 8 * g + l;
            t.inv[g][l] = i < td_count ? uint64_t(td_table[i].inv) : 1;
            t.lim[g][l] = i < td_count ? td_table[i].lim64 : 0;
        }
        t.first_sq[g] = uint64_t(td_p[8 * g]) * td_p[8 * g];
    }
    return t;
}();

// the odd primes to td_bound out of x < 2^64 into F; returns the cofactor
template <class Add>
uint64_t trial64(uint64_t x, Add add) noexcept {
    for (unsigned g = 0; g < td_groups && x > 1; ++g) {
        if (td64.first_sq[g] > x) break;
#if SBN4_NT_TRIAL_KERNEL
        uint8_t m = kernel::trial_mask8(x, td64.inv[g], td64.lim[g]);
#else
        uint8_t m = 0;
        for (unsigned l = 0; l < 8; ++l) m |= uint8_t(x * td64.inv[g][l] <= td64.lim[g][l]) << l;
#endif
        while (m) {
            const unsigned l = unsigned(__builtin_ctz(m));
            m &= uint8_t(m - 1);
            const uint64_t inv = td64.inv[g][l], lim = td64.lim[g][l];
            unsigned e = 0;
            for (uint64_t q; (q = x * inv) <= lim;) x = q, ++e;
            add(td_p[8 * g + l], e);
        }
    }
    return x;
}

// ECM plans (nt/factor_tune.hpp): the defaults by n's bit length (measured, bench/runs/2026-11-03_factor), B2 = 25 B1
constexpr unsigned babies = 8;
constexpr uint8_t baby[babies] = {1, 7, 11, 13, 17, 19, 23, 29};   // below 30, prime to 60

constexpr factor_plans defaults_plans = [] {
    factor_plans p{};
    // B1 by the parts' bit length (tune_b1.txt, tune_big.txt: the means are flat within ~5 % around these; 25 B2 beat
    // 50 B2 at every size, one vector beat two to 96 bits and tied above, PRAC beat the ladder by 10-14 % from 64 bits)
    constexpr uint8_t bits[] = {32, 36, 44, 52, 56, 64, 72, 76, 80, 88, 96, 100, 104};
    constexpr uint16_t b1[] = {25, 35, 33, 60, 90, 128, 250, 347, 495, 820, 1000, 2000, 2200};
    p.rho_bits = 26, p.vectors = 1, p.stage1 = ecm_stage1::prac, p.classes = sizeof bits;   // tune_rho2.txt
    // the ramp from 76 bits (tune_ramp2.txt, start 40 step 12 against none: random n 0.45-0.63 of the time, balanced
    // semiprimes 0.97-1.14; below 76 bits semiprimes lost 29-34 % for random n's 33-39 %)
    p.ramp_min = 76, p.ramp_start = 40, p.ramp_step = 12;
    // below 76 bits one small first round (tune_first.txt: random n 0.63-0.94, semiprimes 0.93 at 48 bits, 1.11-1.17
    // at 56-72)
    p.ramp_step_small = 64;
    p.first_likely = false;
    for (unsigned c = 0; c < sizeof bits; ++c) p.bits[c] = bits[c], p.ecm[c] = {b1[c], 25u * b1[c]};
    return p;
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
// a factor of n in common with some lane of x (strictly between 1 and n), else 0: one gcd of the lanes' product (each
// lane broadcast, the eight multiplied in the ring), the lanes one by one only when that product is 0 modulo n
template <class Ring>
u128 lane_factor(const Ring &r, const typename Ring::value &x, u128 n) noexcept {
    constexpr unsigned D = Ring::digits;
    uint64_t d[D * 8], b[D * 8];
    Ring::store(r.canonical(x), d);
    typename Ring::value prod = r.one;
    for (unsigned l = 0; l < 8; ++l) {
        for (unsigned j = 0; j < D; ++j)
            for (unsigned k = 0; k < 8; ++k) b[8 * j + k] = d[8 * j + l];
        prod = r.mul(prod, Ring::load(b));
    }
    u128 p[8];
    lanes_of(r, prod, p);
    const u128 g = gcd(p[0], n);
    if (g != n) return g == 1 ? 0 : g;
    u128 v[8];
    lanes_of(r, x, v);
    for (unsigned l = 0; l < 8; ++l) {
        const u128 h = gcd(v[l], n);
        if (h != 1 && h != n) return h;
    }
    return 0;
}

constexpr unsigned ecm_max_rounds = 4096;

// the plan of the class for parts of the given bit length
const ecm_plan &ecm_class(const factor_plans &P, unsigned bits) noexcept {
    unsigned c = 0;
    while (c + 1 < P.classes && bits > P.bits[c]) ++c;
    return P.ecm[c];
}

template <unsigned D, bool Lazy, unsigned V>
u128 ecm(u128 n, const factor_plans &P, uint32_t &sigma) noexcept {
    using Ring = ring8<D, Lazy>;
    using value = typename Ring::value;
    lane_moduli<D> c;
    lane_setup_same<D, Lazy>(n, c);
    const Ring r(c, false);
    const unsigned bits = bit_length(n);
    const ecm_stage1 stage1 = P.stage1;
    for (unsigned round = 0; round < ecm_max_rounds / V; ++round) {
        const unsigned step = bits >= P.ramp_min ? P.ramp_step : P.ramp_step_small;
        const unsigned rb = step ? P.ramp_start + step * round : bits;
        const ecm_plan &e = ecm_class(P, rb < bits ? rb : bits);
        const unsigned B1 = e.b1 < gen::prac_max ? e.b1 : gen::prac_max,
                       B2 = e.b2 < 60 * gen::stage2_j_max ? e.b2 : 60 * gen::stage2_j_max;
        const unsigned j_lo = B1 + 1 > 29 + 60 ? (B1 + 1 - 29 + 59) / 60 : 1, j_hi = (B2 + 29) / 60;
        xpoint<Ring> Q[V];
        value A24[V], C24[V];
        for (unsigned v = 0; v < V; ++v) {
            uint32_t s[8];
            for (unsigned l = 0; l < 8; ++l) s[l] = sigma++;
            suyama(r, s, Q[v], A24[v], C24[v]);
        }
        // stage 1: Q <- [q]Q for the largest power q <= B1 of every prime
        for (unsigned q = 2; q <= B1; q *= 2)
            for (unsigned v = 0; v < V; ++v) Q[v] = xdbl(r, Q[v], A24[v], C24[v]);
        for (unsigned i = 0; i < gen::prac_count && gen::prac_p[i] <= B1; ++i) {
            const unsigned p = gen::prac_p[i];
            for (unsigned q = p; q <= B1; q *= p) {
                if (stage1 == ecm_stage1::prac) {
                    prac(r, Q, p, gen::prac_r[i], A24, C24);
                } else {
                    xpoint<Ring> R0[V], R1[V];
                    const uint64_t k[1] = {p};
                    ladder(r, R0, R1, Q, A24, C24, k, 32 - unsigned(__builtin_clz(p)));
                    for (unsigned v = 0; v < V; ++v) Q[v] = R0[v];
                }
            }
        }
        // a check here too (measured: without it random n took 2-4x as long, their small factors fall out of stage 1)
        for (unsigned v = 0; v < V; ++v)
            if (const u128 g = lane_factor(r, Q[v].Z, n)) return g;
        // stage 2: babies [i]Q for i prime to 60 below 30, giants [60 j]Q; prod over (j, i) of X_G Z_b - X_b Z_G
        xpoint<Ring> B[V][babies], G0[V], G1[V], S[V];
        value acc[V];
        for (unsigned v = 0; v < V; ++v) {
            const xpoint<Ring> Q2 = xdbl(r, Q[v], A24[v], C24[v]);
            xpoint<Ring> odd[15];   // [1]Q, [3]Q, ..., [29]Q
            odd[0] = Q[v], odd[1] = xadd(r, Q2, Q[v], Q[v]);
            for (unsigned i = 2; i < 15; ++i) odd[i] = xadd(r, odd[i - 1], Q2, odd[i - 2]);
            for (unsigned b = 0; b < babies; ++b) B[v][b] = odd[baby[b] / 2];
            const xpoint<Ring> Q30 = xdbl(r, odd[7], A24[v], C24[v]);   // [30]Q = 2 [15]Q
            S[v] = xdbl(r, Q30, A24[v], C24[v]);                         // [60]Q
            acc[v] = r.one;
        }
        {
            const uint64_t jk[1] = {j_lo};
            ladder(r, G0, G1, S, A24, C24, jk, unsigned(bit_length(j_lo)));
        }
        for (unsigned j = j_lo; j <= j_hi; ++j) {
            const uint8_t m = gen::stage2_mask[j];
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

template <unsigned D, bool Lazy>
u128 ecm_v(u128 n, const factor_plans &P, uint32_t &sigma) noexcept {
    switch (P.vectors) {
    case 2: return ecm<D, Lazy, 2>(n, P, sigma);
    case 3: return ecm<D, Lazy, 3>(n, P, sigma);
    case 4: return ecm<D, Lazy, 4>(n, P, sigma);
    default: return ecm<D, Lazy, 1>(n, P, sigma);
    }
}

// a factor of the odd composite n (no factor up to 1031, not a perfect power), strictly between 1 and n; 0 if none
// was found within the effort
u128 find_factor(u128 n, const factor_plans &P) noexcept {
    const unsigned b = bit_length(n);
    if (b <= P.rho_bits)
        if (const uint64_t g = rho(uint64_t(n))) return g;
    uint32_t sigma = 11;
    if (n >> 50 == 0) return ecm_v<1, true>(n, P, sigma);
    if (n >> 52 == 0) return ecm_v<1, false>(n, P, sigma);
    if (n >> 102 == 0) return ecm_v<2, true>(n, P, sigma);
    return ecm_v<2, false>(n, P, sigma);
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
void split(u128 n, unsigned e, factors &out, bool first, const factor_plans &P) noexcept {
    proof how;
    if (n < u128(1031) * 1031 || is_prime_word(n, &how, !first || P.first_likely)) {
        out.add(n, e, n < u128(1031) * 1031 ? proof::proven : how);
        return;
    }
    u128 m;
    unsigned k;
    if (perfect_power(n, m, k)) return split(m, e * k, out, false, P);
    const u128 d = find_factor(n, P);
    if (!d) {
        out.add(n, e, proof::composite_unfactored);
        return;
    }
    split(d, e, out, false, P);
    split(n / d, e, out, false, P);
}

}  // namespace

const factor_plans &factor_defaults() noexcept { return defaults_plans; }

unsigned factor_word(u128 n, word_factor *out) noexcept { return factor_word_with(n, out, defaults_plans); }

unsigned factor_word_with(u128 n, word_factor *out, const factor_plans &P) noexcept {
    if (n == 0) return 0;
    if (n >= word_limit) {
        out[0] = {n, 1, proof::composite_unfactored};
        return 1;
    }
    factors F;
    if (const unsigned z = ctz128(n)) F.add(2, z, proof::proven), n >>= z;
    auto add_small = [&](unsigned p, unsigned e) { F.add(p, e, proof::proven); };
    if (n >> 64 == 0) {
        n = trial64(uint64_t(n), add_small);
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
    if (n > 1) split(n, 1, F, true, P);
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
