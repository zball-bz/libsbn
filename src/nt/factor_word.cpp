// SPDX-License-Identifier: LGPL-3.0-or-later
// factor_word and factor_words (nt/factor.hpp; docs/design/factor.md 4): trial division to 16381 (a word below 2^32 to
// its square root), Miller-Rabin / Baillie-PSW (is_prime_word), perfect powers, Pollard-Brent rho for small parts, ECM
// on the 8-lane rings for the rest (stage 1 by PRAC chains, stage 2 baby step giant step, B1 per bit length), the
// parts split again until every one is prime; one part's Montgomery constants serve its test, rho and ECM; the plans
// and switches in nt/factor_tune.hpp (round 7: bench/runs/2026-11-03_factor_round7).
#include "nt/ecm_lanes.hpp"
#include "nt/factor.hpp"
#include "nt/factor_tune.hpp"
#include "nt/gen/ecm_tables.hpp"
#include "nt/prime_lanes.hpp"
#include <array>

// ECM's phase hooks for probes (bench/runs/2026-11-03_factor_halfbit/halfbit.cpp includes this file with them defined;
// D and Lazy are in scope where they stand): nothing in the library
#ifndef SBN4_NT_ECM_PROBE
#define SBN4_NT_ECM_PROBE(event) ((void)0)
#endif

namespace sbn4::nt {
namespace {

// ---- trial division: tables at compile time for the odd primes below 2^16. A word below 2^32 (one chunk) may take
//      all of them, up to its square root (td_sqrt: what is left is 1 or prime); wider words take the first td_primes
//      (below 16384: the chunk weights' bound) ----

constexpr unsigned td1_max = 65536;   // words of one chunk: every odd prime below 2^16
constexpr unsigned td_max = 16384;    // wider words: the primes below 16384
// odd composites below 2^16 (index i: 2 i + 1), by a sieve
constexpr auto td_odd_composite = [] {
    std::array<bool, td1_max / 2> c{};
    c[0] = true;
    for (unsigned p = 3; p * p < td1_max; p += 2)
        if (!c[p / 2])
            for (unsigned q = p * p; q < td1_max; q += 2 * p) c[q / 2] = true;
    return c;
}();
constexpr unsigned td_odd_primes_below(unsigned m) {
    unsigned c = 0;
    for (unsigned p = 3; p < m; p += 2) c += !td_odd_composite[p / 2];
    return c;
}
constexpr unsigned td_count = td_odd_primes_below(td_max), td1_count = td_odd_primes_below(td1_max);
constexpr unsigned td_g16 = (td_count + 15) / 16, td_lanes = 16 * td_g16;
constexpr unsigned td1_g16 = (td1_count + 15) / 16, td1_lanes = 16 * td1_g16;
constexpr unsigned td_chunks = 7;   // 16-bit chunks of x < 2^112
// K chunks (K >= 2): d_0 + sum_{j >= 1} d_j w_j < 2^16 (1 + (K - 1) p) stays below 2^32 for p <= (2^16 - 1) / (K - 1)
// (nt/avx512/trial.hpp); a word below 2^32 enters as itself, any p
constexpr unsigned td_pmax(unsigned K) { return K <= 1 ? ~0u : 0xffffu / (K - 1); }
// the odd primes below 2^16 ascending
constexpr auto td_p = [] {
    std::array<uint16_t, td1_count> t{};
    unsigned c = 0;
    for (unsigned p = 3; p < td1_max; p += 2)
        if (!td_odd_composite[p / 2]) t[c++] = uint16_t(p);
    return t;
}();
// the prime after the first k (cutoffs: every factor left after the first k primes is at least td_next(k))
constexpr uint32_t td_next(unsigned k) noexcept { return k < td1_count ? td_p[k] : 65537; }
// per lane (16 primes a group): p^-1 mod 2^32, floor((2^32 - 1) / p) for every prime below 2^16, and 2^(16 j) mod p
// for chunks j = 1 .. 6 for the primes below 16384; lanes past the last prime hold inv = 1, lim = 0, w = 0 (s inv <= 0
// never holds for s >= 1) (nt/avx512/trial.hpp)
struct td_tables {
    alignas(64) uint32_t inv[td1_lanes];
    alignas(64) uint32_t lim[td1_lanes];
    alignas(64) uint16_t w[td_chunks - 1][td_lanes];
};
constexpr td_tables td = [] {
    td_tables t{};
    for (unsigned i = 0; i < td1_lanes; ++i) {
        if (i >= td1_count) {
            t.inv[i] = 1, t.lim[i] = 0;
            continue;
        }
        const uint32_t p = td_p[i];
        uint32_t x = p;   // Newton: x <- x (2 - p x), 3 bits to 48
        for (int k = 0; k < 4; ++k) x *= 2 - p * x;
        t.inv[i] = x, t.lim[i] = ~uint32_t(0) / p;
        if (i < td_count) {
            uint32_t w = 1;
            for (unsigned j = 1; j < td_chunks; ++j) w = uint32_t(uint64_t(w) * 65536 % p), t.w[j - 1][i] = uint16_t(w);
        }
    }
    return t;
}();

// the first group in [g0, g1) with a prime dividing x (chunks d, K of them; K = 1: d[0] = x < 2^32), its lanes in m
template <unsigned K>
[[gnu::always_inline]] inline unsigned trial_scan(const uint32_t *d, unsigned g0, unsigned g1, uint32_t &m) noexcept {
#if SBN4_NT_TRIAL_KERNEL
    const kernel::trial_tables t{td.inv, td.lim, &td.w[0][0], td_lanes};
    return kernel::trial_scan16<K>(d, g0, g1, t, &m);
#else
    for (unsigned g = g0; g < g1; ++g) {
        uint32_t a = 0;
        for (unsigned l = 0; l < 16; ++l) {
            const unsigned i = 16 * g + l;
            uint32_t sum = d[0];
            for (unsigned j = 1; j < K; ++j) sum += d[j] * td.w[j - 1][i];
            a |= uint32_t(sum * td.inv[i] <= td.lim[i]) << l;
        }
        if (a) return m = a, g;
    }
    return g1;
#endif
}

// trial_scan without the early exit for c <= 4 groups: their hit lanes, group g0 + i's in bits 16 i ..
template <unsigned K>
[[gnu::always_inline]] inline uint64_t trial_masks(const uint32_t *d, unsigned g0, unsigned c) noexcept {
#if SBN4_NT_TRIAL_KERNEL
    const kernel::trial_tables t{td.inv, td.lim, &td.w[0][0], td_lanes};
    return kernel::trial_masks16<K>(d, g0, c, t);
#else
    uint64_t m = 0;
    for (unsigned i = 0; i < 16 * c; ++i) {
        const unsigned l = 16 * g0 + i;
        uint32_t sum = d[0];
        for (unsigned j = 1; j < K; ++j) sum += d[j] * td.w[j - 1][l];
        m |= uint64_t(sum * td.inv[l] <= td.lim[l]) << i;
    }
    return m;
#endif
}

// the groups a word x needs are those whose smallest prime p0 has p0^2 <= x, that is p0 <= s for any s >= floor(sqrt
// x): td_stop[s / 64] = the groups whose p0 is below 64 (s / 64 + 1) (at most a group or two more than needed); no
// branches to mispredict (the binary search it replaces took one per halving, again after every hit)
constexpr unsigned td_stop_buckets = td1_max / 64;
constexpr auto td_stop = [] {
    std::array<uint16_t, td_stop_buckets> t{};
    unsigned g = 0;
    for (unsigned b = 0; b < td_stop_buckets; ++b) {
        while (g < td1_g16 && td_p[16 * g] < 64 * (b + 1)) ++g;
        t[b] = uint16_t(g);
    }
    return t;
}();
// the end of the groups [g, g1) x needs (td_stop; any x from 2^32 needs them all)
template <class X>
[[gnu::always_inline]] inline unsigned trial_stop(X x, unsigned g, unsigned g1) noexcept {
    if (x >> 32) return g1;
    const unsigned s = unsigned(__builtin_sqrt(double(uint32_t(x)))) + 1;   // >= floor(sqrt(x)): a double's root of a
                                                                           // 32-bit integer is within an ulp
    const unsigned e = s / 64 < td_stop_buckets ? td_stop[s / 64] : td1_g16;
    return e < g ? g : e < g1 ? e : g1;
}

// the primes a word of K chunks can take (the chunk sum below 2^32)
template <unsigned K>
constexpr unsigned td_cap = [] {
    unsigned c = 0;
    while (c < td_count && td_p[c] <= td_pmax(K)) ++c;
    return c;
}();
// the primes trial division takes for x
template <class X>
unsigned trial_count(X x, unsigned count) noexcept {
    if (x >> 32 == 0) return count;
    const unsigned K = (top_bit(u128(x)) + 16) / 16;
    const unsigned cap = K <= 5 ? td_cap<5> : K == 6 ? td_cap<6> : td_cap<7>;
    return count < cap ? count : cap;
}

// the odd primes of index start .. count - 1 out of x (odd, < 2^104; X: uint64_t when x < 2^64, else u128), its
// chunks d (K): a prime after the ones divided out divides the cofactor exactly when it divides x, so the chunks stay
// and only the end of the scan follows the cofactor; returns the cofactor
template <unsigned K, class X, class Add>
X trial_k(X x, const uint32_t *d, unsigned start, unsigned count, Add add) noexcept {
    if constexpr (K >= 2) {   // the primes this chunk count can take (trial_count: the caller's cutoff follows it)
        if (count > td_cap<K>) count = td_cap<K>;
    } else if (count > td1_count) {
        count = td1_count;
    }
    unsigned g = start / 16, g1 = trial_stop(x, g, (count + 15) / 16);
    // the hit lanes m of groups hit .. hit + span - 1 (at most 4): divide out exactly (p^-1 mod 2^64 by one Newton
    // step from the table's 2^32 inverse)
    auto take = [&](uint64_t m, unsigned hit, unsigned span) {
        if (16 * hit < start) m &= ~uint64_t(0) << (start - 16 * hit);                    // done before start
        if (count - 16 * hit < 16 * span) m &= (uint64_t(1) << (count - 16 * hit)) - 1;   // past the plan's last prime
        while (m) {
            const unsigned i = 16 * hit + unsigned(__builtin_ctzll(m));
            m &= m - 1;
            const uint32_t p = td_p[i];
            unsigned e = 0;
            if constexpr (sizeof(X) == 8) {
                const uint64_t inv = uint64_t(td.inv[i]) * (2 - uint64_t(p) * td.inv[i]);
                for (uint64_t q; divides(x, p, inv, q);) x = q, ++e;
            } else {
                while (x % p == 0) x /= p, ++e;
            }
            add(p, e);
        }
    };
    while (g < g1) {
        // up to 4 groups left: all of them without a branch each (a mispredicted exit per hit costs more there; 8
        // groups lost, round 7); else the first group with a hit
        if (g1 - g <= 4) {
            take(trial_masks<K>(d, g, g1 - g), g, g1 - g);
            break;
        }
        uint32_t m = 0;
        const unsigned hit = trial_scan<K>(d, g, g1, m);
        if (hit >= g1) break;
        take(m, hit, 1);
        if (x == 1) break;
        g = hit + 1, g1 = trial_stop(x, g, g1);
    }
    return x;
}

template <class X, class Add>
X trial(X x, unsigned start, unsigned count, Add add) noexcept {
    uint32_t d[td_chunks] = {};
    if (x >> 32 == 0) return trial_k<1>(x, (d[0] = uint32_t(x), d), start, count, add);
    const unsigned K = (top_bit(u128(x)) + 16) / 16;
    for (unsigned j = 0; j < K; ++j) d[j] = uint32_t(x >> (16 * j)) & 0xffff;
    switch (K) {
    case 2: return trial_k<2>(x, d, start, count, add);
    case 3: return trial_k<3>(x, d, start, count, add);
    case 4: return trial_k<4>(x, d, start, count, add);
    case 5: return trial_k<5>(x, d, start, count, add);
    case 6: return trial_k<6>(x, d, start, count, add);
    default: return trial_k<7>(x, d, start, count, add);
    }
}

// ECM plans (nt/factor_tune.hpp): the defaults by n's bit length (measured, bench/runs/2026-11-03_factor), B2 = 25 B1
constexpr unsigned babies = 8;
constexpr uint8_t baby[babies] = {1, 7, 11, 13, 17, 19, 23, 29};   // below 30, prime to 60

constexpr factor_plans defaults_plans = [] {
    factor_plans p{};
    // B1 by the bit length of the part ECM splits, per bit (round 7, bench/runs/2026-11-03_factor_round7: tune_b1.jsonl
    // and tune_b1_low.jsonl time five B1 per bit length on balanced semiprimes, fit_b1.py fits a cubic in the bit
    // length to log of the optima; the classes of 4 .. 8 bits it replaces had B1 tuned at each class's top, 10-25 %
    // too large at its bottom); 25 B2 beat 50 B2 at every size, one vector beat two (round 7: two lose 1.1-1.5x),
    // PRAC beat the ladder by 10-14 % from 64 bits
    constexpr uint16_t b1[ecm_bits_max + 1] = {
        10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
        10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
        10, 10, 10, 10, 11, 12, 13, 15, 16, 18, 19, 21, 23, 25, 27,
        30, 32, 35, 38, 42, 45, 49, 54, 58, 63, 69, 74, 81, 87, 94,
        102, 111, 120, 129, 140, 151, 163, 175, 189, 204, 220, 237, 255, 274, 295,
        317, 341, 366, 393, 422, 453, 486, 521, 558, 598, 641, 686, 734, 786, 841,
        899, 961, 1027, 1098, 1172, 1252, 1336, 1426, 1521, 1622, 1729, 1843, 1964, 2093, 2229,
    };
    p.rho_bits = 26, p.vectors = 1, p.stage1 = ecm_stage1::prac;   // tune_rho2.txt
    p.stage2 = ecm_stage2::affine_auto;
    p.rho_lanes_bits = 0;   // rho on lanes: 0.51-0.77 of scalar rho, but ECM ahead at every size from 30 bits (tune_rho3.txt)
    p.affine_a24_bits = 255;   // exp2: projective Stage 1 wins across all <=104-bit sizes
    p.mont64_ecm_k = 0;        // exp4: ring8<2> wins by ~1.5x at 52..63 bits
    p.batch_rho_bits = 0;      // exp6v2: 16-lane batch ECM (projective pairs) beats batch SIMD rho on 32..52 bits
    p.stage2_d210_b2 = 2500;   // exp3v2: D=210 (affine210 single / pairs210 batch) wins from B2 >= 2500 (~s >= 60)
    // the ramp from 76 bits (tune_ramp2.txt, start 40 step 12 against none: random n 0.45-0.63 of the time, balanced
    // semiprimes 0.97-1.14; below 76 bits semiprimes lost 29-34 % for random n's 33-39 %)
    p.ramp_min = 76, p.ramp_start = 40, p.ramp_step = 12;
    // no small first round (owner 2026-11-03, "不需要"; it stayed to 52 bits while both inputs gained there; with B1
    // per bit it lost: round 7 ab_smallramp.jsonl, balanced semiprimes of 41-52 bits 0.875 without it, random n 1.017;
    // the switch stays: ramp_small_max, ramp_start_small, ramp_step_small)
    p.ramp_step_small = 64, p.ramp_small_max = 0, p.ramp_start_small = 40;
    // the first test after trial division in the likely order (tune_likely2.txt: random n 0.90 at 32-48 bits, 0.96
    // at 56; balanced semiprimes 1.02-1.05 there): the cofactor of a random n is mostly prime by now
    p.first_likely = true;
    // trial division to 16381 (trial_bounds2.txt, against the primes to 1021: random n 0.39 at 32 bits, 0.56 at 40,
    // 0.67 at 48, 0.83 at 64, 0.89 at 72, 0.96-0.99 above; balanced semiprimes 1.03-1.04 at 32-40 bits, 1.00 above)
    p.td_primes = 1899;
    // a word below 2^32 to its square root: semiprimes there leave ECM (halfbit README, round 7); perfect powers by
    // residues (round 7)
    p.td_sqrt = true, p.pp_filter = true, p.mont_once = true;
    for (unsigned b = 0; b <= ecm_bits_max; ++b) p.b1[b] = b1[b];
    p.b2_ratio = 25;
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
// n = m^k for a prime k <= 7, the old way (pp_filter off): squares filtered modulo 64, 63, 65, 11, every k rooted
bool perfect_power_rooted(u128 n, u128 &m, unsigned &k) noexcept {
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

// k-th power residues modulo m (m <= 64): bit r set when r = x^k mod m for some x
constexpr uint64_t power_residues(unsigned mod, unsigned k) {
    uint64_t s = 0;
    for (unsigned x = 0; x < mod; ++x) {
        unsigned y = 1;
        for (unsigned i = 0; i < k; ++i) y = y * x % mod;
        s |= uint64_t(1) << y;
    }
    return s;
}
template <unsigned Mod, unsigned E>
inline constexpr uint64_t residue_mask = power_residues(Mod, E);
// n modulo M < 2^32 with 64-bit operations by constants: (hi mod M) (2^64 mod M) + lo mod M
template <uint32_t M>
[[gnu::always_inline]] inline uint32_t mod_word(u128 n) noexcept {
    constexpr uint64_t r64 = uint64_t((u128(1) << 64) % M);
    return uint32_t(((uint64_t(n >> 64) % M) * r64 + uint64_t(n) % M) % M);
}
// n = m^k for a prime k (n odd, every prime factor at least q0 > 2^7): k <= log n / log q0, so k = 2 needs n >= q0^2,
// 3 needs q0^3, 5 q0^5, 7 q0^7 (q0 > 2^14 after the default trial division: no power below 2^28, squares alone below
// 2^42, no seventh power below 2^98). A k-th power is a k-th power residue modulo every m: modulo the primes p = 1 mod
// k up to 53 (one unit in k is a residue), 8 for squares (odd squares are 1 mod 8) and 9, 25, 49 for k = 3, 5, 7 (one
// unit in k), and the 15 primes 3 .. 53 for squares; n modulo three products below 2^32 gives them all. A non-power
// passes the squares' masks with probability about 1e-5, the cubes' 5e-4, the fifth powers' 2e-3, the seventh 3e-3;
// only survivors are rooted.
bool perfect_power(u128 n, uint32_t q0, u128 &m, unsigned &k) noexcept {
    constexpr uint32_t M1 = 3u * 5 * 7 * 11 * 13 * 17 * 19 * 23, M2 = 29u * 31 * 37 * 41 * 43,
                       M3 = 8u * 9 * 25 * 49 * 47 * 53;
    const u128 q2 = u128(q0) * q0;
    if (n < q2) return false;
    const uint32_t a = mod_word<M1>(n), b = mod_word<M2>(n), c = mod_word<M3>(n);
#define SBN4_PP(r, mod, e) ((residue_mask<mod, e> >> ((r) % (mod))) & 1)
    // squares: modulo 8 and the 15 odd primes
    if (SBN4_PP(c, 8, 2) & SBN4_PP(a, 3, 2) & SBN4_PP(a, 5, 2) & SBN4_PP(a, 7, 2) & SBN4_PP(a, 11, 2) &
        SBN4_PP(a, 13, 2) & SBN4_PP(a, 17, 2) & SBN4_PP(a, 19, 2) & SBN4_PP(a, 23, 2) & SBN4_PP(b, 29, 2) &
        SBN4_PP(b, 31, 2) & SBN4_PP(b, 37, 2) & SBN4_PP(b, 41, 2) & SBN4_PP(b, 43, 2) & SBN4_PP(c, 47, 2) &
        SBN4_PP(c, 53, 2)) {
        const uint64_t r = isqrt(n);
        if (u128(r) * r == n) return m = r, k = 2, true;
    }
    const u128 q3 = q2 * q0;
    if (n < q3) return false;
    // cubes: 9 and the primes 1 mod 3
    if (SBN4_PP(c, 9, 3) & SBN4_PP(a, 7, 3) & SBN4_PP(a, 13, 3) & SBN4_PP(a, 19, 3) & SBN4_PP(b, 31, 3) &
        SBN4_PP(b, 37, 3) & SBN4_PP(b, 43, 3)) {
        const uint64_t r = iroot(n, 3);
        if (power(r, 3) == n) return m = r, k = 3, true;
    }
    const u128 q5 = q3 * q2;
    if (n < q5) return false;
    // fifth powers: 25 and the primes 1 mod 5
    if (SBN4_PP(c, 25, 5) & SBN4_PP(a, 11, 5) & SBN4_PP(b, 31, 5) & SBN4_PP(b, 41, 5)) {
        const uint64_t r = iroot(n, 5);
        if (power(r, 5) == n) return m = r, k = 5, true;
    }
    if (n < q5 * q2) return false;
    // seventh powers: 49 and the primes 1 mod 7
    if (SBN4_PP(c, 49, 7) & SBN4_PP(b, 29, 7) & SBN4_PP(b, 43, 7)) {
        const uint64_t r = iroot(n, 7);
        if (power(r, 7) == n) return m = r, k = 7, true;
    }
#undef SBN4_PP
    return false;
}

// ---- Pollard-Brent rho on mont64 (n odd, composite, below 2^64) ----
// 2-way interleaved Brent switching rho (EPR-style): advances two chains simultaneously to saturate multiplier
// throughput and breaks immediately on zero accumulator product without replay.
uint64_t rho(const mont64 &M) noexcept {
    const uint64_t n = M.n;
    for (uint64_t c = 1; c <= 16; ++c) {
        const uint64_t cm = M.to(c);
        auto step = [&](uint64_t x) { return M.add(M.sqr(x), cm); };
        uint64_t b1 = M.to(2), b2 = M.to(3);
        uint64_t adv = 8;
        const uint64_t pre = 2 * adv + 2;
        for (uint64_t i = 0; i < pre; ++i) b1 = step(b1), b2 = step(b2);
        uint64_t a1 = b1, a2 = b2;
        for (uint64_t i = 0; i < adv; ++i) b1 = step(b1), b2 = step(b2);
        uint64_t q = M.one, total = pre + adv;
        while (total < (uint64_t(1) << 18)) {
            adv += adv >> 1;
            a1 = a2;
            const uint64_t tmp = b1;
            b1 = b2, b2 = tmp;
            a2 = b2;
            bool dead = false;
            constexpr uint64_t gcd_thresh = 256;
            for (uint64_t i = 0; i < adv; i += gcd_thresh) {
                const uint64_t len = gcd_thresh < adv - i ? gcd_thresh : adv - i;
                uint64_t diff = 1;
                for (uint64_t j = 0; j < len; ++j) {
                    b1 = step(b1), b2 = step(b2);
                    diff = b1 >= a1 ? b1 - a1 : a1 - b1;
                    const uint64_t nq = M.mul(q, diff);
                    if (!nq) break;
                    q = nq;
                }
                total += len;
                const uint64_t g = gcd64(q, n);
                if (g > 1 && g < n) return g;
                if (!diff || g == n) {
                    dead = true;
                    break;
                }
            }
            if (dead) break;
        }
    }
    return 0;
}

// ---- Scalar K-way interleaved Montgomery arithmetic (for 52..63-bit ECM) ----

template <unsigned K>
struct mont64_ring {
    static constexpr unsigned lanes = K;
    const mont64 &M;
    struct value {
        uint64_t d[K];
    };
    value one;

    explicit mont64_ring(const mont64 &m) noexcept : M(m) {
        for (unsigned k = 0; k < K; ++k) one.d[k] = m.one;
    }
    [[gnu::always_inline]] static value zero() noexcept { return value{}; }
    [[gnu::always_inline]] value mul(const value &a, const value &b) const noexcept {
        value r;
        for (unsigned k = 0; k < K; ++k) r.d[k] = M.mul(a.d[k], b.d[k]);
        return r;
    }
    [[gnu::always_inline]] value sqr(const value &a) const noexcept {
        value r;
        for (unsigned k = 0; k < K; ++k) r.d[k] = M.sqr(a.d[k]);
        return r;
    }
    [[gnu::always_inline]] value add(const value &a, const value &b) const noexcept {
        value r;
        for (unsigned k = 0; k < K; ++k) r.d[k] = M.add(a.d[k], b.d[k]);
        return r;
    }
    [[gnu::always_inline]] value sub(const value &a, const value &b) const noexcept {
        value r;
        for (unsigned k = 0; k < K; ++k) r.d[k] = M.sub(a.d[k], b.d[k]);
        return r;
    }
};

// Batch-invert count scalars z[0 .. count - 1] in Montgomery form modulo odd n < 2^64 (count in [1, 128]).
inline bool batch_inv_scalar(const mont64 &M, const uint64_t *z, unsigned count, uint64_t *inv_out,
                             uint64_t &factor_out) noexcept {
    uint64_t pref[128];
    pref[0] = z[0];
    for (unsigned i = 1; i < count; ++i) pref[i] = M.mul(pref[i - 1], z[i]);
    uint64_t inv_plain = 0;
    const uint64_t g = invmod_odd64(M.from(pref[count - 1]), M.n, inv_plain);
    if (g != 1) {
        if (g < M.n) return factor_out = g, false;
        for (unsigned i = 0; i < count; ++i) {
            const uint64_t h = gcd64(z[i], M.n);
            if (h != 1 && h != M.n) return factor_out = h, false;
        }
        return factor_out = 0, false;
    }
    uint64_t inv_acc = M.to(inv_plain);
    for (unsigned i = count - 1; i >= 1; --i) {
        inv_out[i] = M.mul(inv_acc, pref[i - 1]);
        inv_acc = M.mul(inv_acc, z[i]);
    }
    inv_out[0] = inv_acc;
    return true;
}

template <class Ring, class Curve>
void make_stage2_babies_60(const Ring &r, const xpoint<Ring> &Q, const Curve &C, xpoint<Ring> *B,
                           xpoint<Ring> &S) noexcept {
    const xpoint<Ring> Q2 = xdbl(r, Q, C);
    xpoint<Ring> odd[15];   // [1]Q, [3]Q, ..., [29]Q
    odd[0] = Q, odd[1] = xadd(r, Q2, Q, Q);
    for (unsigned i = 2; i < 15; ++i) odd[i] = xadd(r, odd[i - 1], Q2, odd[i - 2]);
    for (unsigned b = 0; b < babies; ++b) B[b] = odd[baby[b] / 2];
    const xpoint<Ring> Q30 = xdbl(r, odd[7], C);   // [30]Q = 2 [15]Q
    S = xdbl(r, Q30, C);                           // [60]Q
}

template <class Ring, class Curve>
void make_stage2_babies_210(const Ring &r, const xpoint<Ring> &Q, const Curve &C, xpoint<Ring> *B,
                            xpoint<Ring> &S) noexcept {
    const xpoint<Ring> Q2 = xdbl(r, Q, C);
    const xpoint<Ring> Q3 = xadd(r, Q2, Q, Q);
    const xpoint<Ring> Q5 = xadd(r, Q3, Q2, Q);
    const xpoint<Ring> Q6 = xdbl(r, Q3, C);
    xpoint<Ring> c1[18], c5[17];
    c1[0] = Q, c1[1] = xadd(r, Q6, Q, Q5);
    for (unsigned k = 2; k < 18; ++k) c1[k] = xadd(r, c1[k - 1], Q6, c1[k - 2]);
    c5[0] = Q5, c5[1] = xadd(r, Q6, Q5, Q);
    for (unsigned k = 2; k < 17; ++k) c5[k] = xadd(r, c5[k - 1], Q6, c5[k - 2]);
    for (unsigned b = 0; b < gen::stage2_210_babies_count; ++b) {
        const unsigned idx = gen::stage2_210_baby[b];
        B[b] = (idx % 6 == 1) ? c1[idx / 6] : c5[idx / 6];
    }
    const xpoint<Ring> Q70 = xdbl(r, c5[5], C);          // [70]Q from c5[5] = [35]Q
    const xpoint<Ring> Q105 = xadd(r, Q70, c5[5], c5[5]);
    S = xdbl(r, Q105, C);                                // [210]Q
}

template <class Curve, class Ring, unsigned V>
void run_stage1_curves(const Ring &r, xpoint<Ring> (&Q)[V], const Curve (&C)[V], unsigned B1,
                       ecm_stage1 stage1) noexcept {
    for (unsigned q = 2; q <= B1; q *= 2)
        for (unsigned v = 0; v < V; ++v) Q[v] = xdbl(r, Q[v], C[v]);
    for (unsigned i = 0; i < gen::prac_count && gen::prac_p[i] <= B1; ++i) {
        const unsigned p = gen::prac_p[i];
        for (unsigned q = p; q <= B1; q *= p) {
            if (stage1 == ecm_stage1::prac) {
                prac_c(r, Q, p, gen::prac_r[i], C);
            } else {
                xpoint<Ring> R0[V], R1[V];
                const uint64_t k[1] = {p};
                ladder_c(r, R0, R1, Q, C, k, 32 - unsigned(__builtin_clz(p)));
                for (unsigned v = 0; v < V; ++v) Q[v] = R0[v];
            }
        }
    }
}

void round_bounds(unsigned bits, unsigned round, const factor_plans &P, unsigned &B1, unsigned &B2,
                  bool is_210) noexcept {
    const bool big = bits >= P.ramp_min, small = !big && bits <= P.ramp_small_max;
    const unsigned step = big ? P.ramp_step : small ? P.ramp_step_small : 0;
    const unsigned rb = step ? (big ? P.ramp_start : P.ramp_start_small) + step * round : bits;
    const unsigned eb = rb < bits ? rb : bits, b1 = P.b1[eb < ecm_bits_max ? eb : ecm_bits_max],
                   b2 = P.b2_ratio * b1;
    const unsigned b2_max = is_210 ? 210u * gen::stage2_210_j_max : 60u * gen::stage2_j_max;
    B1 = b1 < gen::prac_max ? b1 : gen::prac_max;
    B2 = b2 < b2_max ? b2 : b2_max;
}

template <unsigned K>
uint64_t ecm_mont64(const mont64 &M, const factor_plans &P, uint32_t &sigma) noexcept {
    using Ring = mont64_ring<K>;
    using value = typename Ring::value;
    const Ring r(M);
    const uint64_t n = M.n;
    const unsigned bits = bit_length(n);
    const ecm_stage1 stage1 = P.stage1;
    const uint64_t five = M.to(5);
    for (unsigned round = 0; round < 4096; ++round) {
        unsigned B1 = 0, B2 = 0;
        round_bounds(bits, round, P, B1, B2, false);
        const bool is_210 = P.stage2 == ecm_stage2::affine210 ||
                            (P.stage2 == ecm_stage2::affine_auto && B2 >= P.stage2_d210_b2);
        if (is_210) round_bounds(bits, round, P, B1, B2, true);
        const unsigned nb = is_210 ? gen::stage2_210_babies_count : babies;
        const unsigned d_step = is_210 ? 210u : 60u, max_baby = is_210 ? 103u : 29u;
        const unsigned j_lo = B1 + 1 > max_baby + d_step ? (B1 + 1 - max_baby + d_step - 1) / d_step : 1;
        const unsigned j_max = is_210 ? gen::stage2_210_j_max : gen::stage2_j_max;
        const unsigned j_hi_raw = (B2 + max_baby) / d_step;
        const unsigned j_hi = j_hi_raw < j_max ? j_hi_raw : j_max;

        xpoint<Ring> Q[1];
        value A24, C24;
        for (unsigned k = 0; k < K; ++k) {
            const uint64_t s = M.to(sigma++);
            const uint64_t s2 = M.add(s, s), v = M.add(s2, s2);
            const uint64_t u = M.sub(M.sqr(s), five);
            const uint64_t u3 = M.mul(M.sqr(u), u), v3 = M.mul(M.sqr(v), v), vu = M.sub(v, u);
            Q[0].X.d[k] = u3, Q[0].Z.d[k] = v3;
            A24.d[k] = M.mul(M.mul(M.sqr(vu), vu), M.add(M.add(M.add(u, u), u), v));
            uint64_t c = M.mul(u3, v);
            for (int i = 0; i < 4; ++i) c = M.add(c, c);
            C24.d[k] = c;
        }
        uint64_t invC[K], fac64 = 0;
        if (!batch_inv_scalar(M, C24.d, K, invC, fac64)) {
            if (fac64) return fac64;
            continue;
        }
        curve_aff<Ring> C[1];
        for (unsigned k = 0; k < K; ++k) C[0].a24.d[k] = M.mul(A24.d[k], invC[k]);

        run_stage1_curves(r, Q, C, B1, stage1);
        for (unsigned k = 0; k < K; ++k) {
            const uint64_t g = gcd64(Q[0].Z.d[k], n);
            if (g != 1 && g < n) return g;
        }

        xpoint<Ring> B[24], S, G0[1], G1[1];
        if (is_210) make_stage2_babies_210(r, Q[0], C[0], B, S);
        else make_stage2_babies_60(r, Q[0], C[0], B, S);

        uint64_t bz[24 * K], binv[24 * K];
        for (unsigned b = 0; b < nb; ++b)
            for (unsigned k = 0; k < K; ++k) bz[b * K + k] = B[b].Z.d[k];
        if (!batch_inv_scalar(M, bz, nb * K, binv, fac64)) {
            if (fac64) return fac64;
            continue;
        }
        value bx[24];
        for (unsigned b = 0; b < nb; ++b)
            for (unsigned k = 0; k < K; ++k) bx[b].d[k] = M.mul(B[b].X.d[k], binv[b * K + k]);

        {
            const uint64_t jk[1] = {j_lo};
            const xpoint<Ring> Sa[1] = {S};
            ladder_c(r, G0, G1, Sa, C, jk, unsigned(bit_length(j_lo)));
        }
        value a0 = r.one, a1 = r.one, a2 = r.one, a3 = r.one;
        constexpr unsigned KC = 16;
        for (unsigned j0 = j_lo; j0 <= j_hi; j0 += KC) {
            const unsigned chunk = j_hi - j0 + 1 < KC ? j_hi - j0 + 1 : KC;
            xpoint<Ring> Gbuf[KC];
            uint64_t gZ[KC * K], gInv[KC * K];
            value gx[KC];
            uint8_t pt[KC * 24], pb[KC * 24];
            unsigned np = 0;
            for (unsigned t = 0; t < chunk; ++t) {
                Gbuf[t] = G0[0];
                for (unsigned k = 0; k < K; ++k) gZ[t * K + k] = G0[0].Z.d[k];
                const xpoint<Ring> next = xadd(r, G1[0], S, G0[0]);
                G0[0] = G1[0], G1[0] = next;
                uint32_t mask = is_210 ? gen::stage2_mask210[j0 + t] : gen::stage2_mask[j0 + t];
                while (mask) {
                    pt[np] = uint8_t(t), pb[np++] = uint8_t(__builtin_ctz(mask));
                    mask &= mask - 1;
                }
            }
            if (!np) continue;
            if (!batch_inv_scalar(M, gZ, chunk * K, gInv, fac64)) {
                if (fac64) return fac64;
                break;
            }
            for (unsigned t = 0; t < chunk; ++t)
                for (unsigned k = 0; k < K; ++k) gx[t].d[k] = M.mul(Gbuf[t].X.d[k], gInv[t * K + k]);
            unsigned i = 0;
            for (; i + 4 <= np; i += 4) {
                a0 = r.mul(a0, r.sub(gx[pt[i + 0]], bx[pb[i + 0]]));
                a1 = r.mul(a1, r.sub(gx[pt[i + 1]], bx[pb[i + 1]]));
                a2 = r.mul(a2, r.sub(gx[pt[i + 2]], bx[pb[i + 2]]));
                a3 = r.mul(a3, r.sub(gx[pt[i + 3]], bx[pb[i + 3]]));
            }
            for (; i < np; ++i) a0 = r.mul(a0, r.sub(gx[pt[i]], bx[pb[i]]));
        }
        const value acc = r.mul(r.mul(a0, a1), r.mul(a2, a3));
        for (unsigned k = 0; k < K; ++k) {
            const uint64_t g = gcd64(acc.d[k], n);
            if (g != 1 && g < n) return g;
        }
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
// a factor of n in common with some lane of x (strictly between 1 and n), else 0: one gcd of the lanes' product (three
// lane rotations and products leave it in every lane; Montgomery form changes nothing, R being a unit), the lanes one
// by one only when that product is 0 modulo n
template <class Ring>
u128 lane_factor(const Ring &r, const typename Ring::value &x, u128 n) noexcept {
    typename Ring::value prod = r.mul(x, Ring::template rotate<4>(x));
    prod = r.mul(prod, Ring::template rotate<2>(prod));
    prod = r.mul(prod, Ring::template rotate<1>(prod));
    uint64_t d[Ring::digits * 8];
    Ring::store(r.canonical(prod), d);
    const u128 p0 = Ring::digits == 1 ? u128(d[0]) : u128(d[0]) | (u128(d[8]) << 52);
    const u128 g = gcd_word(p0, n);
    if (g != n) return g == 1 ? 0 : g;
    u128 v[8];
    lanes_of(r, x, v);
    for (unsigned l = 0; l < 8; ++l) {
        const u128 h = gcd_word(v[l], n);
        if (h != 1 && h != n) return h;
    }
    return 0;
}

constexpr unsigned ecm_max_rounds = 4096;

template <unsigned D, bool Lazy, unsigned V, bool Affine>
u128 ecm_impl(const ring8<D, Lazy> &r, u128 n, unsigned bits, const factor_plans &P, uint32_t &sigma) noexcept {
    using Ring = ring8<D, Lazy>;
    using value = typename Ring::value;
    using Curve = std::conditional_t<Affine, curve_aff<Ring>, curve_proj<Ring>>;
    const ecm_stage1 stage1 = P.stage1;
    const unsigned max_r = P.max_ecm_curves ? ((unsigned(P.max_ecm_curves) + 8u * V - 1u) / (8u * V)) : (ecm_max_rounds / V);
    for (unsigned round = 0; round < max_r; ++round) {
        unsigned B1 = 0, B2 = 0;
        const bool want_210_fixed = P.stage2 == ecm_stage2::affine210 || P.stage2 == ecm_stage2::pairs210;
        round_bounds(bits, round, P, B1, B2, want_210_fixed);
        const bool is_210 = want_210_fixed || (P.stage2 == ecm_stage2::affine_auto && B2 >= P.stage2_d210_b2);
        if (is_210 && !want_210_fixed) round_bounds(bits, round, P, B1, B2, true);
        const bool use_affine2 =
            P.stage2 == ecm_stage2::affine60 || P.stage2 == ecm_stage2::affine210 ||
            (P.stage2 == ecm_stage2::affine_auto && is_210);

        xpoint<Ring> Q[V];
        Curve C[V];
        if constexpr (Affine) {
            value A24[V], C24[V], invC[V];
            for (unsigned v = 0; v < V; ++v) {
                uint32_t s[8];
                for (unsigned l = 0; l < 8; ++l) s[l] = sigma++;
                suyama(r, s, Q[v], A24[v], C24[v]);
            }
            u128 fac = 0;
            if (!batch_inv_array(r, C24, V, n, invC, fac)) {
                if (fac) return fac;
                continue;
            }
            for (unsigned v = 0; v < V; ++v) C[v].a24 = r.mul(A24[v], invC[v]);
        } else {
            for (unsigned v = 0; v < V; ++v) {
                uint32_t s[8];
                for (unsigned l = 0; l < 8; ++l) s[l] = sigma++;
                suyama(r, s, Q[v], C[v].A24, C[v].C24);
            }
        }
        SBN4_NT_ECM_PROBE(curves);
        run_stage1_curves(r, Q, C, B1, stage1);
        SBN4_NT_ECM_PROBE(stage1);
        for (unsigned v = 0; v < V; ++v)
            if (const u128 g = lane_factor(r, Q[v].Z, n)) return SBN4_NT_ECM_PROBE(found1), g;
        SBN4_NT_ECM_PROBE(check1);

        const unsigned nb = is_210 ? gen::stage2_210_babies_count : babies;
        const unsigned d_step = is_210 ? 210u : 60u, max_baby = is_210 ? 103u : 29u;
        const unsigned j_lo = B1 + 1 > max_baby + d_step ? (B1 + 1 - max_baby + d_step - 1) / d_step : 1;
        const unsigned j_max = is_210 ? gen::stage2_210_j_max : gen::stage2_j_max;
        const unsigned j_hi_raw = (B2 + max_baby) / d_step;
        const unsigned j_hi = j_hi_raw < j_max ? j_hi_raw : j_max;

        xpoint<Ring> B[V][24], G0[V], G1[V], S[V];
        for (unsigned v = 0; v < V; ++v) {
            if (is_210) make_stage2_babies_210(r, Q[v], C[v], B[v], S[v]);
            else make_stage2_babies_60(r, Q[v], C[v], B[v], S[v]);
        }
        {
            const uint64_t jk[1] = {j_lo};
            ladder_c(r, G0, G1, S, C, jk, unsigned(bit_length(j_lo)));
        }
        SBN4_NT_ECM_PROBE(prep2);

        value acc[V];
        if (use_affine2) {
            value bx[V][24], a0[V], a1[V], a2[V], a3[V];
            bool degen = false;
            for (unsigned v = 0; v < V; ++v) {
                value bz[24], binv[24];
                for (unsigned b = 0; b < nb; ++b) bz[b] = B[v][b].Z;
                u128 fac = 0;
                if (!batch_inv_array(r, bz, nb, n, binv, fac)) {
                    if (fac) return SBN4_NT_ECM_PROBE(found2), fac;
                    degen = true;
                    break;
                }
                for (unsigned b = 0; b < nb; ++b) bx[v][b] = r.mul(B[v][b].X, binv[b]);
                a0[v] = r.one, a1[v] = r.one, a2[v] = r.one, a3[v] = r.one;
            }
            if (degen) continue;
            constexpr unsigned KC = 32;
            for (unsigned j0 = j_lo; j0 <= j_hi && !degen; j0 += KC) {
                const unsigned chunk = j_hi - j0 + 1 < KC ? j_hi - j0 + 1 : KC;
                uint8_t pt[KC * 24], pb[KC * 24];
                unsigned np = 0;
                for (unsigned t = 0; t < chunk; ++t) {
                    uint32_t bits_m = is_210 ? gen::stage2_mask210[j0 + t] : gen::stage2_mask[j0 + t];
                    while (bits_m) {
                        pt[np] = uint8_t(t), pb[np++] = uint8_t(__builtin_ctz(bits_m));
                        bits_m &= bits_m - 1;
                    }
                }
                for (unsigned v = 0; v < V; ++v) {
                    xpoint<Ring> Gbuf[KC];
                    value gZ[KC], gInv[KC];
                    for (unsigned t = 0; t < chunk; ++t) {
                        Gbuf[t] = G0[v], gZ[t] = G0[v].Z;
                        const xpoint<Ring> next = xadd(r, G1[v], S[v], G0[v]);
                        G0[v] = G1[v], G1[v] = next;
                    }
                    if (!np) continue;
                    u128 fac = 0;
                    if (!batch_inv_array(r, gZ, chunk, n, gInv, fac)) {
                        if (fac) return SBN4_NT_ECM_PROBE(found2), fac;
                        degen = true;
                        break;
                    }
                    for (unsigned t = 0; t < chunk; ++t) gInv[t] = r.mul(Gbuf[t].X, gInv[t]);
                    unsigned i = 0;
                    for (; i + 4 <= np; i += 4) {
                        a0[v] = r.mul(a0[v], r.sub(gInv[pt[i + 0]], bx[v][pb[i + 0]]));
                        a1[v] = r.mul(a1[v], r.sub(gInv[pt[i + 1]], bx[v][pb[i + 1]]));
                        a2[v] = r.mul(a2[v], r.sub(gInv[pt[i + 2]], bx[v][pb[i + 2]]));
                        a3[v] = r.mul(a3[v], r.sub(gInv[pt[i + 3]], bx[v][pb[i + 3]]));
                    }
                    for (; i < np; ++i) a0[v] = r.mul(a0[v], r.sub(gInv[pt[i]], bx[v][pb[i]]));
                }
            }
            for (unsigned v = 0; v < V; ++v) acc[v] = r.mul(r.mul(a0[v], a1[v]), r.mul(a2[v], a3[v]));
        } else if (P.stage2 != ecm_stage2::branch) {
            value acc2[V];
            for (unsigned v = 0; v < V; ++v) acc[v] = r.one, acc2[v] = r.one;
            for (unsigned j = j_lo; j <= j_hi; ++j) {
                const uint32_t m = is_210 ? gen::stage2_mask210[j] : gen::stage2_mask[j];
                for (unsigned v = 0; v < V; ++v) {
                    auto pair = [&](unsigned b) {
                        return r.sub(r.mul(G0[v].X, B[v][b].Z), r.mul(B[v][b].X, G0[v].Z));
                    };
                    for (uint32_t bits_m = m; bits_m;) {
                        acc[v] = r.mul(acc[v], pair(unsigned(__builtin_ctz(bits_m))));
                        bits_m &= bits_m - 1;
                        if (!bits_m) break;
                        acc2[v] = r.mul(acc2[v], pair(unsigned(__builtin_ctz(bits_m))));
                        bits_m &= bits_m - 1;
                    }
                    const xpoint<Ring> next = xadd(r, G1[v], S[v], G0[v]);
                    G0[v] = G1[v], G1[v] = next;
                }
            }
            for (unsigned v = 0; v < V; ++v) acc[v] = r.mul(acc[v], acc2[v]);
        } else {
            for (unsigned v = 0; v < V; ++v) acc[v] = r.one;
            for (unsigned j = j_lo; j <= j_hi; ++j) {
                const uint8_t m = gen::stage2_mask[j];
                for (unsigned v = 0; v < V; ++v) {
                    for (unsigned b = 0; b < babies; ++b)
                        if (m >> b & 1)
                            acc[v] = r.mul(acc[v], r.sub(r.mul(G0[v].X, B[v][b].Z), r.mul(B[v][b].X, G0[v].Z)));
                    const xpoint<Ring> next = xadd(r, G1[v], S[v], G0[v]);
                    G0[v] = G1[v], G1[v] = next;
                }
            }
        }
        SBN4_NT_ECM_PROBE(stage2);
        for (unsigned v = 0; v < V; ++v)
            if (const u128 g = lane_factor(r, acc[v], n)) return SBN4_NT_ECM_PROBE(found2), g;
        SBN4_NT_ECM_PROBE(check2);
    }
    SBN4_NT_ECM_PROBE(fail);
    return 0;
}

// M: n's 64-bit Montgomery constants when n < 2^64 (the part's, built once: n^-1 and R^2 mod n come from them)
template <unsigned D, bool Lazy, unsigned V>
u128 ecm(u128 n, const factor_plans &P, uint32_t &sigma, const mont64 *M) noexcept {
    using Ring = ring8<D, Lazy>;
    SBN4_NT_ECM_PROBE(begin);
    lane_moduli<D> c;
    lane_setup_same<D, Lazy>(n, c, M ? M->inv : 0);
    Ring r(c, !M);
    if (M) {
        const uint64_t r2 = r_squared_mont<D>(*M);
        uint64_t dig[D * 8];
        for (unsigned l = 0; l < 8; ++l)
            for (unsigned j = 0; j < D; ++j) dig[8 * j + l] = (r2 >> (52 * j)) & digit_mask;
        r.r2 = Ring::load(dig);
    }
    const unsigned bits = bit_length(n);
    SBN4_NT_ECM_PROBE(setup);
    if (bits >= P.affine_a24_bits) return ecm_impl<D, Lazy, V, true>(r, n, bits, P, sigma);
    return ecm_impl<D, Lazy, V, false>(r, n, bits, P, sigma);
}

template <unsigned D, bool Lazy>
u128 ecm_v(u128 n, const factor_plans &P, uint32_t &sigma, const mont64 *M) noexcept {
    switch (P.vectors) {
    case 2: return ecm<D, Lazy, 2>(n, P, sigma, M);
    case 3: return ecm<D, Lazy, 3>(n, P, sigma, M);
    case 4: return ecm<D, Lazy, 4>(n, P, sigma, M);
    default: return ecm<D, Lazy, 1>(n, P, sigma, M);
    }
}

// Pollard-Brent rho on the lanes: 8 sequences y <- y^2 + c (c = 1 .. 8 per lane) modulo the same n < 2^50, each
// lane's product of x - y over blocks of 128 steps, one gcd per block on the lanes' product (lane_factor); a lane
// whose product reached 0 modulo n is replayed step by step from the block's start. The first of 8 sequences to meet
// takes about 1 / sqrt(8) of one sequence's steps, at about one scalar step's latency each.
template <class Ring>
u128 rho_lanes(u128 n) noexcept {
    using value = typename Ring::value;
    lane_moduli<Ring::digits> c;
    lane_setup_same<Ring::digits, Ring::lazy>(n, c);
    const Ring r(c, false);
    const uint32_t cs[8] = {1, 2, 3, 4, 5, 6, 7, 8}, twos[8] = {2, 2, 2, 2, 2, 2, 2, 2};
    const value cm = small_multiple(r, cs, 4);
    auto f = [&](const value &y) { return r.add(r.sqr(y), cm); };
    value y = small_multiple(r, twos, 2), x = y, ys = y, q = r.one;
    constexpr unsigned m = 128;
    for (uint64_t len = 1; len < (uint64_t(1) << 24); len *= 2) {
        x = y;
        for (uint64_t i = 0; i < len; ++i) y = f(y);
        for (uint64_t k = 0; k < len; k += m) {
            ys = y;
            const uint64_t steps = len - k < m ? len - k : m;
            for (uint64_t i = 0; i < steps; ++i) y = f(y), q = r.mul(q, r.sub(x, y));
            if (const u128 g = lane_factor(r, q, n)) return g;
            if (r.is_zero(q)) {   // some lane met modulo every prime of n at once in this block: replay it
                for (uint64_t i = 0; i < steps; ++i) {
                    ys = f(ys);
                    if (const u128 g = lane_factor(r, r.sub(x, ys), n)) return g;
                }
                return 0;   // the meeting is exact modulo n in some lane: ECM takes over
            }
        }
    }
    return 0;
}

// a factor of the odd composite n (no factor in the trial division, not a perfect power), strictly between 1 and n;
// 0 if none was found within the effort
// M: n's 64-bit Montgomery constants (n < 2^64), else null
u128 find_factor(u128 n, const factor_plans &P, const mont64 *M) noexcept {
    const unsigned b = bit_length(n);
    if (b <= P.rho_bits && M)
        if (const uint64_t g = rho(*M)) return g;
    if (b <= P.rho_lanes_bits && b <= 50)
        if (const u128 g = rho_lanes<ring8<1, true>>(n)) return g;
    uint32_t sigma = 11;
    if (b >= 52 && M && (P.mont64_ecm_k == 2 || P.mont64_ecm_k == 4)) {
        if (P.mont64_ecm_k == 4)
            if (const uint64_t g = ecm_mont64<4>(*M, P, sigma)) return g;
        if (P.mont64_ecm_k == 2)
            if (const uint64_t g = ecm_mont64<2>(*M, P, sigma)) return g;
    }
    if (n >> 50 == 0) return ecm_v<1, true>(n, P, sigma, M);
    if (n >> 52 == 0) return ecm_v<1, false>(n, P, sigma, M);
    if (n >> 102 == 0) return ecm_v<2, true>(n, P, sigma, M);
    return ecm_v<2, false>(n, P, sigma, M);
}

// ---- assembling the factorization ----

// the factorization as it is assembled, in the caller's out (at most word_factor_max distinct primes: the product of
// the first 23 primes is above 2^104)
struct factors {
    word_factor *f;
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

// what trial division left: every prime factor at least q0; a part below cutoff is prime (q0^2, or any part when a
// word below 2^32 went to its square root)
struct td_bound {
    uint32_t q0;
    u128 cutoff;
};
// n > 1 odd without a factor in the plan's trial division, to the power e
void split(u128 n, unsigned e, factors &out, bool first, const factor_plans &P, const td_bound &B) noexcept {
    if (n < B.cutoff) return out.add(n, e, proof::proven);
    // below 2^64 the part's Montgomery constants once (n^-1 by Newton, R and R^2 mod n by two divisions), for its
    // test, rho and ECM (owner, round 7: Montgomery form throughout, n' computed once); every factor of n is above
    // 59 (trial division to 1021 at least)
    const bool word = n >> 64 == 0 && P.mont_once;
    const mont64 M(word ? uint64_t(n) : 1);
    proof how = proof::proven;
    if (word ? is_prime_word_mont(M, !first || P.first_likely) : is_prime_word(n, &how, !first || P.first_likely))
        return out.add(n, e, how);
    u128 m;
    unsigned k;
    if (P.pp_filter ? perfect_power(n, B.q0, m, k) : perfect_power_rooted(n, m, k))
        return split(m, e * k, out, false, P, B);
    const u128 d = find_factor(n, P, word ? &M : nullptr);
    if (!d) {
        out.add(n, e, proof::composite_unfactored);
        return;
    }
    split(d, e, out, false, P, B);
    split(n / d, e, out, false, P, B);
}

// ---- batched word factorization (factor_words) ----

struct batch_item {
    u128 n;
    uint32_t sigma;
    uint8_t owner;
    uint8_t exp;
    uint16_t round;
    uint8_t state;   // 0: unchecked (cutoff / is_prime_words / pp), 1: odd composite ready to split
    uint8_t tried_rho;
};

template <unsigned V>
void batch_rho_d1(u128 (&mod)[8 * V], uint8_t (&owner_u)[8 * V], unsigned nu, u128 (&found)[16]) noexcept {
    using Ring = ring8<1, true>;
    using value = typename Ring::value;
    lane_moduli<1> cm_tab[V];
    Ring r[V];
    value cm[V], y[V], x[V], ys[V], q[V];
    const uint32_t twos[8] = {2, 2, 2, 2, 2, 2, 2, 2};
    uint32_t c_val[8 * V];
    for (unsigned v = 0; v < V; ++v) {
        u128 m[8];
        uint32_t cs[8];
        for (unsigned l = 0; l < 8; ++l) {
            m[l] = mod[8 * v + l];
            c_val[8 * v + l] = 1 + 8 * v + l;
            cs[l] = c_val[8 * v + l];
        }
        lane_setup<1, true>(m, cm_tab[v]);
        r[v] = Ring(cm_tab[v], false);
        cm[v] = small_multiple(r[v], cs, 5);
        y[v] = small_multiple(r[v], twos, 2);
        q[v] = r[v].one;
    }
    constexpr uint64_t pre = 24, max_steps = 896;
    for (uint64_t i = 0; i < pre; ++i)
        for (unsigned v = 0; v < V; ++v) y[v] = r[v].add(r[v].sqr(y[v]), cm[v]);
    uint64_t total = pre;
    unsigned nsolved = 0;
    for (uint64_t len = 16; total < max_steps && nsolved < nu; len *= 2) {
        for (unsigned v = 0; v < V; ++v) x[v] = y[v];
        for (uint64_t i = 0; i < len; ++i)
            for (unsigned v = 0; v < V; ++v) y[v] = r[v].add(r[v].sqr(y[v]), cm[v]);
        const uint64_t m_step = total < 128 ? 64 : 128;
        for (uint64_t k = 0; k < len && total < max_steps && nsolved < nu; k += m_step) {
            for (unsigned v = 0; v < V; ++v) ys[v] = y[v];
            const uint64_t steps = len - k < m_step ? len - k : m_step;
            for (uint64_t i = 0; i < steps; ++i)
                for (unsigned v = 0; v < V; ++v) {
                    y[v] = r[v].add(r[v].sqr(y[v]), cm[v]);
                    q[v] = r[v].mul(q[v], r[v].sub(x[v], y[v]));
                }
            total += steps;
            for (unsigned v = 0; v < V; ++v) {
                uint64_t qd[8];
                Ring::store(r[v].canonical(q[v]), qd);
                for (unsigned l = 0; l < 8; ++l) {
                    const unsigned idx = 8 * v + l, u = owner_u[idx];
                    if (found[u]) continue;
                    const uint64_t n = uint64_t(mod[idx]);
                    const uint64_t g = gcd64(qd[l], n);
                    if (g != 1 && g < n) {
                        found[u] = g, ++nsolved;
                    } else if (g == n) {
                        uint64_t xd[8], ysd[8];
                        Ring::store(r[v].from(x[v]), xd);
                        Ring::store(r[v].from(ys[v]), ysd);
                        const mont64 M(n);
                        const uint64_t xm = M.to(xd[l]), cs = M.to(c_val[idx]);
                        uint64_t ym = M.to(ysd[l]);
                        for (uint64_t s_i = 0; s_i < steps; ++s_i) {
                            ym = M.add(M.sqr(ym), cs);
                            const uint64_t h = gcd64(xm > ym ? xm - ym : ym - xm, n);
                            if (h != 1 && h < n) {
                                found[u] = h, ++nsolved;
                                break;
                            }
                            if (h == n) break;
                        }
                    }
                }
            }
            if (nu >= 8 && nsolved * 2 >= nu && total >= 192) return;
        }
    }
}

template <unsigned D, bool Lazy, unsigned V, bool Affine>
void batch_ecm_pack(const u128 (&mod)[V][8], const uint32_t (&sigmas)[V][8], const uint8_t (&owner_u)[V][8],
                    unsigned nu, unsigned B1, unsigned B2, ecm_stage1 stage1, ecm_stage2 st2_mode, uint16_t d210_b2,
                    u128 (&found)[16]) noexcept {
    using Ring = ring8<D, Lazy>;
    using value = typename Ring::value;
    using Curve = std::conditional_t<Affine, curve_aff<Ring>, curve_proj<Ring>>;

    lane_moduli<D> cm_tab[V];
    Ring r[V];
    uint8_t valid_mask[V];
    xpoint<Ring> Q[V];
    Curve C[V];
    for (unsigned v = 0; v < V; ++v) {
        lane_setup<D, Lazy>(mod[v], cm_tab[v]);
        r[v] = Ring(cm_tab[v], true);
        valid_mask[v] = 0xff;
    }
    if constexpr (Affine) {
        for (unsigned v = 0; v < V; ++v) {
            value A24, C24;
            suyama(r[v], sigmas[v], Q[v], A24, C24);
            uint64_t cd[D * 8], id[D * 8] = {};
            Ring::store(r[v].from(C24), cd);
            for (unsigned l = 0; l < 8; ++l) {
                const unsigned u = owner_u[v][l];
                if (found[u]) {
                    valid_mask[v] &= uint8_t(~(1u << l));
                    continue;
                }
                u128 cv = 0, inv_l = 0;
                for (unsigned j = 0; j < D; ++j) cv |= u128(cd[8 * j + l]) << (52 * j);
                const u128 g = invmod_odd(cv, mod[v][l], inv_l);
                if (g == 1) {
                    for (unsigned j = 0; j < D; ++j) id[8 * j + l] = uint64_t(inv_l >> (52 * j)) & digit_mask;
                } else {
                    valid_mask[v] &= uint8_t(~(1u << l));
                    if (g < mod[v][l]) found[u] = g;
                }
            }
            C[v].a24 = r[v].mul(A24, r[v].to(Ring::load(id)));
        }
    } else {
        for (unsigned v = 0; v < V; ++v) suyama(r[v], sigmas[v], Q[v], C[v].A24, C[v].C24);
    }

    auto all_solved = [&] {
        for (unsigned u = 0; u < nu; ++u)
            if (!found[u]) return false;
        return true;
    };
    if (all_solved()) return;

    // Stage 1: PRAC or ladder across all V rings interleaved
    for (unsigned q = 2; q <= B1; q *= 2)
        for (unsigned v = 0; v < V; ++v) Q[v] = xdbl(r[v], Q[v], C[v]);
    for (unsigned i = 0; i < gen::prac_count && gen::prac_p[i] <= B1; ++i) {
        const unsigned p = gen::prac_p[i];
        for (unsigned q = p; q <= B1; q *= p) {
            if (stage1 == ecm_stage1::prac) {
                prac_m(r, Q, p, gen::prac_r[i], C);
            } else {
                xpoint<Ring> R0[V], R1[V];
                const uint64_t k[1] = {p};
                ladder_m(r, R0, R1, Q, C, k, 32 - unsigned(__builtin_clz(p)));
                for (unsigned v = 0; v < V; ++v) Q[v] = R0[v];
            }
        }
    }

    for (unsigned v = 0; v < V; ++v) {
        uint64_t zd[D * 8];
        Ring::store(r[v].canonical(Q[v].Z), zd);
        for (unsigned l = 0; l < 8; ++l) {
            const unsigned u = owner_u[v][l];
            if (!(valid_mask[v] >> l & 1) || found[u]) {
                valid_mask[v] &= uint8_t(~(1u << l));
                continue;
            }
            u128 zv = 0;
            for (unsigned j = 0; j < D; ++j) zv |= u128(zd[8 * j + l]) << (52 * j);
            const u128 g = gcd_word(zv, mod[v][l]);
            if (g != 1 && g < mod[v][l]) found[u] = g, valid_mask[v] &= uint8_t(~(1u << l));
        }
    }
    if (all_solved()) return;
    bool any_valid = false;
    for (unsigned v = 0; v < V; ++v) any_valid |= valid_mask[v] != 0;
    if (!any_valid) return;

    // Stage 2: in multi-n batch mode (nu > 1), projective pairs / pairs210 avoids paying 8x scalar invmod_odd per chunk;
    // on nu == 1 tail-folds, all 8 lanes share one modulus so batch_inv_array pays only 1 invmod_odd (affine210).
    const bool want_210_fixed = st2_mode == ecm_stage2::affine210 || st2_mode == ecm_stage2::pairs210;
    const bool is_210 = want_210_fixed || (st2_mode == ecm_stage2::affine_auto && B2 >= d210_b2);
    const unsigned d_step = is_210 ? 210u : 60u, max_baby = is_210 ? 103u : 29u;
    const unsigned nb = is_210 ? gen::stage2_210_babies_count : babies;
    const unsigned j_lo = B1 + 1 > max_baby + d_step ? (B1 + 1 - max_baby + d_step - 1) / d_step : 1;
    const unsigned j_max = is_210 ? gen::stage2_210_j_max : gen::stage2_j_max;
    const unsigned j_hi_raw = (B2 + max_baby) / d_step;
    const unsigned j_hi = j_hi_raw < j_max ? j_hi_raw : j_max;
    const bool use_affine2 = st2_mode == ecm_stage2::affine60 || st2_mode == ecm_stage2::affine210 ||
                             (st2_mode == ecm_stage2::affine_auto && is_210 && nu == 1);

    xpoint<Ring> B[V][24], G0[V], G1[V], S[V];
    for (unsigned v = 0; v < V; ++v) {
        if (is_210) make_stage2_babies_210(r[v], Q[v], C[v], B[v], S[v]);
        else make_stage2_babies_60(r[v], Q[v], C[v], B[v], S[v]);
    }
    {
        const uint64_t jk[1] = {j_lo};
        ladder_m(r, G0, G1, S, C, jk, unsigned(bit_length(j_lo)));
    }

    value acc[V];
    if (use_affine2) {
        value bx[V][24], a0[V], a1[V], a2[V], a3[V];
        for (unsigned v = 0; v < V; ++v) {
            a0[v] = r[v].one, a1[v] = r[v].one, a2[v] = r[v].one, a3[v] = r[v].one;
            if (!valid_mask[v]) continue;
            value bz[24], binv[24];
            for (unsigned b = 0; b < nb; ++b) bz[b] = B[v][b].Z;
            if (nu == 1) {
                u128 fac = 0;
                if (!batch_inv_array(r[v], bz, nb, mod[v][0], binv, fac)) {
                    if (fac) {
                        found[0] = fac;
                        return;
                    }
                    valid_mask[v] = 0;
                    continue;
                }
            } else {
                u128 lfac[8] = {};
                batch_inv_lanes_time(r[v], bz, nb, mod[v], binv, lfac, valid_mask[v]);
                for (unsigned l = 0; l < 8; ++l)
                    if (lfac[l] && !found[owner_u[v][l]]) found[owner_u[v][l]] = lfac[l];
                for (unsigned l = 0; l < 8; ++l)
                    if (found[owner_u[v][l]]) valid_mask[v] &= uint8_t(~(1u << l));
                if (!valid_mask[v]) continue;
            }
            for (unsigned b = 0; b < nb; ++b) bx[v][b] = r[v].mul(B[v][b].X, binv[b]);
        }
        if (all_solved()) return;

        constexpr unsigned KC = 32;
        for (unsigned j0 = j_lo; j0 <= j_hi; j0 += KC) {
            const unsigned chunk = j_hi - j0 + 1 < KC ? j_hi - j0 + 1 : KC;
            uint8_t pt[KC * 24], pb[KC * 24];
            unsigned np = 0;
            for (unsigned t = 0; t < chunk; ++t) {
                uint32_t bits_m = is_210 ? gen::stage2_mask210[j0 + t] : gen::stage2_mask[j0 + t];
                while (bits_m) {
                    pt[np] = uint8_t(t), pb[np++] = uint8_t(__builtin_ctz(bits_m));
                    bits_m &= bits_m - 1;
                }
            }
            for (unsigned v = 0; v < V; ++v) {
                if (!valid_mask[v]) continue;
                value gX[KC], gZ[KC], gInv[KC];
                for (unsigned t = 0; t < chunk; ++t) {
                    gX[t] = G0[v].X, gZ[t] = G0[v].Z;
                    const xpoint<Ring> next = xadd(r[v], G1[v], S[v], G0[v]);
                    G0[v] = G1[v], G1[v] = next;
                }
                if (!np) continue;
                if (nu == 1) {
                    u128 fac = 0;
                    if (!batch_inv_array(r[v], gZ, chunk, mod[v][0], gInv, fac)) {
                        if (fac) {
                            found[0] = fac;
                            return;
                        }
                        valid_mask[v] = 0;
                        continue;
                    }
                } else {
                    u128 lfac[8] = {};
                    if (!batch_inv_lanes_time(r[v], gZ, chunk, mod[v], gInv, lfac, valid_mask[v])) {
                        for (unsigned l = 0; l < 8; ++l)
                            if (lfac[l] && !found[owner_u[v][l]]) found[owner_u[v][l]] = lfac[l];
                        continue;
                    }
                    for (unsigned l = 0; l < 8; ++l) {
                        if (lfac[l] && !found[owner_u[v][l]]) found[owner_u[v][l]] = lfac[l];
                        if (found[owner_u[v][l]]) valid_mask[v] &= uint8_t(~(1u << l));
                    }
                }
                for (unsigned t = 0; t < chunk; ++t) gInv[t] = r[v].mul(gX[t], gInv[t]);
                unsigned i = 0;
                for (; i + 4 <= np; i += 4) {
                    a0[v] = r[v].mul(a0[v], r[v].sub(gInv[pt[i + 0]], bx[v][pb[i + 0]]));
                    a1[v] = r[v].mul(a1[v], r[v].sub(gInv[pt[i + 1]], bx[v][pb[i + 1]]));
                    a2[v] = r[v].mul(a2[v], r[v].sub(gInv[pt[i + 2]], bx[v][pb[i + 2]]));
                    a3[v] = r[v].mul(a3[v], r[v].sub(gInv[pt[i + 3]], bx[v][pb[i + 3]]));
                }
                for (; i < np; ++i) a0[v] = r[v].mul(a0[v], r[v].sub(gInv[pt[i]], bx[v][pb[i]]));
            }
            if (all_solved()) return;
        }
        for (unsigned v = 0; v < V; ++v) acc[v] = r[v].mul(r[v].mul(a0[v], a1[v]), r[v].mul(a2[v], a3[v]));
    } else {
        value acc2[V];
        for (unsigned v = 0; v < V; ++v) acc[v] = r[v].one, acc2[v] = r[v].one;
        for (unsigned j = j_lo; j <= j_hi; ++j) {
            const uint32_t m = is_210 ? gen::stage2_mask210[j] : gen::stage2_mask[j];
            for (unsigned v = 0; v < V; ++v) {
                auto pair = [&](unsigned b) {
                    return r[v].sub(r[v].mul(G0[v].X, B[v][b].Z), r[v].mul(B[v][b].X, G0[v].Z));
                };
                for (uint32_t bits_m = m; bits_m;) {
                    acc[v] = r[v].mul(acc[v], pair(unsigned(__builtin_ctz(bits_m))));
                    bits_m &= bits_m - 1;
                    if (!bits_m) break;
                    acc2[v] = r[v].mul(acc2[v], pair(unsigned(__builtin_ctz(bits_m))));
                    bits_m &= bits_m - 1;
                }
                const xpoint<Ring> next = xadd(r[v], G1[v], S[v], G0[v]);
                G0[v] = G1[v], G1[v] = next;
            }
        }
        for (unsigned v = 0; v < V; ++v) acc[v] = r[v].mul(acc[v], acc2[v]);
    }

    for (unsigned v = 0; v < V; ++v) {
        if (!valid_mask[v]) continue;
        uint64_t ad[D * 8];
        Ring::store(r[v].canonical(acc[v]), ad);
        for (unsigned l = 0; l < 8; ++l) {
            const unsigned u = owner_u[v][l];
            if (!(valid_mask[v] >> l & 1) || found[u]) continue;
            u128 av = 0;
            for (unsigned j = 0; j < D; ++j) av |= u128(ad[8 * j + l]) << (52 * j);
            const u128 g = gcd_word(av, mod[v][l]);
            if (g != 1 && g < mod[v][l]) found[u] = g;
        }
    }
}

template <unsigned D, bool Lazy, unsigned V>
void dispatch_batch_ecm_v(const factor_plans &P, const unsigned *idxs, unsigned nu, batch_item *work,
                          u128 (&found)[16]) noexcept {
    u128 mod[V][8];
    uint32_t sigmas[V][8];
    uint8_t owner_u[V][8];
    unsigned b1_max = 0, b2_max = 0;
    const bool is_210_fixed = P.stage2 == ecm_stage2::affine210 || P.stage2 == ecm_stage2::pairs210;
    for (unsigned lane = 0; lane < 8 * V; ++lane) {
        const unsigned v = lane / 8, l = lane & 7;
        const unsigned u = lane % nu;
        const batch_item &w = work[idxs[u]];
        mod[v][l] = w.n;
        sigmas[v][l] = w.sigma + (lane / nu);
        owner_u[v][l] = uint8_t(u);
        unsigned b1 = 0, b2 = 0;
        const unsigned eff_round = w.round / 8;
        round_bounds(bit_length(w.n), eff_round, P, b1, b2, is_210_fixed);
        if (!is_210_fixed && P.stage2 == ecm_stage2::affine_auto && b2 >= P.stage2_d210_b2)
            round_bounds(bit_length(w.n), eff_round, P, b1, b2, true);
        if (b1 > b1_max) b1_max = b1;
        if (b2 > b2_max) b2_max = b2;
    }
    // Multi-n batch ECM always keeps projective Stage 1 (zero per-lane scalar invmod overhead).
    batch_ecm_pack<D, Lazy, V, false>(mod, sigmas, owner_u, nu, b1_max, b2_max, P.stage1, P.stage2,
                                      P.stage2_d210_b2, found);
}

void factor_words_block(const u128 *n, unsigned m, word_factor *out, unsigned *counts,
                        const factor_plans &P) noexcept {
    word_factor *owner_out[64];
    unsigned owner_k[64];
    uint8_t owner_tail[64];
    uint32_t owner_q0[64];
    u128 owner_cutoff[64];
    uint64_t touched = 0;
    batch_item work[704];
    unsigned nw = 0;

    auto emit = [&](unsigned owner, u128 p, unsigned e, proof how) {
        word_factor *f = owner_out[owner];
        unsigned &k = owner_k[owner];
        for (unsigned i = owner_tail[owner]; i < k; ++i)
            if (f[i].p == p) {
                f[i].e += e;
                return;
            }
        f[k++] = {p, e, how};
    };

    const unsigned td_lim = td_count < P.td_primes ? td_count : P.td_primes < 171 ? 171 : P.td_primes;
    for (unsigned i = 0; i < m; ++i) {
        word_factor *f = out + word_factor_max * i;
        u128 x = n[i];
        if (x == 0) {
            counts[i] = 0;
            continue;
        }
        if (x >= word_limit) {
            f[0] = {x, 1, proof::composite_unfactored};
            counts[i] = 1;
            continue;
        }
        unsigned k = 0;
        if (const unsigned z = ctz128(x)) f[k++] = {2, z, proof::proven}, x >>= z;
        auto add_small = [&](unsigned p, unsigned e) { f[k++] = {p, e, proof::proven}; };
        const bool whole = P.td_sqrt && x >> 32 == 0;
        const unsigned taken = whole ? td1_count : trial_count(x, td_lim);
        x = x >> 64 ? trial(x, 0, taken, add_small) : u128(trial(uint64_t(x), 0, taken, add_small));
        if (x <= 1) {
            counts[i] = k;
            continue;
        }
        if (whole) {
            f[k++] = {x, 1, proof::proven};
            counts[i] = k;
            continue;
        }
        const uint32_t q0 = td_next(taken);
        owner_out[i] = f, owner_k[i] = k, owner_tail[i] = uint8_t(k), owner_q0[i] = q0,
        owner_cutoff[i] = u128(q0) * q0;
        touched |= uint64_t(1) << i;
        work[nw++] = {x, 11, uint8_t(i), 1, 0, 0, 0};
    }
    if (nw == 0) return;

    auto compact_work = [&] {
        unsigned dst = 0;
        for (unsigned j = 0; j < nw; ++j)
            if (work[j].n != 0) work[dst++] = work[j];
        nw = dst;
    };

    while (nw > 0) {
        // 1. Cutoffs and batched primality + perfect powers on unchecked items
        unsigned chk_idx[704];
        u128 chk_n[704];
        unsigned nc = 0;
        for (unsigned j = 0; j < nw; ++j) {
            batch_item &w = work[j];
            if (w.state != 0) continue;
            if (w.n < owner_cutoff[w.owner]) {
                emit(w.owner, w.n, w.exp, proof::proven);
                w.n = 0;
            } else {
                chk_idx[nc] = j;
                chk_n[nc++] = w.n;
            }
        }
        if (nc > 0) {
            uint8_t is_p[704];
            proof p_how[704];
            is_prime_words(chk_n, nc, is_p, p_how);
            bool reduced_power = false;
            for (unsigned t = 0; t < nc; ++t) {
                batch_item &w = work[chk_idx[t]];
                if (is_p[t]) {
                    emit(w.owner, w.n, w.exp, p_how[t]);
                    w.n = 0;
                    continue;
                }
                u128 mr = 0;
                unsigned pk = 0;
                if (P.pp_filter ? perfect_power(w.n, owner_q0[w.owner], mr, pk)
                                : perfect_power_rooted(w.n, mr, pk)) {
                    w.n = mr;
                    w.exp = uint8_t(w.exp * pk);
                    w.round = 0;
                    w.sigma = 11;
                    w.tried_rho = 0;
                    w.state = 0;
                    reduced_power = true;
                } else {
                    w.state = 1;
                }
            }
            compact_work();
            if (reduced_power) continue;
        } else {
            compact_work();
        }
        if (nw == 0) break;

        // 2. Optional batched 8-lane SIMD Pollard's rho for D=1 composites <= batch_rho_bits
        if (P.batch_rho_bits > 0) {
            unsigned rho_idxs[704], nr = 0;
            for (unsigned j = 0; j < nw; ++j)
                if (!work[j].tried_rho && (work[j].n >> 50 == 0) && bit_length(work[j].n) <= P.batch_rho_bits)
                    rho_idxs[nr++] = j;
            if (nr > 0) {
                for (unsigned pos = 0; pos < nr;) {
                    const unsigned rem = nr - pos;
                    u128 mod[16], found[16] = {};
                    uint8_t owner_u[16];
                    if (rem >= 12) {
                        const unsigned nu = rem < 16 ? rem : 16;
                        for (unsigned l = 0; l < 16; ++l) {
                            const unsigned u = l % nu;
                            mod[l] = work[rho_idxs[pos + u]].n;
                            owner_u[l] = uint8_t(u);
                        }
                        batch_rho_d1<2>(mod, owner_u, nu, found);
                        for (unsigned u = 0; u < nu; ++u) {
                            batch_item &w = work[rho_idxs[pos + u]];
                            if (found[u] && found[u] < w.n) {
                                const u128 d = found[u], cof = w.n / d;
                                const uint8_t ow = w.owner, ex = w.exp;
                                w = {d, 11, ow, ex, 0, 0, 0};
                                work[nw++] = {cof, 11, ow, ex, 0, 0, 0};
                            } else {
                                w.tried_rho = 1;
                            }
                        }
                        pos += nu;
                    } else {
                        const unsigned nu = rem < 8 ? rem : 8;
                        u128 mod8[8];
                        uint8_t owner8[8];
                        for (unsigned l = 0; l < 8; ++l) {
                            const unsigned u = l % nu;
                            mod8[l] = work[rho_idxs[pos + u]].n;
                            owner8[l] = uint8_t(u);
                        }
                        batch_rho_d1<1>(mod8, owner8, nu, found);
                        for (unsigned u = 0; u < nu; ++u) {
                            batch_item &w = work[rho_idxs[pos + u]];
                            if (found[u] && found[u] < w.n) {
                                const u128 d = found[u], cof = w.n / d;
                                const uint8_t ow = w.owner, ex = w.exp;
                                w = {d, 11, ow, ex, 0, 0, 0};
                                work[nw++] = {cof, 11, ow, ex, 0, 0, 0};
                            } else {
                                w.tried_rho = 1;
                            }
                        }
                        pos += nu;
                    }
                }
                continue;
            }
        }

        // 3. Bucket remaining composites by ring class and size band; sweep all full packs in the chosen bucket before
        // returning to primality testing (larger batches for is_prime_words).
        unsigned bkt[7][704], bcnt[7] = {};
        auto bucket_of = [](u128 x) -> unsigned {
            if (x >> 50 == 0) return bit_length(x) <= 42 ? 0 : 1;
            if (x >> 52 == 0) return 2;
            if (x >> 102 == 0) {
                const unsigned b = bit_length(x);
                return b <= 68 ? 3 : b <= 86 ? 4 : 5;
            }
            return 6;
        };
        for (unsigned j = 0; j < nw; ++j) {
            const unsigned bi = bucket_of(work[j].n);
            bkt[bi][bcnt[bi]++] = j;
        }
        int chosen = -1;
        for (int bi = 0; bi < 7; ++bi)
            if (bcnt[bi] >= 8) {
                chosen = bi;
                break;
            }
        if (chosen < 0)
            for (int bi = 0; bi < 7; ++bi)
                if (bcnt[bi] > 0) {
                    chosen = bi;
                    break;
                }

        unsigned *list = bkt[chosen];
        const unsigned ktot = bcnt[chosen];
        auto item_b1 = [&](unsigned idx) {
            const batch_item &w = work[idx];
            unsigned b1 = 0, b2 = 0;
            round_bounds(bit_length(w.n), w.round / 8, P, b1, b2,
                         P.stage2 == ecm_stage2::affine210 || P.stage2 == ecm_stage2::pairs210);
            return b1;
        };
        for (unsigned i = 1; i < ktot; ++i) {
            const unsigned key = list[i], kb1 = item_b1(key);
            unsigned j = i;
            while (j > 0 && item_b1(list[j - 1]) > kb1) {
                list[j] = list[j - 1];
                --j;
            }
            list[j] = key;
        }

        auto apply_ecm_results = [&](const unsigned *slice, unsigned nu, unsigned vecs, const u128 (&found)[16]) {
            const unsigned total_lanes = 8 * vecs;
            for (unsigned u = 0; u < nu; ++u) {
                const unsigned tried = (total_lanes - 1 - u) / nu + 1;
                batch_item &w = work[slice[u]];
                if (found[u] && found[u] < w.n) {
                    const u128 d = found[u], cof = w.n / d;
                    const uint8_t ow = w.owner, ex = w.exp;
                    w = {d, 11, ow, ex, 0, 0, 0};
                    work[nw++] = {cof, 11, ow, ex, 0, 0, 0};
                } else {
                    w.sigma += tried;
                    w.round = uint16_t(w.round + tried);
                    const unsigned max_c = P.max_ecm_curves ? unsigned(P.max_ecm_curves) : ecm_max_rounds;
                    if (w.round >= max_c) {
                        emit(w.owner, w.n, w.exp, proof::composite_unfactored);
                        w.n = 0;
                    }
                }
            }
        };

        if (ktot >= 8) {
            unsigned pos = 0;
            while (pos + 8 <= ktot) {
                u128 found[16] = {};
                if (chosen <= 1 && ktot - pos >= 16) {
                    dispatch_batch_ecm_v<1, true, 2>(P, list + pos, 16, work, found);
                    apply_ecm_results(list + pos, 16, 2, found);
                    pos += 16;
                } else {
                    if (chosen <= 1) dispatch_batch_ecm_v<1, true, 1>(P, list + pos, 8, work, found);
                    else if (chosen == 2) dispatch_batch_ecm_v<1, false, 1>(P, list + pos, 8, work, found);
                    else if (chosen <= 5) dispatch_batch_ecm_v<2, true, 1>(P, list + pos, 8, work, found);
                    else dispatch_batch_ecm_v<2, false, 1>(P, list + pos, 8, work, found);
                    apply_ecm_results(list + pos, 8, 1, found);
                    pos += 8;
                }
            }
        } else {
            const unsigned b1_0 = item_b1(list[0]);
            unsigned nu = 1;
            while (nu < ktot && item_b1(list[nu]) <= 2 * b1_0) ++nu;
            u128 found[16] = {};
            if (chosen <= 1) dispatch_batch_ecm_v<1, true, 1>(P, list, nu, work, found);
            else if (chosen == 2) dispatch_batch_ecm_v<1, false, 1>(P, list, nu, work, found);
            else if (chosen <= 5) dispatch_batch_ecm_v<2, true, 1>(P, list, nu, work, found);
            else dispatch_batch_ecm_v<2, false, 1>(P, list, nu, work, found);
            apply_ecm_results(list, nu, 1, found);
        }
        compact_work();
    }

    while (touched) {
        const unsigned i = unsigned(__builtin_ctzll(touched));
        touched &= touched - 1;
        word_factor *f = owner_out[i];
        const unsigned tail = owner_tail[i], k = owner_k[i];
        for (unsigned a = tail + 1; a < k; ++a)
            for (unsigned b = a; b > tail && f[b - 1].p > f[b].p; --b) {
                const word_factor t = f[b];
                f[b] = f[b - 1], f[b - 1] = t;
            }
        counts[i] = k;
    }
}

}  // namespace

const factor_plans &factor_defaults() noexcept { return defaults_plans; }

bool word_perfect_power(u128 n, uint32_t q0, u128 &m, unsigned &k, bool filter) noexcept {
    return filter ? perfect_power(n, q0, m, k) : perfect_power_rooted(n, m, k);
}

unsigned factor_word(u128 n, word_factor *out) noexcept { return factor_word_with(n, out, defaults_plans); }

unsigned factor_word_with(u128 n, word_factor *out, const factor_plans &P) noexcept {
    if (n == 0) return 0;
    if (n >= word_limit) {
        out[0] = {n, 1, proof::composite_unfactored};
        return 1;
    }
    factors F{out};
    if (const unsigned z = ctz128(n)) F.f[F.k++] = {2, z, proof::proven}, n >>= z;
    // trial division's primes ascend and differ (and differ from 2): appended
    auto add_small = [&](unsigned p, unsigned e) { F.f[F.k++] = {p, e, proof::proven}; };
    const unsigned count = td_count < P.td_primes ? td_count : P.td_primes < 171 ? 171 : P.td_primes;
    // the primes actually taken (words of 6 and 7 chunks stop earlier, td_pmax; a word below 2^32 every prime to its
    // square root with td_sqrt); a part below the next one's square without a factor among them is prime
    const bool whole = P.td_sqrt && n >> 32 == 0;
    const unsigned taken = whole ? td1_count : trial_count(n, count);
    n = n >> 64 ? trial(n, 0, taken, add_small) : u128(trial(uint64_t(n), 0, taken, add_small));
    const uint32_t q0 = td_next(taken);
    const td_bound B{q0, whole ? u128(1) << 64 : u128(q0) * q0};
    if (n > 1 && whole) {   // to its square root: prime, above every prime trial division took
        F.f[F.k++] = {n, 1, proof::proven};
    } else if (n > 1) {
        // split's parts are above trial division's primes: only they need ordering (insertion sort; at most 22)
        const unsigned tail = F.k;
        split(n, 1, F, true, P, B);
        for (unsigned i = tail + 1; i < F.k; ++i)
            for (unsigned j = i; j > tail && F.f[j - 1].p > F.f[j].p; --j) {
                const word_factor t = F.f[j];
                F.f[j] = F.f[j - 1], F.f[j - 1] = t;
            }
    }
    return F.k;
}

void factor_words_with(const u128 *n, size_t count, word_factor *out, unsigned *counts,
                       const factor_plans &P) noexcept {
    if (count == 1) {
        counts[0] = factor_word_with(n[0], out, P);
        return;
    }
    for (size_t off = 0; off < count; off += 64) {
        const unsigned m = unsigned(count - off < 64 ? count - off : 64);
        factor_words_block(n + off, m, out + word_factor_max * off, counts + off, P);
    }
}

void factor_words(const u128 *n, size_t count, word_factor *out, unsigned *counts) noexcept {
    factor_words_with(n, count, out, counts, defaults_plans);
}

}  // namespace sbn4::nt
