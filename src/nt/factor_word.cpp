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
    p.stage2 = ecm_stage2::pairs;   // round 7
    p.rho_lanes_bits = 0;   // rho on lanes: 0.51-0.77 of scalar rho, but ECM ahead at every size from 30 bits (tune_rho3.txt)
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

// gcd(u, v), binary: the next shift is counted from the difference while the minimum is taken, no branch in the loop
// but its end (the swap of the textbook loop mispredicts half the time)
uint64_t gcd64(uint64_t u, uint64_t v) noexcept {
    if (!u) return v;
    if (!v) return u;
    const unsigned shift = unsigned(__builtin_ctzll(u | v));
    u >>= __builtin_ctzll(u);
    unsigned vz = unsigned(__builtin_ctzll(v));
    for (;;) {
        v >>= vz;
        const uint64_t d = v - u;
        if (!d) break;
        vz = unsigned(__builtin_ctzll(d));   // that of u - v too
        const uint64_t lo = v < u ? v : u;
        v = v < u ? u - v : d;
        u = lo;
    }
    return u << shift;
}
// gcd(a, n) for odd n: 128-bit steps until both fit a word
u128 gcd_word(u128 a, u128 n) noexcept {
    if (n >> 64 == 0) return gcd64(uint64_t(a), uint64_t(n));
    if (!a) return n;
    a >>= ctz128(a);
    while (a >> 64 || n >> 64) {   // both odd
        if (a > n) {
            const u128 t = a;
            a = n, n = t;
        }
        n -= a;
        if (!n) return a;
        n >>= ctz128(n);
    }
    return gcd64(uint64_t(a), uint64_t(n));
}

uint64_t rho(const mont64 &M) noexcept {
    const uint64_t n = M.n;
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

// M: n's 64-bit Montgomery constants when n < 2^64 (the part's, built once: n^-1 and R^2 mod n come from them)
template <unsigned D, bool Lazy, unsigned V>
u128 ecm(u128 n, const factor_plans &P, uint32_t &sigma, const mont64 *M) noexcept {
    using Ring = ring8<D, Lazy>;
    using value = typename Ring::value;
    SBN4_NT_ECM_PROBE(begin);
    lane_moduli<D> c;
    lane_setup_same<D, Lazy>(n, c, M ? M->inv : 0);
    // R^2 mod n once a call (each curve's sigma by one product, suyama): from M, else by the ring's squarings
    Ring r(c, !M);
    if (M) {
        const uint64_t r2 = r_squared_mont<D>(*M);
        uint64_t dig[D * 8];
        for (unsigned l = 0; l < 8; ++l)
            for (unsigned j = 0; j < D; ++j) dig[8 * j + l] = (r2 >> (52 * j)) & digit_mask;
        r.r2 = Ring::load(dig);
    }
    const unsigned bits = bit_length(n);
    const ecm_stage1 stage1 = P.stage1;
    SBN4_NT_ECM_PROBE(setup);
    for (unsigned round = 0; round < ecm_max_rounds / V; ++round) {
        const bool big = bits >= P.ramp_min, small = !big && bits <= P.ramp_small_max;
        const unsigned step = big ? P.ramp_step : small ? P.ramp_step_small : 0;
        const unsigned rb = step ? (big ? P.ramp_start : P.ramp_start_small) + step * round : bits;
        const unsigned eb = rb < bits ? rb : bits, b1 = P.b1[eb < ecm_bits_max ? eb : ecm_bits_max],
                       b2 = P.b2_ratio * b1;
        const unsigned B1 = b1 < gen::prac_max ? b1 : gen::prac_max,
                       B2 = b2 < 60 * gen::stage2_j_max ? b2 : 60 * gen::stage2_j_max;
        const unsigned j_lo = B1 + 1 > 29 + 60 ? (B1 + 1 - 29 + 59) / 60 : 1, j_hi = (B2 + 29) / 60;
        xpoint<Ring> Q[V];
        value A24[V], C24[V];
        for (unsigned v = 0; v < V; ++v) {
            uint32_t s[8];
            for (unsigned l = 0; l < 8; ++l) s[l] = sigma++;
            suyama(r, s, Q[v], A24[v], C24[v]);
        }
        SBN4_NT_ECM_PROBE(curves);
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
        SBN4_NT_ECM_PROBE(stage1);
        // a check here too (measured: without it random n took 2-4x as long, their small factors fall out of stage 1)
        for (unsigned v = 0; v < V; ++v)
            if (const u128 g = lane_factor(r, Q[v].Z, n)) return SBN4_NT_ECM_PROBE(found1), g;
        SBN4_NT_ECM_PROBE(check1);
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
        SBN4_NT_ECM_PROBE(prep2);
        if (P.stage2 == ecm_stage2::pairs) {
            // the babies by the set bits of the giant's mask (no branch per baby), two at a time into two running
            // products (half the chain of multiplications); X_G Z_b - X_b Z_G as before (the identity (X_G - X_b)
            // (Z_G + Z_b) - X_G Z_G + X_b Z_b saves a product for three more additions: slower on both rings, round 7)
            value acc2[V];
            for (unsigned v = 0; v < V; ++v) acc2[v] = r.one;
            for (unsigned j = j_lo; j <= j_hi; ++j) {
                const uint32_t m = gen::stage2_mask[j];
                for (unsigned v = 0; v < V; ++v) {
                    auto pair = [&](unsigned b) {
                        return r.sub(r.mul(G0[v].X, B[v][b].Z), r.mul(B[v][b].X, G0[v].Z));
                    };
                    for (uint32_t bits = m; bits;) {
                        acc[v] = r.mul(acc[v], pair(unsigned(__builtin_ctz(bits))));
                        bits &= bits - 1;
                        if (!bits) break;
                        acc2[v] = r.mul(acc2[v], pair(unsigned(__builtin_ctz(bits))));
                        bits &= bits - 1;
                    }
                    const xpoint<Ring> next = xadd(r, G1[v], S[v], G0[v]);   // [60 (j + 2)]Q: G1 + S, difference G0
                    G0[v] = G1[v], G1[v] = next;
                }
            }
            for (unsigned v = 0; v < V; ++v) acc[v] = r.mul(acc[v], acc2[v]);
        } else {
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
        }
        SBN4_NT_ECM_PROBE(stage2);
        for (unsigned v = 0; v < V; ++v)
            if (const u128 g = lane_factor(r, acc[v], n)) return SBN4_NT_ECM_PROBE(found2), g;
        SBN4_NT_ECM_PROBE(check2);
    }
    SBN4_NT_ECM_PROBE(fail);
    return 0;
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

void factor_words(const u128 *n, size_t count, word_factor *out, unsigned *counts) noexcept {
    for (size_t i = 0; i < count; ++i) counts[i] = factor_word(n[i], out + word_factor_max * i);
}

}  // namespace sbn4::nt
