// SPDX-License-Identifier: LGPL-3.0-or-later
// factor_word and factor_words (nt/factor.hpp; docs/design/factor.md 4): trial division to 16381, Miller-Rabin /
// Baillie-PSW (is_prime_word), perfect powers, Pollard-Brent rho for small parts, ECM on the 8-lane rings for the
// rest (stage 1 by PRAC chains, stage 2 baby step giant step), the parts split again until every one is prime; the
// plans and switches in nt/factor_tune.hpp.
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

// ---- trial division: tables at compile time for the odd primes below td_max, a plan takes the first td_primes ----

constexpr unsigned td_max = 16384;
constexpr unsigned td_count = [] {
    unsigned c = 0;
    for (unsigned p = 3; p < td_max; p += 2) {
        bool q = true;
        for (unsigned d = 3; d * d <= p; d += 2) q = q && p % d;
        c += q;
    }
    return c;
}();
constexpr unsigned td_g16 = (td_count + 15) / 16, td_lanes = 16 * td_g16;
constexpr unsigned td_chunks = 7;   // 16-bit chunks of x < 2^112
// K chunks (K >= 2): d_0 + sum_{j >= 1} d_j w_j < 2^16 (1 + (K - 1) p) stays below 2^32 for p <= (2^16 - 1) / (K - 1)
// (nt/avx512/trial.hpp); a word below 2^32 enters as itself, any p
constexpr unsigned td_pmax(unsigned K) { return K <= 1 ? ~0u : 0xffffu / (K - 1); }
constexpr bool td_is_prime(unsigned p) {
    for (unsigned d = 3; d * d <= p; d += 2)
        if (p % d == 0) return false;
    return p > 2;
}
// the odd primes ascending and the prime after the last (cutoffs: every factor left after the first k primes is at
// least td_p[k])
constexpr auto td_p = [] {
    std::array<uint16_t, td_count + 1> t{};
    unsigned c = 0;
    for (unsigned p = 3; c <= td_count; p += 2)
        if (td_is_prime(p)) t[c++] = uint16_t(p);
    return t;
}();
// per lane (16 primes a group): p^-1 mod 2^32, floor((2^32 - 1) / p), 2^(16 j) mod p for chunks j = 1 .. 6; lanes
// past the last prime hold inv = 1, lim = 0, w = 0 (s inv <= 0 never holds for s >= 1) (nt/avx512/trial.hpp)
struct td_tables {
    alignas(64) uint32_t inv[td_lanes];
    alignas(64) uint32_t lim[td_lanes];
    alignas(64) uint16_t w[td_chunks - 1][td_lanes];
};
constexpr td_tables td = [] {
    td_tables t{};
    for (unsigned i = 0; i < td_lanes; ++i) {
        if (i >= td_count) {
            t.inv[i] = 1, t.lim[i] = 0;
            continue;
        }
        const uint32_t p = td_p[i];
        uint32_t x = p;   // Newton: x <- x (2 - p x), 3 bits to 48
        for (int k = 0; k < 4; ++k) x *= 2 - p * x;
        t.inv[i] = x, t.lim[i] = ~uint32_t(0) / p;
        uint32_t w = 1;
        for (unsigned j = 1; j < td_chunks; ++j) w = uint32_t(uint64_t(w) * 65536 % p), t.w[j - 1][i] = uint16_t(w);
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

// the groups [g, g1) whose smallest prime p0 has p0^2 <= x (binary search: the first one past them)
template <class X>
unsigned trial_stop(X x, unsigned g, unsigned g1) noexcept {
    while (g < g1) {
        const unsigned mid = (g + g1) / 2;
        if (X(uint64_t(td_p[16 * mid]) * td_p[16 * mid]) > x) g1 = mid;
        else g = mid + 1;
    }
    return g1;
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
    if constexpr (K >= 2)   // the primes this chunk count can take (trial_count: the caller's cutoff follows it)
        if (count > td_cap<K>) count = td_cap<K>;
    unsigned g = start / 16, g1 = trial_stop(x, g, (count + 15) / 16);
    while (g < g1) {
        uint32_t m = 0;
        const unsigned hit = trial_scan<K>(d, g, g1, m);
        if (hit >= g1) break;
        if (16 * hit < start) m &= ~uint32_t(0) << (start - 16 * hit);             // done before start
        if (16 * (hit + 1) > count) m &= (uint32_t(1) << (count - 16 * hit)) - 1;   // past the plan's last prime
        while (m) {   // divide out exactly: p^-1 mod 2^64 by one Newton step from the table's 2^32 inverse
            const unsigned i = 16 * hit + unsigned(__builtin_ctz(m));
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
    // B1 by the parts' bit length (tune_b1.txt, tune_big.txt: the means are flat within ~5 % around these; 25 B2 beat
    // 50 B2 at every size, one vector beat two to 96 bits and tied above, PRAC beat the ladder by 10-14 % from 64 bits)
    constexpr uint8_t bits[] = {32, 36, 44, 52, 56, 64, 72, 76, 80, 88, 96, 100, 104};
    constexpr uint16_t b1[] = {25, 35, 33, 60, 90, 128, 250, 347, 495, 820, 1000, 2000, 2200};
    p.rho_bits = 26, p.vectors = 1, p.stage1 = ecm_stage1::prac, p.classes = sizeof bits;   // tune_rho2.txt
    p.rho_lanes_bits = 0;   // rho on lanes: 0.51-0.77 of scalar rho, but ECM ahead at every size from 30 bits (tune_rho3.txt)
    // the ramp from 76 bits (tune_ramp2.txt, start 40 step 12 against none: random n 0.45-0.63 of the time, balanced
    // semiprimes 0.97-1.14; below 76 bits semiprimes lost 29-34 % for random n's 33-39 %)
    p.ramp_min = 76, p.ramp_start = 40, p.ramp_step = 12;
    // one small first round for parts to 52 bits only (one-digit rings; tune_first2.txt: both inputs gained at 48
    // bits), none from 53 to 75 bits (owner 2026-11-03, "不需要": it took random n to 0.75-0.86 at 56-72 bits for
    // semiprimes' 1.11-1.17)
    p.ramp_step_small = 64, p.ramp_small_max = 52;
    // the first test after trial division in the likely order (tune_likely2.txt: random n 0.90 at 32-48 bits, 0.96
    // at 56; balanced semiprimes 1.02-1.05 there): the cofactor of a random n is mostly prime by now
    p.first_likely = true;
    // trial division to 16381 (trial_bounds2.txt, against the primes to 1021: random n 0.39 at 32 bits, 0.56 at 40,
    // 0.67 at 48, 0.83 at 64, 0.89 at 72, 0.96-0.99 above; balanced semiprimes 1.03-1.04 at 32-40 bits, 1.00 above)
    p.td_primes = 1899;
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
    SBN4_NT_ECM_PROBE(begin);
    lane_moduli<D> c;
    lane_setup_same<D, Lazy>(n, c);
    const Ring r(c, false);
    const unsigned bits = bit_length(n);
    const ecm_stage1 stage1 = P.stage1;
    SBN4_NT_ECM_PROBE(setup);
    for (unsigned round = 0; round < ecm_max_rounds / V; ++round) {
        const unsigned step = bits >= P.ramp_min ? P.ramp_step : bits <= P.ramp_small_max ? P.ramp_step_small : 0;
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
        SBN4_NT_ECM_PROBE(stage2);
        for (unsigned v = 0; v < V; ++v)
            if (const u128 g = lane_factor(r, acc[v], n)) return SBN4_NT_ECM_PROBE(found2), g;
        SBN4_NT_ECM_PROBE(check2);
    }
    SBN4_NT_ECM_PROBE(fail);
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
u128 find_factor(u128 n, const factor_plans &P) noexcept {
    const unsigned b = bit_length(n);
    if (b <= P.rho_bits)
        if (const uint64_t g = rho(uint64_t(n))) return g;
    if (b <= P.rho_lanes_bits && b <= 50)
        if (const u128 g = rho_lanes<ring8<1, true>>(n)) return g;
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

// n > 1 odd without a factor in the plan's trial division (below cutoff then prime), to the power e
void split(u128 n, unsigned e, factors &out, bool first, const factor_plans &P, u128 cutoff) noexcept {
    proof how;
    if (n < cutoff || is_prime_word(n, &how, !first || P.first_likely)) {
        out.add(n, e, n < cutoff ? proof::proven : how);
        return;
    }
    u128 m;
    unsigned k;
    if (perfect_power(n, m, k)) return split(m, e * k, out, false, P, cutoff);
    const u128 d = find_factor(n, P);
    if (!d) {
        out.add(n, e, proof::composite_unfactored);
        return;
    }
    split(d, e, out, false, P, cutoff);
    split(n / d, e, out, false, P, cutoff);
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
    const unsigned count = td_count < P.td_primes ? td_count : P.td_primes < 171 ? 171 : P.td_primes;
    // the primes actually taken (words of 6 and 7 chunks stop earlier, td_pmax); a part below the next one's square
    // without a factor among them is prime
    const unsigned taken = trial_count(n, count);
    n = n >> 64 ? trial(n, 0, taken, add_small) : u128(trial(uint64_t(n), 0, taken, add_small));
    const u128 cutoff = u128(td_p[taken]) * td_p[taken];
    if (n > 1) split(n, 1, F, true, P, cutoff);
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
