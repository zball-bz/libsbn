// SPDX-License-Identifier: LGPL-3.0-or-later
// is_prime_word and is_prime_words (nt/factor.hpp; docs/design/factor.md 4.2) on the 8-lane rings (nt/lanes.hpp).
#include "nt/factor.hpp"
#include "nt/factor_tune.hpp"
#include "nt/prime_lanes.hpp"
#include <initializer_list>

namespace sbn4::nt {
namespace {

constexpr uint32_t first_primes[16] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53};
constexpr uint64_t odd_product = 16294579238595022365ull;   // 3 * 5 * ... * 53, below 2^64

// r = n mod 3 * 5 * ... * 53 has a factor in common with that product (constant divisors: multiplications)
bool odd_factor_to_53(uint64_t r) noexcept {
    return r % 3 == 0 || r % 5 == 0 || r % 7 == 0 || r % 11 == 0 || r % 13 == 0 || r % 17 == 0 || r % 19 == 0 ||
           r % 23 == 0 || r % 29 == 0 || r % 31 == 0 || r % 37 == 0 || r % 41 == 0 || r % 43 == 0 || r % 47 == 0 ||
           r % 53 == 0;
}

// the Lucas half of Baillie-PSW for odd n above every P tried: P = 3, 4, ... with ((P^2 - 4) / n) = -1 (Baillie's
// choice for the extra strong test); squares have no such P
bool lucas_param(u128 n, uint32_t &P_out) noexcept {
    const uint64_t q = isqrt(n);
    if (u128(q) * q == n) return false;
    uint32_t P = 3;
    for (;; ++P) {
        const int j = jacobi(uint64_t(P) * P - 4, n);
        if (j == -1) break;
        if (j == 0) return false;   // a factor in common with P^2 - 4 < n
    }
    P_out = P;
    return true;
}

template <class Ring>
bool lucas(const Ring &R, u128 n) noexcept {
    uint32_t P = 0;
    if (!lucas_param(n, P)) return false;
    u128 e = n + 1;
    const unsigned t = ctz128(e);
    e >>= t;
    const uint32_t p8[8] = {P, P, P, P, P, P, P, P};
    return lucas_same(R, small_multiple(R, p8, 32 - unsigned(__builtin_clz(P))), e, t) & 1;
}

// n >= 2^64 odd without a factor to 53: below psi_13 deterministic Miller-Rabin to the first 16 primes (two vectors,
// one chain's latency); at or above psi_13:
//   likely_prime = true: check lucas_param first (rejects squares and small factors), then run 8 bases {2..19} and
//     extra-strong Lucas interleaved in a single chain pass (sprp_lucas_same);
//   likely_prime = false: check 8 bases {2..19} in one vector first (rejects random composites in half the work), then
//     Lucas only on survivors.
template <unsigned D, bool Lazy>
bool big_prime(u128 n, proof *how, bool likely_prime) noexcept {
    lane_moduli<D> c;
    lane_setup_same<D, Lazy>(n, c);
    const ring8<D, Lazy> R(c, false);
    u128 d = n - 1;
    const unsigned s = ctz128(d);
    d >>= s;
    const uint32_t b0[8] = {2, 3, 5, 7, 11, 13, 17, 19};
    if (n < psi_13) {
        const uint32_t b1[8] = {23, 29, 31, 37, 41, 43, 47, 53};
        const typename ring8<D, Lazy>::value b[2] = {small_multiple(R, b0, 5), small_multiple(R, b1, 6)};
        return sprp_same(R, b, d, s) == 0xffff;
    }
    if (likely_prime) {
        uint32_t P = 0;
        if (!lucas_param(n, P)) return false;
        u128 e = n + 1;
        const unsigned t = ctz128(e);
        e >>= t;
        const uint32_t p8[8] = {P, P, P, P, P, P, P, P};
        const bool p = sprp_lucas_same(R, small_multiple(R, b0, 5),
                                       small_multiple(R, p8, 32 - unsigned(__builtin_clz(P))), d, s, e, t);
        if (p && how) *how = proof::probable;
        return p;
    }
    const typename ring8<D, Lazy>::value b[1] = {small_multiple(R, b0, 5)};
    if (sprp_same(R, b, d, s) != 0xff) return false;
    const bool p = lucas(R, n);
    if (p && how) *how = proof::probable;   // composites stay proven: the Lucas test never rejects a prime
    return p;
}

// the batch: lanes modulo different n, (n, base) pairs, one ring class each
enum : unsigned { d1_lazy, d1_strict, d2_lazy, d2_strict, ring_classes };
unsigned ring_class(u128 n) noexcept { return n >> 50 == 0 ? d1_lazy : n >> 52 == 0 ? d1_strict : n >> 102 == 0 ? d2_lazy : d2_strict; }

template <unsigned D, bool Lazy>
struct pair_batch {
    const u128 *n;
    uint8_t *dead;   // dead[i]: some base is a witness for n[i]
    uint8_t idx[32];
    uint32_t base[32];
    unsigned k = 0;

    void add(unsigned i, uint32_t b) noexcept {
        idx[k] = uint8_t(i), base[k] = b;
        if (++k == 32) flush();
    }
    void flush() noexcept {
        if (k > 16) run<4>();
        else if (k > 8) run<2>();
        else if (k) run<1>();
        k = 0;
    }
    template <unsigned V>
    void run() noexcept {
        using Ring = ring8<D, Lazy>;
        Ring r[V];
        typename Ring::value b[V];
        u128 d[V][8];
        uint8_t s[V][8];
        for (unsigned v = 0; v < V; ++v) {
            u128 mod[8];
            uint32_t bl[8], all = 0;
            for (unsigned l = 0; l < 8; ++l) {
                const unsigned j = 8 * v + l;
                if (j < k) {
                    mod[l] = n[idx[j]], bl[l] = base[j];
                    const unsigned z = ctz128(mod[l] - 1);
                    d[v][l] = (mod[l] - 1) >> z, s[v][l] = uint8_t(z);
                } else {
                    mod[l] = 1, bl[l] = 0, d[v][l] = 0, s[v][l] = 0;   // a dummy lane: every value 0, passes
                }
                all |= bl[l];
            }
            lane_moduli<D> c;
            lane_setup<D, Lazy>(mod, c);
            r[v] = Ring(c, false);
            b[v] = small_multiple(r[v], bl, all ? 32 - unsigned(__builtin_clz(all)) : 1);
        }
        const uint32_t pass = sprp_lanes(r, b, d, s);
        for (unsigned j = 0; j < k; ++j)
            if (!(pass >> j & 1)) dead[idx[j]] = 1;
    }
};

// the bases after 2 for a candidate n < 2^64 (nt::is_prime's sets, nt::sprp_rest)
template <class F>
void other_bases(u128 n, F f) noexcept {
    if (n < 1373653) return f(3);
    if (n < 25326001) return f(3), f(5);
    if (n < 4759123141ull) return f(7), f(61);
    if (n < 2152302898747ull) return f(3), f(5), f(7), f(11);
    if (n < 3474749660383ull) return f(3), f(5), f(7), f(11), f(13);
    constexpr uint32_t sinclair[6] = {325, 9375, 28178, 450775, 9780504, 1795265022};
    for (uint32_t b : sinclair) f(b);
}

void words_block(const u128 *n, unsigned m, uint8_t *prime, proof *how, words_rest rest) noexcept {
    uint8_t dead[64] = {}, cand[64];
    unsigned nc = 0;
    for (unsigned i = 0; i < m; ++i) {
        const u128 x = n[i];
        prime[i] = 0;
        if (how) how[i] = proof::proven;
        if (x >= word_limit) {
            if (how) how[i] = proof::composite_unfactored;
            continue;
        }
        if (x < 2 || !(x & 1)) {
            prime[i] = x == 2;
            continue;
        }
        const uint64_t r = x >> 64 ? uint64_t(x % odd_product) : uint64_t(x) % odd_product;
        if (x < 59 * 59) {   // every factor of a composite is below 59: decided
            bool p = true;
            for (unsigned j = 1; j < 16 && p; ++j) p = !(x % first_primes[j] == 0 && x != first_primes[j]);
            prime[i] = p;
            continue;
        }
        if (odd_factor_to_53(r)) continue;
        cand[nc++] = uint8_t(i);
    }
    pair_batch<1, true> b0{n, dead, {}, {}};
    pair_batch<1, false> b1{n, dead, {}, {}};
    pair_batch<2, true> b2{n, dead, {}, {}};
    pair_batch<2, false> b3{n, dead, {}, {}};
    auto add = [&](unsigned i, uint32_t base) {
        switch (ring_class(n[i])) {
        case d1_lazy: b0.add(i, base); break;
        case d1_strict: b1.add(i, base); break;
        case d2_lazy: b2.add(i, base); break;
        default: b3.add(i, base); break;
        }
    };
    auto flush = [&] { b0.flush(), b1.flush(), b2.flush(), b3.flush(); };
    for (unsigned c = 0; c < nc; ++c) add(cand[c], 2);   // base 2 first: most composites stop here
    flush();
    // below 2^64 the rest of the bases as pairs or one scalar call (rest; automatic: pairs in one-digit lanes)
    auto paired = [&](u128 x) {
        return !(x >> 64) && (rest == words_rest::pairs || (rest == words_rest::automatic && !(x >> 52)));
    };
    for (unsigned c = 0; c < nc; ++c)
        if (!dead[cand[c]] && paired(n[cand[c]])) other_bases(n[cand[c]], [&](uint32_t base) { add(cand[c], base); });
    flush();
    for (unsigned c = 0; c < nc; ++c) {
        const unsigned i = cand[c];
        if (dead[i]) continue;
        const u128 x = n[i];
        if (x >> 64) {   // one at a time: already passed base 2, so likely prime (interleaved MR + Lucas above psi_13)
            proof h = proof::proven;
            prime[i] = x >> 102 ? big_prime<2, false>(x, &h, true) : big_prime<2, true>(x, &h, true);
            if (how) how[i] = h;
        } else if (!paired(x)) {
            const mont64 M{uint64_t(x)};
            uint64_t d = uint64_t(x) - 1;
            const unsigned s = unsigned(__builtin_ctzll(d));
            prime[i] = sprp_rest(M, d >> s, s);
        } else {
            prime[i] = 1;
        }
    }
}

// n odd below 2^64 without a factor to 53 and above 59^2: Miller-Rabin to a deterministic set of at most 8 bases,
// all in the lanes of one vector modulo n (one pass over the exponent's bits: one chain's latency); the bases in
// Montgomery form b R mod n from mont64 (b 2^64, times R mod n), the spare lanes base 2 again
template <unsigned D, bool Lazy>
bool word_prime_lanes(const mont64 &M, const uint64_t (&base)[8]) noexcept {
    using Ring = ring8<D, Lazy>;
    const uint64_t n = M.n;
    lane_moduli<D> c;
    lane_setup_same<D, Lazy>(n, c, M.inv);
    const Ring R(c, false);
    uint64_t one = 0;   // R mod n
    for (unsigned j = 0; j < D; ++j) one |= c.one[j][0] << (52 * j);
    uint64_t dig[D * 8];
    for (unsigned l = 0; l < 8; ++l) {
        const uint64_t v = M.mul(M.to(base[l]), one);
        for (unsigned j = 0; j < D; ++j) dig[8 * j + l] = (v >> (52 * j)) & digit_mask;
    }
    const typename Ring::value b[1] = {Ring::load(dig)};
    uint64_t d = n - 1;
    const unsigned s = unsigned(__builtin_ctzll(d));
    d >>= s;
    return sprp_same(R, b, d, s) == 0xff;
}

bool word_prime_one_pass(const mont64 &M) noexcept {
    const uint64_t n = M.n;
    uint64_t b[8] = {2, 2, 2, 2, 2, 2, 2, 2};
    auto set = [&](std::initializer_list<uint64_t> v) {
        unsigned i = 0;
        for (uint64_t x : v) b[i++] = x;
    };
    if (n < 2047) set({2});
    else if (n < 1373653) set({2, 3});
    else if (n < 25326001) set({2, 3, 5});
    else if (n < 4759123141ull) set({2, 7, 61});
    else if (n < 2152302898747ull) set({2, 3, 5, 7, 11});
    else if (n < 3474749660383ull) set({2, 3, 5, 7, 11, 13});
    else set({2, 325, 9375, 28178, 450775, 9780504, 1795265022});
    if (n >> 50 == 0) return word_prime_lanes<1, true>(M, b);
    if (n >> 52 == 0) return word_prime_lanes<1, false>(M, b);
    return word_prime_lanes<2, true>(M, b);
}

}  // namespace

bool is_prime_word_path(u128 n, proof *how, bool likely_prime, word_mr path) noexcept {
    if (how) *how = proof::proven;
    if (n >> 64 == 0 && path != word_mr::scalar) {
        const uint64_t x = uint64_t(n);
        if (x < 2 || !(x & 1)) return x == 2;
        if (x < 59 * 59) {
            for (unsigned j = 1; j < 16; ++j)
                if (x % first_primes[j] == 0) return x == first_primes[j];
            return true;
        }
        if (odd_factor_to_53(x % odd_product)) return false;
        return word_prime_one_pass(mont64(x));
    }
    if (n >> 64 == 0) return is_prime(uint64_t(n), likely_prime);
    return is_prime_word(n, how, likely_prime);
}

bool is_prime_word_mont(const mont64 &M, bool likely_prime) noexcept {
    const uint64_t n = M.n;
    if (likely_prime && n >> 52 == 0 && n >> 35) return word_prime_one_pass(M);
    return is_prime_mont(M, likely_prime);
}

bool is_prime_word(u128 n, proof *how, bool likely_prime) noexcept {
    if (how) *how = proof::proven;
    // from 2^35 to 2^52 a likely prime takes the lanes' one pass (mr_lanes.txt: 0.67-0.83 of nt::is_prime's likely
    // order at 40-52 bits, 1.03-1.06 at 24-32; composites stop sooner in nt::is_prime's base-2-first order, 1.46-1.8x
    // faster); from 2^52 the two-digit lanes lose (1.46x): nt::is_prime
    if (likely_prime && n >> 52 == 0 && n >> 35) return is_prime_word_path(n, how, true, word_mr::lanes);
    if (n >> 64 == 0) return is_prime(uint64_t(n), likely_prime);
    if (n >= word_limit) {
        if (how) *how = proof::composite_unfactored;
        return false;
    }
    if (!(n & 1) || odd_factor_to_53(uint64_t(n % odd_product))) return false;
    return n >> 102 ? big_prime<2, false>(n, how, likely_prime) : big_prime<2, true>(n, how, likely_prime);
}

void is_prime_words(const u128 *n, size_t count, uint8_t *prime, proof *how, words_rest rest) noexcept {
    for (size_t i = 0; i < count; i += 64) {
        const unsigned m = unsigned(count - i < 64 ? count - i : 64);
        words_block(n + i, m, prime + i, how ? how + i : nullptr, rest);
    }
}

}  // namespace sbn4::nt
