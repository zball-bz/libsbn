// SPDX-License-Identifier: LGPL-3.0-or-later
// The half-bit probe's input sets (../2026-11-03_factor_halfbit/halfbit.cpp: random n in [2^s, 2^(s + 1/2)), balanced
// semiprimes with p, q in [2^(s/2), 2^(s/2 + 1/4)), the same seeds) and one timed pass of factor_word_with over a set
// (every answer's product checked), for the round 7 probes ab.cpp and tune_b1.cpp.
#pragma once
#include "nt/factor.hpp"
#include "nt/factor_tune.hpp"
#include <chrono>
#include <cmath>
#include <vector>

namespace round7 {

using namespace sbn4::nt;
using u128 = unsigned __int128;

struct rng {
    uint64_t s;
    uint64_t next() {
        s += 0x9e3779b97f4a7c15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    u128 next128() { return (u128(next()) << 64) | next(); }
};
inline u128 pow2_ceil(long double e) {
    const long double v = exp2l(e);
    u128 r = u128(v);
    if ((long double)r < v) ++r;
    return r;
}
inline u128 uniform(rng &g, u128 lo, u128 hi) { return lo + g.next128() % (hi - lo); }
inline u128 prime_in(rng &g, u128 lo, u128 hi) {
    for (;;) {
        const u128 x = uniform(g, lo, hi) | 1;
        if (x < hi && is_prime_word(x)) return x;
    }
}
// the half-bit probe's sets (halfbit.cpp inputs), the first count / divisor of them
inline std::vector<u128> inputs(double s, bool semi, unsigned divisor) {
    rng g{0x6a09e667f3bcc909ull ^ (uint64_t(2 * s) << 20) ^ (semi ? 0x5e : 0x7a)};
    for (int i = 0; i < 4; ++i) g.next();
    const size_t count = !semi ? (s < 64 ? 16384 : 8192) : s < 64 ? 4096 : s < 80 ? 2048 : 1024;
    std::vector<u128> v(count / divisor);
    const u128 lo = pow2_ceil(s), hi = pow2_ceil(s + 0.5L);
    const u128 plo = pow2_ceil(s / 2), phi = pow2_ceil(s / 2 + 0.25L);
    for (auto &x : v) {
        if (semi) {
            const u128 p = prime_in(g, plo, phi), q = prime_in(g, plo, phi);
            x = p * q;
        } else {
            x = uniform(g, lo, hi);
        }
    }
    return v;
}
inline unsigned bad = 0;
inline double pass(const std::vector<u128> &v, const factor_plans &P) {
    const auto t = std::chrono::steady_clock::now();
    word_factor f[word_factor_max];
    for (u128 x : v) {
        const unsigned k = factor_word_with(x, f, P);
        u128 q = 1;
        for (unsigned i = 0; i < k; ++i)
            for (uint32_t e = 0; e < f[i].e; ++e) q *= f[i].p;
        bad += q != x;
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace round7
