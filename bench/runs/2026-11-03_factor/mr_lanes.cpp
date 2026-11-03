// SPDX-License-Identifier: LGPL-3.0-or-later
// Primality below 2^64: nt::is_prime in its two orders (base 2 first; every base interleaved) against the base set
// in the 8 lanes of one vector in one pass (is_prime_word_path, word_mr::lanes); ns per call on primes and on
// composites without a factor to 53, the best of 7 passes. Build against build/native/libsbn4.a; one pinned CPU.
#include "nt/factor_tune.hpp"
#include <chrono>
#include <cstdio>
#include <vector>
using namespace sbn4::nt;
static uint64_t st = 555;
static uint64_t rnd() { st += 0x9e3779b97f4a7c15ull; uint64_t z = st; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
template <class F> static double ns(size_t n, F f) {
    double best = 1e30;
    for (int r = 0; r < 7; ++r) {
        auto t = std::chrono::steady_clock::now();
        f();
        const double v = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t).count() / n;
        if (v < best) best = v;
    }
    return best;
}
static volatile unsigned sink;
int main() {
    std::printf("bits  input       scalar  scalar_likely  lanes   lanes/scalar  lanes/likely\n");
    for (unsigned b : {24u, 32u, 40u, 48u, 50u, 52u, 56u, 60u, 64u}) {
        for (int kind = 0; kind < 2; ++kind) {
            std::vector<uint64_t> v;
            while (v.size() < 4000) {
                const uint64_t x = (rnd() >> (64 - b)) | (uint64_t(1) << (b - 1)) | 1;
                bool td = true;
                for (uint64_t p = 3; p <= 53; p += 2) td = td && x % p;
                if (!td) continue;
                if (is_prime(x) == (kind == 0)) v.push_back(x);
            }
            auto run = [&](bool likely, word_mr path) {
                return ns(v.size(), [&] { unsigned c = 0; for (uint64_t x : v) c += is_prime_word_path(x, nullptr, likely, path); sink = c; });
            };
            const double a = run(false, word_mr::scalar), l = run(true, word_mr::scalar), z = run(false, word_mr::lanes);
            std::printf("%4u  %-10s %7.1f  %13.1f  %6.1f  %12.2f  %12.2f\n", b, kind ? "composite" : "prime", a, l, z, z / a, z / l);
            std::fflush(stdout);
        }
    }
}
