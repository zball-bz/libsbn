// SPDX-License-Identifier: LGPL-3.0-or-later
// nt::factor_word: mean ns per call on balanced semiprimes (two primes of half the size; the hardest inputs) and on
// random n, by bit length; each point a fixed set of inputs (seeded), the best of 3 passes over it.
// Build against build/native/libsbn4.a; run on one pinned CPU.
#include "nt/factor.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace sbn4::nt;
using u128 = unsigned __int128;
static uint64_t st = 2026;
static uint64_t rnd() { st += 0x9e3779b97f4a7c15ull; uint64_t z = st; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
static u128 bits(unsigned b) { const u128 x = (u128(rnd()) << 64) | rnd(); return (x & ((u128(1) << (b - 1)) - 1)) | (u128(1) << (b - 1)); }
static u128 prime(unsigned b) { for (;;) { const u128 x = bits(b) | 1; if (is_prime_word(x)) return x; } }
static volatile unsigned sink;
int main(int argc, char **argv) {
    const unsigned lo = argc > 1 ? unsigned(atoi(argv[1])) : 16, hi = argc > 2 ? unsigned(atoi(argv[2])) : 104,
                   step = argc > 3 ? unsigned(atoi(argv[3])) : 8;
    std::printf("bits  semiprime_us  random_us  (inputs)\n");
    for (unsigned b = lo; b <= hi; b += step) {
        const unsigned count = b <= 48 ? 2000 : b <= 72 ? 200 : b <= 88 ? 40 : 16;
        std::vector<u128> semi(count), rand(count * 4);
        for (auto &x : semi) x = prime(b / 2) * prime(b - b / 2);
        for (auto &x : rand) x = bits(b);
        double best_s = 1e30, best_r = 1e30;
        for (int pass = 0; pass < 3; ++pass) {
            word_factor f[word_factor_max];
            auto t = std::chrono::steady_clock::now();
            unsigned c = 0;
            for (u128 x : semi) c += factor_word(x, f);
            const double s = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / semi.size();
            t = std::chrono::steady_clock::now();
            for (u128 x : rand) c += factor_word(x, f);
            const double r = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / rand.size();
            sink = c;
            if (s < best_s) best_s = s;
            if (r < best_r) best_r = r;
        }
        std::printf("%4u  %12.2f  %9.2f  (%u, %u)\n", b, best_s, best_r, count, count * 4);
    }
}
