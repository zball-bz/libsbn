// SPDX-License-Identifier: LGPL-3.0-or-later
// Trial division inside factor_word: mean ns per call on primes of b bits (every group scanned, then one primality
// test: factor_word - is_prime_word is the trial division and the bookkeeping), on random n and on balanced
// semiprimes; with an argument "bounds" also the plan's bound swept (td_primes 171 .. 1899). A fixed seeded set per
// size, the best of 5 passes. Build against a libsbn4.a; one pinned CPU.
#include "nt/factor_tune.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
using namespace sbn4::nt;
using u128 = unsigned __int128;
static uint64_t st = 31337;
static uint64_t rnd() { st += 0x9e3779b97f4a7c15ull; uint64_t z = st; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
static u128 bits(unsigned b) { const u128 x = (u128(rnd()) << 64) | rnd(); return (x & ((u128(1) << (b - 1)) - 1)) | (u128(1) << (b - 1)); }
static u128 prime(unsigned b) { for (;;) { const u128 x = bits(b) | 1; if (is_prime_word(x)) return x; } }
template <class F> static double ns(size_t n, F f) {
    double best = 1e30;
    for (int r = 0; r < 5; ++r) {
        auto t = std::chrono::steady_clock::now();
        f();
        const double v = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t).count() / n;
        if (v < best) best = v;
    }
    return best;
}
static volatile unsigned sink;
int main(int argc, char **argv) {
    const bool bounds = argc > 1 && !strcmp(argv[1], "bounds");
    std::printf("bits  td_primes  prime:factor_word  prime:is_prime_word  difference  random  semiprime\n");
    for (unsigned b : {24u, 32u, 40u, 48u, 56u, 64u, 72u, 88u, 104u}) {
        std::vector<u128> pv(2000), rv(b <= 64 ? 20000 : 4000), sv(b <= 48 ? 2000 : b <= 72 ? 300 : 40);
        for (auto &x : pv) x = prime(b);
        for (auto &x : rv) x = bits(b);
        for (auto &x : sv) x = prime(b / 2) * prime(b - b / 2);
        const double ip = ns(pv.size(), [&] { unsigned c = 0; for (u128 x : pv) c += is_prime_word(x); sink = c; });
        for (unsigned tdp : {171u, 563u, 1028u, 1400u, 1899u}) {
            if (!bounds && tdp != 171) continue;
            factor_plans p = factor_defaults();
#ifndef OLD_TREE
            p.td_primes = uint16_t(tdp);
#endif
            word_factor f[word_factor_max];
            auto run = [&](const std::vector<u128> &v) {
                return ns(v.size(), [&] { unsigned c = 0; for (u128 x : v) c += factor_word_with(x, f, p); sink = c; });
            };
            const double fp = run(pv), r = run(rv), s = run(sv);
            std::printf("%4u  %9u  %17.1f  %19.1f  %10.1f  %6.1f  %9.1f\n", b, tdp, fp, ip, fp - ip, r, s);
            std::fflush(stdout);
        }
    }
}
