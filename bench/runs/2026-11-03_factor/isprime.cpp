// SPDX-License-Identifier: LGPL-3.0-or-later
// nt::is_prime: the old one (u128 remainders, all twelve prime bases one after the other) against the default order
// (base 2 alone, then the other bases interleaved) and likely_prime (every base interleaved); ns per call, the best of
// the repeats. Build: clang++ -O2 -std=c++20 -march=x86-64-v4 -mtune=znver5 -Isrc isprime.cpp; run on one pinned CPU.
#include "nt/word.hpp"
#include <chrono>
#include <cstdio>
#include <vector>
using namespace sbn4::nt;
namespace old {
uint64_t mulmod(uint64_t a, uint64_t b, uint64_t m) { return uint64_t(u128(a) * b % m); }
uint64_t powmod(uint64_t a, uint64_t e, uint64_t m) {
    uint64_t r = 1 % m;
    for (a %= m; e; e >>= 1, a = mulmod(a, a, m)) if (e & 1) r = mulmod(r, a, m);
    return r;
}
bool is_prime(uint64_t n) {
    if (n < 2) return false;
    constexpr uint64_t bases[12] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t q : bases) if (n % q == 0) return n == q;
    uint64_t d = n - 1; unsigned s = 0;
    while (!(d & 1)) d >>= 1, ++s;
    for (uint64_t a : bases) {
        uint64_t x = powmod(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (unsigned r = 1; r < s && comp; ++r) if ((x = mulmod(x, x, n)) == n - 1) comp = false;
        if (comp) return false;
    }
    return true;
}
}
static uint64_t st = 12345;
static uint64_t rnd() { st += 0x9e3779b97f4a7c15ull; uint64_t z = st; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
template <class F> double run(const std::vector<uint64_t> &v, F f, int reps) {
    double best = 1e30; unsigned c = 0;
    for (int r = 0; r < reps; ++r) {
        auto t = std::chrono::steady_clock::now();
        for (uint64_t n : v) c += f(n);
        double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t).count() / v.size();
        if (ns < best) best = ns;
    }
    if (c == 7) std::puts("");
    return best;
}
int main() {
    std::vector<uint64_t> odd64, p64, p32, small;
    for (int i = 0; i < 20000; ++i) odd64.push_back(rnd() | 1);
    while (p64.size() < 2000) { uint64_t n = rnd() | 1; if (old::is_prime(n)) p64.push_back(n); }
    while (p32.size() < 2000) { uint64_t n = (rnd() >> 32) | 1 | (1ull << 31); if (old::is_prime(n)) p32.push_back(n); }
    for (uint64_t q = 3; q < 2000000; q += 2) small.push_back(q);
    std::vector<uint64_t> c64;
    while (c64.size() < 5000) { uint64_t n = rnd() | 1; bool td = true; for (uint64_t q : {3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37}) td = td && n % q; if (td && !old::is_prime(n)) c64.push_back(n); }
    std::vector<uint64_t> c32, c40;
    while (c32.size() < 5000) { uint64_t n = (rnd() >> 32) | 1 | (1ull << 31); bool td = true; for (uint64_t q : {3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37}) td = td && n % q; if (td && !old::is_prime(n)) c32.push_back(n); }
    while (c40.size() < 5000) { uint64_t n = (rnd() >> 24) | 1 | (1ull << 39); bool td = true; for (uint64_t q : {3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37}) td = td && n % q; if (td && !old::is_prime(n)) c40.push_back(n); }
    std::vector<uint64_t> p40; while (p40.size() < 2000) { uint64_t n = (rnd() >> 24) | 1 | (1ull << 39); if (old::is_prime(n)) p40.push_back(n); }
    struct { const char *name; std::vector<uint64_t> *v; int reps; } sets[] = {{"random odd 64-bit", &odd64, 9}, {"64-bit composites, TD", &c64, 9}, {"64-bit primes", &p64, 9}, {"32-bit primes", &p32, 9}, {"40-bit primes", &p40, 9}, {"32-bit composites, TD", &c32, 9}, {"40-bit composites, TD", &c40, 9}, {"odd 3..2e6 (cancel)", &small, 5}};
    for (auto &s : sets) {
        for (int round = 0; round < 2; ++round) {
            double a = run(*s.v, old::is_prime, s.reps), c = run(*s.v, [](uint64_t n) { return is_prime(n, true); }, s.reps), b = run(*s.v, [](uint64_t n) { return is_prime(n); }, s.reps);
            std::printf("%-24s old %7.1f  likely_prime %7.1f  default %7.1f ns   /old %.3f %.3f\n", s.name, a, c, b, c / a, b / a);
        }
    }
}
