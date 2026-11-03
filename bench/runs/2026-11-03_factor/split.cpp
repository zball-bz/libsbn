// SPDX-License-Identifier: LGPL-3.0-or-later
// Miller-Rabin on 64-bit n with Sinclair's seven bases: the first P bases interleaved, then the other 7 - P; ns per
// call on composites that pass trial division and on primes. Build as isprime.cpp.
#include "nt/word.hpp"
#include <chrono>
#include <cstdio>
#include <vector>
using namespace sbn4::nt;
static uint64_t st = 12345;
static uint64_t rnd() { st += 0x9e3779b97f4a7c15ull; uint64_t z = st; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
constexpr uint64_t S7[7] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
template <unsigned P> bool split(uint64_t n) {
    for (uint64_t q : {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37}) if (n % q == 0) return n == q;
    const mont64 M(n);
    uint64_t d = n - 1; unsigned s = 0;
    while (!(d & 1)) d >>= 1, ++s;
    uint64_t a[P], b[7 - P];
    for (unsigned i = 0; i < P; ++i) a[i] = S7[i];
    for (unsigned i = P; i < 7; ++i) b[i - P] = S7[i];
    if (!strong_probable_prime<P>(M, a, d, s)) return false;
    if constexpr (P < 7) return strong_probable_prime<7 - P>(M, b, d, s);
    return true;
}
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
    std::vector<uint64_t> c64, p64;
    while (c64.size() < 5000) { uint64_t n = rnd() | 1; bool td = true; for (uint64_t q : {3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37}) td = td && n % q; if (td && !is_prime(n)) c64.push_back(n); }
    while (p64.size() < 2000) { uint64_t n = rnd() | 1; if (is_prime(n)) p64.push_back(n); }
    for (int round = 0; round < 2; ++round) {
        std::printf("P:          1       2       3       4       7\n");
        std::printf("comp  %7.1f %7.1f %7.1f %7.1f %7.1f\n", run(c64, split<1>, 9), run(c64, split<2>, 9), run(c64, split<3>, 9), run(c64, split<4>, 9), run(c64, split<7>, 9));
        std::printf("prime %7.1f %7.1f %7.1f %7.1f %7.1f\n", run(p64, split<1>, 9), run(p64, split<2>, 9), run(p64, split<3>, 9), run(p64, split<4>, 9), run(p64, split<7>, 9));
    }
}
