// SPDX-License-Identifier: LGPL-3.0-or-later
// nt::kernel::ring8 (D = 1, 2, strict / lazy) and nt::mont64: ns per squaring, one chain (latency) and C independent
// chains interleaved (throughput); the ring's figures are per vector of 8 lanes. Best of the repeats.
// Build: clang++ -O2 -std=c++20 <native flags> -Isrc ring8.cpp; run on one pinned CPU.
#include "nt/lanes.hpp"
#include <chrono>
#include <cstdio>
using namespace sbn4::nt;
using u128 = unsigned __int128;
static uint64_t st = 99;
static uint64_t rnd() { st += 0x9e3779b97f4a7c15ull; uint64_t z = st; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
template <class F> double best(F f, long reps) {
    double b = 1e30;
    for (int r = 0; r < 7; ++r) {
        auto t = std::chrono::steady_clock::now();
        f(reps);
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t).count() / reps;
        if (ns < b) b = ns;
    }
    return b;
}
static volatile uint64_t sink;
template <unsigned D, bool Lazy, unsigned C> double ring_sqr(unsigned bits) {
    u128 n[8];
    for (auto &x : n) x = (((u128(rnd()) << 64) | rnd()) & ((u128(1) << bits) - 1)) | 1 | (u128(1) << (bits - 1));
    lane_moduli<D> c;
    lane_setup<D, Lazy>(n, c);
    const kernel::ring8<D, Lazy> R(c);
    typename kernel::ring8<D, Lazy>::value x[C];
    for (unsigned i = 0; i < C; ++i) x[i] = R.add(R.one, i ? x[i - 1] : R.one);
    return best([&](long reps) {
        for (long r = 0; r < reps; ++r)
            for (unsigned i = 0; i < C; ++i) x[i] = R.sqr(x[i]);
        uint64_t o[16];
        kernel::ring8<D, Lazy>::store(x[0], o);
        sink = o[0];
    }, 2000000 / C) / C;
}
template <unsigned C> double scalar_sqr(unsigned bits) {
    const mont64 M((rnd() >> (64 - bits)) | 1 | (uint64_t(1) << (bits - 1)));
    uint64_t x[C];
    for (unsigned i = 0; i < C; ++i) x[i] = M.to(3 + i);
    return best([&](long reps) {
        for (long r = 0; r < reps; ++r)
            for (unsigned i = 0; i < C; ++i) x[i] = M.sqr(x[i]);
        sink = x[0];
    }, 2000000 / C) / C;
}
int main() {
    std::printf("ns per squaring (ring8: per vector of 8 lanes)       1 chain   2 chains  4 chains  8 chains\n");
    std::printf("mont64, 64-bit n                                     %8.2f  %8.2f  %8.2f  %8.2f\n", scalar_sqr<1>(64), scalar_sqr<2>(64), scalar_sqr<4>(64), scalar_sqr<8>(64));
    std::printf("ring8 D=1 strict, 52-bit n                           %8.2f  %8.2f  %8.2f  %8.2f\n", ring_sqr<1, false, 1>(52), ring_sqr<1, false, 2>(52), ring_sqr<1, false, 4>(52), ring_sqr<1, false, 8>(52));
    std::printf("ring8 D=1 lazy, 50-bit n                             %8.2f  %8.2f  %8.2f  %8.2f\n", ring_sqr<1, true, 1>(50), ring_sqr<1, true, 2>(50), ring_sqr<1, true, 4>(50), ring_sqr<1, true, 8>(50));
    std::printf("ring8 D=2 strict, 104-bit n                          %8.2f  %8.2f  %8.2f  %8.2f\n", ring_sqr<2, false, 1>(104), ring_sqr<2, false, 2>(104), ring_sqr<2, false, 4>(104), ring_sqr<2, false, 8>(104));
    std::printf("ring8 D=2 lazy, 102-bit n                            %8.2f  %8.2f  %8.2f  %8.2f\n", ring_sqr<2, true, 1>(102), ring_sqr<2, true, 2>(102), ring_sqr<2, true, 4>(102), ring_sqr<2, true, 8>(102));
}
