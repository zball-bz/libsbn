// SPDX-License-Identifier: LGPL-3.0-or-later
// One PQ16 shape through the library entry (mul_pq16), for code-variant comparisons: build it
// against two source trees (-I<tree>/src) and alternate the binaries, or run it under perf.
// usage: ioprobe N M BITS BALANCED an [seconds] [sqr]     (recipe: CT for M > 1 or BITS > 16 or BALANCED;
//        IOPROBE_PFA=1: the classic PFA for 16-bit M > 1)
#include "core/pq16.cpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

namespace {
double now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return 1e9 * double(t.tv_sec) + double(t.tv_nsec);
}
uint64_t xs = 0x9e3779b97f4a7c15ull;
uint64_t rnd() { xs ^= xs << 13; xs ^= xs >> 7; xs ^= xs << 17; return xs; }
}  // namespace

int main(int argc, char **argv) {
    if (argc < 6) { std::fprintf(stderr, "usage: ioprobe N M BITS BALANCED an [seconds] [sqr]\n"); return 2; }
    const uint32_t N = uint32_t(std::atoi(argv[1])), M = uint32_t(std::atoi(argv[2]));
    const unsigned bits = unsigned(std::atoi(argv[3]));
    const bool bal = std::atoi(argv[4]) != 0, sq = argc > 7 && !std::strcmp(argv[7], "sqr");
    const size_t an = std::strtoull(argv[5], nullptr, 10);
    const double seconds = argc > 6 ? std::atof(argv[6]) : 1.0;
    const bool pfa = std::getenv("IOPROBE_PFA") && std::atoi(std::getenv("IOPROBE_PFA"));   // the classic PFA recipe for M > 1
    const auto recipe = (!pfa && (M > 1 || bits > 16 || bal)) ? sbn4::core::pq16::Recipe::CooleyTukeyPQ : sbn4::core::pq16::Recipe::PfaPQ;
    const sbn4::core::pq16_shape s{ N, N / M, M, false, recipe, bits, bal };
    if (!sbn4::core::pq16::supported(s, an, an, 1)) { std::fprintf(stderr, "unsupported shape\n"); return 1; }
    const size_t tb = sbn4::core::pq16_table_bytes(s) + 4096, sb = sbn4::core::pq16_scratch_bytes(s, an, an);
    void *tmem = std::aligned_alloc(4096, (tb + 4095) / 4096 * 4096), *smem = std::aligned_alloc(4096, (sb + 4095) / 4096 * 4096);
    sbn4::frame tf(tmem, tb);
    const auto *T = sbn4::core::pq16_prepare(tf, s);
    std::vector<uint64_t> a(an), b(an), r(2 * an);
    for (auto &x : a) x = rnd();
    for (auto &x : b) x = rnd();
    const uint64_t *bp = sq ? a.data() : b.data();
    std::vector<double> t;
    for (int round = 0; round < 15; ++round) {
        long k = 0;
        const double t0 = now_ns();
        do { sbn4::core::mul_pq16(r.data(), a.data(), an, bp, an, *T, smem, sb); ++k; } while (now_ns() - t0 < seconds * 1e9 / 15);
        t.push_back((now_ns() - t0) / k);
    }
    std::sort(t.begin(), t.end());
    uint64_t h = 0;
    for (auto x : r) h = h * 0x100000001b3ull ^ x;
    std::printf("N=%u M=%u bits=%u bal=%d an=%zu %s: median %.0f ns, min %.0f ns, product hash %016llx\n", N, M, bits, bal, an,
                sq ? "sqr" : "mul", t[7], t[0], (unsigned long long)h);
    return 0;
}
