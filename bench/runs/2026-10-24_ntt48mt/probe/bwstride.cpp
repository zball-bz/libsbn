// SPDX-License-Identifier: LGPL-3.0-or-later
// The fused pass's output pattern (2026-10-24): B column runs S bytes apart; per step one NT line per column, in
// column order (the line assemblers of all columns complete in the same row). Per thread its own regions.
//   bwst W B S MODE    MODE 0: all columns at the same line offset (the fused pass today); 1: column b at line offset
//                      (l + (b mod 4)) (a stagger of 4); 2: (l + b) mod L (every column at its own offset)
#include <immintrin.h>
#include <sched.h>
#include <sys/mman.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <thread>
#include <vector>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
template <int MODE> void fill(char *base, size_t B, size_t S, __m512i v) {
    const size_t L = S / 64;
    for (size_t l = 0; l < L; ++l)
        for (size_t b = 0; b < B; ++b) {
            const size_t line = MODE == 0 ? l : MODE == 1 ? (l + (b & 3)) % L : (l + b) % L;
            _mm512_stream_si512((__m512i *)(base + b * S + line * 64), v);
        }
}
int main(int argc, char **argv) {
    std::vector<int> cpus;
    std::string s = getenv("SBN_PERF_CPUS");
    for (size_t i = 0; i < s.size();) { size_t j = s.find(',', i); cpus.push_back(atoi(s.c_str() + i)); if (j == std::string::npos) break; i = j + 1; }
    const unsigned W = atoi(argv[1]);
    const size_t B = atoi(argv[2]), S = atoi(argv[3]);
    const int mode = argc > 4 ? atoi(argv[4]) : 0;
    const size_t region = B * S, regions = (size_t(96) << 20) / region;
    std::vector<char *> z(W);
    for (unsigned w = 0; w < W; ++w) { z[w] = (char *)aligned_alloc(2 << 20, regions * region + (2 << 20)); madvise(z[w], regions * region, MADV_HUGEPAGE); memset(z[w], 1, regions * region); }
    double best = 0;
    for (int rep = 0; rep < 4; ++rep) {
        std::atomic<int> go{0}, ready{0};
        std::vector<double> t1(W);
        std::vector<std::thread> th;
        for (unsigned w = 0; w < W; ++w) th.emplace_back([&, w] {
            cpu_set_t m; CPU_ZERO(&m); CPU_SET(cpus[w], &m); sched_setaffinity(0, sizeof m, &m);
            ++ready; while (!go) _mm_pause();
            const __m512i v = _mm512_set1_epi64(w);
            for (size_t g = 0; g < regions; ++g) {
                if (mode == 0) fill<0>(z[w] + g * region, B, S, v);
                else if (mode == 1) fill<1>(z[w] + g * region, B, S, v);
                else fill<2>(z[w] + g * region, B, S, v);
            }
            _mm_sfence();
            t1[w] = now();
        });
        while (ready < int(W)) _mm_pause();
        const double t0 = now(); go = 1;
        for (auto &t : th) t.join();
        double end = 0; for (double v : t1) end = end > v ? end : v;
        const double gbs = double(regions * region) * W / (end - t0) / 1e9;
        if (gbs > best) best = gbs;
    }
    printf("W %u B %zu stride %zu mode %d: %.1f GB/s\n", W, B, S, mode, best);
}
