// SPDX-License-Identifier: LGPL-3.0-or-later
// NT line writes in the rows pass's order (2026-10-24): each thread fills a 128 MiB span laid out as B blocks of
// R lines; for each row r (strip of S rows at a time) one line goes to every block (stride R lines), i.e. scattered
// across B DRAM pages; against "run": each block's S lines of the strip written back to back.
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
int main(int argc, char **argv) {
    std::vector<int> cpus;
    std::string s = getenv("SBN_PERF_CPUS");
    for (size_t i = 0; i < s.size();) { size_t j = s.find(',', i); cpus.push_back(atoi(s.c_str() + i)); if (j == std::string::npos) break; i = j + 1; }
    const unsigned W = atoi(argv[1]);
    const size_t B = atoi(argv[2]), S = 24;            // blocks; lines per block per strip
    const size_t span = size_t(128) << 20, lines = span / 64, R = lines / B;   // lines per block
    std::vector<char *> z(W);
    for (unsigned w = 0; w < W; ++w) { z[w] = (char *)aligned_alloc(2 << 20, span); madvise(z[w], span, MADV_HUGEPAGE); memset(z[w], 1, span); }
    for (int mode = 0; mode < 2; ++mode) {
        double best = 0;
        for (int rep = 0; rep < 4; ++rep) {
            std::atomic<int> go{0}, ready{0};
            std::vector<double> t1(W);
            std::vector<std::thread> th;
            for (unsigned w = 0; w < W; ++w) th.emplace_back([&, w] {
                cpu_set_t m; CPU_ZERO(&m); CPU_SET(cpus[w], &m); sched_setaffinity(0, sizeof m, &m);
                ++ready; while (!go) _mm_pause();
                __m512i v = _mm512_set1_epi64(w);
                __m512i *base = (__m512i *)z[w];
                for (size_t r0 = 0; r0 + S <= R; r0 += S) {
                    if (mode == 0) { for (size_t r = r0; r < r0 + S; ++r) for (size_t b = 0; b < B; ++b) _mm512_stream_si512(base + b * R + r, v); }
                    else { for (size_t b = 0; b < B; ++b) for (size_t r = r0; r < r0 + S; ++r) _mm512_stream_si512(base + b * R + r, v); }
                }
                _mm_sfence();
                t1[w] = now();
            });
            while (ready < int(W)) _mm_pause();
            const double t0 = now(); go = 1;
            for (auto &t : th) t.join();
            double end = 0; for (double v : t1) end = end > v ? end : v;
            const double gbs = double(B * (R / S) * S * 64) * W / (end - t0) / 1e9;
            if (gbs > best) best = gbs;
        }
        printf("W %u B %zu %s: %.1f GB/s\n", W, B, mode ? "runs of 24 lines" : "row order (scattered)", best);
    }
}
