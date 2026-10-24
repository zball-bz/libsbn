// SPDX-License-Identifier: LGPL-3.0-or-later
// Memory bandwidth ceilings of a CPU set (2026-10-24): W threads (SBN_PERF_CPUS order), each on its own 64 MiB span
// (2 MiB pages): read (AVX-512 loads, summed), NT write, copy (read + NT write), read 2 + NT write 1. Best of 5 GB/s.
#include <immintrin.h>
#include <pthread.h>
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
    const unsigned W = argc > 1 ? atoi(argv[1]) : cpus.size();
    const size_t span = size_t(64) << 20;
    std::vector<char *> a(W), b(W), c(W);
    for (unsigned w = 0; w < W; ++w) for (auto *v : {&a, &b, &c}) { (*v)[w] = (char *)aligned_alloc(2 << 20, span); madvise((*v)[w], span, MADV_HUGEPAGE); memset((*v)[w], 1, span); }
    std::atomic<int> go{0}, ready{0};
    double best[4] = {0, 0, 0, 0};
    for (int test = 0; test < 4; ++test)
        for (int rep = 0; rep < 5; ++rep) {
            std::vector<std::thread> th;
            ready = 0; go = 0;
            std::vector<double> t1(W);
            double t0 = 0;
            for (unsigned w = 0; w < W; ++w) th.emplace_back([&, w] {
                cpu_set_t m; CPU_ZERO(&m); CPU_SET(cpus[w], &m); sched_setaffinity(0, sizeof m, &m);
                ++ready; while (!go) _mm_pause();
                __m512i acc = _mm512_setzero_si512();
                const __m512i *x = (const __m512i *)a[w], *y = (const __m512i *)b[w]; __m512i *z = (__m512i *)c[w];
                const size_t n = span / 64;
                if (test == 0) for (size_t i = 0; i < n; i += 4) acc = _mm512_add_epi64(acc, _mm512_add_epi64(_mm512_add_epi64(x[i], x[i + 1]), _mm512_add_epi64(x[i + 2], x[i + 3])));
                if (test == 1) for (size_t i = 0; i < n; ++i) _mm512_stream_si512(z + i, acc);
                if (test == 2) for (size_t i = 0; i < n; ++i) _mm512_stream_si512(z + i, x[i]);
                if (test == 3) for (size_t i = 0; i < n; ++i) _mm512_stream_si512(z + i, _mm512_add_epi64(x[i], y[i]));
                _mm_sfence();
                t1[w] = now();
                if (_mm512_reduce_add_epi64(acc) == 42) printf(".");
            });
            while (ready < int(W)) _mm_pause();
            t0 = now(); go = 1;
            for (auto &t : th) t.join();
            double end = 0; for (double v : t1) end = end > v ? end : v;
            const double bytes = double(span) * W * (test == 0 ? 1 : test == 1 ? 1 : test == 2 ? 2 : 3);
            const double gbs = bytes / (end - t0) / 1e9;
            if (gbs > best[test]) best[test] = gbs;
        }
    printf("W %u: read %.1f GB/s, NT write %.1f, copy %.1f, read2+write %.1f\n", W, best[0], best[1], best[2], best[3]);
}
