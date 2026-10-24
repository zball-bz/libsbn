// SPDX-License-Identifier: LGPL-3.0-or-later
// The time of ntt48_prepare alone (the tables a fresh call makes on the caller before the team region), 2026-10-24.
//   prep NP WIDTH [sqr] [flat] N...
#include "plan/ntt48.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return t.tv_sec * 1e6 + t.tv_nsec * 1e-3; }
int main(int argc, char **argv) {
    const unsigned np = unsigned(atoi(argv[1])), width = unsigned(atoi(argv[2]));
    bool square = false, flat = false;
    int i = 3;
    for (; i < argc && (!strcmp(argv[i], "sqr") || !strcmp(argv[i], "flat")); ++i) (argv[i][0] == 's' ? square : flat) = true;
    for (; i < argc; ++i) {
        const size_t n = strtoull(argv[i], nullptr, 10);
        sbn4::plan::ntt48_plan p;
        if (!sbn4::plan::ntt48_query_candidate(n, n, square, np, flat, p, width).ok()) { std::printf("%zu: no candidate\n", n); continue; }
        void *tables = std::aligned_alloc(64, (p.table_bytes + 63) / 64 * 64);
        std::vector<double> t;
        for (int k = 0; k < 21; ++k) {
            const double t0 = now();
            sbn4::frame f(tables, p.table_bytes);
            const void *h = sbn4::plan::ntt48_prepare(p, f);
            asm volatile("" ::"r"(h) : "memory");
            if (k) t.push_back(now() - t0);
        }
        std::sort(t.begin(), t.end());
        std::printf("%zu np %u %s w %u M2 2^%u tables %.2f MiB: prepare %.1f us\n", n, p.np, p.flat ? "flat" : "bailey", p.width,
                    p.row_log, p.table_bytes / 1048576.0, t[t.size() / 2]);
        std::free(tables);
    }
}
