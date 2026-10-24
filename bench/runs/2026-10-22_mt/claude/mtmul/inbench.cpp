// SPDX-License-Identifier: LGPL-3.0-or-later
// Diagnostic: every rank repeats only its share of the input pass (vx_input_pair on its fused item ranges) of one
// operand; per-rank time per repetition at widths 1, 2, 4, 8. Link with a pq16.cpp object built with
// -DSBN4_MT_PROFILE.   inbench CPUS N REPS
#include "core/pq16.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <sched.h>
#include <string>
#include <unistd.h>
#include <vector>
#include <x86intrin.h>
extern "C" {
uint64_t sbn4_mt_stamp[64][16];
int sbn4_mt_mode;
int sbn4_mt_staged;
int sbn4_mt_chunk;
}
namespace sbn4::core {
bool pq16_phase_bench(const limb *a, size_t an, const pq16::Tables &t, void *scratch, size_t scratch_bytes, team *tm,
                      unsigned width, unsigned reps, unsigned phase) noexcept;
size_t pq16_team_scratch_bytes(pq16_shape, size_t an, size_t bn, unsigned width) noexcept;
}
int main(int argc, char **argv) {
    std::vector<int> cpus;
    for (char *p = argv[1]; *p;) { cpus.push_back(int(strtol(p, &p, 10))); if (*p == ',') ++p; }
    const unsigned N = unsigned(atoi(argv[2])), reps = unsigned(atoi(argv[3]));
    cpu_set_t self; CPU_ZERO(&self); CPU_SET(cpus[0], &self); sched_setaffinity(0, sizeof self, &self);
    timespec ta, tb; clock_gettime(CLOCK_MONOTONIC_RAW, &ta); const uint64_t c0 = __rdtsc(); usleep(20000);
    clock_gettime(CLOCK_MONOTONIC_RAW, &tb); const double f = double(__rdtsc() - c0) / double((tb.tv_sec - ta.tv_sec) * 1000000000ll + (tb.tv_nsec - ta.tv_nsec));
    sbn4::team_options o; o.cpus = cpus.data(); o.width = unsigned(cpus.size());
    std::vector<uint8_t> store(sbn4::team_storage_bytes(o)); sbn4::team *tm = nullptr;
    if (!sbn4::team_prepare(&tm, o, store.data(), store.size()).ok()) return 2;
    const sbn4::core::pq16_shape s{N, N, 1, false, sbn4::core::pq16::Recipe::CooleyTukeyPQ, 16, true};
    size_t n = N / 4 - 1;
    while (!sbn4::core::pq16_supported(s, n, n)) --n;
    const size_t tbytes = sbn4::core::pq16_table_bytes(s) + (1 << 16);
    void *tbase = std::aligned_alloc(4096, (tbytes + 4095) / 4096 * 4096);
    sbn4::frame tf(tbase, tbytes);
    const auto *t = sbn4::core::pq16_prepare(tf, s);
    std::vector<uint64_t> a(n); for (size_t i = 0; i < n; ++i) a[i] = 0x9e3779b97f4a7c15ull * (i + 1);
    std::vector<uint8_t> scratch(sbn4::core::pq16_team_scratch_bytes(s, n, n, 8));
    const unsigned only = argc > 4 ? unsigned(atoi(argv[4])) : 0, phase = argc > 5 ? unsigned(atoi(argv[5])) : 0;
    for (unsigned w = 1; w <= o.width; w *= 2) {
        if (only && w != only) continue;
        std::vector<double> per;
        for (int i = 0; i < (only ? 400 : 25); ++i) {
            if (!sbn4::core::pq16_phase_bench(a.data(), n, *t, scratch.data(), scratch.size(), tm, w, reps, phase)) break;
            if (i < 5) continue;
            double mx = 0;
            for (unsigned k = 0; k < w; ++k) mx = std::max(mx, double(sbn4_mt_stamp[k][1] - sbn4_mt_stamp[k][0]) / f);
            per.push_back(mx / reps);
        }
        std::sort(per.begin(), per.end());
        if (!per.empty()) std::printf("N %u phase share (square: one operand) W%u: slowest rank %.2f us per repetition (%u reps, median of 20)\n", N, w, per[per.size() / 2] / 1e3, reps);
    }
    sbn4::team_destroy(tm);
    return 0;
}
