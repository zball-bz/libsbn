// SPDX-License-Identifier: LGPL-3.0-or-later
// plan::mullo_rows against the low products a fold runs today (2026-10-22, owner: try making a fold's correction
// parallel): for k on the 1/8-octave grid 16..1024, mul and sqr, the result is checked against the serial mullo,
// then timed (median of 9 samples of about 20 us, each after a warm call): serial (the table's method), the current
// team rule at widths 2/4/8 (full product on the team from 2k = 1536, else serial), and mullo_rows at 2/4/8.
//   rowsprobe CPUS (the first the caller's; a team on all of them)
#include "plan/fold.hpp"
#include "plan/mul.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sched.h>
#include <string>
#include <vector>
using namespace sbn4;
using core::limb;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return 1e9 * t.tv_sec + t.tv_nsec; }
template <class F> static double time_ns(F &&f) {
    f();
    double t0 = now();
    f();
    const double one = std::max(now() - t0, 1.0);
    const size_t n = std::max<size_t>(1, size_t(2e4 / one));
    std::vector<double> s;
    for (int r = 0; r < 9; ++r) {
        f();
        t0 = now();
        for (size_t i = 0; i < n; ++i) f();
        s.push_back((now() - t0) / double(n));
    }
    std::sort(s.begin(), s.end());
    return s[4];
}
int main(int argc, char **argv) {
    std::vector<int> cpus;
    for (const char *c = argv[1]; *c;) { char *e; cpus.push_back(int(std::strtol(c, &e, 10))); c = *e ? e + 1 : e; }
    cpu_set_t self; CPU_ZERO(&self); CPU_SET(cpus[0], &self); sched_setaffinity(0, sizeof self, &self);
    region reg; region_options o; o.bytes = uint64_t(1) << 30; o.team.cpus = cpus.data(); o.team.width = unsigned(cpus.size());
    if (!reg.create(o).ok()) return 2;
    const exec &e = reg.exec();
    std::vector<limb> a(2048), b(2048), r0(2048), r1(2048);
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < 2048; ++i) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; a[i] = x; x ^= x << 13; x ^= x >> 7; x ^= x << 17; b[i] = x; }
    std::printf("op k serial team2 team4 team8 rows2 rows4 rows8 (ns)\n");
    unsigned bad = 0;
    for (int sq = 0; sq < 2; ++sq)
        for (int j = 0;; ++j) {
            const size_t k = size_t(std::llround(16 * std::exp2(j / 8.0)));
            if (k > plan::mullo_rows_max) break;
            const limb *bp = sq ? a.data() : b.data();
            const plan::mul_rule serial{&plan::default_tuning(), 1, false};
            plan::mullo(exec{e.stack}, r0.data(), a.data(), k, bp, k, k, sq, serial);
            double t[7];
            t[0] = time_ns([&] { plan::mullo(exec{e.stack}, r1.data(), a.data(), k, bp, k, k, sq, serial); });
            int i = 1;
            for (unsigned w : {2u, 4u, 8u}) {
                const plan::mul_rule rule{&plan::default_tuning(), w, false};
                const exec ew{e.stack, team_part(e.team, 0, w)};
                t[i++] = time_ns([&] { plan::mullo(ew, r1.data(), a.data(), k, bp, k, k, sq, rule); });
            }
            for (unsigned w : {2u, 4u, 8u}) {
                const team_view v = team_part(e.team, 0, w);
                std::fill(r1.begin(), r1.end(), 0);
                plan::mullo_rows(exec{e.stack}, r1.data(), a.data(), bp, k, v);
                if (std::memcmp(r0.data(), r1.data(), k * sizeof(limb))) ++bad, std::printf("MISMATCH %s k %zu w %u\n", sq ? "sqr" : "mul", k, w);
                t[i++] = time_ns([&] { plan::mullo_rows(exec{e.stack}, r1.data(), a.data(), bp, k, v); });
            }
            std::printf("%s %zu", sq ? "sqr" : "mul", k);
            for (double v : t) std::printf(" %.0f", v);
            std::printf("\n");
        }
    std::printf("mismatches %u\n", bad);
    return bad ? 1 : 0;
}
