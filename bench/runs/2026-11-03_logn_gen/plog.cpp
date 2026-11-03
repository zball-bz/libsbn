// SPDX-License-Identifier: LGPL-3.0-or-later
// log n by its primary formula (series/logn.hpp, the constant layer's ratio terminal): the formula's query, the plan,
// then constant_execute (every series, its product by the coefficient, its division, the sum; no radix conversion, as
// y-cruncher's "Begin Computation" to "Processing Hexadecimal Digits"), timed once after the frame is prefaulted (THP);
// one JSON line per n.
//   plog <digits> <threads> <n,n,...>     (threads > 1: SBN_PERF_CPUS lists the CPUs)
#include "series/logn.hpp"
#include "team/team.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sched.h>
#include <sys/mman.h>
#include <vector>
using namespace sbn4;
using namespace sbn4::series;
static double now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return double(t.tv_sec) + 1e-9 * double(t.tv_nsec);
}
int main(int argc, char **argv) {
    if (argc < 4) return 2;
    const double digits = atof(argv[1]);
    const unsigned w = unsigned(atoi(argv[2]));
    team *tm = nullptr;
    std::vector<uint8_t> ts;
    if (w > 1) {
        std::vector<int> cpus;
        if (const char *env = getenv("SBN_PERF_CPUS"))
            for (const char *p = env; *p;) {
                const int a = int(strtol(p, (char **)&p, 10));
                int b = a;
                if (*p == '-') ++p, b = int(strtol(p, (char **)&p, 10));
                for (int c = a; c <= b; ++c) cpus.push_back(c);
                if (*p == ',') ++p;
            }
        cpus.resize(w);
        cpu_set_t self;
        CPU_ZERO(&self);
        CPU_SET(cpus[0], &self);
        sched_setaffinity(0, sizeof self, &self);
        team_options o;
        o.cpus = cpus.data(), o.width = w;
        ts.resize(team_storage_bytes(o));
        if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) return 2;
    }
    const int64_t leps = -int64_t(std::ceil(digits * std::log2(10.0)));
    for (const char *s = argv[3]; *s;) {
        const uint64_t n = strtoull(s, (char **)&s, 10);
        if (*s == ',') ++s;
        log_formula P, S;
        const double tf = now();
        if (!log_formula_query(n, P, S).ok()) return std::printf("refused %llu\n", (unsigned long long)n), 1;
        const double formula_s = now() - tf;
        const constant_formula f = log_constant(P);
        series_limits lim;
        lim.threads = w;
        constant_plan p;
        const double tq = now();
        if (!constant_query(f, leps, lim, series_switches{}, p).ok()) return std::printf("refused %llu\n", (unsigned long long)n), 1;
        const double query_s = now() - tq;
        void *m = mmap(nullptr, p.frame_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        madvise(m, p.frame_bytes, MADV_HUGEPAGE);
        uint8_t *room = static_cast<uint8_t *>(m);
        for (size_t i = 0; i < p.frame_bytes; i += 4096) room[i] = 0;
        frame fr(room, p.frame_bytes);
        const exec e{fr, tm ? team_view{tm, 0, w} : team_view{}};
        std::vector<fp::limb> z(size_t(p.limbs) + 2);
        const double t0 = now();
        constant_execute(p, e, z.data());
        const double t1 = now();
        std::printf("{\"n\":%llu,\"digits\":%.0f,\"threads\":%u,\"series\":%u,\"cost\":%.3f,\"formula_s\":%.6f,"
                    "\"query_s\":%.6f,\"execute_s\":%.4f,\"x\":[",
                    (unsigned long long)n, digits, w, P.count, P.cost, formula_s, query_s, t1 - t0);
        for (unsigned i = 0; i < P.count; ++i) std::printf("%s%llu", i ? "," : "", (unsigned long long)P.term[i].x);
        std::printf("]}\n");
        std::fflush(stdout);
        munmap(m, p.frame_bytes);
    }
    if (tm) team_destroy(tm);
}
