// SPDX-License-Identifier: LGPL-3.0-or-later
// The cost of one Machin component 2 acoth(x) = log((x + 1) / (x - 1)) against x (docs/design/logn.md 5, 9 step 1;
// from bench/runs/2026-11-03_logn_gen, with Zuniga's log(u / v) tokens and the value check, 2026-11-04):
// for each x the series alone (series_execute) and the whole constant (series, product by the coefficient, the
// division), each timed once after the frame is prefaulted; one JSON line per x.
//   pcost <digits> <threads> <x,x,...>     (threads > 1: SBN_PERF_CPUS lists the CPUs; x 0: log 2 by Zuniga's series,
//   x 1: log2_machin, the whole constant; z<u>:<v>: Zuniga's log(u / v) series)
#include "series/catalog.hpp"
#include "series/constant.hpp"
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
        // x, or z<u>:<v>: Zuniga's log(u / v) series (2025) instead, the same value for u / v = (x + 1) / (x - 1)
        const bool zun = *s == 'z';
        if (zun) ++s;
        uint64_t x = strtoull(s, (char **)&s, 10), v = 0;
        if (zun && *s == ':') v = strtoull(s + 1, (char **)&s, 10);
        if (*s == ',') ++s;
        constant_formula f{};
        f.kind = terminal::ratio, f.n = 1, f.term[0] = acoth(x), f.coeff[0] = int64_t(2 * x), f.divisor = 1;
        f.log2_value = std::log2(std::log((x + 1.0) / (x - 1.0))) + 0.01;
        if (zun)   // S = 2 log(u / v) / (u - v)
            f.term[0] = zuniga_log(x, v), f.coeff[0] = int64_t(x - v), f.divisor = 2,
            f.log2_value = std::log2(std::log(double(x) / double(v))) + 0.01;
        if (x == 0) f = constant_of(constant_id::log2);   // x 0: log 2 by Zuniga's series (2024-ii)
        if (x == 1) f = constant_of(constant_id::log2_machin);   // x 1: log 2 by its three acoth series
        series_limits lim;
        lim.threads = w;
        constant_plan p;
        const double tq = now();
        if (!constant_query(f, leps, lim, series_switches{}, p).ok()) return std::printf("refused %llu\n", (unsigned long long)x), 1;
        const double query_s = now() - tq;
        void *m = mmap(nullptr, p.frame_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        madvise(m, p.frame_bytes, MADV_HUGEPAGE);
        uint8_t *room = static_cast<uint8_t *>(m);
        for (size_t i = 0; i < p.frame_bytes; i += 4096) room[i] = 0;
        frame fr(room, p.frame_bytes);
        const exec e{fr, tm ? team_view{tm, 0, w} : team_view{}};
        const series_plan &c = p.comp[0];
        std::vector<fp::limb> nb(c.n_room + 3), db(c.d_room + 3), z(size_t(p.limbs) + 2);
        value N{nb.data(), 0, 0, 0, 0}, D{db.data(), 0, 0, 0, 0};
        const double t0 = now();
        series_execute(c, e, N, D);
        const double t1 = now();
        const fp::fxr r = constant_execute(p, e, z.data());
        const double t2 = now();
        // the value's top against long double (a library that computes the wrong value times nothing: 2026-11-04, a
        // mutation test's archive left in place timed a(k) = 0 as 2.4x faster)
        long double got = 0, want = 0;
        const int64_t n = fp::len(r.ns);
        for (int64_t i = std::max<int64_t>(0, n - 2); i < n; ++i) got += std::ldexp((long double)z[size_t(i)], int(64 * (r.e - n + i)));
        if (r.ns & fp::sign_bit) got = -got;
        if (zun) want = std::log1p((long double)(x - v) / (long double)v);
        else if (x == 0 || x == 1) want = 0.693147180559945309417232121458176568L;
        else want = std::log1p(2.0L / (long double)(x - 1));
        const bool right = std::fabs(got / want - 1) < 1e-15L;
        std::printf("{\"x\":%llu,\"v\":%llu,\"digits\":%.0f,\"threads\":%u,\"terms\":%llu,\"series_s\":%.4f,\"constant_s\":%.4f,"
                    "\"predicted_ns\":%.0f,\"query_s\":%.6f,\"value_ok\":%s}\n",
                    (unsigned long long)x, (unsigned long long)v, digits, w, (unsigned long long)(c.end - c.F.term.begin), t1 - t0, t2 - t1,
                    c.ns, query_s, right ? "true" : "false");
        if (!right) return std::fprintf(stderr, "pcost: wrong value for %llu\n", (unsigned long long)x), 1;
        std::fflush(stdout);
        munmap(m, p.frame_bytes);
    }
    if (tm) team_destroy(tm);
}
