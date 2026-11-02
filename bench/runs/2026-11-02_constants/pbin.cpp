// scratch probe: a constant's fp value at n fraction limbs (leps = -64 n): constant_query + constant_execute
// args: width name limbs...   env ROUNDS
#include "series/constant.hpp"
#include "team/team.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sched.h>
#include <vector>
using namespace sbn4; using namespace sbn4::series;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv) {
    const unsigned w = atoi(argv[1]);
    constant_id id = constant_id::pi;
    for (unsigned i = 0; i < constant_count; ++i) if (!strcmp(constant_name(constant_id(i)), argv[2])) id = constant_id(i);
    team *tm = nullptr; std::vector<uint8_t> ts;
    if (w > 1) {
        std::vector<int> cpus;
        if (const char *env = getenv("SBN_PERF_CPUS")) { for (const char *p = env; *p;) { cpus.push_back(int(strtol(p, (char **)&p, 10))); if (*p == ',') ++p; } }
        cpus.resize(w);
        cpu_set_t self; CPU_ZERO(&self); CPU_SET(cpus[0], &self); sched_setaffinity(0, sizeof self, &self);
        team_options o; o.cpus = cpus.data(); o.width = w; ts.resize(team_storage_bytes(o));
        if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) return 2;
    }
    const int rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 1;
    for (int i = 3; i < argc; ++i) {
        const int64_t n = atoll(argv[i]);
        series_limits lim; lim.threads = w;
        constant_plan p;
        const double q0 = now();
        if (!constant_query(id, -64 * n, lim, series_switches{}, p).ok()) { printf("refused\n"); continue; }
        const double qt = now() - q0;
        std::vector<uint8_t> room(p.frame_bytes);
        std::vector<fp::limb> z(size_t(p.limbs));
        double best = 1e9;
        for (int k = 0; k < rounds; ++k) {
            frame f(room.data(), room.size());
            const double t0 = now();
            (void)constant_execute(p, exec{f, tm ? team_view{tm, 0, w} : team_view{}}, z.data());
            best = std::min(best, now() - t0);
        }
        printf("v4 w%u %s limbs %lld: execute %.4f s (query %.2f ms) frame %.1f MB\n", w, argv[2], (long long)n, best, qt * 1e3, p.frame_bytes / 1e6);
    }
    if (tm) team_destroy(tm);
}
