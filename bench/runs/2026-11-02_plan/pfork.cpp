// scratch probe: forks on a team (series_tree forks / split) against the serial subtree on the whole team; the cost
// estimate's prediction for each. args: width series N...   env ROUNDS
#include "series/catalog.hpp"
#include "series/engine.hpp"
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
    const char *name = argv[2];
    series_term t = !strcmp(name, "chud") ? chudnovsky() : !strcmp(name, "e") ? e_minus_one() : !strcmp(name, "zeta3") ? zeta3()
                    : !strcmp(name, "acoth26") ? acoth(26) : log2_binary();
    series_facts F{};
    if (!series_analyze(t, F).ok()) return 1;
    const int rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 3;
    team *tm = nullptr; std::vector<uint8_t> ts;
    if (w > 1) {
        cpu_set_t set; CPU_ZERO(&set); sched_getaffinity(0, sizeof set, &set);
        std::vector<int> cpus; for (int c = 0; c < CPU_SETSIZE && cpus.size() < w; ++c) if (CPU_ISSET(c, &set)) cpus.push_back(c);
        const char *env = getenv("SBN_PERF_CPUS");
        if (env) { cpus.clear(); for (const char *p = env; *p;) { cpus.push_back(int(strtol(p, (char **)&p, 10))); if (*p == ',') ++p; } }
        cpu_set_t self; CPU_ZERO(&self); CPU_SET(cpus[0], &self); sched_setaffinity(0, sizeof self, &self);
        team_options o; o.cpus = cpus.data(); o.width = w; ts.resize(team_storage_bytes(o));
        if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) return 2;
    }
    const unsigned need = need_t | need_d;
    for (int i = 3; i < argc; ++i) {
        const uint64_t N = uint64_t(strtod(argv[i], 0)), a = F.term.begin, b = a + N;
        std::vector<uint64_t> tb(series_exact_room(F, part::t, a, b)), db(series_exact_room(F, part::d, a, b));
        struct arm { const char *name; series_tree t; } arms[3];
        arms[0].name = "serial"; arms[0].t.forks = 0;
        arms[1].name = "fork-mass"; arms[1].t.split = tree_split::mass;
        arms[2].name = "fork-mid"; arms[2].t.split = tree_split::midpoint;
        double base = 0;
        for (const arm &x : arms) {
            const uint64_t qb = series_exact_bytes(F, a, b, need, x.t, w);
            std::vector<uint8_t> room(qb);
            double best = 1e9;
            for (int k = 0; k < rounds; ++k) {
                frame f(room.data(), qb);
                node_value out{}; out.t.p = tb.data(), out.d.p = db.data();
                const double t0 = now();
                series_exact(F, a, b, need, x.t, exec{f, tm ? team_view{tm, 0, w} : team_view{}}, out);
                best = std::min(best, now() - t0);
            }
            if (!base) base = best;
            const double pred = series_tree_ns(F, a, b, need, x.t, w) * 1e-9;
            printf("w%u %s N %llu %-9s %.5f s / serial %.3f  predicted %.5f s (pred/meas %.2f)  frame %.1f MB\n", w, name,
                   (unsigned long long)N, x.name, best, best / base, pred, pred / best, qb / 1e6);
        }
    }
    if (tm) team_destroy(tm);
}
