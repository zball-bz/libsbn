// scratch probe: series_query + series_execute at `digits` decimal digits; switches from the environment
// args: width series digits...   env ROUNDS FRAC MINL SUFFIX LEAF FORKS SPLIT
#include "series/catalog.hpp"
#include "series/plan.hpp"
#include "team/team.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sched.h>
#include <vector>
using namespace sbn4; using namespace sbn4::series;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static double envd(const char *k, double d) { const char *v = getenv(k); return v ? atof(v) : d; }
int main(int argc, char **argv) {
    const unsigned w = atoi(argv[1]);
    const char *name = argv[2];
    series_term t = !strcmp(name, "chud") ? chudnovsky() : !strcmp(name, "e") ? e_minus_one() : !strcmp(name, "zeta3") ? zeta3()
                    : !strcmp(name, "acoth26") ? acoth(26) : log2_binary();
    series_facts F{};
    if (!series_analyze(t, F).ok()) return 1;
    const int rounds = int(envd("ROUNDS", 3));
    team *tm = nullptr; std::vector<uint8_t> ts;
    if (w > 1) {
        std::vector<int> cpus;
        const char *env = getenv("SBN_PERF_CPUS");
        if (env) { for (const char *p = env; *p;) { cpus.push_back(int(strtol(p, (char **)&p, 10))); if (*p == ',') ++p; } }
        else { cpu_set_t set; CPU_ZERO(&set); sched_getaffinity(0, sizeof set, &set); for (int c = 0; c < CPU_SETSIZE && cpus.size() < w; ++c) if (CPU_ISSET(c, &set)) cpus.push_back(c); }
        cpus.resize(w);
        cpu_set_t self; CPU_ZERO(&self); CPU_SET(cpus[0], &self); sched_setaffinity(0, sizeof self, &self);
        team_options o; o.cpus = cpus.data(); o.width = w; ts.resize(team_storage_bytes(o));
        if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) return 2;
    }
    series_switches sw;
    sw.block_fraction = envd("FRAC", sw.block_fraction);
    sw.block_min_limbs = uint64_t(envd("MINL", double(sw.block_min_limbs)));
    sw.exact_suffix = uint8_t(envd("SUFFIX", sw.exact_suffix));
    sw.tree.leaf = uint32_t(envd("LEAF", sw.tree.leaf));
    sw.tree.forks = uint8_t(envd("FORKS", sw.tree.forks));
    sw.tree.split = tree_split(int(envd("SPLIT", int(sw.tree.split))));
    for (int i = 3; i < argc; ++i) {
        const double digits = strtod(argv[i], 0), bits = digits * std::log2(10.0);
        series_limits lim; lim.threads = w;
        series_plan pl;
        const double q0 = now();
        if (!series_query(F, bits, lim, sw, pl).ok()) { printf("query refused\n"); continue; }
        const double qt = now() - q0;
        std::vector<uint8_t> room(pl.frame_bytes);
        std::vector<core::limb> nb(pl.n_room), db(pl.d_room);
        double best = 1e9;
        for (int k = 0; k < rounds; ++k) {
            frame f(room.data(), room.size());
            value n{nb.data(), 0, 0, 0, 0}, d{db.data(), 0, 0, 0, 0};
            const double t0 = now();
            series_execute(pl, exec{f, tm ? team_view{tm, 0, w} : team_view{}}, n, d);
            best = std::min(best, now() - t0);
        }
        printf("w%u %s %.0e digits frac %.2f minl %llu suffix %u leaf %u forks %u: %.4f s  query %.2f ms  blocks %u  terms %llu  frame %.1f MB  pred %.4f s\n",
               w, name, digits, sw.block_fraction, (unsigned long long)sw.block_min_limbs, sw.exact_suffix, sw.tree.leaf, sw.tree.forks,
               best, qt * 1e3, pl.blocks, (unsigned long long)(pl.end - F.term.begin), pl.frame_bytes / 1e6, pl.ns * 1e-9);
    }
    if (tm) team_destroy(tm);
}
