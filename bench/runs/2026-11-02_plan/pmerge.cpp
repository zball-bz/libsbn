// one merge by each route: [a, a + N) split at its midpoint, the children computed once; args: width series N...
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
    series_facts F{}; series_analyze(t, F);
    const int rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 5;
    team *tm = nullptr; std::vector<uint8_t> ts;
    if (w > 1) {
        std::vector<int> cpus;
        if (const char *env = getenv("SBN_PERF_CPUS")) { for (const char *p = env; *p;) { cpus.push_back(int(strtol(p, (char **)&p, 10))); if (*p == ',') ++p; } }
        else { cpu_set_t set; CPU_ZERO(&set); sched_getaffinity(0, sizeof set, &set); for (int c = 0; c < CPU_SETSIZE && cpus.size() < w; ++c) if (CPU_ISSET(c, &set)) cpus.push_back(c); }
        cpus.resize(w);
        cpu_set_t self; CPU_ZERO(&self); CPU_SET(cpus[0], &self); sched_setaffinity(0, sizeof self, &self);
        team_options o; o.cpus = cpus.data(); o.width = w; ts.resize(team_storage_bytes(o));
        if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) return 2;
    }
    const unsigned need = F.kind == recipe::common ? 7 : 3;
    const merge_program prog = merge_program_of(F.kind);
    for (int i = 3; i < argc; ++i) {
        const uint64_t N = uint64_t(strtod(argv[i], 0)), a = F.term.begin + N, b = a + N, m = a + N / 2;   // an inner node
        const unsigned nl = child_need(prog, need, false), nr = child_need(prog, need, true);
        std::vector<uint64_t> buf[9];
        node_value L{}, R{}, O{};
        value *vs[9] = {&L.t, &L.d, &L.u, &R.t, &R.d, &R.u, &O.t, &O.d, &O.u};
        const uint64_t lo[3] = {a, m, a}, hi[3] = {m, b, b};
        for (unsigned k = 0; k < 9; ++k) { buf[k].assign(series_exact_room(F, part(k % 3), lo[k / 3], hi[k / 3]) + 8, 0); vs[k]->p = buf[k].data(); }
        for (int side = 0; side < 2; ++side) {
            const uint64_t qb = series_exact_bytes(F, lo[side], hi[side], side ? nr : nl, 16, w);
            std::vector<uint8_t> room(qb); frame f(room.data(), qb);
            series_exact(F, lo[side], hi[side], side ? nr : nl, 16, exec{f, tm ? team_view{tm, 0, w} : team_view{}}, side ? R : L);
        }
        double base = 0;
        uint64_t lo_t = UINT64_MAX, hi_t = 0;
        for (unsigned q = 0; q < prog.nprod; ++q) {
            auto room = [&](operand o) { const unsigned k = unsigned(o); return series_exact_room(F, part(k % 3), lo[k / 3], hi[k / 3]); };
            const uint64_t tt = room(prog.prod[q].a) + room(prog.prod[q].b);
            lo_t = std::min(lo_t, tt), hi_t = std::max(hi_t, tt);
        }
        printf("fill %.2f ", double(lo_t) / double(hi_t));
        printf("w%u %s N %llu (D %llu limbs):", w, name, (unsigned long long)N, (unsigned long long)series_exact_room(F, part::d, a, b));
        for (merge_route rt : {merge_route::products, merge_route::pq16}) {
            const uint64_t qb = series_merge_bytes(F, a, m, b, need, rt, w);
            std::vector<uint8_t> room(qb);
            double best = 1e9;
            for (int r = 0; r < rounds; ++r) {
                frame f(room.data(), qb);
                node_value o = O;
                const double t0 = now();
                series_merge(F, L, R, a, m, b, need, rt, exec{f, tm ? team_view{tm, 0, w} : team_view{}}, o);
                best = std::min(best, now() - t0);
            }
            if (!base) base = best;
            printf("  %s %.1f us (%.3f)", rt == merge_route::products ? "products" : rt == merge_route::pq16 ? "pq16" : "ntt48", best * 1e6, best / base);
        }
        printf("\n");
    }
    if (tm) team_destroy(tm);
}
