// scratch probe: the tuning's measured cost lines (route by the total, serial and by width) against sbn4::mul's time
// args: width totals...   (ratio 1 and 3)
#include "api/mul.hpp"
#include "plan/tuning.hpp"
#include "team/team.hpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
#include <sched.h>
using namespace sbn4; using namespace sbn4::plan;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static double line(const key_table<uint32_t, cost_line> &t, uint64_t T) { const cost_line &c = query(t, T); return c.base + c.per_limb * double(T); }
int main(int argc, char **argv) {
    const unsigned w = atoi(argv[1]);
    const tuning &tu = default_tuning();
    team *tm = nullptr; std::vector<uint8_t> ts;
    if (w > 1) {
        cpu_set_t set; CPU_ZERO(&set); sched_getaffinity(0, sizeof set, &set);
        std::vector<int> cpus; for (int c = 0; c < CPU_SETSIZE && cpus.size() < w; ++c) if (CPU_ISSET(c, &set)) cpus.push_back(c);
        cpu_set_t self; CPU_ZERO(&self); CPU_SET(cpus[0], &self); sched_setaffinity(0, sizeof self, &self);
        team_options o; o.cpus = cpus.data(); o.width = w; ts.resize(team_storage_bytes(o));
        if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) return 2;
    }
    const auto &tab = w == 1 ? tu.bcost.total : tu.bcost_w[unbal_width_index(w)].total;
    std::vector<uint8_t> room(size_t(1) << 31);
    for (int i = 2; i < argc; ++i) {
        const uint64_t T = strtoull(argv[i], 0, 10);
        for (unsigned ratio : {1u, 3u}) {
            const uint64_t bn = T / (ratio + 1), an = T - bn;
            std::vector<core::limb> a(an, 0x9e3779b97f4a7c15ull), b(bn, 0x7f4a7c159e3779b9ull), r(T);
            frame f(room.data(), room.size());
            exec e{f, tm ? team_view{tm, 0, w} : team_view{}};
            double best = 1e30; int reps = 0; const double t_end = now() + 0.25;
            do { const double t0 = now(); (void)sbn4::mul(e, r.data(), a.data(), an, b.data(), bn); best = std::min(best, now() - t0); ++reps; } while (now() < t_end || reps < 3);
            const double pred = tab.count ? line(tab, T) : -1;
            printf("w%u T %9llu ratio %u  measured %12.0f ns  line %12.0f ns  line/measured %.3f\n", w, (unsigned long long)T, ratio, best * 1e9, pred, pred / (best * 1e9));
        }
    }
    if (tm) team_destroy(tm);
}
