// the constant's fp value at n fraction limbs: the series alone (series_execute of the plan's first component) and the
// whole constant_execute; args: width name digits
#include "series/constant.hpp"
#include "team/team.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sched.h>
#include <vector>
#include <sys/mman.h>
using namespace sbn4; using namespace sbn4::series;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv) {
    const unsigned w = atoi(argv[1]);
    constant_id id = constant_id::pi;
    for (unsigned i = 0; i < constant_count; ++i) if (!strcmp(constant_name(constant_id(i)), argv[2])) id = constant_id(i);
    const double digits = atof(argv[3]);
    const int64_t n = int64_t(std::ceil(digits * std::log2(10.0) / 64));
    team *tm = nullptr; std::vector<uint8_t> ts;
    if (w > 1) {
        std::vector<int> cpus;
        if (const char *env = getenv("SBN_PERF_CPUS")) {
            for (const char *p = env; *p;) {
                const int a = int(strtol(p, (char **)&p, 10)); int b = a;
                if (*p == '-') ++p, b = int(strtol(p, (char **)&p, 10));
                for (int c = a; c <= b; ++c) cpus.push_back(c);
                if (*p == ',') ++p;
            }
        }
        cpus.resize(w);
        cpu_set_t self; CPU_ZERO(&self); CPU_SET(cpus[0], &self); sched_setaffinity(0, sizeof self, &self);
        team_options o; o.cpus = cpus.data(); o.width = w; ts.resize(team_storage_bytes(o));
        if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) return 2;
    }
    series_limits lim; lim.threads = w;
    constant_plan p;
    const double q0 = now();
    if (!constant_query(id, -64 * n, lim, series_switches{}, p).ok()) { printf("refused\n"); return 1; }
    const double qt = now() - q0;
    // the room: THP=1 an mmap with MADV_HUGEPAGE (as sbn4::region), prefaulted; else a vector (4 KiB pages)
    std::vector<uint8_t> vroom;
    struct span { uint8_t *p; size_t n; uint8_t *data() { return p; } size_t size() const { return n; } } room{nullptr, p.frame_bytes};
    if (getenv("THP") && atoi(getenv("THP"))) {
        void *m = mmap(nullptr, p.frame_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        madvise(m, p.frame_bytes, MADV_HUGEPAGE);
        room.p = static_cast<uint8_t *>(m);
        for (size_t i = 0; i < p.frame_bytes; i += 4096) room.p[i] = 0;
    } else {
        vroom.resize(p.frame_bytes);
        room.p = vroom.data();
    }
    std::vector<fp::limb> z(size_t(p.limbs));
    const exec e0{*new frame(room.data(), room.size()), tm ? team_view{tm, 0, w} : team_view{}};
    // the series of component 0 alone
    double ts0 = 0;
    if (!getenv("ONLY")) {
        frame f(room.data(), room.size());
        const exec e{f, e0.team};
        const series_plan &c = p.comp[0];
        std::vector<fp::limb> nb(c.n_room + 3), db(c.d_room + 3);
        value N{nb.data(), 0, 0, 0, 0}, D{db.data(), 0, 0, 0, 0};
        const double t0 = now();
        series_execute(c, e, N, D);
        ts0 = now() - t0;
    }
    frame f(room.data(), room.size());
    const double t0 = now();
    (void)constant_execute(p, exec{f, e0.team}, z.data());
    const double tc = now() - t0;
    printf("v4 w%u %s %.0e digits (%lld limbs): constant %.3f s = series %.3f + terminal %.3f (query %.1f ms, %u blocks, frame %.2f GB)\n",
           w, argv[2], digits, (long long)n, tc, ts0, tc - ts0, qt * 1e3, p.comp[0].blocks, p.frame_bytes / 1e9);
    if (tm) team_destroy(tm);
}
