// pi's series at 1e9 with the instrumented engine and chain: per width the merges' and serial subtrees' summed walls
#include "series/constant.hpp"
#include "series/engine.hpp"
#include "team/team.hpp"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <sched.h>
#include <sys/mman.h>
#include <vector>
namespace sbn4::series {
extern std::atomic<uint64_t> probe_merge_ns[17], probe_serial_ns[17], probe_serial_max[17], probe_fork_ns[17], probe_merge_cnt[17];
extern uint64_t probe_chain[8];
extern uint64_t probe_lo, probe_bailey;
extern std::atomic<uint64_t> probe_forced;
}
using namespace sbn4; using namespace sbn4::series;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint8_t *huge(size_t n) { void *m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); madvise(m, n, MADV_HUGEPAGE); for (size_t i = 0; i < n; i += 4096) static_cast<uint8_t *>(m)[i] = 0; return static_cast<uint8_t *>(m); }
int main(int argc, char **argv) {
    const unsigned w = atoi(argv[1]);
    const constant_id id = constant_id(atoi(argv[3]));
    const int64_t n = int64_t(std::ceil(atof(argv[2]) * std::log2(10.0) / 64));
    if (getenv("LO")) probe_lo = strtoull(getenv("LO"), 0, 10);
    if (getenv("BAILEY")) probe_bailey = strtoull(getenv("BAILEY"), 0, 10);
    team *tm = nullptr; std::vector<uint8_t> ts;
    if (w > 1) {
        std::vector<int> cpus;
        if (const char *env = getenv("SBN_PERF_CPUS")) for (const char *p = env; *p;) { const int a = int(strtol(p, (char **)&p, 10)); int b = a; if (*p == '-') ++p, b = int(strtol(p, (char **)&p, 10)); for (int c = a; c <= b; ++c) cpus.push_back(c); if (*p == ',') ++p; }
        cpus.resize(w);
        cpu_set_t self; CPU_ZERO(&self); CPU_SET(cpus[0], &self); sched_setaffinity(0, sizeof self, &self);
        team_options o; o.cpus = cpus.data(); o.width = w; ts.resize(team_storage_bytes(o));
        if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) return 2;
    }
    const team_view tv = tm ? team_view{tm, 0, w} : team_view{};
    series_limits lim; lim.threads = w;
    series_switches sw;
    if (getenv("ROUTE")) sw.tree.route = merge_route(atoi(getenv("ROUTE")));
    if (getenv("LEAF")) sw.tree.leaf = atoi(getenv("LEAF"));
    if (getenv("GCD")) sw.tree.gcd = uint8_t(atoi(getenv("GCD")));
    if (getenv("FRAC")) sw.block_fraction = atof(getenv("FRAC"));
    if (getenv("MINL")) sw.block_min_limbs = strtoull(getenv("MINL"), 0, 10);
    constant_plan cp;
    if (!constant_query(id, -64 * n, lim, sw, cp).ok()) return 1;
    const series_plan &p = cp.comp[0];
    const size_t room_bytes = cp.frame_bytes + (size_t(4) << 30);
    uint8_t *room = huge(room_bytes);
    std::vector<core::limb> nb(p.n_room + 3), db(p.d_room + 3);
    value N{nb.data(), 0, 0, 0, 0}, D{db.data(), 0, 0, 0, 0};
    frame f(room, room_bytes);
    const exec e{f, tv};
    const double t0 = now();
    series_execute(p, e, N, D);
    const double ts_ = now() - t0;
    printf("%s %s w%u (gcd %u, loaded %u): series %.3f s, %u blocks; N %llu D %llu limbs\n", constant_name(id), argv[2], w, p.sw.tree.gcd, p.sw.tree.loaded, ts_, p.blocks, (unsigned long long)N.n, (unsigned long long)D.n);
    for (unsigned k = 1; k <= 16; ++k)
        if (probe_merge_cnt[k] || probe_serial_ns[k])
            printf("  width %2u: merges %5llu, sum %.3f s (/%u ranks' parts = %.3f wall); forks %.3f s; serial subtrees sum %.3f s, max %.3f s\n", k,
                   (unsigned long long)probe_merge_cnt[k].load(), 1e-9 * probe_merge_ns[k], w / k, 1e-9 * probe_merge_ns[k] / (w / k), 1e-9 * probe_fork_ns[k],
                   1e-9 * probe_serial_ns[k], 1e-9 * probe_serial_max[k]);
    const char *nm[8] = {"block trees", "N first product", "compact", "D product", "assign D", "N second product", "window+sum", "truncate+release"};
    for (unsigned k = 0; k < 8; ++k) printf("  chain %-17s %.3f s\n", nm[k], 1e-9 * probe_chain[k]);
    if (tm) team_destroy(tm);
}
