// A constant's value (constant_query + constant_execute: series and terminal) on a prefaulted THP frame, with the
// switches from the environment: LOADED (series_tree::loaded), GCD (series_tree::gcd), LEAF (series_tree::leaf, 0 auto),
// GCD_RULE (series_tree::gcd_rule), VEC (series_tree::gcd_vectors)
// args: width name digits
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
using namespace sbn4; using namespace sbn4::series;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv) {
    const unsigned w = unsigned(atoi(argv[1]));
    constant_id id = constant_id::pi;
    for (unsigned i = 0; i < constant_count; ++i) if (!strcmp(constant_name(constant_id(i)), argv[2])) id = constant_id(i);
    const int64_t n = int64_t(std::ceil(atof(argv[3]) * std::log2(10.0) / 64));
    team *tm = nullptr; std::vector<uint8_t> ts;
    if (w > 1) {
        std::vector<int> cpus;
        if (const char *env = getenv("SBN_PERF_CPUS")) for (const char *p = env; *p;) { const int a = int(strtol(p, (char **)&p, 10)); int b = a; if (*p == '-') ++p, b = int(strtol(p, (char **)&p, 10)); for (int c = a; c <= b; ++c) cpus.push_back(c); if (*p == ',') ++p; }
        cpus.resize(w);
        cpu_set_t self; CPU_ZERO(&self); CPU_SET(cpus[0], &self); sched_setaffinity(0, sizeof self, &self);
        team_options o; o.cpus = cpus.data(); o.width = w; ts.resize(team_storage_bytes(o));
        if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) return 2;
    }
    series_switches sw;
    if (getenv("LOADED")) sw.tree.loaded = uint8_t(atoi(getenv("LOADED")));
    if (getenv("GCD")) sw.tree.gcd = uint8_t(atoi(getenv("GCD")));
    if (getenv("LEAF")) sw.tree.leaf = uint32_t(atoi(getenv("LEAF")));
    if (getenv("GCD_RULE")) sw.tree.gcd_rule = uint8_t(atoi(getenv("GCD_RULE")));
    if (getenv("VEC")) sw.tree.gcd_vectors = uint8_t(atoi(getenv("VEC")));
    series_limits lim; lim.threads = w;
    constant_plan cp;
    const double q0 = now();
    if (!constant_query(id, -64 * n, lim, sw, cp).ok()) return 1;
    const double qt = now() - q0;
    const size_t bytes = cp.frame_bytes + 4096;
    auto *room = static_cast<uint8_t *>(mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    madvise(room, bytes, MADV_HUGEPAGE);
    for (size_t i = 0; i < bytes; i += 4096) room[i] = 0;
    std::vector<fp::limb> z(size_t(cp.limbs) + 8);
    frame f(room, bytes);
    const double t0 = now();
    const fp::fxr r = constant_execute(cp, exec{f, tm ? team_view{tm, 0, w} : team_view{}}, z.data());
    const double tc = now() - t0;
    uint64_t h = 1469598103934665603ull;
    for (int64_t i = 0; i < fp::len(r.ns); ++i) h = (h ^ z[size_t(i)]) * 1099511628211ull;
    printf("v4 w%u %s %s digits loaded %u gcd %u vectors %u leaf %u: %.3f s (query %.1f ms, %u blocks, frame %.2f GB, top %016llx)\n", w, argv[2], argv[3],
           cp.comp[0].sw.tree.loaded, cp.comp[0].sw.tree.gcd, cp.comp[0].sw.tree.gcd_vectors, cp.comp[0].sw.tree.leaf, tc, 1e3 * qt, cp.comp[0].blocks, cp.frame_bytes / 1e9,
           (unsigned long long)z[size_t(fp::len(r.ns)) - 1]);
    if (tm) team_destroy(tm);
}
