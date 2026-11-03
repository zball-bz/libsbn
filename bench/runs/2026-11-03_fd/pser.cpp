// The series of a constant's first component alone (series_execute), timed once after the frame is prefaulted
// (THP), with the run's CLOCK_MONOTONIC window printed for perf (-k CLOCK_MONOTONIC); args: width name digits;
// env GCD, SHARED, LEAF, FORKS, LOADED, WORDS, DIFFS switch series_tree (default: the library's).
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
    const double tmain = now();
    const unsigned w = atoi(argv[1]);
    constant_id id = constant_id::pi;
    for (unsigned i = 0; i < constant_count; ++i) if (!strcmp(constant_name(constant_id(i)), argv[2])) id = constant_id(i);
    const double digits = atof(argv[3]);
    const int64_t n = int64_t(std::ceil(digits * std::log2(10.0) / 64));
    team *tm = nullptr; std::vector<uint8_t> ts;
    if (w > 1) {
        std::vector<int> cpus;
        if (const char *env = getenv("SBN_PERF_CPUS"))
            for (const char *p = env; *p;) {
                const int a = int(strtol(p, (char **)&p, 10)); int b = a;
                if (*p == '-') ++p, b = int(strtol(p, (char **)&p, 10));
                for (int c = a; c <= b; ++c) cpus.push_back(c);
                if (*p == ',') ++p;
            }
        cpus.resize(w);
        cpu_set_t self; CPU_ZERO(&self); CPU_SET(cpus[0], &self); sched_setaffinity(0, sizeof self, &self);
        team_options o; o.cpus = cpus.data(); o.width = w; ts.resize(team_storage_bytes(o));
        if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) return 2;
    }
    series_limits lim; lim.threads = w;
    series_switches sw;
    if (getenv("GCD")) sw.tree.gcd = uint8_t(atoi(getenv("GCD")));
    if (getenv("SHARED")) sw.tree.shared = uint8_t(atoi(getenv("SHARED")));
    if (getenv("LEAF")) sw.tree.leaf = uint32_t(atoi(getenv("LEAF")));
    if (getenv("FORKS")) sw.tree.forks = uint8_t(atoi(getenv("FORKS")));
    if (getenv("LOADED")) sw.tree.loaded = uint8_t(atoi(getenv("LOADED")));
    if (getenv("WORDS")) sw.tree.words = uint8_t(atoi(getenv("WORDS")));
    if (getenv("DIFFS")) sw.tree.diffs = uint8_t(atoi(getenv("DIFFS")));
    constant_plan p;
    if (!constant_query(id, -64 * n, lim, sw, p).ok()) { printf("refused\n"); return 1; }
    void *m = mmap(nullptr, p.frame_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    madvise(m, p.frame_bytes, MADV_HUGEPAGE);
    uint8_t *room = static_cast<uint8_t *>(m);
    for (size_t i = 0; i < p.frame_bytes; i += 4096) room[i] = 0;
    frame f(room, p.frame_bytes);
    const exec e{f, tm ? team_view{tm, 0, w} : team_view{}};
    const series_plan &c = p.comp[0];
    std::vector<fp::limb> nb(c.n_room + 3), db(c.d_room + 3);
    value N{nb.data(), 0, 0, 0, 0}, D{db.data(), 0, 0, 0, 0};
    const double t0 = now();
    series_execute(c, e, N, D);
    const double t1 = now();
    printf("v4 w%u %s %.0e digits: series %.3f s (%u blocks, %llu terms, frame %.2f GB) window %.6f %.6f (from main %.3f %.3f)\n", w, argv[2],
           digits, t1 - t0, c.blocks, (unsigned long long)(c.end - c.F.term.begin), p.frame_bytes / 1e9, t0, t1, t0 - tmain, t1 - tmain);
    if (tm) team_destroy(tm);
}
