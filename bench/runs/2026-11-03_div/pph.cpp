// a team Bailey product's phases (knob 15: 2 rows alone, 1 rows and tile, 0 the whole product) at n x n on W ranks
// args: W n...
#include "plan/ntt48.hpp"
#include "team/team.hpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <sched.h>
#include <sys/mman.h>
#include <vector>
extern "C" { uint64_t sbn4_ntt48_trace[64][8]; int sbn4_ntt48_knob[24]; }
using namespace sbn4; using namespace sbn4::plan;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint8_t *huge(size_t n) { void *m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); madvise(m, n, MADV_HUGEPAGE); for (size_t i = 0; i < n; i += 4096) static_cast<uint8_t *>(m)[i] = 0; return static_cast<uint8_t *>(m); }
int main(int argc, char **argv) {
    const unsigned w = atoi(argv[1]);
    std::vector<int> cpus;
    if (const char *env = getenv("SBN_PERF_CPUS")) for (const char *p = env; *p;) { const int a = int(strtol(p, (char **)&p, 10)); int b = a; if (*p == '-') ++p, b = int(strtol(p, (char **)&p, 10)); for (int c = a; c <= b; ++c) cpus.push_back(c); if (*p == ',') ++p; }
    cpus.resize(w);
    cpu_set_t self; CPU_ZERO(&self); CPU_SET(cpus[0], &self); sched_setaffinity(0, sizeof self, &self);
    team_options o; o.cpus = cpus.data(); o.width = w; std::vector<uint8_t> ts(team_storage_bytes(o));
    team *tm = nullptr;
    if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) return 2;
    const team_view tv{tm, 0, w};
    for (int i = 2; i < argc; ++i) {
        const size_t n = strtoull(argv[i], 0, 10);
        ntt48_limits l; l.threads = w;
        ntt48_plan p;
        if (!ntt48_query(n, n, false, l, p).ok()) return 3;
        const size_t room = p.table_bytes + p.work_bytes + p.work_alignment + (1 << 20);
        uint8_t *mem = huge(room);
        std::vector<core::limb> a(n), b(n), r(2 * n);
        uint64_t z = 5;
        for (auto *v : {&a, &b}) for (auto &x : *v) { z ^= z << 13; z ^= z >> 7; z ^= z << 17; x = z; }
        frame f(mem, room);
        frame tf(f.take(p.table_bytes, 64), p.table_bytes);
        const void *h = ntt48_prepare(p, tf, tv);
        void *work = f.take(p.work_bytes, p.work_alignment < 64 ? 64 : p.work_alignment);
        double t[3];
        for (int k : {2, 1, 0}) {
            sbn4_ntt48_knob[15] = k;
            ntt48_execute(p, h, r.data(), a.data(), b.data(), work, tv);
            double best = 1e9;
            for (int rep = 0; rep < 3; ++rep) { const double t0 = now(); ntt48_execute(p, h, r.data(), a.data(), b.data(), work, tv); best = std::min(best, now() - t0); }
            t[k] = best;
        }
        sbn4_ntt48_knob[15] = 0;
        printf("w%u n %9zu (np %u %s w%u): rows %.2f ms, tile %.2f ms, fused irow+emit %.2f ms; whole %.2f ms (tile %.0f %%)\n", w, n, p.np, p.flat ? "Flat" : "Bailey", p.width,
               1e3 * t[2], 1e3 * (t[1] - t[2]), 1e3 * (t[0] - t[1]), 1e3 * t[0], 100 * (t[1] - t[2]) / t[0]);
        munmap(mem, room);
    }
    team_destroy(tm);
}
