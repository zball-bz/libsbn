// gamma at `digits` on `width` ranks (SBN_PERF_CPUS): the least of REPS of the harmonic sums alone, of the fp value
// (constant_execute) and of the decimal digits (constant_digits, with its own query outside the time)
#include "series/constant.hpp"
#include "team/team.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <sched.h>
#include <sys/mman.h>
#include <vector>
using namespace sbn4; using namespace sbn4::series;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint8_t *room_of(size_t n) { void *m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); madvise(m, n, MADV_HUGEPAGE); for (size_t i = 0; i < n; i += 4096) static_cast<uint8_t *>(m)[i] = 0; return static_cast<uint8_t *>(m); }
int main(int argc, char **argv) {
    const unsigned w = unsigned(atoi(argv[1]));
    const uint64_t digits = strtoull(argv[2], nullptr, 10);
    const int reps = argc > 3 ? atoi(argv[3]) : 5;
    team *tm = nullptr; std::vector<uint8_t> ts; std::vector<int> cpus;
    if (const char *env = getenv("SBN_PERF_CPUS"))
        for (const char *p = env; *p;) { const int a = int(strtol(p, (char **)&p, 10)); int b = a; if (*p == '-') ++p, b = int(strtol(p, (char **)&p, 10)); for (int c = a; c <= b; ++c) cpus.push_back(c); if (*p == ',') ++p; }
    if (w > 1) {
        cpus.resize(w);
        cpu_set_t self; CPU_ZERO(&self); CPU_SET(cpus[0], &self); sched_setaffinity(0, sizeof self, &self);
        team_options o; o.cpus = cpus.data(); o.width = w; ts.resize(team_storage_bytes(o));
        if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) return 2;
    }
    const team_view tv = tm ? team_view{tm, 0, w} : team_view{};
    series_limits lim; lim.threads = w;
    series_switches sw;
    if (getenv("TREE")) sw.harmonic_tree = uint8_t(atoi(getenv("TREE")));
    const int64_t leps = -int64_t(std::ceil(double(digits) * 3.3219280948873623)) - 64;
    constant_plan p;
    if (!constant_query(constant_id::gamma, leps, lim, sw, p).ok()) return 1;
    digits_plan d;
    if (!constant_digits_query(constant_id::gamma, digits, lim, sw, d).ok()) return 1;
    const size_t fb = std::max<size_t>(p.frame_bytes, d.frame_bytes);
    uint8_t *room = room_of(fb);
    std::vector<fp::limb> z(size_t(p.limbs) + 4);
    std::vector<uint8_t> out(d.layout.bytes);
    double th = 1e30, tv_ = 1e30, td = 1e30, tq = 1e30;
    for (int r = 0; r < reps; ++r) {
        {
            frame f(room, fb);
            harmonic_value hv{{f.take<fp::limb>(p.h.room[0] + 1), 0, 0, 0, 0}, {f.take<fp::limb>(p.h.room[1] + 1), 0, 0, 0, 0},
                              {f.take<fp::limb>(p.h.room[2] + 1), 0, 0, 0, 0}, {f.take<fp::limb>(p.h.room[3] + 1), 0, 0, 0, 0}};
            const double a = now(); harmonic_execute(p.h, exec{f, tv}, hv); th = std::min(th, now() - a);
        }
        { frame f(room, fb); const double a = now(); constant_execute(p, exec{f, tv}, z.data()); tv_ = std::min(tv_, now() - a); }
        { frame f(room, fb); const double a = now(); constant_digits(d, exec{f, tv}, out.data()); td = std::min(td, now() - a); }
        { const double a = now(); digits_plan d2; constant_digits_query(constant_id::gamma, digits, lim, sw, d2); tq = std::min(tq, now() - a); }
    }
    std::printf("%8llu digits W%-2u: harmonic %8.3f ms, value %8.3f ms, digits %8.3f ms + query %6.3f ms (blocks %u, frame %.1f MiB)\n",
                (unsigned long long)digits, w, th * 1e3, tv_ * 1e3, td * 1e3, tq * 1e3, p.h.blocks, p.frame_bytes / 1048576.0);
    if (tm) team_destroy(tm);
}
