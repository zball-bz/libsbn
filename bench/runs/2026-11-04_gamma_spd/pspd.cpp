// gamma's parts at `digits` on `width` ranks (SBN_PERF_CPUS), the least of REPS: the queries (the whole, the harmonic
// sums', C's and ln n's series') and the executions (harmonic sums, C's series, ln n's, the fp value, the digits)
#include "series/catalog.hpp"
#include "series/constant.hpp"
#include "series/logn.hpp"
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
    const int64_t leps = -int64_t(std::ceil(double(digits) * 3.3219280948873623)) - 64;
    constant_plan p;
    if (!constant_query(constant_id::gamma, leps, lim, sw, p).ok()) return 1;
    digits_plan d;
    if (!constant_digits_query(constant_id::gamma, digits, lim, sw, d).ok()) return 1;
    // the sub-queries' inputs
    series_facts FC{}, FL{};
    series_analyze(bm_refinement(p.bm_n), FC);
    log_formula lf{};
    lf.n = p.bm_n, lf.count = 1, lf.d = 1, lf.term[0] = log_term{2, 1, int64_t(p.bm_m), 0, 0};
    const constant_formula cf = log_constant(lf);
    series_analyze(cf.term[0], FL);
    const size_t fb = std::max<size_t>(p.frame_bytes, d.frame_bytes);
    uint8_t *room = room_of(fb);
    std::vector<fp::limb> z(size_t(p.limbs) + 4);
    std::vector<uint8_t> out(d.layout.bytes);
    double t[10];
    for (double &x : t) x = 1e30;
    for (int r = 0; r < reps; ++r) {
        double a;
        { a = now(); constant_plan q; constant_query(constant_id::gamma, leps, lim, sw, q); t[0] = std::min(t[0], now() - a); }
        { a = now(); digits_plan q; constant_digits_query(constant_id::gamma, digits, lim, sw, q); t[1] = std::min(t[1], now() - a); }
        { a = now(); harmonic_plan q; harmonic_query(p.bm_n, p.h.terms, p.h.bits, lim, sw, q); t[2] = std::min(t[2], now() - a); }
        { a = now(); series_plan q; series_query(FC, p.comp[0].bits, lim, sw, q); t[3] = std::min(t[3], now() - a); }
        { a = now(); series_plan q; series_query(FL, p.comp[1].bits, lim, sw, q); t[4] = std::min(t[4], now() - a); }
        {
            frame f(room, fb);
            harmonic_value hv{{f.take<fp::limb>(p.h.room[0] + 1), 0, 0, 0, 0}, {f.take<fp::limb>(p.h.room[1] + 1), 0, 0, 0, 0},
                              {f.take<fp::limb>(p.h.room[2] + 1), 0, 0, 0, 0}, {f.take<fp::limb>(p.h.room[3] + 1), 0, 0, 0, 0}};
            a = now(); harmonic_execute(p.h, exec{f, tv}, hv); t[5] = std::min(t[5], now() - a);
        }
        for (unsigned c = 0; c < 2; ++c) {
            frame f(room, fb);
            const series_plan &sp = p.comp[c];
            value N{f.take<fp::limb>(sp.n_room + 3), 0, 0, 0, 0}, D{f.take<fp::limb>(sp.d_room + 3), 0, 0, 0, 0};
            a = now(); series_execute(sp, exec{f, tv}, N, D); t[6 + c] = std::min(t[6 + c], now() - a);
        }
        { frame f(room, fb); a = now(); constant_execute(p, exec{f, tv}, z.data()); t[8] = std::min(t[8], now() - a); }
        { frame f(room, fb); a = now(); constant_digits(d, exec{f, tv}, out.data()); t[9] = std::min(t[9], now() - a); }
    }
    const double rest = t[8] - t[5] - t[6] - t[7];
    std::printf("%7llu W%-2u query: all %.3f digits %.3f (harmonic %.3f C %.3f ln n %.3f) | run: harmonic %.3f C %.3f ln n %.3f "
                "terminal %.3f value %.3f digits %.3f ms\n", (unsigned long long)digits, w, t[0] * 1e3, t[1] * 1e3, t[2] * 1e3,
                t[3] * 1e3, t[4] * 1e3, t[5] * 1e3, t[6] * 1e3, t[7] * 1e3, rest * 1e3, t[8] * 1e3, t[9] * 1e3);
    if (tm) team_destroy(tm);
}
