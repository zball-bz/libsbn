// (2026-11-04_gamma_n: GAMMA_N=n forces Brent-McMillan's n, series_switches::gamma_n)
// gamma's fp value at `digits` on `width` ranks (SBN_PERF_CPUS): constant_query + constant_execute on a prefaulted
// MADV_HUGEPAGE frame (as 2026-11-02_1e9's pbin2), the harmonic sums' share (PARTS=1: harmonic_execute alone first),
// the decimal digits' last ten against a check (DIGITS=1: constant_digits, untimed)
#include "series/constant.hpp"
#include "team/team.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sched.h>
#include <string>
#include <vector>
#include <sys/mman.h>
using namespace sbn4; using namespace sbn4::series;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint8_t *room_of(size_t bytes) {
    void *m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    madvise(m, bytes, MADV_HUGEPAGE);
    uint8_t *p = static_cast<uint8_t *>(m);
    for (size_t i = 0; i < bytes; i += 4096) p[i] = 0;
    return p;
}
int main(int argc, char **argv) {
    const unsigned w = unsigned(atoi(argv[1]));
    const uint64_t digits = strtoull(argv[2], nullptr, 10);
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
        if (cpus.size() < w) return 3;
        cpus.resize(w);
        cpu_set_t self; CPU_ZERO(&self); CPU_SET(cpus[0], &self); sched_setaffinity(0, sizeof self, &self);
        team_options o; o.cpus = cpus.data(); o.width = w; ts.resize(team_storage_bytes(o));
        if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) return 2;
    }
    const team_view tv = tm ? team_view{tm, 0, w} : team_view{};
    series_limits lim; lim.threads = w;
    if (getenv("DIGITS")) {
        digits_plan d;
        if (!constant_digits_query(constant_id::gamma, digits, lim, series_switches{}, d).ok()) return 1;
        uint8_t *room = room_of(d.frame_bytes);
        std::vector<uint8_t> out(d.layout.bytes);
        frame f(room, d.frame_bytes);
        const plan::format_result r = constant_digits(d, exec{f, tv}, out.data());
        const std::string frac(out.begin() + long(d.layout.integer_digits), out.begin() + long(d.layout.integer_digits + r.fraction_digits));
        std::printf("digits %llu proven %llu last10 %s\n", (unsigned long long)digits, (unsigned long long)r.fraction_digits,
                    frac.substr(frac.size() >= 10 ? frac.size() - 10 : 0).c_str());
        if (tm) team_destroy(tm);
        return 0;
    }
    const int64_t leps = -int64_t(std::ceil(double(digits) * 3.3219280948873623)) - 64;
    const double q0 = now();
    constant_plan p;
    series_switches sw;
    if (getenv("GAMMA_N")) sw.gamma_n = strtoull(getenv("GAMMA_N"), nullptr, 10);
    if (!constant_query(constant_id::gamma, leps, lim, sw, p).ok()) { std::printf("refused\n"); return 1; }
    const double qt = now() - q0;
    uint8_t *room = room_of(p.frame_bytes);
    if (getenv("THPCHECK")) {   // the frame's huge pages after the prefault
        FILE *f = std::fopen("/proc/self/smaps_rollup", "r");
        char line[256];
        while (f && std::fgets(line, sizeof line, f))
            if (!std::strncmp(line, "AnonHugePages:", 14)) std::printf("frame %.1f MiB, %s", double(p.frame_bytes) / 1048576.0, line);
        if (f) std::fclose(f);
    }
    double th = 0, tser[2] = {0, 0};
    if (getenv("PARTS")) {   // the harmonic sums, C's series and ln n's series alone, each on the whole team
        {
            frame f(room, p.frame_bytes);
            harmonic_value hv{{f.take<fp::limb>(p.h.room[0] + 1), 0, 0, 0, 0}, {f.take<fp::limb>(p.h.room[1] + 1), 0, 0, 0, 0},
                              {f.take<fp::limb>(p.h.room[2] + 1), 0, 0, 0, 0}};
            const double a = now();
            harmonic_execute(p.h, exec{f, tv}, hv);
            th = now() - a;
        }
        for (unsigned c = 0; c < 2; ++c) {
            frame f(room, p.frame_bytes);
            const series_plan &sp = p.comp[c];
            value N{f.take<fp::limb>(sp.n_room + 3), 0, 0, 0, 0}, D{f.take<fp::limb>(sp.d_room + 3), 0, 0, 0, 0};
            const double a = now();
            series_execute(sp, exec{f, tv}, N, D);
            tser[c] = now() - a;
        }
        std::printf("parts: harmonic %.3f s, C %.3f s (%llu terms), ln n %.3f s\n", th, tser[0],
                    (unsigned long long)p.comp[0].end, tser[1]);
    }
    std::vector<fp::limb> z(size_t(p.limbs) + 4);
    frame f(room, p.frame_bytes);
    const double a = now();
    const fp::fxr r = constant_execute(p, exec{f, tv}, z.data());
    const double tx = now() - a;
    std::printf("gamma %llu digits W%u: query %.4f s execute %.3f s (harmonic alone %.3f s) n %llu N %llu blocks %u "
                "frame %.1f MiB e %lld\n", (unsigned long long)digits, w, qt, tx, th, (unsigned long long)p.bm_n,
                (unsigned long long)p.h.terms, p.h.blocks, double(p.frame_bytes) / 1048576.0, (long long)r.e);
    if (tm) team_destroy(tm);
    return 0;
}
