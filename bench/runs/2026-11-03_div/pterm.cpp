// pi's terminal step by step (the public fp operations, as constant_execute runs them) after its series, and the series
// with switches from the environment (FRAC, MINL): args width digits
#include "api/fp.hpp"
#include "series/constant.hpp"
#include "series/engine.hpp"
#include "team/team.hpp"
#include "core/word.hpp"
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
static uint8_t *huge(size_t n) { void *m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); madvise(m, n, MADV_HUGEPAGE); for (size_t i = 0; i < n; i += 4096) static_cast<uint8_t *>(m)[i] = 0; return static_cast<uint8_t *>(m); }
static fp::fx as_fx(value &v) {
    const int64_t s = ((v.e2 % 64) + 64) % 64, q = (v.e2 - s) / 64;
    if (s) { const fp::limb top = v.p[v.n - 1] >> (64 - s); for (uint64_t i = v.n - 1; i > 0; --i) v.p[i] = v.p[i] << s | v.p[i - 1] >> (64 - s); v.p[0] <<= s; if (top) v.p[v.n++] = top; v.e2 -= s; }
    return fp::fx{v.p, q + int64_t(v.n), uint64_t(v.n) | (v.neg ? fp::sign_bit : 0)};
}
int main(int argc, char **argv) {
    const unsigned w = atoi(argv[1]);
    const int64_t n = int64_t(std::ceil(atof(argv[2]) * std::log2(10.0) / 64));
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
    series_switches sw;
    if (getenv("FRAC")) sw.block_fraction = atof(getenv("FRAC"));
    if (getenv("MINL")) sw.block_min_limbs = strtoull(getenv("MINL"), 0, 10);
    series_limits lim; lim.threads = w;
    constant_plan cp;
    if (!constant_query(constant_id::pi, -64 * n, lim, sw, cp).ok()) return 1;
    const series_plan &p = cp.comp[0];
    const size_t room_bytes = cp.frame_bytes + (size_t(4) << 30);
    uint8_t *room = huge(room_bytes);
    std::vector<core::limb> nb(p.n_room + 3), db(p.d_room + 3), q(size_t(cp.room[1]) + 8), y(size_t(cp.room[0]) + 8), r(size_t(cp.room[2]) + 8);
    value N{nb.data(), 0, 0, 0, 0}, D{db.data(), 0, 0, 0, 0};
    frame f(room, room_bytes);
    const exec e{f, tv};
    double t0 = now();
    series_execute(p, e, N, D);
    const double t_series = now() - t0;
    t0 = now();
    const fp::fx a = as_fx(D), b = as_fx(N);
    const double t_align = now() - t0;
    const fp::limb rl = 10005; const fp::fx x{&rl, 1, 1};
    fp::fxr yr{}, qr{}, rr{};
    t0 = now(); if (!fp::rsqrt(e, yr, y.data(), x, cp.op_leps[0]).ok()) return 3; const double t_rsqrt = now() - t0;
    t0 = now(); if (!fp::div(e, qr, q.data(), a, b, cp.op_leps[1]).ok()) return 4; const double t_div = now() - t0;
    t0 = now(); if (!fp::mul(e, rr, r.data(), fp::fx{q.data(), qr.e, qr.ns}, fp::fx{y.data(), yr.e, yr.ns}, cp.op_leps[2]).ok()) return 5; const double t_mul = now() - t0;
    t0 = now(); (void)core::mul_1(q.data(), r.data(), size_t(fp::len(rr.ns)), 4270934400ull); const double t_mul1 = now() - t0;
    printf("pi %s digits w%u (frac %.2f, min %llu): series %.3f s (%u blocks); terminal: align %.3f, rsqrt %.3f (%lld limbs), div %.3f (%lld), mul %.3f, mul_1 %.3f = %.3f s\n",
           argv[2], w, sw.block_fraction, (unsigned long long)sw.block_min_limbs, t_series, p.blocks, t_align, t_rsqrt,
           (long long)fp::len(yr.ns), t_div, (long long)fp::len(qr.ns), t_mul, t_mul1, t_align + t_rsqrt + t_div + t_mul + t_mul1);
    if (tm) team_destroy(tm);
}
