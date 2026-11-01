// scratch: team phase profile of plan/gcd.cpp's instrumented copy (instrument.py + inst2.py + inst3.py; tools/mkprof.sh)
// usage: SBN_PERF_CPUS=... gcdprofY N [R]  (NOWARM: no warm-up call); the team on those CPUs, the caller on the first
#include "plan/gcd.hpp"
#include "team/team.hpp"
#include <sched.h>
#include <sstream>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
#include <x86intrin.h>
namespace sbn4::plan {
struct gprof_t { uint64_t t[16][48]; uint64_t c[16][48]; };
extern gprof_t gprof;

extern uint64_t g_steps[48];
extern uint64_t gx[4][48], gxc[48], gmac[16], gmacc[16];
struct pf_t { double fw_wall[16], fw_ideal[16], fw_calls[16], mc_wall[16], mc_P[16], mc_E[16], mc_busyP[16], mc_busyE[16],
  mc_calls[16], w1_prod[16], w1_emit[16], prep[16]; };
extern pf_t pf;
void gprof_levels(size_t N, const tuning &tu);
}
using limb = uint64_t;
extern "C" { uint64_t sbn4_ntt48_trace[64][8]; int sbn4_ntt48_knob[24]; }
static uint64_t seed = 0x51ed27a1;
static limb rnd() { seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17; return seed; }
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
static const char *names[] = {"leafE", "leafA", "stepE", "stepA", "adj1", "adj2", "apply", "compE", "compA", "copy", "outer", "first", "trailE"};
int main(int argc, char **argv) {
    using namespace sbn4; using namespace sbn4::plan;
    const size_t N = strtoull(argv[1], 0, 0);
    const unsigned R = argc > 2 ? atoi(argv[2]) : 1;
    const bool lv = argc > 3;
    const tuning &tu = default_tuning();

    if (lv) plan::gprof_levels(N, tu);
    std::vector<limb> a(N), b(N), g(N + 4);
    // SBN_PERF_CPUS (scratch team variant): a team on those CPUs, the caller on the first
    std::vector<int> cpus;
    if (getenv("SBN_PERF_CPUS")) { std::istringstream in(getenv("SBN_PERF_CPUS")); std::string it; while (std::getline(in, it, ',')) cpus.push_back(atoi(it.c_str())); }
    team *tm = nullptr;
    if (cpus.size() > 1) {
        cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cpus[0], &cs); sched_setaffinity(0, sizeof cs, &cs);
        team_options o; o.cpus = cpus.data(); o.width = unsigned(cpus.size());
        const size_t tb = team_storage_bytes(o); void *ts = std::aligned_alloc(4096, (tb + 4095) & ~size_t(4095));
        if (!team_prepare(&tm, o, ts, tb).ok()) return 2;
    }
    const unsigned W = tm ? unsigned(cpus.size()) : 1;
    plan::gcd_plan p{};
    if (!plan::gcd_query(N, N, mul_limits{0, W}, p, tu).ok()) return 1;
    std::vector<uint8_t> work(p.frame_bytes + 4096);
    // calibrate rdtsc
    double t0 = now(); uint64_t c0 = __rdtsc();
    volatile double x = 0; for (int i = 0; i < 20000000; ++i) x += i;
    const double ghz = double(__rdtsc() - c0) / (now() - t0);
    double total = 0;
    for (unsigned r = getenv("NOWARM") ? 1u : 0u; r < R + 1; ++r) {
        for (size_t i = 0; i < N; ++i) a[i] = rnd(), b[i] = rnd();
        a[N - 1] |= limb(1) << 63, b[N - 1] |= limb(1) << 63;
        if (r == 1) std::memset(&plan::gprof, 0, sizeof plan::gprof), std::memset(plan::g_steps, 0, sizeof plan::g_steps), std::memset(plan::gx, 0, sizeof plan::gx), std::memset(plan::gxc, 0, sizeof plan::gxc), std::memset(plan::gmac, 0, sizeof plan::gmac), std::memset(plan::gmacc, 0, sizeof plan::gmacc), std::memset(&plan::pf, 0, sizeof plan::pf);
        frame f(work.data(), work.size());
        const exec e{f, tm ? team_all(tm) : team_view{}};
        const double s = now();
        plan::gcd_execute(p, e, g.data(), a.data(), b.data(), tu);
        if (r) total += now() - s;
    }
    std::printf("N=%zu total %.2f ms/call (tsc %.3f GHz)\n", N, total / R / 1e6, ghz);
    std::printf("%-7s", "bin");
    for (unsigned ph = 0; ph < 13; ++ph) std::printf("%9s", names[ph]);
    std::printf("%9s\n", "sum");
    double col[13] = {};
    for (unsigned bin = 0; bin < 48; ++bin) {
        double row = 0; bool any = false;
        for (unsigned ph = 0; ph < 13; ++ph) any |= plan::gprof.c[ph][bin] != 0;
        if (!any) continue;
        std::printf("2^%-5u", bin);
        for (unsigned ph = 0; ph < 13; ++ph) {
            const double ms = plan::gprof.t[ph][bin] / ghz / 1e6 / R;
            col[ph] += ms, row += ms;
            std::printf("%9.2f", ms);
        }
        std::printf("%9.2f %6llu\n", row, (unsigned long long)(plan::g_steps[bin] / R));
    }
    std::printf("%-7s", "sum");
    double all = 0;
    for (unsigned ph = 0; ph < 13; ++ph) std::printf("%9.2f", col[ph]), all += col[ph];
    std::printf("%9.2f\n", all);
    std::printf("per-call us (calls):\n");
    for (unsigned bin = 0; bin < 48; ++bin) {
        bool any = false;
        for (unsigned ph = 0; ph < 13; ++ph) any |= plan::gprof.c[ph][bin] != 0;
        if (!any) continue;
        std::printf("2^%-5u", bin);
        for (unsigned ph = 0; ph < 13; ++ph) {
            const uint64_t c = plan::gprof.c[ph][bin] / R;
            if (c) std::printf(" %7.1f(%5llu)", plan::gprof.t[ph][bin] / ghz / 1e3 / R / c, (unsigned long long)c); else std::printf(" %14s", "-");
        }
        std::printf("\n");
    }
    std::printf("%-7s", "calls");
    for (unsigned ph = 0; ph < 13; ++ph) { uint64_t c = 0; for (unsigned b2 = 0; b2 < 48; ++b2) c += plan::gprof.c[ph][b2]; std::printf("%9llu", (unsigned long long)(c / R)); }
    std::printf("\n");

    {   // the PQ16 dot tasks by result length; the NTT48 dots by primes
        double T = 0, L = 0, I = 0;
        std::printf("pq16 tasks: bin  calls  tasks_ms  tails_ms  idle_bound_ms  tails/call\n");
        for (unsigned b2 = 0; b2 < 48; ++b2) if (plan::gxc[b2]) {
            const double t = plan::gx[0][b2] / ghz / 1e6 / R, l = plan::gx[1][b2] / ghz / 1e6 / R, i = plan::gx[2][b2] / ghz / 1e6 / R;
            T += t, L += l, I += i;
            std::printf("  2^%-3u %7llu %9.2f %9.2f %9.2f %5.2f\n", b2, (unsigned long long)(plan::gxc[b2] / R), t, l, i, double(plan::gx[3][b2]) / plan::gxc[b2]);
        }
        std::printf("  all  %9.2f %9.2f %9.2f\n", T, L, I);
        double M = 0;
        for (unsigned np = 0; np < 16; ++np) if (plan::gmacc[np]) { const double t = plan::gmac[np] / ghz / 1e6 / R; M += t; std::printf("ntt48 np %2u: %6llu calls %9.2f ms\n", np, (unsigned long long)(plan::gmacc[np] / R), t); }
        std::printf("ntt48 all %9.2f ms\n", M);
    }

    {   // the NTT48 forwards and dots by primes (ms per call of the GCD)
        const double k = 1.0 / ghz / 1e6 / R;
        double S[11] = {};
        std::printf("np | fwd calls wall ideal8 | mac calls wall  P  E  serial  busyP busyE ideal8 | W1 prod emit | glue\n");
        for (unsigned np = 4; np <= 10; ++np) {
            const auto &q = plan::pf;
            if (!q.fw_calls[np] && !q.mc_calls[np]) continue;
            const double fw = q.fw_wall[np] * k, fi = q.fw_ideal[np] * k, mw = q.mc_wall[np] * k, P = q.mc_P[np] * k, E = q.mc_E[np] * k;
            const double bp = q.mc_busyP[np] * k, be = q.mc_busyE[np] * k, ser = mw - P - E;
            const double mi = P > 0 ? bp / 8 + be / 8 + ser : mw, w1p = q.w1_prod[np] * k, w1e = q.w1_emit[np] * k;
            const double glue = plan::gmac[np] / ghz / 1e6 / R - fw - mw;
            std::printf("%2u | %5.0f %8.2f %8.2f | %5.0f %8.2f %8.2f %8.2f %7.2f %8.2f %8.2f %8.2f | %8.2f %8.2f | %7.2f\n", np,
                        q.fw_calls[np] / R, fw, fi, q.mc_calls[np] / R, mw, P, E, ser, bp, be, mi, w1p, w1e, glue);
            S[0] += fw, S[1] += fi, S[2] += mw, S[3] += P, S[4] += E, S[5] += ser, S[6] += bp, S[7] += be, S[8] += mi, S[9] += w1p + w1e, S[10] += glue;
        }
        { double pp = 0; for (unsigned np = 0; np < 16; ++np) pp += plan::pf.prep[np] * k; std::printf("prepare %.2f ms\n", pp); }
        std::printf("all | fwd %.2f ideal %.2f | mac %.2f P %.2f E %.2f serial %.2f busyP %.2f busyE %.2f ideal %.2f | W1 mac parts %.2f | glue %.2f\n",
                    S[0], S[1], S[2], S[3], S[4], S[5], S[6], S[7], S[8], S[9], S[10]);
    }
}
