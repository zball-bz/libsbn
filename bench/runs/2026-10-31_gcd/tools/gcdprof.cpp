// scratch: phase profile of plan/gcd.cpp's instrumented copy
#include "plan/gcd.hpp"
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
void gprof_levels(size_t N, const tuning &tu);
}
using limb = uint64_t;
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
    plan::gcd_plan p{};
    if (!plan::gcd_query(N, N, mul_limits{0, 1}, p, tu).ok()) return 1;
    std::vector<uint8_t> work(p.frame_bytes + 4096);
    // calibrate rdtsc
    double t0 = now(); uint64_t c0 = __rdtsc();
    volatile double x = 0; for (int i = 0; i < 20000000; ++i) x += i;
    const double ghz = double(__rdtsc() - c0) / (now() - t0);
    double total = 0;
    for (unsigned r = 0; r < R + 1; ++r) {
        for (size_t i = 0; i < N; ++i) a[i] = rnd(), b[i] = rnd();
        a[N - 1] |= limb(1) << 63, b[N - 1] |= limb(1) << 63;
        if (r == 1) std::memset(&plan::gprof, 0, sizeof plan::gprof), std::memset(plan::g_steps, 0, sizeof plan::g_steps);
        frame f(work.data(), work.size());
        const exec e{f};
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
}
