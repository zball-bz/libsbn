// probe: sbn4::mul n x n against sbn4::mulmid (2n-1) x n through the public calls on one region and one team (as the
// bh drivers: region value stack, a process team's first WIDTH ranks), calls alternating, 4 operand sets in turn;
// median ns per call of REPS each.
//   apiprobe N WIDTH REPS        CPUs from SBN_PERF_CPUS
#include "api/mul.hpp"
#include "api/mulmid.hpp"
#include "region/region.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <sched.h>
#include <vector>
using sbn4::core::limb;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return double(t.tv_sec) * 1e9 + double(t.tv_nsec); }
static std::vector<int> cpulist(const char *s) {
    std::vector<int> v;
    while (*s) { char *e; long a = strtol(s, &e, 10), b = a; if (*e == '-') b = strtol(e + 1, &e, 10); for (long c = a; c <= b; ++c) v.push_back(int(c)); s = *e == ',' ? e + 1 : e; }
    return v;
}
int main(int argc, char **argv) {
    const size_t n = strtoull(argv[1], nullptr, 10), an = 2 * n - 1, bn = n;
    const unsigned width = unsigned(atoi(argv[2])), reps = unsigned(atoi(argv[3]));
    const int only = argc > 4 ? atoi(argv[4]) : 2;   // 0 mul alone, 1 mulmid alone, 2 alternating
    const char *env = getenv("SBN_PERF_CPUS");
    std::vector<int> cpus = cpulist(env && *env ? env : "3");
    cpus.resize(width);
    cpu_set_t self; CPU_ZERO(&self); CPU_SET(cpus[0], &self); sched_setaffinity(0, sizeof self, &self);
    sbn4::team *t = nullptr;
    sbn4::team_options o; o.cpus = cpus.data(); o.width = width;
    std::vector<uint8_t> store(sbn4::team_storage_bytes(o));
    if (width > 1 && !sbn4::team_prepare(&t, o, store.data(), store.size()).ok()) return 1;
    sbn4::region reg;
    sbn4::region_options ro; ro.bytes = uint64_t(16) << 30;
    if (!reg.create(ro).ok()) return 2;
    const sbn4::exec e{reg.stack(), sbn4::team_view{t, 0, width}};
    constexpr int SETS = 4;
    std::vector<std::vector<limb>> A(SETS, std::vector<limb>(an)), B(SETS, std::vector<limb>(bn));
    uint64_t x = 0x9e3779b97f4a7c15ull ^ n;
    for (auto &v : A) for (auto &w : v) x ^= x << 13, x ^= x >> 7, x ^= x << 17, w = x;
    for (auto &v : B) for (auto &w : v) x ^= x << 13, x ^= x >> 7, x ^= x << 17, w = x;
    std::vector<limb> r(an + bn + 8);
    std::vector<double> tm, tmid;
    for (unsigned k = 0; k < reps + 2; ++k) {
        const int s = int(k % SETS);
        double t0 = now();
        if (only != 1 && sbn4::mul(e, r.data(), A[s].data() + (an - bn), bn, B[s].data(), bn).c != sbn4::code::ok) return 3;
        double t1 = now();
        if (only != 0 && sbn4::mulmid(e, r.data(), A[s].data(), an, B[s].data(), bn).c != sbn4::code::ok) return 4;
        double t2 = now();
        if (k >= 2) tm.push_back(t1 - t0), tmid.push_back(t2 - t1);
    }
    std::sort(tm.begin(), tm.end());
    std::sort(tmid.begin(), tmid.end());
    const double m = tm[tm.size() / 2], d = tmid[tmid.size() / 2];
    if (only == 0) std::printf("n %8zu W%-2u: mul n x n alone %9.1f us\n", n, width, m / 1e3);
    else if (only == 1) std::printf("n %8zu W%-2u: mulmid alone %9.1f us\n", n, width, d / 1e3);
    else std::printf("n %8zu W%-2u: mul n x n %9.1f us  mulmid %9.1f us  mid/mul %.3f\n", n, width, m / 1e3, d / 1e3, d / m);
    if (t) sbn4::team_destroy(t);
}
