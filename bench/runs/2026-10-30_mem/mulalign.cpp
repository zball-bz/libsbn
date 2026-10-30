// SPDX-License-Identifier: LGPL-3.0-or-later
// sbn4::mul / sqr (fresh calls) with r 64-byte aligned and 16 bytes past a line: median of 5 rounds of >= 200 us.
// usage: mulalign W CPU0,CPU1,... N...
#include "api/mul.hpp"
#include "region/region.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <vector>
using namespace sbn4;
static double now() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint64_t rnd() { rs ^= rs << 13, rs ^= rs >> 7, rs ^= rs << 17; return rs; }
template <class F> static double bench(F f) {
    f();
    size_t n = 1;
    for (;;) {
        const double t0 = now();
        for (size_t i = 0; i < n; ++i) f();
        const double t = now() - t0;
        if (t >= 2e5) break;
        n = std::max<size_t>(n + 1, size_t(double(n) * 2.4e5 / std::max(t, 1.0)));
    }
    double v[5];
    for (double &x : v) {
        const double t0 = now();
        for (size_t i = 0; i < n; ++i) f();
        x = (now() - t0) / double(n);
    }
    std::sort(v, v + 5);
    return v[2];
}
int main(int argc, char **argv) {
    const unsigned w = unsigned(std::atoi(argv[1]));
    std::vector<int> cpus;
    char *list = std::getenv("SBN_PERF_CPUS") ? std::getenv("SBN_PERF_CPUS") : argv[2];
    for (char *p = list; *p;) { cpus.push_back(int(std::strtol(p, &p, 10))); if (*p == ',') ++p; }
    cpus.resize(w);
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpus[0], &cs);
    sched_setaffinity(0, sizeof cs, &cs);
    region reg;
    region_options o;
    o.bytes = uint64_t(16) << 30;
    if (!reg.create(o).ok()) return 3;
    team *tm = nullptr;
    std::vector<uint8_t> store;
    if (w > 1) {
        team_options to;
        to.cpus = cpus.data();
        to.width = w;
        store.resize(team_storage_bytes(to));
        if (!team_prepare(&tm, to, store.data(), store.size()).ok()) return 4;
    }
    const exec ex{reg.stack(), team_view{tm, 0, tm ? w : 1u}};
    for (int i = 3; i < argc; ++i) {
        const size_t n = size_t(std::strtoull(argv[i], nullptr, 10));
        std::vector<limb> a(n), b(n), store_r(2 * n + 16);
        for (auto &v : a) v = rnd();
        for (auto &v : b) v = rnd();
        limb *r0 = store_r.data();
        while (uintptr_t(r0) & 63) ++r0;
        limb *r16 = r0 + 2;
        double t[4];
        t[0] = bench([&] { (void)mul(ex, r0, a.data(), n, b.data(), n); });
        t[1] = bench([&] { (void)mul(ex, r16, a.data(), n, b.data(), n); });
        t[2] = bench([&] { (void)sqr(ex, r0, a.data(), n); });
        t[3] = bench([&] { (void)sqr(ex, r16, a.data(), n); });
        std::printf("%u\t%zu\tmul %.0f %.0f\tsqr %.0f %.0f\n", w, n, t[0], t[1], t[2], t[3]);
        std::fflush(stdout);
    }
    if (tm) team_destroy(tm);
}
