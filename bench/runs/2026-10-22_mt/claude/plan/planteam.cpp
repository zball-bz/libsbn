// SPDX-License-Identifier: LGPL-3.0-or-later
// Diagnostic (not acceptance): plan::mul (W1) against plan::mul_team (WN) as fresh calls back to back, each call the
// whole route (tables, scratch, execute) on 4 rotating inputs, alternating W1 and WN per sample. Prints the median
// ns per call of each and their ratio. Link with build/native/libsbn4.a.
//
//   planteam CPUS mul|sqr N1 [N2 ...]
//   planteam CPUS lo N1 [N2 ...]     the fold's mullo alone (k = 2n - ring), W1 and WN, regions per call, the route
//                                    of its top product (Mulders p x p or the full k x k)
#include "plan/fold.hpp"
#include "plan/mul.hpp"
#include "region/region.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <random>
#include <sched.h>
#include <string>
#include <vector>
#include <x86intrin.h>

using namespace sbn4;
using core::limb;

static std::vector<int> cpulist(const char *s) {
    std::vector<int> out;
    std::string str(s);
    size_t i = 0;
    while (i < str.size()) {
        size_t j = str.find(',', i);
        std::string part = str.substr(i, j == std::string::npos ? std::string::npos : j - i);
        size_t d = part.find('-');
        int lo = atoi(part.c_str()), hi = d == std::string::npos ? lo : atoi(part.c_str() + d + 1);
        for (int c = lo; c <= hi; ++c) out.push_back(c);
        if (j == std::string::npos) break;
        i = j + 1;
    }
    return out;
}

static double now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return double(t.tv_sec) * 1e9 + double(t.tv_nsec);
}

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    const std::vector<int> cpus = cpulist(argv[1]);
    const bool square = !std::strcmp(argv[2], "sqr"), lo = !std::strcmp(argv[2], "lo");
    cpu_set_t self;
    CPU_ZERO(&self);
    CPU_SET(cpus[0], &self);
    sched_setaffinity(0, sizeof self, &self);
    team_options o;
    o.cpus = cpus.data();
    o.width = unsigned(cpus.size());
    std::vector<uint8_t> ts(team_storage_bytes(o));
    team *t = nullptr;
    if (o.width > 1 && !team_prepare(&t, o, ts.data(), ts.size()).ok()) return 3;
    region reg;
    region_options ro;
    if (!reg.create(ro).ok()) return 4;
    std::mt19937_64 g(42);
    for (int k = 3; k < argc; ++k) {
        const size_t n = size_t(atol(argv[k]));
        std::vector<std::vector<limb>> a(4, std::vector<limb>(n)), b(4, std::vector<limb>(n));
        for (auto &v : a) for (auto &x : v) x = g();
        for (auto &v : b) for (auto &x : v) x = g();
        std::vector<limb> r(2 * n), r2(2 * n);
        if (lo) {
            core::pq16_shape sh{};
            if (plan::route_mul(n, n, false, plan::default_tuning(), &sh) != plan::mul_tier::pq16_fold) continue;
            const size_t c = core::pq16_ring_limbs(sh), k = 2 * n > c ? 2 * n - c : 0;
            if (!k) continue;   // the product fits the ring: no mullo
            const plan::mullo_entry e = plan::tune_mullo(plan::default_tuning(), false, k);
            const size_t p = plan::mullo_method(e.method) == plan::mullo_method::mulders
                                 ? std::min(k - 1, (k * e.beta + 99) / 100) : k;
            core::pq16_shape ps{};
            const auto pt = plan::route_mul(p, p, false, plan::default_tuning(), &ps);
            std::vector<double> s1, sn;
            uint64_t regions = 0;
            for (int i = 0; i < 28; ++i) {
                const int j = i & 3;
                double t0 = now_ns();
                plan::mullo(reg.stack(), r.data(), a[j].data(), n, b[j].data(), n, k);
                double t1 = now_ns();
                const uint64_t e0 = t ? t->epoch : 0;
                plan::mullo(reg.stack(), r2.data(), a[j].data(), n, b[j].data(), n, k, plan::default_tuning(),
                            plan::team_use{t, o.width});
                double t2 = now_ns();
                regions = t ? t->epoch - e0 : 0;
                if (std::memcmp(r.data(), r2.data(), k * sizeof(limb))) return 6;
                if (i >= 4) {
                    s1.push_back(t1 - t0);
                    sn.push_back(t2 - t1);
                }
            }
            std::sort(s1.begin(), s1.end());
            std::sort(sn.begin(), sn.end());
            std::printf("lo n %6zu ring %6zu k %6zu method %u beta %u p %6zu -> tier %u N %7u r%u b%u%s recipe %u: "
                        "W1 %8.0f ns, W%u %8.0f ns (%llu regions), %.2fx\n",
                        n, c, k, unsigned(e.method), unsigned(e.beta), p, unsigned(pt), unsigned(ps.nfull),
                        unsigned(ps.radix), unsigned(ps.bits), ps.balanced ? "" : "u", unsigned(ps.recipe),
                        s1[s1.size() / 2], o.width, sn[sn.size() / 2], (unsigned long long)regions,
                        s1[s1.size() / 2] / sn[sn.size() / 2]);
            continue;
        }
        const int reps = n > 30000 ? 24 : n > 8000 ? 60 : 200;
        std::vector<double> s1, sn;
        for (int i = 0; i < reps + 4; ++i) {
            const int j = i & 3;
            const limb *bp = square ? a[j].data() : b[j].data();
            double t0 = now_ns();
            plan::mul(reg.stack(), r.data(), a[j].data(), n, bp, n);
            double t1 = now_ns();
            plan::mul_team(reg.stack(), r2.data(), a[j].data(), n, bp, n, t, o.width);
            double t2 = now_ns();
            if (std::memcmp(r.data(), r2.data(), 2 * n * sizeof(limb))) {
                std::printf("MISMATCH n %zu\n", n);
                return 5;
            }
            if (i >= 4) {
                s1.push_back(t1 - t0);
                sn.push_back(t2 - t1);
            }
        }
        std::sort(s1.begin(), s1.end());
        std::sort(sn.begin(), sn.end());
        const double m1 = s1[s1.size() / 2], mn = sn[sn.size() / 2];
        core::pq16_shape sh{};
        const auto tier = plan::route_mul(n, n, square, plan::default_tuning(), &sh);
        std::printf("%s n %6zu tier %u N %7u r%u b%u%s: W1 %9.0f ns, W%u %9.0f ns, speedup %.2fx\n", argv[2], n,
                    unsigned(tier), unsigned(sh.nfull), unsigned(sh.radix), unsigned(sh.bits), sh.balanced ? "" : "u",
                    m1, o.width, mn, m1 / mn);
    }
    if (t) team_destroy(t);
    return 0;
}
