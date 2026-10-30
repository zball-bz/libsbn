// SPDX-License-Identifier: LGPL-3.0-or-later
// fp division and its products on 8 against 16 ranks of one team (owner 2026-10-30 "继续": division's W16 equalled W8
// below k 524288). Per call, median of 5 rounds of at least 100 us, the widths interleaved (3 passes, the best median).
// Team CPUs as bh's w16 set (12-15, 8-11, 0-7), the caller on 12, under ../2026-10-29_div/pinrun.py.
//   fpw K...   fdiv and fp inv of k-limb operands at k limbs (fpbench's div.same), the middle product (k + 3) x h and the
//              product h x h (h = (k + 4) / 2: the Karp-Markstein level's), with their routes at each width
#include "api/fp.hpp"
#include "api/mul.hpp"
#include "api/mulmid.hpp"
#include "plan/fp.hpp"
#include "plan/mulmid.hpp"
#include "region/region.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sched.h>
#include <vector>

#ifdef FPW_PROBE_KNOB   // the measurement's library knob (src/plan/fp.cpp, removed): mode 1 Bailey's routes on Bailey's
                       // stored spectrum, 3 on Flat's at 8 ranks; without it modes 1 and 3 run as 0
namespace sbn4::plan { extern unsigned fpw_probe_mode; }
#define SET_MODE(m) (plan::fpw_probe_mode = (m))
#else
#define SET_MODE(m) ((void)(m))
#endif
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
        if (t >= 1e5) break;
        n = std::max<size_t>(n + 1, size_t(double(n) * 1.2e5 / std::max(t, 1.0)));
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
    std::vector<int> cpus = {12, 13, 14, 15, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7};
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpus[0], &cs);
    sched_setaffinity(0, sizeof cs, &cs);
    region reg;
    region_options o;
    o.bytes = uint64_t(16) << 30;
    if (!reg.create(o).ok()) return 3;
    team *tm = nullptr;
    team_options to;
    to.cpus = cpus.data();
    to.width = 16;
    std::vector<uint8_t> store(team_storage_bytes(to));
    if (!team_prepare(&tm, to, store.data(), store.size()).ok()) return 4;
    for (int i = 1; i < argc; ++i) {
        const int64_t k = std::strtoll(argv[i], nullptr, 10), h = (k + 4) / 2;
        std::vector<limb> a(static_cast<size_t>(k) + 3), b(static_cast<size_t>(k)), z(static_cast<size_t>(4 * k + 16));
        for (auto &v : a) v = rnd();
        for (auto &v : b) v = rnd();
        a[size_t(k - 1)] |= limb(1) << 63;
        a[size_t(k)] = a[size_t(k + 1)] = a[size_t(k + 2)] = 0;
        b[size_t(k - 1)] |= limb(1) << 63;
        const fp::fx af{a.data(), k, uint64_t(k)}, bf{b.data(), k, uint64_t(k)};
        const int64_t leps = 64 * (1 - k) + 2, ileps = -64 * (2 * k) + 2;   // inv: 1/b ~ B^-k, k limbs
        const unsigned ww = std::getenv("WIDTH") ? unsigned(std::atoi(std::getenv("WIDTH"))) : 16u;
        const unsigned widths[2] = {8, 16}, cw[4] = {8, ww, ww, ww}, cm[4] = {0, 0, 1, 3};
        double t[4][4] = {};
        const int passes = std::getenv("PASSES") ? std::atoi(std::getenv("PASSES")) : 3;
        const bool fp_only = std::getenv("FPONLY") != nullptr;
        for (int pass = 0; pass < passes; ++pass)
            for (int j = 0; j < 4; ++j) {
                if (fp_only && (j == 0 || j == 3)) continue;   // the 16-rank modes 0 and 1 alone
                SET_MODE(cm[j]);
                const exec ex{reg.stack(), team_view{tm, 0, cw[j]}};
                const double v[4] = {
                    bench([&] { fp::fxr r{}; if (!fp::div(ex, r, z.data(), af, bf, leps).ok()) std::abort(); }),
                    bench([&] { fp::fxr r{}; if (!fp::inv(ex, r, z.data(), bf, ileps).ok()) std::abort(); }),
                    fp_only ? 1.0 : bench([&] { if (!mulmid(ex, z.data(), a.data(), size_t(k + 3), b.data(), size_t(h)).ok()) std::abort(); }),
                    fp_only ? 1.0 : bench([&] { if (!mul(ex, z.data(), a.data(), size_t(h), b.data(), size_t(h)).ok()) std::abort(); }),
                };
                for (int q = 0; q < 4; ++q)
                    if (!pass || v[q] < t[j][q]) t[j][q] = v[q];
            }
        std::printf("k %lld h %lld", (long long)k, (long long)h);
        const char *names[4] = {"fdiv", "inv", "mulmid", "mul"};
        SET_MODE(0u);
        if (fp_only) {
            std::printf("k %lld\tfdiv bailey-spec / now %.3f\tinv %.3f\n", (long long)k, t[2][0] / t[1][0], t[2][1] / t[1][1]);
            std::fflush(stdout);
            continue;
        }
        for (int q = 0; q < 4; ++q)
            std::printf("\t%s w8 %.0f w16 %.3f bailey-spec %.3f flat8-spec %.3f", names[q], t[0][q], t[1][q] / t[0][q], t[2][q] / t[0][q],
                        t[3][q] / t[0][q]);
        for (unsigned w : widths) {
            plan::mulmid_plan mp;
            plan::mul_plan pp;
            plan::fp_plan fq;
            std::printf("\tw%u:", w);
            if (plan::mulmid_query(uint64_t(k + 3), uint64_t(h), plan::mul_limits{0, w}, mp).ok()) {
                const plan::mulmid_info d = plan::mulmid_describe(mp);
                std::printf(" mid %s np %u x%u", plan::mulmid_algorithm_name(d.algorithm), d.product.np, d.product.width);
            }
            if (plan::mul_query(uint64_t(h), uint64_t(h), false, plan::mul_limits{0, w}, pp).ok()) {
                const plan::mul_info d = plan::mul_describe(pp);
                std::printf(" mul %s x%u", plan::mul_algorithm_name(d.algorithm), d.width);
            }
            if (plan::fp_div_query(k, k, plan::mul_limits{0, w}, fq).ok()) {
                const plan::fp_info d = plan::fp_describe(fq);
                std::printf(" fdiv m%u spectra %u res %s x%u", unsigned(d.method), unsigned(d.spectra),
                            plan::mul_algorithm_name(d.product.algorithm), d.product.width);
            }
        }
        std::printf("\n");
        std::fflush(stdout);
    }
    team_destroy(tm);
    return 0;
}
