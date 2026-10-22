// SPDX-License-Identifier: LGPL-3.0-or-later
// Diagnostic: where a folded product's time goes on a team (branch mt-plan). For equal operands of n limbs on the
// fold route: the whole product W1 (plan::mul) and WN (plan::mul_team), and mul_folded's parts the way it runs them:
// the short product C(k) (plan::mullo, W1 and WN), the minus ring with its tables (WN), the assembly (fold_bnm1).
// Fresh calls, 4 rotating inputs, medians. Link with build/native/libsbn4.a.
//
//   foldprof CPUS mul|sqr N1 [N2 ...]
#include "core/pq16.hpp"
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

using namespace sbn4;
using core::limb;

static std::vector<int> cpulist(const char *s) {
    std::vector<int> out;
    std::string str(s);
    size_t i = 0;
    while (i < str.size()) {
        size_t j = str.find(',', i);
        std::string p = str.substr(i, j == std::string::npos ? std::string::npos : j - i);
        size_t d = p.find('-');
        int lo = atoi(p.c_str()), hi = d == std::string::npos ? lo : atoi(p.c_str() + d + 1);
        for (int c = lo; c <= hi; ++c) out.push_back(c);
        if (j == std::string::npos) break;
        i = j + 1;
    }
    return out;
}
static double now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return double(t.tv_sec) * 1e9 + double(t.tv_nsec);
}
template <class F> static double median_ns(int reps, F &&f) {
    std::vector<double> v;
    for (int i = 0; i < reps + 3; ++i) {
        const double t0 = now();
        f(i & 3);
        const double t1 = now();
        if (i >= 3) v.push_back(t1 - t0);
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    const std::vector<int> cpus = cpulist(argv[1]);
    const bool square = !std::strcmp(argv[2], "sqr");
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
    const plan::team_use tm{t, o.width};
    region reg;
    region_options ro;
    if (!reg.create(ro).ok()) return 4;
    std::mt19937_64 g(7);
    std::printf("# %s W%u; us: whole W1, whole WN | mullo W1, mullo WN | ring+tables WN | fold_bnm1 | k, ring\n",
                argv[2], o.width);
    for (int arg = 3; arg < argc; ++arg) {
        const size_t n = size_t(atol(argv[arg]));
        core::pq16_shape s{};
        if (plan::route_mul(n, n, square, plan::default_tuning(), &s) != plan::mul_tier::pq16_fold) {
            std::printf("n %zu: not a fold route\n", n);
            continue;
        }
        const size_t c = core::pq16_ring_limbs(s), k = 2 * n > c ? 2 * n - c : 0;
        std::vector<std::vector<limb>> a(4, std::vector<limb>(n)), b(4, std::vector<limb>(n));
        for (auto &v : a) for (auto &x : v) x = g();
        for (auto &v : b) for (auto &x : v) x = g();
        std::vector<limb> r(2 * n + 1), lo(k + 1);
        const int reps = n > 30000 ? 20 : 60;
        auto B = [&](int j) { return square ? a[j].data() : b[j].data(); };
        const double w1 = median_ns(reps, [&](int j) { plan::mul(reg.stack(), r.data(), a[j].data(), n, B(j), n); });
        const double wn = median_ns(reps, [&](int j) { plan::mul_team(reg.stack(), r.data(), a[j].data(), n, B(j), n, t, o.width); });
        double lo1 = 0, lon = 0;
        if (k) {
            lo1 = median_ns(reps, [&](int j) { plan::mullo(reg.stack(), lo.data(), a[j].data(), n, B(j), n, k); });
            lon = median_ns(reps, [&](int j) {
                plan::mullo(reg.stack(), lo.data(), a[j].data(), n, B(j), n, k, plan::default_tuning(), tm);
            });
        }
        const double ring = median_ns(reps, [&](int j) {
            frame &st = reg.stack();
            frame_scope scope(st);
            const size_t tb = core::pq16_table_bytes(s);
            frame tables(st.take(tb, 128), tb);
            const auto *pt = core::pq16_prepare(tables, s);
            size_t sb = core::pq16_cyclic_scratch_bytes(s);
            const size_t want = core::pq16_cyclic_team_scratch_bytes(s, o.width);
            if (o.width > 1 && want > sb) sb = want;
            void *w = st.take(sb, 64);
            if (o.width <= 1 || !core::mul_pq16_cyclic_team(r.data(), a[j].data(), n, B(j), n, *pt, w, sb, t, o.width))
                core::mul_pq16_cyclic(r.data(), a[j].data(), n, B(j), n, *pt, w, sb);
        });
        double fold = 0;
        if (k) {
            plan::mul(reg.stack(), r.data(), a[0].data(), n, B(0), n);   // a real product to fold apart and back
            fold = median_ns(reps, [&](int) { plan::fold_bnm1(r.data(), r.data(), c, r.data() + c, k); });
        }
        std::printf("n %6zu: %8.1f %8.1f | %7.1f %7.1f | %7.1f | %6.1f | k %6zu ring %6zu  (%.2fx)\n", n, w1 / 1e3,
                    wn / 1e3, lo1 / 1e3, lon / 1e3, ring / 1e3, fold / 1e3, k, c, w1 / wn);
    }
    if (t) team_destroy(t);
    return 0;
}
