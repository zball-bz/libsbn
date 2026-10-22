// SPDX-License-Identifier: LGPL-3.0-or-later
// Diagnostic: the short product C(k) = (a b) mod 2^(64k) by method at the top (the table's, full, Mulders beta),
// W1 and on a team (branch mt-plan, plan::mullo_by with team_use). Fresh calls, 4 rotating inputs, medians.
//
//   mulloprof CPUS K1 [K2 ...]
#include "plan/fold.hpp"
#include "plan/mul.hpp"
#include "region/region.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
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
int main(int argc, char **argv) {
    const std::vector<int> cpus = cpulist(argv[1]);
    cpu_set_t self;
    CPU_ZERO(&self);
    CPU_SET(cpus[0], &self);
    sched_setaffinity(0, sizeof self, &self);
    team_options o;
    o.cpus = cpus.data();
    o.width = unsigned(cpus.size());
    std::vector<uint8_t> ts(team_storage_bytes(o));
    team *t = nullptr;
    if (o.width > 1) team_prepare(&t, o, ts.data(), ts.size());
    region reg;
    region_options ro;
    reg.create(ro);
    std::mt19937_64 g(9);
    const plan::tuning &tu = plan::default_tuning();
    std::printf("# k: table entry | us W1 / W%u for table, full, mulders beta 50 60 70 80 90\n", o.width);
    for (int arg = 2; arg < argc; ++arg) {
        const size_t k = size_t(atol(argv[arg]));
        std::vector<std::vector<limb>> a(4, std::vector<limb>(k)), b(4, std::vector<limb>(k));
        for (auto &v : a) for (auto &x : v) x = g();
        for (auto &v : b) for (auto &x : v) x = g();
        std::vector<limb> r(k), ref(k);
        const plan::mullo_entry te = plan::tune_mullo(tu, false, k);
        std::vector<plan::mullo_entry> es{te, {uint8_t(plan::mullo_method::full), 0, {0, 0}}};
        for (uint8_t beta : {50, 60, 70, 80, 90}) es.push_back({uint8_t(plan::mullo_method::mulders), beta, {0, 0}});
        std::printf("k %6zu: table m%u b%u |", k, unsigned(te.method), unsigned(te.beta));
        plan::mullo_by(reg.stack(), ref.data(), a[0].data(), b[0].data(), k, te, tu);
        for (auto e : es)
            for (unsigned w : {1u, o.width}) {
                const plan::team_use tm = w > 1 ? plan::team_use{t, w} : plan::team_use{};
                std::vector<double> v;
                const int reps = k > 10000 ? 16 : 40;
                for (int i = 0; i < reps + 3; ++i) {
                    const int j = i & 3;
                    const double t0 = now();
                    plan::mullo_by(reg.stack(), r.data(), a[j].data(), b[j].data(), k, e, tu, tm);
                    const double t1 = now();
                    if (i >= 3) v.push_back(t1 - t0);
                    if (j == 0 && i < 4) {
                        for (size_t q = 0; q < k; ++q)
                            if (r[q] != ref[q]) { std::printf(" MISMATCH"); return 5; }
                    }
                }
                std::sort(v.begin(), v.end());
                std::printf(" %s%.1f", w == 1 ? "" : "/", v[v.size() / 2] / 1e3);
            }
        std::printf("\n");
    }
    if (t) team_destroy(t);
}
