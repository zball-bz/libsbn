// SPDX-License-Identifier: LGPL-3.0-or-later
// The integer root's costs per length (docs/design/sqrt.md): the fp square root alone at m + 1 limbs (guard_leps), the
// root (the dispatch, random a: the guard limb decides), sqrtrem with each residue forced (low, a ring) and by the rule;
// each call's query and execution (what the one-call path does), the median of 5 rounds of at least 100 us, on CPU 3
// (run under ../2026-10-29_div/pinrun.py at bh's pinned clock). Prints TSV: grid na m row kind ring ns.
// usage: probe GRID   (res: quarter octaves 3 .. 2^19 | small: every na 1 .. 64 | pts NA ...)
#include "api/fp.hpp"
#include "api/sqrt.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <string>
#include <vector>

using namespace sbn4;
using namespace sbn4::plan;
using vec = std::vector<limb>;

static double now() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static uint64_t rs = 0x9e3779b97f4a7c15ull;
static limb rnd() {
    rs ^= rs << 13, rs ^= rs >> 7, rs ^= rs << 17;
    return rs;
}
static region reg;

// ns per call of f, median of 5 rounds of at least 100 us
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

static const char *kind_name(residue_kind k) {
    return k == residue_kind::ring ? "ring" : k == residue_kind::ntt48_ring ? "ntt48" : "low";
}

static void rows(const char *grid, size_t na) {
    vec a(na), s((na + 1) / 2), r((na + 1) / 2 + 1), z(na / 2 + 3);
    for (auto &x : a) x = rnd();
    a.back() |= 1;
    const size_t m = (na + 1) / 2;
    auto out = [&](const char *row, const char *kind, uint64_t ring, double ns) {
        std::printf("%s\t%zu\t%zu\t%s\t%s\t%llu\t%.1f\n", grid, na, m, row, kind, (unsigned long long)ring, ns);
        std::fflush(stdout);
    };
    out("fsqrt", "-", 0, bench([&] {
            fp::fxr o;
            (void)fp::sqrt(reg.exec(), o, z.data(), fp::fx{a.data(), int64_t(na), uint64_t(na)}, guard_leps);
        }));
    out("root", "-", 0, bench([&] { (void)sbn4::sqrt(reg.exec(), s.data(), a.data(), na); }));
    sqrt_plan p;
    if (sqrt_query(na, root_want::remainder, {reg.stack().room(1), 1}, p).ok()) {
        const sqrt_info d = sqrt_describe(p);
        out("rule", kind_name(d.residue), d.ring,
            bench([&] { (void)sbn4::sqrtrem(reg.exec(), s.data(), r.data(), a.data(), na); }));
    }
    if (na < 3) return;
    for (int res : {0, 1}) {
        if (!sqrt_query_method(na, root_want::remainder, sqrt_method::single, {reg.stack().room(1), 1}, p, default_tuning(),
                               res).ok())
            continue;
        const sqrt_info d = sqrt_describe(p);
        if (res == 1 && d.residue == residue_kind::low) continue;
        out("forced", kind_name(d.residue), d.ring, bench([&] {
                sqrt_plan pp;
                (void)sqrt_query_method(na, root_want::remainder, sqrt_method::single, {reg.stack().room(1), 1}, pp,
                                        default_tuning(), res);
                sqrt_execute(pp, reg.exec(), s.data(), r.data(), a.data());
            }));
    }
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(3, &cs);
    sched_setaffinity(0, sizeof cs, &cs);
    region_options o;
    o.bytes = uint64_t(1) << 32;
    if (!reg.create(o).ok()) return 3;
    const std::string g = argv[1];
    if (g == "res") {
        std::vector<size_t> ns;
        for (int i = 6; i <= 76; ++i) {
            const size_t na = size_t(std::lround(std::pow(2.0, i / 4.0)));
            if (ns.empty() || na != ns.back()) ns.push_back(na);
        }
        for (size_t na : ns) rows("res", na);
    } else if (g == "small") {
        for (size_t na = 1; na <= 64; ++na) rows("small", na);
    } else if (g == "pts") {
        for (int i = 2; i < argc; ++i) rows("pts", size_t(std::strtoull(argv[i], nullptr, 10)));
    } else {
        return 2;
    }
    return 0;
}
