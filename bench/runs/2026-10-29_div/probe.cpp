// SPDX-License-Identifier: LGPL-3.0-or-later
// The division methods' times per shape (docs/design/div.md section 5): a forced method, block length and residue, the
// query and the execution per call (what the one-call path does), the median of 5 rounds of at least 100 us each, on
// CPU 3 (run under pinrun.py at bh's pinned clock). Random a and b. Prints TSV: grid nb qn method s residue ns.
// usage: probe GRID   (school | blocks | ring | single)
#include "api/div.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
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

// ns per call of query + execute (forced method m, block length s, residue), median of 5 rounds; -1 where unsupported
static double timed(const vec &a, const vec &b, div_method m, size_t s, int residue, size_t &s_out, int &res_out) {
    const size_t na = a.size(), nb = b.size(), qn = na - nb + 1;
    vec q(qn), r(nb);
    div_plan p;
    if (!div_query_method(na, nb, residue_want::remainder, 0, m, s, {reg.stack().room(1), 1}, p, default_tuning(), residue).ok())
        return -1;
    s_out = size_t(p.s), res_out = int(p.residue);
    auto call = [&] {
        div_plan pp;
        (void)div_query_method(na, nb, residue_want::remainder, 0, m, s, {reg.stack().room(1), 1}, pp, default_tuning(), residue);
        div_execute(pp, reg.exec(), q.data(), r.data(), a.data(), b.data());
    };
    call();
    size_t n = 1;
    for (;;) {
        const double t0 = now();
        for (size_t i = 0; i < n; ++i) call();
        const double t = now() - t0;
        if (t >= 1e5) break;
        n = std::max<size_t>(n + 1, size_t(double(n) * 1.2e5 / std::max(t, 1.0)));
    }
    double v[5];
    for (double &x : v) {
        const double t0 = now();
        for (size_t i = 0; i < n; ++i) call();
        x = (now() - t0) / double(n);
    }
    std::sort(v, v + 5);
    return v[2];
}

static void shape_rows(const char *grid, size_t nb, size_t qn, const std::vector<std::pair<div_method, size_t>> &ms,
                       const std::vector<int> &residues) {
    vec a(nb + qn - 1), b(nb);
    for (auto &x : a) x = rnd();
    for (auto &x : b) x = rnd();
    a.back() |= 1, b.back() |= 1;
    for (auto [m, s] : ms)
        for (int res : residues) {
            size_t so = 0;
            int ro = 0;
            const double t = timed(a, b, m, s, res, so, ro);
            if (t < 0) continue;
            std::printf("%s\t%zu\t%zu\t%s\t%zu\t%s\t%.1f\n", grid, nb, qn, div_method_name(m), so, ro ? "ring" : "low", t);
            std::fflush(stdout);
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
    if (g == "school") {   // school against single and blocks for short divisors
        for (size_t nb : {3, 4, 6, 8, 12, 16, 24, 32, 40, 48, 64, 96, 128, 192, 256})
            for (size_t qn : {1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 4096})
                shape_rows("school", nb, qn, {{div_method::school, 0}, {div_method::single, 0}, {div_method::blocks, 0}}, {-1});
    } else if (g == "blocks") {   // the block length: single against blocks of f nb
        for (size_t nb : {64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768})
            for (double r : {0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 8.0, 16.0}) {
                const size_t qn = size_t(r * double(nb));
                if (nb >= 16384 && r > 4) continue;
                std::vector<std::pair<div_method, size_t>> ms{{div_method::single, 0}};
                for (double f : {0.5, 0.75, 1.0, 1.5, 2.0}) {
                    const size_t s = std::max<size_t>(1, size_t(f * double(nb)));
                    if ((qn + s - 1) / s >= 2) ms.push_back({div_method::blocks, s});
                }
                shape_rows("blocks", nb, qn, ms, {-1});
            }
    } else if (g == "small") {   // short divisors: the block length's floor (per-block overhead) against school, single
        for (size_t nb : {7, 8, 12, 16, 24, 32, 48, 64})
            for (size_t qn : {64, 256, 1024, 4096}) {
                std::vector<std::pair<div_method, size_t>> ms{{div_method::school, 0}, {div_method::single, 0}};
                for (size_t s : {nb, 2 * nb, 4 * nb, size_t(32), size_t(64), size_t(128), size_t(256)})
                    if ((qn + s - 1) / s >= 2) ms.push_back({div_method::blocks, s});
                shape_rows("small", nb, qn, ms, {-1});
            }
    } else if (g == "tiny") {   // divisors of 3..6 limbs: school against blocks of 16..64
        for (size_t nb : {3, 4, 5, 6})
            for (size_t qn : {64, 256, 1024, 4096})
                shape_rows("tiny", nb, qn, {{div_method::school, 0}, {div_method::single, 0}, {div_method::blocks, 16},
                                            {div_method::blocks, 32}, {div_method::blocks, 64}}, {-1});
    } else if (g == "mid") {   // the middle band under the ring rule: single against blocks of f nb
        for (size_t nb : {192, 256, 384, 512, 768, 1024, 1536})
            for (double r : {1.0, 1.5, 2.0, 3.0, 4.0, 8.0}) {
                const size_t qn = size_t(r * double(nb));
                std::vector<std::pair<div_method, size_t>> ms{{div_method::single, 0}};
                for (double f : {0.5, 0.75, 1.0, 1.5, 2.0}) {
                    const size_t s = size_t(f * double(nb));
                    if ((qn + s - 1) / s >= 2) ms.push_back({div_method::blocks, s});
                }
                shape_rows("mid", nb, qn, ms, {-1});
            }
    } else if (g == "fresh") {   // the dispatch: sbn4::divrem per call, quarter-octave divisors, qn / nb ratios
        for (double lb = 1.0; lb <= 16.01; lb += 0.25) {
            const size_t nb = size_t(std::exp2(lb) + 0.5);
            for (double r : {1.0 / 16, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0, 16.0}) {
                const size_t qn = std::max<size_t>(1, size_t(r * double(nb)));
                if (double(qn) * double(nb) > 1.2e10) continue;
                vec a(nb + qn - 1), b(nb), q(qn), rr(nb);
                for (auto &x : a) x = rnd();
                for (auto &x : b) x = rnd();
                a.back() |= 1, b.back() |= 1;
                auto call = [&] { (void)divrem(reg.exec(), q.data(), rr.data(), a.data(), a.size(), b.data(), nb); };
                call();
                size_t n = 1;
                for (;;) {
                    const double t0 = now();
                    for (size_t i = 0; i < n; ++i) call();
                    const double t = now() - t0;
                    if (t >= 1e5) break;
                    n = std::max<size_t>(n + 1, size_t(double(n) * 1.2e5 / std::max(t, 1.0)));
                }
                double v[5];
                for (double &x : v) {
                    const double t0 = now();
                    for (size_t i = 0; i < n; ++i) call();
                    x = (now() - t0) / double(n);
                }
                std::sort(v, v + 5);
                div_plan p;
                const div_method m = div_method_for(a.size(), nb, residue_want::remainder, 0);
                size_t s = 0, t = 1;
                const char *res = "-";
                if (m == div_method::single || m == div_method::blocks) {
                    (void)div_query(a.size(), nb, residue_want::remainder, 0, {0, 1}, p);
                    s = size_t(p.s), t = size_t(p.t), res = p.residue ? "ring" : "low";
                }
                std::printf("fresh\t%zu\t%zu\t%s\t%zu\t%s\t%.1f\t%zu\n", nb, qn, div_method_name(m), s, res, v[2], t);
                std::fflush(stdout);
            }
        }
    } else if (g == "pts") {   // the dispatch at given points nb:qn (argv[2..])
        for (int i = 2; i < argc; ++i) {
            size_t nb = 0, qn = 0;
            if (std::sscanf(argv[i], "%zu:%zu", &nb, &qn) != 2) return 2;
            vec a(nb + qn - 1), b(nb), q(qn), rr(nb);
            for (auto &x : a) x = rnd();
            for (auto &x : b) x = rnd();
            a.back() |= 1, b.back() |= 1;
            auto call = [&] { (void)divrem(reg.exec(), q.data(), rr.data(), a.data(), a.size(), b.data(), nb); };
            call();
            double v[5];
            for (double &x : v) {
                const double t0 = now();
                call();
                x = now() - t0;
            }
            std::sort(v, v + 5);
            std::printf("pts\t%zu\t%zu\t%.0f\n", nb, qn, v[2]);
            std::fflush(stdout);
        }
    } else if (g == "ring") {   // the residue: low against a ring
        for (size_t nb : {96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 4096, 8192, 32768})
            for (size_t qn : {size_t(1), nb / 8, nb / 2, nb, 4 * nb}) {
                if (!qn) continue;
                shape_rows("ring", nb, qn, {{qn >= 2 * nb ? div_method::blocks : div_method::single, 0}}, {0, 1});
            }
    } else {
        return 2;
    }
    return 0;
}
