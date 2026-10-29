// SPDX-License-Identifier: LGPL-3.0-or-later
// The division methods' times per shape (docs/design/div.md section 5): a forced method, block length and residue, the
// query and the execution per call (what the one-call path does), the median of 5 rounds of at least 100 us each, on
// CPU 3 (run under pinrun.py at bh's pinned clock). Random a and b. Prints TSV: grid nb qn method s residue ns.
// usage: probe GRID   (school | blocks | small | tiny | mid | ring | want | ab | hensel | halves | fresh | pts)
#include "api/div.hpp"
#include "api/mul.hpp"
#include "core/bdiv.hpp"
#include "plan/bdiv.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <tuple>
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
static double timed(const vec &a, const vec &b, div_method m, size_t s, int residue, size_t &s_out, int &res_out,
                    residue_want want = residue_want::remainder) {
    const size_t na = a.size(), nb = b.size(), qn = na - nb + 1;
    vec q(qn), r(nb);
    div_plan p;
    if (!div_query_method(na, nb, want, m, s, {reg.stack().room(1), 1}, p, default_tuning(), residue).ok())
        return -1;
    s_out = size_t(p.s), res_out = int(p.residue);
    auto call = [&] {
        div_plan pp;
        (void)div_query_method(na, nb, want, m, s, {reg.stack().room(1), 1}, pp, default_tuning(), residue);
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
                const div_method m = div_method_for(a.size(), nb, residue_want::remainder);
                size_t s = 0, t = 1;
                const char *res = "-";
                if (m == div_method::single || m == div_method::blocks) {
                    (void)div_query(a.size(), nb, residue_want::remainder, {0, 1}, p);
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
    } else if (g == "want") {   // the quotient and divexact (no residue on the last block): single against blocks
        const char *names[3] = {"quotient", "remainder", "exact"};
        for (size_t nb : {16, 24, 48, 100, 160, 256, 384, 600, 1000, 1536, 2400, 4096, 6000, 10000, 16384, 32768})
            for (double r : {0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 16.0}) {
                const size_t qn = size_t(r * double(nb));
                if (double(qn) * double(nb) > 1.1e9 || qn < 8) continue;
                vec a(nb + qn - 1), b(nb);
                for (auto &x : a) x = rnd();
                for (auto &x : b) x = rnd();
                a.back() |= 1, b.back() |= 1;
                const size_t s2 = (qn + 1) / 2, s3 = (qn + 2) / 3;
                for (residue_want w : {residue_want::quotient, residue_want::exact, residue_want::remainder})
                    for (auto [m, s] : std::vector<std::pair<div_method, size_t>>{
                             {div_method::single, 0}, {div_method::blocks, 0}, {div_method::blocks, s2}, {div_method::blocks, s3}}) {
                        size_t so = 0;
                        int ro = 0;
                        const double t = timed(a, b, m, s, -1, so, ro, w);
                        if (t < 0) continue;
                        std::printf("want\t%zu\t%zu\t%s\t%zu\t%s\t%.1f\t%s\n", nb, qn, div_method_name(m), so, ro ? "ring" : "low", t,
                                    names[int(w)]);
                        std::fflush(stdout);
                    }
            }
    } else if (g == "ab") {   // the per-want dispatch (10-29 evening) against the dispatch of v4-1029d, same run, per point
        const char *names[3] = {"quotient", "remainder", "exact"};
        auto old_count = [](size_t qn, size_t nb) -> size_t {   // block_count of 53ff1495 (every want)
            size_t target;
            if (nb < 256) {
                target = std::max<size_t>(nb, 32);
                if (qn <= 2 * target) return 1;
            } else if (nb < 384) {
                target = 3 * nb / 2;
            } else {
                target = qn <= 3 * nb ? nb / 2 : qn <= 6 * nb ? 2 * nb / 3 : 3 * nb / 4;
            }
            return std::max<size_t>(1, (2 * qn + target) / (2 * target));
        };
        for (double lb = 4.0; lb <= 15.01; lb += 0.25) {
            const size_t nb = size_t(std::exp2(lb) + 0.5);
            for (double r : {0.5, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.4, 3.0}) {
                const size_t qn = std::max<size_t>(8, size_t(r * double(nb)));
                if (qn <= div_school_area / nb || double(qn) * double(nb) > 6e8) continue;
                vec a(nb + qn - 1), b(nb);
                for (auto &x : a) x = rnd();
                for (auto &x : b) x = rnd();
                a.back() |= 1, b.back() |= 1;
                const size_t t_old = old_count(qn, nb);
                const div_method m_old = t_old > 1 ? div_method::blocks : div_method::single;
                const size_t s_old = t_old > 1 ? (qn + t_old - 1) / t_old : 0;
                for (residue_want w : {residue_want::quotient, residue_want::exact, residue_want::remainder}) {
                    const div_method m_new = div_method_for(a.size(), nb, w);
                    div_plan pn;
                    (void)div_query(a.size(), nb, w, {0, 1}, pn);
                    size_t so = 0, sn = 0;
                    int ro = 0;
                    const double t_n = timed(a, b, m_new, m_new == div_method::blocks ? size_t(pn.s) : 0, -1, sn, ro, w);
                    const double t_o = (m_new == m_old && sn == (s_old ? s_old : sn)) ? t_n : timed(a, b, m_old, s_old, -1, so, ro, w);
                    std::printf("ab\t%zu\t%zu\t%s\t%s\t%zu\t%s\t%zu\t%.1f\t%.1f\n", nb, qn, names[int(w)], div_method_name(m_old),
                                s_old, div_method_name(m_new), sn, t_o, t_n);
                    std::fflush(stdout);
                }
            }
        }
    } else if (g == "hensel") {   // q = a / b mod B^h: the schoolbook's bound (Newton's base and the plain schoolbook)
        for (double lh = 2.0; lh <= 14.01; lh += 0.25) {
            const size_t h = size_t(std::exp2(lh) + 0.5);
            vec a(h), b(h), q(h);
            for (auto &x : a) x = rnd();
            for (auto &x : b) x = rnd();
            b[0] |= 1;
            for (size_t sm : {size_t(8), size_t(16), size_t(24), size_t(32), size_t(48), size_t(64), size_t(96), size_t(128),
                              size_t(192), size_t(256), size_t(1) << 40}) {
                if (sm > 4 * h && sm != (size_t(1) << 40)) continue;
                if (sm == (size_t(1) << 40) && h > 4096) continue;
                const mul_rule rule{&default_tuning(), 1, false};
                const double t = bench([&] { bdiv_q(reg.exec(), q.data(), a.data(), b.data(), h, h, rule, sm); });
                std::printf("hensel\t%zu\t%zu\t%.1f\n", h, sm == (size_t(1) << 40) ? 0 : sm, t);
                std::fflush(stdout);
            }
        }
    } else if (g == "halves") {   // divexact: single, blocks, halves at splits h = f qn (f = 1: Hensel alone)
        for (double lb = 3.0; lb <= 14.01; lb += 0.5) {
            const size_t nb = size_t(std::exp2(lb) + 0.5);
            for (double r : {0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0}) {
                const size_t qn = std::max<size_t>(2, size_t(r * double(nb)));
                if (double(qn) * double(nb) > 3e8) continue;
                vec k(qn), b(nb);
                for (auto &x : k) x = rnd();
                for (auto &x : b) x = rnd();
                b.back() |= 1;
                k.back() = (k.back() >> 1) | 1;
                vec a(qn + nb);
                if (!sbn4::mul(reg.exec(), a.data(), k.data(), qn, b.data(), nb).ok()) return 4;
                while (a.size() > nb && !a.back()) a.pop_back();
                const size_t na = a.size(), q_n = na - nb + 1;
                vec q(q_n);
                auto one = [&](div_method m, size_t s, double f) {
                    div_plan p;
                    if (!div_query_method(na, nb, residue_want::exact, m, s, {reg.stack().room(1), 1}, p).ok()) return;
                    const double t = bench([&] {
                        div_plan pp;
                        (void)div_query_method(na, nb, residue_want::exact, m, s, {reg.stack().room(1), 1}, pp);
                        div_execute(pp, reg.exec(), q.data(), nullptr, a.data(), b.data());
                    });
                    if (!std::equal(k.begin(), k.begin() + std::min(q_n, qn), q.begin())) std::printf("WRONG\t");
                    std::printf("halves\t%zu\t%zu\t%s\t%.2f\t%zu\t%.1f\n", nb, q_n, div_method_name(m), f, size_t(p.s), t);
                    std::fflush(stdout);
                };
                one(div_method::single, 0, 0);
                one(div_method::blocks, 0, 0);
                for (double f : {0.25, 0.33, 0.5, 0.67, 0.75, 1.0}) one(div_method::halves, std::max<size_t>(1, size_t(f * double(q_n) + 0.5)), f);
            }
        }
    } else if (g == "hq") {   // the query alone against query + execution (single, halves at h)
        for (auto [nb, qn, h] : std::vector<std::tuple<size_t, size_t, size_t>>{{64, 65, 33}, {64, 65, 16}, {128, 129, 65}, {91, 137, 45},
                                                                                {512, 513, 257}, {1024, 1025, 513}}) {
            vec a(nb + qn - 1), b(nb), q(qn);
            for (auto &x : a) x = rnd();
            for (auto &x : b) x = rnd();
            a.back() |= 1, b.back() |= 1;
            const size_t na = a.size();
            for (auto [m, s] : {std::pair<div_method, size_t>{div_method::single, 0}, {div_method::halves, h}}) {
                const double tq = bench([&] {
                    div_plan pp;
                    (void)div_query_method(na, nb, residue_want::exact, m, s, {reg.stack().room(1), 1}, pp);
                });
                div_plan p;
                (void)div_query_method(na, nb, residue_want::exact, m, s, {reg.stack().room(1), 1}, p);
                const double te = bench([&] { div_execute(p, reg.exec(), q.data(), nullptr, a.data(), b.data()); });
                std::printf("hq\t%zu\t%zu\t%s\t%zu\tquery %.1f\texecute %.1f\n", nb, qn, div_method_name(m), s, tq, te);
                std::fflush(stdout);
            }
        }
    } else if (g == "abx") {   // divexact: the dispatch of 4237fd3f (the quotient's) against hensel / halves, same run, per point
        for (double lb = std::log2(3.0); lb <= 14.01; lb += 0.25) {
            const size_t nb = size_t(std::exp2(lb) + 0.5);
            for (double r : {0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 6.0}) {
                const size_t qn = std::max<size_t>(1, size_t(r * double(nb)));
                if (double(qn) * double(nb) > 3e8) continue;
                vec k(qn), b(nb);
                for (auto &x : k) x = rnd();
                for (auto &x : b) x = rnd();
                b.back() |= 1;
                k.back() |= 1;
                vec a(qn + nb);
                if (!sbn4::mul(reg.exec(), a.data(), k.data(), qn, b.data(), nb).ok()) return 4;
                while (a.size() > nb && !a.back()) a.pop_back();
                const size_t na = a.size(), q_n = na - nb + 1;
                vec q(q_n);
                auto run = [&](div_method m, size_t s) {
                    div_plan p;
                    if (!div_query_method(na, nb, residue_want::exact, m, s, {reg.stack().room(1), 1}, p).ok()) return -1.0;
                    const double t = bench([&] {
                        div_plan pp;
                        (void)div_query_method(na, nb, residue_want::exact, m, s, {reg.stack().room(1), 1}, pp);
                        div_execute(pp, reg.exec(), q.data(), nullptr, a.data(), b.data());
                    });
                    if (!std::equal(k.begin(), k.begin() + std::min(q_n, qn), q.begin())) std::printf("WRONG\t");
                    return t;
                };
                const div_method mo = div_method_for(na, nb, residue_want::quotient), mn = div_method_for(na, nb, residue_want::exact);
                div_plan po, pn;
                (void)div_query(na, nb, residue_want::quotient, {0, 1}, po);
                (void)div_query(na, nb, residue_want::exact, {0, 1}, pn);
                const size_t so = mo == div_method::blocks ? size_t(po.s) : 0, sn = mn == div_method::blocks || mn == div_method::halves ? size_t(pn.s) : 0;
                const double tn = run(mn, sn), to = (mo == mn && so == sn) ? tn : run(mo, so);
                std::printf("abx\t%zu\t%zu\t%.2f\t%s\t%zu\t%s\t%zu\t%.1f\t%.1f\n", nb, q_n, r, div_method_name(mo), so,
                            div_method_name(mn), sn, to, tn);
                std::fflush(stdout);
            }
        }
    } else if (g == "hshort") {   // divexact on short divisors: the Hensel schoolbook against school, blocks, single
        for (size_t nb : {3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 32})
            for (size_t qn : {33, 64, 128, 256, 1024, 4096}) {
                vec k(qn), b(nb);
                for (auto &x : k) x = rnd();
                for (auto &x : b) x = rnd();
                b.back() |= 1;
                k.back() |= 1;
                vec a(qn + nb);
                if (!sbn4::mul(reg.exec(), a.data(), k.data(), qn, b.data(), nb).ok()) return 4;
                while (a.size() > nb && !a.back()) a.pop_back();
                const size_t na = a.size();
                vec q(na - nb + 1);
                for (auto [m, s] : std::vector<std::pair<div_method, size_t>>{{div_method::hensel, 0}, {div_method::school, 0},
                                                                              {div_method::blocks, 0}, {div_method::single, 0}}) {
                    div_plan p;
                    if (!div_query_method(na, nb, residue_want::exact, m, s, {reg.stack().room(1), 1}, p).ok()) continue;
                    const double t = bench([&] {
                        div_plan pp;
                        (void)div_query_method(na, nb, residue_want::exact, m, s, {reg.stack().room(1), 1}, pp);
                        div_execute(pp, reg.exec(), q.data(), nullptr, a.data(), b.data());
                    });
                    std::printf("hshort\t%zu\t%zu\t%s\t%.1f\n", nb, na - nb + 1, div_method_name(m), t);
                    std::fflush(stdout);
                }
            }
    } else if (g == "hu52") {   // the Hensel schoolbook: scalar (submul_1) against IFMA, each with the copy of a
        for (size_t bn : {1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 28, 32})
            for (size_t h : {4, 8, 16, 32, 64, 256, 1024, 4096}) {
                vec a(h), b(bn), q(h), r(h);
                for (auto &x : a) x = rnd();
                for (auto &x : b) x = rnd();
                b[0] |= 1;
                const limb dinv = sbn4::core::binvert_limb(b[0]);
                const double ts = bench([&] {
                    std::memcpy(r.data(), a.data(), h * 8);
                    sbn4::core::bdiv_q_school(q.data(), r.data(), b.data(), bn, h, dinv);
                });
                const double tu = bench([&] {
                    std::memcpy(q.data(), a.data(), h * 8);
                    sbn4::core::bdiv_q_u52(q.data(), h, b.data(), bn);
                });
                std::printf("hu52\t%zu\t%zu\t%.1f\t%.1f\n", bn, h, ts, tu);
                std::fflush(stdout);
            }
    } else if (g == "qschool") {   // div (the quotient): school against single on small shapes
        for (size_t nb : {3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 27, 28, 32, 40, 48, 64, 96, 128})
            for (size_t qn : {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32, 48, 64}) {
                if (qn * nb > 1536) continue;
                vec a(nb + qn - 1), b(nb);
                for (auto &x : a) x = rnd();
                for (auto &x : b) x = rnd();
                a.back() |= 1, b.back() |= 1;
                for (div_method m : {div_method::school, div_method::single}) {
                    size_t so = 0;
                    int ro = 0;
                    const double t = timed(a, b, m, 0, -1, so, ro, residue_want::quotient);
                    if (t < 0) continue;
                    std::printf("qschool\t%zu\t%zu\t%s\t%.1f\n", nb, qn, div_method_name(m), t);
                    std::fflush(stdout);
                }
            }
    } else if (g == "qapi") {   // the API: divrem (the frameless schoolbook to qn nb <= 192) against div (single there)
        for (size_t nb : {8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 24, 27, 32, 40, 48, 64, 96})
            for (size_t qn : {1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24}) {
                if (qn * nb > 192) continue;
                vec a(nb + qn - 1), b(nb), q(qn), r(nb);
                for (auto &x : a) x = rnd();
                for (auto &x : b) x = rnd();
                a.back() |= 1, b.back() |= 1;
                const double tr = bench([&] { (void)divrem(reg.exec(), q.data(), r.data(), a.data(), a.size(), b.data(), nb); });
                const double tq = bench([&] { (void)sbn4::div(reg.exec(), q.data(), a.data(), a.size(), b.data(), nb); });
                std::printf("qapi\t%zu\t%zu\t%.1f\t%.1f\n", nb, qn, tr, tq);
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
