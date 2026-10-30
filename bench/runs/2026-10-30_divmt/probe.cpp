// SPDX-License-Identifier: LGPL-3.0-or-later
// Division on a team (owner 2026-10-30: "优化一下fdiv/div在多线程上的性能"): per call (query + execute), median of 5
// rounds of at least 100 us, on bh's CPU sets (w1: 12; w4: 12-15; w8: + 8-11; w16: + 0-7), the caller on CPU 12, under
// ../2026-10-29_div/pinrun.py with PIN_CPUS = the set. Prints TSV: what width n na nb ns.
//   probe div W N RATIO...   sbn4::div (the dispatch), forced single, forced blocks, and mul n x n, for na = RATIO n
// usage: probe div W N... (RATIO 2 and 1.7 with nb = n and 0.7 n)
#include "api/div.hpp"
#include "api/fp.hpp"
#include "plan/fold.hpp"
#include "plan/residue.hpp"
#include "plan/ntt48.hpp"
#include "api/mul.hpp"
#include "region/region.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sched.h>
#include <string>
#include <vector>

#ifdef NTT48_FOLD_KNOB
namespace sbn4::plan { extern unsigned ntt48_team_fold_probe; }   // the measurement's library knob (removed): 1 no fold on teams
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
    if (argc < 4) return 2;
    const unsigned w = unsigned(std::atoi(argv[2]));
    std::vector<int> cpus = {12, 13, 14, 15, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7};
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
    if (std::string(argv[1]) == "parts") {   // probe parts W N...: a block's pieces for the 1.7 n / 0.7 n shape (s = n / 3)
        for (int i = 3; i < argc; ++i) {
            const size_t n = size_t(std::strtoull(argv[i], nullptr, 10)), nb = n * 7 / 10, s = (n + 2) / 3;
            std::vector<limb> a(2 * n + 8), b(nb), z(2 * n + 16), r(2 * n + 16);
            (void)z;
            for (auto &v : a) v = rnd();
            for (auto &v : b) v = rnd();
            b[nb - 1] |= limb(1) << 63;
            const plan::mul_rule rule{&plan::default_tuning(), tm ? w : 1u, false};
            std::vector<limb> zz(4 * n + 64);
            const double t_inv = bench([&] {   // b's reciprocal to s + 2 limbs (the blocks' Y)
                fp::fxr o{};
                if (!fp::inv(ex, o, zz.data(), fp::fx{b.data(), int64_t(nb), uint64_t(nb)}, -64 * int64_t(nb + s + 2)).ok())
                    std::abort();
            });
            const size_t na = n * 17 / 10;
            const double t_div = bench([&] {   // a / b to qn + 1 limbs (the single block's fdiv)
                fp::fxr o{};
                if (!fp::div(ex, o, zz.data(), fp::fx{a.data(), int64_t(na), uint64_t(na)}, fp::fx{b.data(), int64_t(nb), uint64_t(nb)},
                             -64).ok())
                    std::abort();
            });
            const double t_sq = bench([&] { if (!mul(ex, r.data(), a.data(), n, a.data(), n).ok()) std::abort(); });
            const double t_est = bench([&] { if (!mul(ex, r.data(), a.data(), s + 3, b.data(), s + 2).ok()) std::abort(); });
            const double t_low = bench([&] { plan::mullo(ex, r.data(), a.data(), s + 1, b.data(), nb, nb, false, rule); });
            const double t_full = bench([&] { if (!mul(ex, r.data(), a.data(), s + 1, b.data(), nb).ok()) std::abort(); });
            std::printf("parts\t%u\t%zu\tnb %zu s %zu\tinv %.0f\tfdiv %.0f\test %.0f\tmullo %.0f\tfull %.0f\tsqr_n %.0f\n", w, n, nb, s,
                        t_inv, t_div, t_est, t_low, t_full, t_sq);
            std::fflush(stdout);
        }
        if (tm) team_destroy(tm);
        return 0;
    }
    if (std::string(argv[1]) == "ratio") {   // probe ratio W NB...: forced single and blocks, qn / nb 1.25..5, quotient and remainder
        for (int i = 3; i < argc; ++i) {
            const size_t nb = size_t(std::strtoull(argv[i], nullptr, 10));
            for (double ratio : {1.25, 1.5, 2.0, 3.0, 5.0}) {
                const size_t qn = size_t(double(nb) * ratio), na = nb + qn - 1;
                std::vector<limb> a(na), b(nb), q(qn + 1), r(nb);
                for (auto &v : a) v = rnd();
                for (auto &v : b) v = rnd();
                b[nb - 1] |= limb(1) << 63;
                for (plan::residue_want want : {plan::residue_want::quotient, plan::residue_want::remainder}) {
                    limb *rp = want == plan::residue_want::remainder ? r.data() : nullptr;
                    uint64_t t_blocks = 0;
                    auto forced = [&](plan::div_method m) {
                        plan::div_plan dp;
                        if (!plan::div_query_method(na, nb, want, m, 0, plan::mul_limits{0, tm ? w : 1u}, dp).ok()) return 0.0;
                        if (m == plan::div_method::blocks) t_blocks = dp.t;
                        return bench([&] { plan::div_execute(dp, ex, q.data(), rp, a.data(), b.data()); });
                    };
                    const double ts = forced(plan::div_method::single), tb = forced(plan::div_method::blocks);
                    plan::div_plan dp;
                    (void)plan::div_query(na, nb, want, plan::mul_limits{0, tm ? w : 1u}, dp);
                    std::printf("ratio\t%u\t%zu\t%.2f\t%s\tsingle %.0f\tblocks %.0f (t %llu)\tb/s %.3f\tdefault %s\n", w, nb, ratio,
                                want == plan::residue_want::quotient ? "q" : "qr", ts, tb, (unsigned long long)t_blocks,
                                ts > 0 ? tb / ts : 0.0, plan::div_method_name(plan::div_method(dp.method)));
                    std::fflush(stdout);
                }
            }
        }
        if (tm) team_destroy(tm);
        return 0;
    }
    if (std::string(argv[1]) == "tlen") {   // probe tlen W NB...: single and blocks of t = 2, 3, 4, 6 (s = ceil(qn / t)), qn / nb 1.1..3
        for (int i = 3; i < argc; ++i) {
            const size_t nb = size_t(std::strtoull(argv[i], nullptr, 10));
            std::vector<double> ratios = {1.1, 1.25, 1.4, 1.6, 2.0, 3.0};
            if (const char *rs = std::getenv("RATIOS")) {
                ratios.clear();
                for (const char *c = rs; *c;) {
                    char *end;
                    ratios.push_back(std::strtod(c, &end));
                    c = *end ? end + 1 : end;
                }
            }
            for (double ratio : ratios) {
                const size_t qn = size_t(double(nb) * ratio), na = nb + qn - 1;
                std::vector<limb> a(na), b(nb), q(qn + 1), r(nb);
                for (auto &v : a) v = rnd();
                for (auto &v : b) v = rnd();
                b[nb - 1] |= limb(1) << 63;
                for (plan::residue_want want : {plan::residue_want::quotient, plan::residue_want::remainder}) {
                    limb *rp = want == plan::residue_want::remainder ? r.data() : nullptr;
                    auto forced = [&](plan::div_method m, size_t s) {
                        plan::div_plan dp;
                        if (!plan::div_query_method(na, nb, want, m, s, plan::mul_limits{0, tm ? w : 1u}, dp).ok()) return 0.0;
                        return bench([&] { plan::div_execute(dp, ex, q.data(), rp, a.data(), b.data()); });
                    };
                    plan::div_plan dd;
                    (void)plan::div_query(na, nb, want, plan::mul_limits{0, tm ? w : 1u}, dd);
                    const double ts = forced(plan::div_method::single, 0);
                    std::printf("tlen\t%u\t%zu\t%.2f\t%s\tdefault %s t %llu res %u\tsingle %.0f", w, nb, ratio,
                                want == plan::residue_want::quotient ? "q" : "qr", plan::div_method_name(plan::div_method(dd.method)),
                                (unsigned long long)dd.t, unsigned(plan::div_describe(dd).residue), ts);
                    for (size_t t : {2, 3, 4, 6}) {
                        const size_t s = (qn + t - 1) / t;
                        if (4 * s < nb && t > 2) continue;
                        std::printf("\tt%zu %.3f", t, forced(plan::div_method::blocks, s) / ts);
                    }
                    std::printf("\n");
                    std::fflush(stdout);
                }
            }
        }
        if (tm) team_destroy(tm);
        return 0;
    }
    if (std::string(argv[1]) == "steps") {   // probe steps W NB...: divrem ratio 2: plan, the residue ring, time of the call and pieces
        for (int i = 3; i < argc; ++i) {
            const size_t nb = size_t(std::strtoull(argv[i], nullptr, 10)), na = 2 * nb, qn = na - nb + 1;
            std::vector<limb> a(na), b(nb), q(qn + 1), r(nb);
            for (auto &v : a) v = rnd();
            for (auto &v : b) v = rnd();
            b[nb - 1] |= limb(1) << 63;
            plan::div_plan dp;
            if (!plan::div_query(na, nb, plan::residue_want::remainder, plan::mul_limits{0, tm ? w : 1u}, dp).ok()) return 6;
            const plan::div_info di = plan::div_describe(dp);
            const double t_all = bench([&] { plan::div_execute(dp, ex, q.data(), r.data(), a.data(), b.data()); });
            const size_t s = size_t(di.s);
            std::vector<limb> zz(4 * nb + 64), X(size_t(plan::residue_limbs(dp.res)) + 8), W(s + nb + 8);
            for (auto &v : W) v = rnd();
            double t_res = 0;
            {
                frame_scope scope(reg.stack());
                const plan::residue_engine eng = plan::residue_prepare(dp.res, ex, b.data(), nb);
                const plan::mul_rule rule{&plan::default_tuning(), tm ? w : 1u, false};
                t_res = bench([&] { plan::residue_of(eng, ex, X.data(), W.data(), s + nb, a.data(), s + 1, b.data(), nb, rule, plan::default_tuning()); });
            }
            const double t_inv = bench([&] {
                fp::fxr o{};
                if (!fp::inv(ex, o, zz.data(), fp::fx{b.data(), int64_t(nb), uint64_t(nb)}, -64 * int64_t(nb + s + 2)).ok()) std::abort();
            });
            const double t_est = bench([&] { if (!mul(ex, zz.data(), a.data(), s + 3, b.data(), s + 2).ok()) std::abort(); });
            const plan::mul_rule erule{&plan::default_tuning(), tm ? w : 1u, false};
            const double t_estr = bench([&] { plan::mul_by_rule(ex, zz.data(), a.data(), s + 3, b.data(), s + 2, false, erule); });
            const double t_prep = bench([&] {
                frame_scope scope(reg.stack());
                (void)plan::residue_prepare(dp.res, ex, b.data(), nb);
            });
            std::printf("steps\t%u\t%zu\t%s s %llu t %llu yspec %d res %u ring %llu low %u (%.3f nb)", w, nb,
                        plan::div_method_name(plan::div_method(dp.method)), (unsigned long long)di.s, (unsigned long long)di.t,
                        int(di.yspec), unsigned(di.residue), (unsigned long long)di.ring, unsigned(dp.res.low),
                        double(di.ring + dp.res.low) / double(nb));
            if (di.residue == plan::residue_kind::ntt48_ring)
                std::printf(" np %u row_log %u trunk %u", unsigned(dp.res.nt.np), unsigned(dp.res.nt.row_log), unsigned(dp.res.nt.trunk_bits));
            std::printf("\tall %.0f\tresidue %.0f\tinv %.0f\test %.0f\test_by_rule %.0f\tprepare %.0f\n", t_all, t_res, t_inv, t_est,
                        t_estr, t_prep);
            std::fflush(stdout);
        }
        if (tm) team_destroy(tm);
        return 0;
    }
    if (std::string(argv[1]) == "rings") {   // probe rings W NB...: the residue (s + 1) x nb (s = nb / 2) on an NTT48 ring of each np
        const plan::mul_rule rule{&plan::default_tuning(), tm ? w : 1u, false};
        for (int i = 3; i < argc; ++i) {
            const size_t nb = size_t(std::strtoull(argv[i], nullptr, 10)), s = (nb + 1) / 2, un = s + 1;
            std::vector<limb> b(nb), u(un), W(s + nb + 8);
            for (auto &v : b) v = rnd();
            for (auto &v : u) v = rnd();
            for (auto &v : W) v = rnd();
            b[nb - 1] |= limb(1) << 63;
            plan::residue_plan chosen{};
            (void)plan::residue_ntt48_ring(chosen, un, nb, false, tm ? w : 1u);
            std::printf("rings\t%u\t%zu\tchosen np %u r %u", w, nb, unsigned(chosen.nt.np), unsigned(chosen.nt.row_log));
            for (unsigned np = 4; np <= 10; ++np) {
                plan::residue_plan rp{};
                if (!plan::ntt48_query_ring(un, nb, nb, np, rp.nt, tm ? w : 1u, false).ok()) continue;
                rp.kind = uint8_t(plan::residue_kind::ntt48_ring);
                rp.ring = plan::ntt48_ring_limbs(rp.nt);
                std::vector<limb> X(size_t(rp.ring) + 8);
                double t;
                {
                    frame_scope scope(reg.stack());
                    const plan::residue_engine eng = plan::residue_prepare(rp, ex, b.data(), nb);
                    t = bench([&] { plan::residue_of(eng, ex, X.data(), W.data(), s + nb, u.data(), un, b.data(), nb, rule, plan::default_tuning()); });
                }
                std::printf("\tnp%u r%u %.2f %.0f", np, unsigned(rp.nt.row_log), double(rp.ring) / double(nb), t);
            }
            std::printf("\n");
            std::fflush(stdout);
        }
        if (tm) team_destroy(tm);
        return 0;
    }
    if (std::string(argv[1]) == "resk") {   // probe resk W NB...: divrem ratio 2 by the default plan, forced to the low product, to a ring
        for (int i = 3; i < argc; ++i) {
            const size_t nb = size_t(std::strtoull(argv[i], nullptr, 10)), na = 2 * nb, qn = na - nb + 1;
            std::vector<limb> a(na), b(nb), q(qn + 1), r(nb);
            for (auto &v : a) v = rnd();
            for (auto &v : b) v = rnd();
            b[nb - 1] |= limb(1) << 63;
            std::printf("resk\t%u\t%zu", w, nb);
            for (int res : {-1, 0, 1}) {
                plan::div_plan dp;
                if (!plan::div_query_method(na, nb, plan::residue_want::remainder, plan::div_method::blocks, 0, plan::mul_limits{0, tm ? w : 1u}, dp,
                                            plan::default_tuning(), res).ok()) {
                    std::printf("\tres%d -", res);
                    continue;
                }
                const plan::div_info di = plan::div_describe(dp);
                const double t = bench([&] { plan::div_execute(dp, ex, q.data(), r.data(), a.data(), b.data()); });
                std::printf("\tres%d kind %u ring %llu %.0f", res, unsigned(di.residue), (unsigned long long)di.ring, t);
            }
            std::printf("\n");
            std::fflush(stdout);
        }
        if (tm) team_destroy(tm);
        return 0;
    }
    if (std::string(argv[1]) == "mulw") {   // probe mulw W N...: n x n by sbn4::mul, its route and ranks
        for (int i = 3; i < argc; ++i) {
            const size_t n = size_t(std::strtoull(argv[i], nullptr, 10));
            std::vector<limb> a(n), b(n), z(2 * n);
            for (auto &v : a) v = rnd();
            for (auto &v : b) v = rnd();
#ifdef NTT48_FOLD_KNOB
            if (std::getenv("FOLDAB")) {   // the one-rank fold table on the team (1) against none (0), interleaved
                double tt[2] = {};
                const char *alg[2] = {"", ""};
                for (int pass = 0; pass < 3; ++pass)
                    for (unsigned m = 0; m < 2; ++m) {
                        plan::ntt48_team_fold_probe = m;
                        plan::mul_plan mq;
                        if (plan::mul_query(n, n, false, plan::mul_limits{0, tm ? w : 1u}, mq).ok())
                            alg[m] = plan::mul_algorithm_name(plan::mul_describe(mq).algorithm);
                        const double v = bench([&] { if (!mul(ex, z.data(), a.data(), n, b.data(), n).ok()) std::abort(); });
                        if (!pass || v < tt[m]) tt[m] = v;
                    }
                plan::ntt48_team_fold_probe = 0;
                std::printf("foldab\t%u\t%zu\tnew %s %.0f\tno-fold %s %.0f\tnew/no %.3f\n", w, n, alg[0], tt[0], alg[1], tt[1], tt[0] / tt[1]);
                std::fflush(stdout);
                continue;
            }
#endif
            plan::mul_plan mp;
            const bool ok = plan::mul_query(n, n, false, plan::mul_limits{0, tm ? w : 1u}, mp).ok();
            const plan::mul_info d = ok ? plan::mul_describe(mp) : plan::mul_info{};
            std::vector<limb> za(2 * n + 8);   // a 64-byte aligned output (std::vector's large blocks are not)
            limb *zal = reinterpret_cast<limb *>((reinterpret_cast<uintptr_t>(za.data()) + 63) & ~uintptr_t(63));
            double t = 0, ta = 0;
            for (int pass = 0; pass < 5; ++pass) {   // interleaved, the best of each
                const double u1 = bench([&] { if (!mul(ex, z.data(), a.data(), n, b.data(), n).ok()) std::abort(); });
                const double u2 = bench([&] { if (!mul(ex, zal, a.data(), n, b.data(), n).ok()) std::abort(); });
                if (!pass || u1 < t) t = u1;
                if (!pass || u2 < ta) ta = u2;
            }
            std::printf("mulw aligned %.0f (output %% 64 = %u)\t", ta, unsigned(reinterpret_cast<uintptr_t>(z.data()) & 63));
            std::printf("mulw\t%u\t%zu\t%s x%u np %u ring %llu bits %u slots %u (%.3f n) cols %u\t%.0f\n", w, n,
                        plan::mul_algorithm_name(d.algorithm), d.width, d.np, (unsigned long long)d.ring, d.bits, d.transform,
                        double(d.transform) * d.bits / 64.0 / double(2 * n), d.columns, t);
            std::fflush(stdout);
        }
        if (tm) team_destroy(tm);
        return 0;
    }
    if (std::string(argv[1]) == "splitab") {   // probe splitab W NB...: residue_of of (nb / 2 + 2) x nb, the full NTT48 ring against the split one
        const plan::mul_rule rule{&plan::default_tuning(), tm ? w : 1u, false};
        for (int i = 3; i < argc; ++i) {
            const size_t nb = size_t(std::strtoull(argv[i], nullptr, 10)), s = (nb + 1) / 2, un = s + 1;
            std::vector<limb> b(nb), u(un), W(s + nb + 8);
            for (auto &v : b) v = rnd();
            for (auto &v : u) v = rnd();
            for (auto &v : W) v = rnd();
            b[nb - 1] |= limb(1) << 63;
            plan::residue_plan full{}, split{};
            if (!plan::residue_ntt48_ring(full, un, nb, false, tm ? w : 1u)) continue;
            const bool has = plan::residue_split(split, un, nb, tm ? w : 1u, true);
            double t[2] = {0, 0};
            for (int pass = 0; pass < 3; ++pass)
                for (int m = 0; m < (has ? 2 : 1); ++m) {
                    const plan::residue_plan &rp = m ? split : full;
                    std::vector<limb> X(size_t(plan::residue_limbs(rp)) + 8);
                    frame_scope scope(reg.stack());
                    const plan::residue_engine eng = plan::residue_prepare(rp, ex, b.data(), nb);
                    const double v = bench([&] { plan::residue_of(eng, ex, X.data(), W.data(), s + nb, u.data(), un, b.data(), nb, rule, plan::default_tuning()); });
                    if (!pass || v < t[m]) t[m] = v;
                }
            std::printf("splitab\t%u\t%zu\tfull np %u r %u ring %llu %.0f", w, nb, unsigned(full.nt.np), unsigned(full.nt.row_log),
                        (unsigned long long)full.ring, t[0]);
            if (has) std::printf("\tsplit np %u r %u ring %llu low %u %.0f\t%.3f", unsigned(split.nt.np), unsigned(split.nt.row_log),
                                 (unsigned long long)split.ring, split.low, t[1], t[1] / t[0]);
            std::printf("\n");
            std::fflush(stdout);
        }
        if (tm) team_destroy(tm);
        return 0;
    }
    if (std::string(argv[1]) == "cands") {   // probe cands W N...: n x n on every NTT48 candidate (Flat / Bailey, np 5..10) on W ranks
        const team_view tv{tm, 0, tm ? w : 1u};
        for (int i = 3; i < argc; ++i) {
            const size_t n = size_t(std::strtoull(argv[i], nullptr, 10));
            std::vector<limb> a(n), b(n);
            for (auto &v : a) v = rnd();
            for (auto &v : b) v = rnd();
            plan::mul_plan mp;
            (void)plan::mul_query(n, n, false, plan::mul_limits{0, tm ? w : 1u}, mp);
            const plan::mul_info d = plan::mul_describe(mp);
            std::printf("cands\t%u\t%zu\troute %s np %u x%u", w, n, plan::mul_algorithm_name(d.algorithm), d.np, d.width);
            for (int flat = 1; flat >= 0; --flat)
                for (unsigned np = 5; np <= 10; ++np) {
                    plan::ntt48_plan p;
                    if (!plan::ntt48_query_candidate(n, n, false, np, flat != 0, p, tm ? w : 1u).ok()) continue;
                    frame &fs = reg.stack();
                    const double t = bench([&] {
                        frame_scope scope(fs);
                        frame tables(fs.take(size_t(p.table_bytes), 64), size_t(p.table_bytes));
                        const void *h = plan::ntt48_prepare(p, tables, tv);
                        void *work = fs.take(size_t(p.work_bytes), p.work_alignment < 64 ? 64 : size_t(p.work_alignment));
                        limb *out = fs.take<limb>(2 * n);
                        plan::ntt48_execute(p, h, out, a.data(), b.data(), work, tv);
                    });
                    std::printf("\t%s%u r%u x%u %.0f", flat ? "F" : "B", np, unsigned(p.row_log), unsigned(p.width), t / 1000);
                }
            std::printf("\n");
            std::fflush(stdout);
        }
        if (tm) team_destroy(tm);
        return 0;
    }
    if (std::string(argv[1]) == "fdiv") {   // probe fdiv W N ITERS: fp::div of the 1.7 n / 0.7 n shape alone (for perf)
        const size_t n = size_t(std::strtoull(argv[3], nullptr, 10)), nb = n * 7 / 10, na = n * 17 / 10;
        std::vector<limb> a(na), b(nb), zz(4 * n + 64);
        for (auto &v : a) v = rnd();
        for (auto &v : b) v = rnd();
        b[nb - 1] |= limb(1) << 63;
        for (int i = 0, it = std::atoi(argv[4]); i < it; ++i) {
            fp::fxr o{};
            if (!fp::div(ex, o, zz.data(), fp::fx{a.data(), int64_t(na), uint64_t(na)}, fp::fx{b.data(), int64_t(nb), uint64_t(nb)}, -64).ok())
                std::abort();
        }
        if (tm) team_destroy(tm);
        return 0;
    }
    if (std::string(argv[1]) == "blocks") {   // probe blocks W N ITERS [RATIO]: the blocks method alone (for perf), shape 1.7 n / 0.7 n
                                              // (with RATIO: nb = N, qn = RATIO nb)
        const size_t n = size_t(std::strtoull(argv[3], nullptr, 10));
        const size_t nb = argc > 5 ? n : n * 7 / 10, na = argc > 5 ? nb + size_t(double(nb) * std::atof(argv[5])) - 1 : n * 17 / 10;
        std::vector<limb> a(na), b(nb), q(na - nb + 1);
        for (auto &v : a) v = rnd();
        for (auto &v : b) v = rnd();
        b[nb - 1] |= limb(1) << 63;
        const bool rem = std::getenv("REM") != nullptr;   // REM: with the remainder (divrem), the dispatch's plan
        std::vector<limb> rr(nb);
        plan::div_plan dp;
        if (rem ? !plan::div_query(na, nb, plan::residue_want::remainder, plan::mul_limits{0, tm ? w : 1u}, dp).ok()
                : !plan::div_query_method(na, nb, plan::residue_want::quotient, plan::div_method::blocks, 0, plan::mul_limits{0, tm ? w : 1u}, dp).ok())
            return 5;
        const plan::div_info di = plan::div_describe(dp);
        std::printf("blocks s %llu t %llu residue %u ring %llu yspec %d\n", (unsigned long long)di.s, (unsigned long long)di.t,
                    unsigned(di.residue), (unsigned long long)di.ring, int(di.yspec));
        for (int i = 0, it = std::atoi(argv[4]); i < it; ++i) plan::div_execute(dp, ex, q.data(), rem ? rr.data() : nullptr, a.data(), b.data());
        if (tm) team_destroy(tm);
        return 0;
    }
    for (int i = 3; i < argc; ++i) {
        const size_t n = size_t(std::strtoull(argv[i], nullptr, 10));
        for (int shape = 0; shape < 2; ++shape) {
            const size_t nb = shape ? n * 7 / 10 : n, na = shape ? n * 17 / 10 : 2 * n, qn = na - nb + 1;
            std::vector<limb> a(na), b(nb), q(qn), p(2 * n);
            for (auto &v : a) v = rnd();
            for (auto &v : b) v = rnd();
            b[nb - 1] |= limb(1) << 63;
            const double t_div = bench([&] { if (!div(ex, q.data(), a.data(), na, b.data(), nb).ok()) std::abort(); });
            auto forced = [&](plan::div_method m) {
                plan::div_plan dp;
                if (!plan::div_query_method(na, nb, plan::residue_want::quotient, m, 0, plan::mul_limits{0, tm ? w : 1u}, dp).ok())
                    return 0.0;
                return bench([&] { plan::div_execute(dp, ex, q.data(), nullptr, a.data(), b.data()); });
            };
            const double t_single = forced(plan::div_method::single), t_blocks = forced(plan::div_method::blocks);
            const double t_mul = bench([&] { if (!mul(ex, p.data(), a.data(), n, b.data(), std::min(nb, n)).ok()) std::abort(); });
            plan::div_plan dp;
            (void)plan::div_query(na, nb, plan::residue_want::quotient, plan::mul_limits{0, tm ? w : 1u}, dp);
            std::printf("div\t%u\t%zu\t%zu\t%zu\tdispatch %.0f (%s s %llu t %llu)\tsingle %.0f\tblocks %.0f\tmul %.0f\n", w, n, na, nb,
                        t_div, plan::div_method_name(plan::div_method(dp.method)), (unsigned long long)dp.s,
                        (unsigned long long)dp.t, t_single, t_blocks, t_mul);
            std::fflush(stdout);
        }
    }
    if (tm) team_destroy(tm);
    return 0;
}
