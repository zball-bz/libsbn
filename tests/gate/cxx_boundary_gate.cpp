// SPDX-License-Identifier: LGPL-3.0-or-later
// The C++ layer's boundary to the library (refactor R3, bench/runs/2026-11-11_cxx_boundary):
//   frames: every sbn4::Integer operation that can need a frame (mul, sqr, divrem, div, rem, sqrt, gcd, to_string,
//     from_string), without a scope, over shapes on both sides of each operation's frameless range: where its one call
//     runs on an empty frame (the oracle: the api call on an exec with no room) no scratch is taken, else exactly one
//     scratch frame of the bytes the operation's own query quotes with no memory limit (its first choice), and the
//     value is the scope's; in checked builds the operation's own query runs once where a frame is needed and never
//     where none is (no call that fails first and plans again; the C++ layer's frameless tests are the plan layer's).
//   plans: the products at 140000, 400000 and 1000000 limbs (and the square at 1000000) without a scope run the plan a
//     scope with ample room gives: the scratch is that plan's quote, and its description (algorithm, primes, bits,
//     transform, columns) is the plan mul_query gives within a region's room; the smallest step's plan (a call on an
//     empty frame, then its quote: before R3) describes another one there.
//   throws (checked builds only, the sanitizers' included: alloc_counters::fail_after, the fault injector, exists there
//     alone; refactor R3b): every allocation of an operation (its result blocks, its scratch) made to throw in turn for
//     Integer and Ball operations, with and without room in the target, with and without a scope: the targets are
//     untouched (value, block, capacity; a Ball target whose own block the ball layer wrote before its status is
//     [0 +- inf]: cxx/ball.cpp run_into), and no block outlives the throw (blocks taken - blocks freed). Native builds
//     skip them and say so.
#include "api/div.hpp"
#include "api/gcd.hpp"
#include "api/mul.hpp"
#include "api/radix.hpp"
#include "api/sqrt.hpp"
#include "common/query_count.hpp"
#include "cxx/ball.hpp"
#include "plan/fexp.hpp"
#include "plan/fp.hpp"
#include "support/gate.hpp"
#include <algorithm>
#include <cstring>
#include <functional>
#include <memory>
#include <new>
#include <sched.h>
#include <string>
#include <vector>

namespace {

using sbn4::Ball;
using sbn4::Integer;
using sbn4::cxx::limb;
namespace cx = sbn4::cxx;
namespace pl = sbn4::plan;
gate::rng R(0xb0a4d4);
uint64_t cases = 0, framed = 0, frameless = 0;
sbn4::region reg;

Integer rand_int(size_t n, bool neg = false) {
    std::vector<limb> d(n ? n : 1);
    for (auto &w : d) w = R();
    if (n) d[n - 1] |= limb(1) << 63;
    return Integer::from_limbs(d.data(), n, neg);
}
std::vector<limb> mag(const Integer &x) { return std::vector<limb>(x.limbs(), x.limbs() + x.size()); }

#if SBN4_CHECKED
uint64_t throws = 0, unbounded = 0;
uint64_t live_blocks() { return cx::counters().blocks.load() - cx::counters().freed.load(); }
uint64_t own_queries(sbn4::detail::query_kind k) {
    uint64_t c[unsigned(sbn4::detail::query_kind::count)];
    sbn4::detail::query_counts(c);
    return c[unsigned(k)];
}
#endif

// One shape of one operation: run_cxx() the C++ call without a scope, scoped() the same in a scope (its value: the
// reference), oracle(e) the api one call on an exec (ok on an empty frame: frameless), quote() the operation's query
// with no limit (its frame_bytes)
struct shape {
    const char *op;
    size_t n1, n2;
    sbn4::detail::query_kind kind;
    std::function<std::string()> run_cxx, scoped;
    std::function<bool(const sbn4::exec &)> oracle;
    std::function<uint64_t()> quote;
};
void frame_case(const shape &s) {
    sbn4::frame none;
    const sbn4::exec e0{none, {}};
    const bool fl = s.oracle(e0);
    const uint64_t q = fl ? 0 : s.quote();
#if SBN4_CHECKED
    auto &c = cx::counters();
    const uint64_t n0 = c.scratch.load(), b0 = c.scratch_bytes.load();
    const uint64_t q0 = own_queries(s.kind);
#endif
    const std::string v = s.run_cxx();
#if SBN4_CHECKED
    const uint64_t dn = c.scratch.load() - n0, db = c.scratch_bytes.load() - b0;
    const uint64_t dq = own_queries(s.kind) - q0;   // (the C++ layer's frameless tests exactly the plan layer's)
    CHECK_MSG(dq == (fl ? 0u : 1u), "%s %zu x %zu (%s): its own query %llu times without a scope", s.op, s.n1, s.n2,
              fl ? "frameless" : "framed", (unsigned long long)dq);
    CHECK_MSG(dn == (fl ? 0u : 1u) && db == q, "%s %zu x %zu (%s): %llu scratch of %llu B, expected %u of %llu", s.op, s.n1,
              s.n2, fl ? "frameless" : "framed", (unsigned long long)dn, (unsigned long long)db, fl ? 0u : 1u,
              (unsigned long long)q);
#else
    (void)q;
#endif
    std::string w;
    {
        cx::scope sc(reg);
        w = s.scoped();
    }
    CHECK_MSG(v == w, "%s %zu x %zu: without a scope a value other than the scope's", s.op, s.n1, s.n2);
    ++cases, ++(fl ? frameless : framed);
}
std::string key(const Integer &a, const Integer &b = Integer()) {
    return cx::to_string(a, 16) + "/" + cx::to_string(b, 16);
}

void frames() {
    using qk = sbn4::detail::query_kind;
    const pl::mul_limits free{0, 1};
    std::vector<limb> out1(1 << 18), out2(1 << 18);
    std::vector<uint8_t> text(1 << 22);
    // products and squares: the S tier (the table, the inline shapes), the M tier, unbalanced
    const size_t pairs[][2] = {{1, 1}, {8, 8}, {9, 2}, {20, 13}, {64, 64}, {100, 3}, {128, 128}, {200, 199}, {400, 300},
                               {1000, 1000}, {3000, 20}, {3000, 3000}, {9000, 400}, {20000, 20000}};
    for (const auto &pr : pairs)
        for (bool sq : {false, true}) {
            if (sq && pr[0] != pr[1]) continue;
            const Integer a = rand_int(pr[0], R() & 1), b = sq ? a : rand_int(pr[1], R() & 1);
            Integer r = rand_int(pr[0] + pr[1] + 2);   // (room: the scratch alone counts)
            const std::vector<limb> A = mag(a), B = mag(b);
            frame_case({sq ? "sqr" : "mul", pr[0], pr[1], qk::mul,
                        [&] { sq ? cx::sqr(r, a) : cx::mul(r, a, b); return key(r); },
                        [&] { Integer t; sq ? cx::sqr(t, a) : cx::mul(t, a, b); return key(t); },
                        [&](const sbn4::exec &e) {
                            return (sq ? sbn4::sqr(e, out1.data(), A.data(), A.size())
                                       : sbn4::mul(e, out1.data(), A.data(), A.size(), B.data(), B.size())).ok();
                        },
                        [&] {
                            pl::mul_plan p;
                            CHECK(pl::mul_query(A.size(), B.size(), sq, free, p).ok());
                            return p.frame_bytes;
                        }});
        }
    // division: the three entries on long and short quotients, divisors of 1 .. 3000 limbs
    const size_t divs[][2] = {{1, 1}, {5, 2}, {9, 3}, {30, 16}, {31, 16}, {40, 30}, {66, 2}, {200, 3}, {200, 8}, {300, 100},
                              {255, 128}, {600, 300}, {2000, 1000}, {3010, 3000}, {9000, 3000}};
    for (const auto &dv : divs)
        for (int which = 0; which < 3; ++which) {
            const Integer a = rand_int(dv[0], R() & 1), b = rand_int(dv[1], R() & 1);
            Integer q = rand_int(dv[0] + 2), r = rand_int(dv[1] + 2);
            const std::vector<limb> A = mag(a), B = mag(b);
            const pl::residue_want want = which == 1 ? pl::residue_want::quotient : pl::residue_want::remainder;
            frame_case({which == 0 ? "divrem" : which == 1 ? "div" : "rem", dv[0], dv[1], qk::div,
                        [&] {
                            if (which == 0) CHECK(cx::divrem(q, r, a, b).ok());
                            if (which == 1) CHECK(cx::div(q, a, b).ok());
                            if (which == 2) CHECK(cx::rem(r, a, b).ok());
                            return which == 1 ? key(q) : which == 2 ? key(r) : key(q, r);
                        },
                        [&] {
                            Integer s, t;
                            if (which == 0) CHECK(cx::divrem(s, t, a, b).ok());
                            if (which == 1) CHECK(cx::div(s, a, b).ok());
                            if (which == 2) CHECK(cx::rem(t, a, b).ok());
                            return which == 1 ? key(s) : which == 2 ? key(t) : key(s, t);
                        },
                        [&](const sbn4::exec &e) {
                            return pl::fdiv_residue(e, out1.data(), want == pl::residue_want::remainder ? out2.data() : nullptr,
                                                    A.data(), A.size(), B.data(), B.size(), want).ok();
                        },
                        [&] {
                            pl::div_plan p;
                            CHECK(pl::div_query(A.size(), B.size(), want, free, p).ok());
                            return p.frame_bytes;
                        }});
        }
    // square roots: the word method, the S kernel's root to sqrt_small_max limbs, the planned root
    const size_t roots[] = {1, 2, 4, 5, 100, pl::sqrt_small_max - 1, pl::sqrt_small_max, pl::sqrt_small_max + 1, 1000, 5000};
    for (size_t n : roots) {
        const Integer a = rand_int(n);
        Integer s = rand_int(n);
        const std::vector<limb> A = mag(a);
        frame_case({"sqrt", n, 0, qk::sqrt, [&] { CHECK(cx::sqrt(s, a).ok()); return key(s); },
                    [&] { Integer t; CHECK(cx::sqrt(t, a).ok()); return key(t); },
                    [&](const sbn4::exec &e) { return sbn4::sqrt(e, out1.data(), A.data(), A.size()).ok(); },
                    [&] {
                        pl::sqrt_plan p;
                        CHECK(pl::sqrt_query(A.size(), pl::root_want::root, free, p).ok());
                        return p.frame_bytes;
                    }});
    }
    // gcd: an operand of at most two limbs, both below gcd_hgcd_min, from it (the HGCD)
    const size_t gcds[][2] = {{2, 1000}, {1000, 1}, {50, 40}, {pl::gcd_hgcd_min - 1, pl::gcd_hgcd_min - 1},
                              {pl::gcd_hgcd_min, 300}, {pl::gcd_hgcd_min, pl::gcd_hgcd_min}, {2000, 1500}};
    for (const auto &gp : gcds) {
        Integer a = rand_int(gp[0]), b = rand_int(gp[1]);
        if (gp[0] > 3 && gp[1] > 3) {   // (a common factor: a long gcd)
            const Integer c = rand_int(std::min(gp[0], gp[1]) / 3);
            a = a * c, b = b * c;
        }
        Integer g = rand_int(gp[0] + gp[1]);
        const std::vector<limb> A = mag(a), B = mag(b);
        frame_case({"gcd", A.size(), B.size(), qk::gcd, [&] { cx::gcd(g, a, b); return key(g); },
                    [&] { Integer t; cx::gcd(t, a, b); return key(t); },
                    [&](const sbn4::exec &e) {
                        size_t gn = 0;
                        return sbn4::gcd(e, out1.data(), gn, A.data(), A.size(), B.data(), B.size()).ok();
                    },
                    [&] {
                        pl::gcd_plan p;
                        CHECK(pl::gcd_query(A.size(), B.size(), free, p).ok());
                        return p.frame_bytes;
                    }});
    }
    // text: bases 10 (the decimal methods, the serial and tree ones), 16 (bits: no frame), 7; 1 .. 3000 limbs
    for (size_t n : {1, 2, 3, 6, 7, 8, 11, 12, 20, 21, 30, 100, 300, 1000, 3000})
        for (unsigned base : {10u, 16u, 7u, 36u}) {
            const Integer a = rand_int(n, R() & 1);
            const std::vector<limb> A = mag(a);
            sbn4::format_shape fs;
            fs.base = base, fs.limbs = n;
            uint8_t alpha[64];
            sbn4::radix_alphabet(base, alpha);
            frame_case({"to_string", n, base, qk::format, [&] { return cx::to_string(a, base); },
                        [&] { return cx::to_string(a, base); },
                        [&](const sbn4::exec &e) {
                            sbn4::format_result fr;
                            return sbn4::format(e, text.data(), fr, A.data(), fs, alpha).ok();
                        },
                        [&] {
                            pl::format_plan p;
                            CHECK(pl::format_query(fs, alpha, free, p).ok());
                            return p.frame_bytes;
                        }});
            const std::string t = cx::to_string(a, base);
            const size_t digits = t.size() - (t[0] == '-');
            sbn4::parse_shape ps;
            ps.base = base, ps.integer_digits = digits;
            std::vector<uint8_t> vals(digits);
            for (size_t i = 0; i < digits; ++i) {
                const char ch = t[i + (t[0] == '-')];
                vals[i] = uint8_t(ch <= '9' ? ch - '0' : ch - 'a' + 10);
            }
            Integer r = rand_int(n + 2);
            frame_case({"from_string", digits, base, qk::parse,
                        [&] { CHECK(cx::from_string(r, t, base).ok()); return key(r); },
                        [&] { Integer u; CHECK(cx::from_string(u, t, base).ok()); return key(u); },
                        [&](const sbn4::exec &e) {
                            uint64_t bad = 0;
                            return sbn4::parse(e, out1.data(), bad, vals.data(), ps).ok();
                        },
                        [&] {
                            pl::parse_plan p;
                            CHECK(pl::parse_query(ps, nullptr, free, p).ok());
                            return p.frame_bytes;
                        }});
        }
}

// the products where the smallest step differs from the first choice: without a scope, the first choice (the plan a
// scope with room runs)
void plans() {
    for (size_t n : {140000, 400000, 1000000})
        for (bool sq : {false, true}) {
            if (sq && n != 1000000) continue;
            const Integer a = rand_int(n), b = sq ? a : rand_int(n);
            pl::mul_plan fr{}, sc{}, ls{};
            CHECK(pl::mul_query(n, n, sq, {0, 1}, fr).ok());
            CHECK(pl::mul_query(n, n, sq, {reg.stack().room(1), 1}, sc).ok());   // (what a scope's mul_fresh queries)
            const sbn4::status s1 = pl::mul_query(n, n, sq, {1, 1}, ls);
            CHECK(s1.c == sbn4::code::insufficient && pl::mul_query(n, n, sq, {s1.needed, 1}, ls).ok());
            const pl::mul_info df = pl::mul_describe(fr), ds = pl::mul_describe(sc), dl = pl::mul_describe(ls);
            auto same = [](const pl::mul_info &x, const pl::mul_info &y) {
                return x.algorithm == y.algorithm && x.np == y.np && x.bits == y.bits && x.transform == y.transform &&
                       x.columns == y.columns && x.width == y.width;
            };
#if SBN4_CHECKED
            auto &c = cx::counters();
            const uint64_t n0 = c.scratch.load(), b0 = c.scratch_bytes.load();
#endif
            Integer r;
            sq ? cx::sqr(r, a) : cx::mul(r, a, b);
#if SBN4_CHECKED
            const uint64_t dn = c.scratch.load() - n0, db = c.scratch_bytes.load() - b0;
            std::printf("    %s %zu: without a scope %s np %u bits %u (%llu B); a scope's %s np %u; the smallest step %s np %u (%llu B)\n",
                        sq ? "sqr" : "mul", n, pl::mul_algorithm_name(df.algorithm), df.np, df.bits, (unsigned long long)db,
                        pl::mul_algorithm_name(ds.algorithm), ds.np, pl::mul_algorithm_name(dl.algorithm), dl.np,
                        (unsigned long long)ls.frame_bytes);
            CHECK_MSG(dn == 1 && db == fr.frame_bytes, "%s %zu: without a scope %llu scratch of %llu B, the first choice quotes %llu",
                      sq ? "sqr" : "mul", n, (unsigned long long)dn, (unsigned long long)db, (unsigned long long)fr.frame_bytes);
#endif
            CHECK_MSG(same(df, ds) && fr.frame_bytes == sc.frame_bytes, "%zu: the no-limit plan is not the scope's", n);
            CHECK_MSG(!same(dl, df) && ls.frame_bytes != fr.frame_bytes, "%zu: the smallest step is the first choice here", n);
            Integer t;
            {
                cx::scope s(reg);
                sq ? cx::sqr(t, a) : cx::mul(t, a, b);
            }
            CHECK(t == r);
            ++cases;
        }
}

void ball_preferred_and_team_and_cmp() {
    auto same_ball = [](const Ball &x, const Ball &y) {
        const auto xv = x.view(), yv = y.view();
        if (xv.m.e != yv.m.e || xv.m.ns != yv.m.ns || xv.r.m != yv.r.m || xv.r.e != yv.r.e) return false;
        const size_t n = size_t(sbn4::fp::len(xv.m.ns));
        return !n || std::memcmp(xv.m.d, yv.m.d, n * sizeof(limb)) == 0;
    };
    // 1. Scopeless Ball mul at 140k x 140k full precision picks preferred (Flat) plan, not smallest-memory (Bailey) fallback.
    {
        const size_t n = 140000;
        const int64_t p = int64_t(2 * n) * 64;
        const Ball a(rand_int(n), p), b(rand_int(n), p);
        const auto w = sbn4::ball::mul_prepare(a.view(), b.view(), p);
        pl::fp_plan pref{}, minp{};
        const auto sh = sbn4::fp::mul_shape(a.view().m, b.view().m, w.q.leps);
        CHECK(pl::fp_mul_query(sh, false, {0, 1}, pref).ok());
        const sbn4::status s1 = pl::fp_mul_query(sh, false, {1, 1}, minp);
        CHECK(s1.c == sbn4::code::insufficient && s1.needed < pref.frame_bytes);
#if SBN4_CHECKED
        auto &c = cx::counters();
        const uint64_t n0 = c.scratch.load(), b0 = c.scratch_bytes.load();
#endif
        Ball r;
        cx::mul(r, a, b, p);
#if SBN4_CHECKED
        CHECK_MSG(c.scratch.load() - n0 == 1 && c.scratch_bytes.load() - b0 == pref.frame_bytes,
                  "Ball mul %zu scopeless: scratch %llu of %llu B, expected 1 of %llu B (preferred)",
                  n, (unsigned long long)(c.scratch.load() - n0), (unsigned long long)(c.scratch_bytes.load() - b0),
                  (unsigned long long)pref.frame_bytes);
#endif
        Ball t;
        {
            cx::scope sc(reg);
            cx::mul(t, a, b, p);
        }
        CHECK(same_ball(r, t));
        ++cases;
    }
    // 2. Scopeless Ball exp at 5000 limbs picks M_BURST preferred frame, not M_LEAN fallback.
    {
        const int64_t p = 5000 * 64;
        Ball x(0.75);
        x.set_precision(p);
        const auto w = sbn4::ball::fn_prepare(sbn4::ball::fn::exp, x.view(), p);
        pl::fp_exp_plan pref{};
        CHECK(pl::fp_exp_query(w.need, false, {0, 1}, pref).ok());
        CHECK(pl::fp_exp_method(pref.method) == pl::fp_exp_method::burst);
        pl::fp_exp_plan minp{};
        const sbn4::status s1 = pl::fp_exp_query(w.need, false, {1, 1}, minp);
        CHECK(s1.c == sbn4::code::insufficient && s1.needed < pref.frame_bytes);
#if SBN4_CHECKED
        auto &c = cx::counters();
        const uint64_t n0 = c.scratch.load(), b0 = c.scratch_bytes.load();
#endif
        Ball r;
        cx::apply(r, sbn4::ball::fn::exp, x, p);
#if SBN4_CHECKED
        CHECK_MSG(c.scratch.load() - n0 == 1 && c.scratch_bytes.load() - b0 == pref.frame_bytes,
                  "Ball exp 5000 scopeless: scratch %llu of %llu B, expected 1 of %llu B (burst)",
                  (unsigned long long)(c.scratch.load() - n0), (unsigned long long)(c.scratch_bytes.load() - b0),
                  (unsigned long long)pref.frame_bytes);
#endif
        Ball t;
        {
            cx::scope sc(reg);
            cx::apply(t, sbn4::ball::fn::exp, x, p);
        }
        CHECK(same_ball(r, t));
        ++cases;
    }
    // 3. Scope overflow with a 2-rank team preserves team (verified via painted worker stack) and preferred plan
    //    for both Ball and Integer.
    {
        std::vector<int> cpus;
        cpu_set_t cset;
        if (sched_getaffinity(0, sizeof cset, &cset) == 0)
            for (int c = 0; c < CPU_SETSIZE && cpus.size() < 2; ++c)
                if (CPU_ISSET(c, &cset)) cpus.push_back(c);
        if (cpus.size() == 2) {
            sbn4::region ball_team, int_team;
            sbn4::region_options so;
            so.bytes = uint64_t(6) << 20;   // 2 MiB team + 4 MiB value stack: overflows on 140k mul
            so.team.cpus = cpus.data();
            so.team.width = 2;
            so.team.paint_stacks = !gate::tsan;   // reading a live worker's stack bytes directly trips TSan
            CHECK(ball_team.create(so).ok());
            CHECK(int_team.create(so).ok());
            const size_t n = 140000;
            const int64_t p = int64_t(2 * n) * 64;
            const Integer ia = rand_int(n), ib = rand_int(n);
            const Ball a(ia, p), b(ib, p);
            const auto w = sbn4::ball::mul_prepare(a.view(), b.view(), p);
            pl::fp_plan pref2{};
            CHECK(pl::fp_mul_query(sbn4::fp::mul_shape(a.view().m, b.view().m, w.q.leps), false, {0, 2}, pref2).ok());
            pl::mul_plan ipref2{};
            CHECK(pl::mul_query(n, n, false, {0, 2}, ipref2).ok());
            Ball r_team, r_ref;
            Integer ir_team, ir_ref;
            {
                cx::scope sc(ball_team);
                const size_t idle_ball = gate::tsan ? 0 : sbn4::team_stack_used(ball_team.team(), 1);
#if SBN4_CHECKED
                auto &c = cx::counters();
                const uint64_t b0 = c.scratch_bytes.load();
#endif
                cx::mul(r_team, a, b, p);
#if SBN4_CHECKED
                CHECK_MSG(c.scratch_bytes.load() - b0 == pref2.frame_bytes,
                          "Ball mul team overflow: scratch %llu B, expected 2-thread preferred %llu B",
                          (unsigned long long)(c.scratch_bytes.load() - b0), (unsigned long long)pref2.frame_bytes);
#endif
                if (!gate::tsan) {
                    const size_t used_ball = sbn4::team_stack_used(ball_team.team(), 1);
                    CHECK_MSG(used_ball > idle_ball + 4096,
                              "Ball mul heap overflow did not run team worker rank 1 (idle %zu B, after %zu B)",
                              idle_ball, used_ball);
                }
                const Ball pi_team = Ball::constant(sbn4::ball::constant::pi, 1 << 18);
                const Ball pi_ref = [&] {
                    cx::scope sc2(reg);
                    return Ball::constant(sbn4::ball::constant::pi, 1 << 18);
                }();
                CHECK(same_ball(pi_team, pi_ref));
            }
            {
                cx::scope sc(int_team);
                const size_t idle_int = gate::tsan ? 0 : sbn4::team_stack_used(int_team.team(), 1);
#if SBN4_CHECKED
                auto &c = cx::counters();
                const uint64_t b0 = c.scratch_bytes.load();
#endif
                cx::mul(ir_team, ia, ib);
#if SBN4_CHECKED
                CHECK_MSG(c.scratch_bytes.load() - b0 == ipref2.frame_bytes,
                          "Integer mul team overflow: scratch %llu B, expected 2-thread preferred %llu B",
                          (unsigned long long)(c.scratch_bytes.load() - b0), (unsigned long long)ipref2.frame_bytes);
#endif
                if (!gate::tsan) {
                    const size_t used_int = sbn4::team_stack_used(int_team.team(), 1);
                    CHECK_MSG(used_int > idle_int + 4096,
                              "Integer mul heap overflow did not run team worker rank 1 (idle %zu B, after %zu B)",
                              idle_int, used_int);
                }
            }
            {
                cx::scope sc(reg);
                cx::mul(r_ref, a, b, p);
                cx::mul(ir_ref, ia, ib);
            }
            CHECK(same_ball(r_team, r_ref));
            CHECK(ir_team == ir_ref);
            ++cases;
        }
    }
    // 4. Preferred-plan OOM degradation: when pref_fn quotes an unallocatable size, run() degrades to st.needed.
    {
        bool ran = false;
        cx::run(
            [](uint32_t) -> uint64_t { return uint64_t(1) << 60; },
            [&](const sbn4::exec &e) -> sbn4::status {
                if (e.stack.room(64) < 4096) return sbn4::status{sbn4::code::insufficient, sbn4::subject::memory_bytes, 0, 4096, 0};
                (void)e.stack.take(4096, 64);
                ran = true;
                return sbn4::ok_status();
            });
        CHECK(ran);
        ++cases;
    }
    // 5. Ball cmp with 10^8 exponent gap resolves in O(1) with zero heap allocations.
    {
        Ball big, tiny;
        cx::mul_2exp(big, Ball(1), 100000000);
        cx::mul_2exp(tiny, Ball(1), -100000000);
        Ball nbig = -big, ntiny = -tiny;
#if SBN4_CHECKED
        auto &c = cx::counters();
        const uint64_t s0 = c.scratch.load(), bl0 = c.blocks.load();
#endif
        CHECK(cx::cmp(big, tiny) == sbn4::ball::tri::gt);
        CHECK(cx::cmp(tiny, big) == sbn4::ball::tri::lt);
        CHECK(cx::cmp(nbig, ntiny) == sbn4::ball::tri::lt);
        CHECK(cx::cmp(ntiny, nbig) == sbn4::ball::tri::gt);
        CHECK(cx::cmp(nbig, tiny) == sbn4::ball::tri::lt);
        CHECK(cx::cmp(big, ntiny) == sbn4::ball::tri::gt);
        CHECK(sbn4::ball::cmp_need(big.view(), tiny.view()) == 0);
#if SBN4_CHECKED
        CHECK(c.scratch.load() == s0 && c.blocks.load() == bl0);
#endif
        ++cases;
    }
}

#if SBN4_CHECKED
// Every allocation of f made to throw in turn: f(), with fail_after = 1, 2, ... until f completes. On each throw the
// targets untouched (snapshot() before each try gives the test) and the blocks alive before
using untouched_test = std::function<bool()>;
void each_throw(const char *what, const std::function<void()> &f, const std::function<untouched_test()> &snapshot) {
    auto &c = cx::counters();
    for (uint64_t k = 1; k < 16; ++k) {
        const untouched_test untouched = snapshot();
        const uint64_t live = live_blocks();
        bool threw = false;
        c.fail_after.store(k);
        try {
            f();
        } catch (const std::bad_alloc &) {
            threw = true;
        }
        const bool fired = c.fail_after.load() == 0;
        c.fail_after.store(0);
        if (!threw) {   // (fewer than k allocations: the injection never reached 0)
            CHECK_MSG(!fired, "%s: the injected failure fired without a throw", what);
            return;
        }
        ++throws;
        CHECK_MSG(untouched(), "%s: a target changed by a call that threw (allocation %llu)", what, (unsigned long long)k);
        CHECK_MSG(live_blocks() == live, "%s: %lld blocks outlive the throw at allocation %llu", what,
                  (long long)(live_blocks() - live), (unsigned long long)k);
    }
    CHECK_MSG(false, "%s: still throwing after 15 allocations", what);
}
struct snap {   // an Integer's value, block and capacity
    std::vector<limb> d;
    const limb *p;
    size_t cap;
    bool neg;
    explicit snap(const Integer &x) : d(mag(x)), p(x.limbs()), cap(x.capacity()), neg(x.negative()) {}
    bool same(const Integer &x) const { return mag(x) == d && x.limbs() == p && x.capacity() == cap && x.negative() == neg; }
};
struct bsnap {   // a Ball's bits and block
    std::vector<limb> d;
    sbn4::ball::bx v;
    size_t cap;
    int64_t p;
    explicit bsnap(const Ball &x) : d(x.view().m.d, x.view().m.d + sbn4::fp::len(x.view().m.ns)), v(x.view()), cap(x.capacity()), p(x.precision()) {}
    bool same(const Ball &x) const {
        const sbn4::ball::bx w = x.view();
        if (w.m.d == v.m.d && x.capacity() == cap && x.precision() == p && !w.m.ns && !w.m.e &&
            sbn4::ball::mag_is_inf(w.r) && sbn4::fp::len(v.m.ns)) {   // (its own block written first: [0 +- inf])
            ++unbounded;
            return true;
        }
        return w.m.d == v.m.d && w.m.ns == v.m.ns && w.m.e == v.m.e && w.r.m == v.r.m && w.r.e == v.r.e && x.capacity() == cap &&
               x.precision() == p && std::vector<limb>(w.m.d, w.m.d + sbn4::fp::len(w.m.ns)) == d;
    }
};

void integer_throws(bool scoped) {
    const Integer a = rand_int(3000), b = rand_int(2900), a2 = rand_int(5999), c = rand_int(1000), d = rand_int(800);
    const std::string t = cx::to_string(rand_int(1000));
    for (int room = 0; room < 2; ++room) {   // the target: the shared zero (a new block), or a block with room
        Integer r, q;
        auto same = [&]() -> untouched_test {
            auto sr = std::make_shared<snap>(r), sq = std::make_shared<snap>(q);
            return [&r, &q, sr, sq] { return sr->same(r) && sq->same(q); };
        };
        // (fresh targets for each operation: one that completed leaves its target with room)
        auto T = [&](const char *what, const std::function<void()> &f) {
            r = room ? rand_int(7000) : Integer(), q = room ? rand_int(7000) : Integer();
            each_throw(what, f, same);
        };
        T("mul", [&] { cx::mul(r, a, b); });
        T("sqr", [&] { cx::sqr(r, a); });
        T("divrem", [&] { (void)cx::divrem(q, r, a2, b); });
        T("divrem (school)", [&] { (void)cx::divrem(q, r, c, Integer(7)); });
        T("div", [&] { (void)cx::div(q, a2, b); });
        T("rem", [&] { (void)cx::rem(r, a2, b); });
        T("rem (short quotient)", [&] { (void)cx::rem(r, a, b); });
        T("sqrt", [&] { (void)cx::sqrt(r, a2); });
        T("gcd", [&] { cx::gcd(r, c, d); });
        T("from_string", [&] { (void)cx::from_string(r, t); });
        T("to_string", [&] { (void)cx::to_string(a); });
        T("a * b", [&] { r = a * b; });
        T("q = a / b", [&] { q = a2 / b; });
        (void)scoped;
    }
}

void ball_throws() {
    auto ball = [](size_t n, int64_t p) {
        std::vector<limb> d(n);
        for (auto &w : d) w = R();
        d[n - 1] |= limb(1) << 62;
        Ball x(Integer::from_limbs(d.data(), n, false), p);
        x.add_error_2exp(64 * int64_t(1) - p - 20);
        return x;
    };
    const int64_t p = 64 * 700;   // (above the fp kernels' inline range: frames)
    const Ball a = ball(700, p), b = ball(690, p);
    Ball s(0.75);
    s.set_precision(p).add_error_2exp(-p - 8);
    for (int room = 0; room < 2; ++room) {
        Ball r;
        auto same = [&]() -> untouched_test {
            auto sr = std::make_shared<bsnap>(r);
            return [&r, sr] { return sr->same(r); };
        };
        auto T = [&](const char *what, const std::function<void()> &f) {   // (fresh targets, as integer_throws)
            r = room ? ball(2000, p) : Ball();
            each_throw(what, f, same);
        };
        T("Ball mul", [&] { cx::mul(r, a, b, p); });
        T("Ball div", [&] { cx::div(r, a, b, p); });
        T("Ball sqrt", [&] { cx::sqrt(r, a, p); });
        T("Ball exp", [&] { cx::apply(r, sbn4::ball::fn::exp, s, p); });
        T("Ball pow", [&] { cx::pow(r, s, s, p); });
        T("Ball root", [&] { cx::root(r, a, 3, p); });
        T("Ball atan2", [&] { cx::atan2(r, a, b, p); });
        T("Ball add", [&] { cx::add(r, a, b, p); });
        T("Ball a * b", [&] { r = a * b; });
        T("Ball constant", [&] { r = Ball::constant(sbn4::ball::constant::pi, 1 << 16); });
    }
}
#endif   // SBN4_CHECKED

}  // namespace

int main() {
    const double t0 = gate::seconds();
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 30;
    CHECK(reg.create(o).ok());
    frames();
    plans();
    ball_preferred_and_team_and_cmp();
#if SBN4_CHECKED
    integer_throws(false);
    {
        cx::scope sc(reg);
        integer_throws(true);
    }
    ball_throws();
    std::printf("cxx_boundary_gate: %llu cases (%llu frameless, %llu framed), %llu throws (the blocks counted; %llu Ball "
                "targets written first, left [0 +- inf]), %.2f s\n",
                (unsigned long long)cases, (unsigned long long)frameless, (unsigned long long)framed, (unsigned long long)throws,
                (unsigned long long)unbounded, gate::seconds() - t0);
    CHECK(throws > 50);
#else
    std::printf("cxx_boundary_gate: %llu cases (%llu frameless, %llu framed), throw cases skipped (native: the fault "
                "injector alloc_counters::fail_after exists in checked builds only), %.2f s\n",
                (unsigned long long)cases, (unsigned long long)frameless, (unsigned long long)framed, gate::seconds() - t0);
#endif
    CHECK(framed > 40 && frameless > 40);
    return gate::finish("cxx_boundary_gate");
}
