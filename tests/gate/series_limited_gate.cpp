// SPDX-License-Identifier: LGPL-3.0-or-later
// The precision-limited chain (series/engine.hpp series_limited; the rule series_kept_words): for the catalog's series
// and random terms, at 300 .. 20000 bits, random cuts into 1 .. 8 blocks: N / D within 2^-bits of the exact T / D of
// the same terms (series_exact), checked exactly (|N D' - T D| 2^bits <= |D D'| as integers); the worst margin is
// printed (how much tighter than asked the chain came out). Frames of exactly the quote, no allocation, a team.
#include "series/catalog.hpp"
#include "series/engine.hpp"
#include "series/plan.hpp"
#include "series/ops.hpp"
#include "support/gate.hpp"
#include "support/series_ref.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cmath>
#include <sched.h>
#include <vector>

using namespace sbn4;
using namespace sbn4::series;
using namespace series_ref;

static big mantissa(const value &v) {
    big b;
    b.w.assign(v.p, v.p + v.n);
    b.neg = v.neg;
    b.trim();
    return b;
}

// The test backend: every value in two separately allocated pieces (its low and high halves), each operation run by
// the resident engine's value operations on contiguous copies.
struct test_backend {
    const series_facts *F;
    std::vector<uint8_t> &scratch;   // shared by every chain of the gate
    struct item {
        std::vector<uint64_t> lo, hi;   // the mantissa's two pieces
        uint64_t n = 0, room = 0;
        int64_t e2 = 0;
        uint32_t neg = 0;
    };
    std::vector<item> items;
    bool ok = true;   // every result within its room, handles released in order
    test_backend(const series_facts *f, std::vector<uint8_t> &s) : F(f), scratch(s) {}

    std::vector<uint64_t> gather(const item &v) const {
        std::vector<uint64_t> x(v.lo);
        x.insert(x.end(), v.hi.begin(), v.hi.end());
        return x;
    }
    void scatter(item &v, const value &x) {
        ok = ok && x.n <= v.room;
        const uint64_t h = x.n / 2;
        v.lo.assign(x.p, x.p + h), v.hi.assign(x.p + h, x.p + x.n);
        v.n = x.n, v.e2 = x.e2, v.neg = x.neg;
    }
    static test_backend &of(void *p) { return *static_cast<test_backend *>(p); }
    static series_handle make(void *p, uint64_t room) {
        auto &b = of(p);
        b.items.push_back(item{});
        b.items.back().room = room;
        return {uint32_t(b.items.size() - 1)};
    }
    static void release(void *p, series_handle h) {
        auto &b = of(p);
        b.ok = b.ok && h.id + 1 == b.items.size();
        b.items.pop_back();
    }
    static series_meta meta(void *p, series_handle h) {
        const item &v = of(p).items[h.id];
        series_meta m{v.n, v.e2, v.neg, 0, 0};
        if (v.n) {
            std::vector<uint64_t> x = of(p).gather(v);
            const value t{x.data(), v.n, v.e2, v.neg, 0};
            m.top = series_top(t);
        }
        return m;
    }
    static void node(void *p, uint64_t a, uint64_t b, unsigned need, series_handle t, series_handle d, series_handle u) {
        auto &B = of(p);
        std::vector<uint64_t> tb(series_exact_room(*B.F, part::t, a, b)), db(series_exact_room(*B.F, part::d, a, b)),
            ub(series_exact_room(*B.F, part::u, a, b));
        node_value o{};
        o.t.p = tb.data(), o.d.p = db.data(), o.u.p = ub.data();
        frame f(B.scratch.data(), B.scratch.size());
        series_exact(*B.F, a, b, need, 16, exec{f}, o);
        if (need & need_t) B.scatter(B.items[t.id], o.t);
        if (need & need_d) B.scatter(B.items[d.id], o.d);
        if (need & need_u) B.scatter(B.items[u.id], o.u);
    }
    value view(std::vector<uint64_t> &x, const item &v) const { return value{x.data(), v.n, v.e2, v.neg, 0}; }
    static void mul(void *p, series_handle r, series_handle x, series_handle y, uint64_t xb, uint64_t yb) {
        auto &B = of(p);
        CHECK(B.items[x.id].n <= xb && B.items[y.id].n <= yb);   // the generic code's bounds hold
        std::vector<uint64_t> a = B.gather(B.items[x.id]), b = B.gather(B.items[y.id]), out(a.size() + b.size() + 1);
        value o{out.data(), 0, 0, 0, 0};
        frame f(B.scratch.data(), B.scratch.size());
        series_value_mul(exec{f}, o, B.view(a, B.items[x.id]), B.view(b, B.items[y.id]));
        B.scatter(B.items[r.id], o);
    }
    static void add(void *p, series_handle r, series_handle x, series_handle y) {
        auto &B = of(p);
        const item &X = B.items[x.id], &Y = B.items[y.id];
        std::vector<uint64_t> a = B.gather(X), b = B.gather(Y);
        const uint64_t room = std::max(X.n, Y.n) + uint64_t(std::llabs(X.e2 - Y.e2)) / 64 + 4;
        std::vector<uint64_t> out(room);
        value o{out.data(), 0, 0, 0, 0};
        series_value_add(o, B.view(a, X), B.view(b, Y));
        B.scatter(B.items[r.id], o);
    }
    static void scale(void *p, series_handle h, int64_t e) {
        item &v = of(p).items[h.id];
        if (v.n) v.e2 += e;
    }
    static void window(void *p, series_handle h, int64_t cut) {
        auto &B = of(p);
        item &v = B.items[h.id];
        std::vector<uint64_t> x = B.gather(v);
        value t = B.view(x, v);
        series_window(t, cut);
        const uint64_t room = v.room;
        B.scatter(v, t);
        v.room = room;
    }
    static void truncate(void *p, series_handle h, uint64_t keep) {
        auto &B = of(p);
        item &v = B.items[h.id];
        std::vector<uint64_t> x = B.gather(v);
        value t = B.view(x, v);
        series_truncate(t, keep);
        B.scatter(v, t);
    }
    static void assign(void *p, series_handle r, series_handle h, uint64_t keep) {
        auto &B = of(p);
        std::vector<uint64_t> x = B.gather(B.items[h.id]);
        value t = B.view(x, B.items[h.id]);
        series_truncate(t, keep);
        CHECK(t.n <= B.items[r.id].room);
        B.scatter(B.items[r.id], t);
    }
    static void compact(void *p, series_handle h, uint64_t keep) {
        auto &B = of(p);
        CHECK(h.id + 1 == B.items.size());
        item &v = B.items[h.id];
        std::vector<uint64_t> x = B.gather(v);
        value t = B.view(x, v);
        series_truncate(t, keep);
        v.room = keep;
        B.scatter(v, t);
    }
    static void read(void *p, series_handle h, value &out) {
        auto &B = of(p);
        const item &v = B.items[h.id];
        std::vector<uint64_t> x = B.gather(v);
        std::copy(x.begin(), x.end(), out.p);
        out.n = v.n, out.e2 = v.e2, out.neg = v.neg;
    }
    series_backend backend() { return {this, make, release, meta, node, mul, add, scale, window, truncate, assign, compact, read}; }
};

int main() {
    const double t0 = gate::seconds();
    const bool slow = gate::asan || gate::tsan;
    gate::rng g(20261104);
    team *tm = nullptr;
    std::vector<uint8_t> ts;
    unsigned width = 1;
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        std::vector<int> cpus;
        if (sched_getaffinity(0, sizeof set, &set) == 0)
            for (int c = 0; c < CPU_SETSIZE && cpus.size() < 4; ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        if (cpus.size() >= 2) {
            cpu_set_t self;
            CPU_ZERO(&self);
            CPU_SET(cpus[0], &self);
            sched_setaffinity(0, sizeof self, &self);
            team_options o;
            o.cpus = cpus.data();
            o.width = unsigned(cpus.size());
            ts.resize(team_storage_bytes(o));
            CHECK(team_prepare(&tm, o, ts.data(), ts.size()).ok());
            width = o.width;
        }
    }
    std::vector<series_term> terms = {e_minus_one(), chudnovsky(), zeta3(), acoth(26), acoth(4801), log2_binary()};
    for (int t = 0; t < 6; ++t) {   // random common terms with signs
        series_term r = acoth(2 + g.below(50));
        r.R.nf = 0, r.Q.nf = 0;
        for (unsigned i = 0; i < 2; ++i) r.Q.f[r.Q.nf++] = lin(1 + g.below(4000), int64_t(g.below(5)));
        for (unsigned i = 0; i < 2; ++i) r.R.f[r.R.nf++] = lin(1 + g.below(3), int64_t(g.below(5)));
        r.R.sign1 = unsigned(g.below(2)), r.P.sign1 = unsigned(g.below(2));
        r.P.f[r.P.nf++] = lin(1 + g.below(9), int64_t(g.below(9)));
        terms.push_back(r);
    }
    std::vector<uint8_t> room;
    std::vector<uint64_t> nb, db, tb, eb;
    std::vector<uint8_t> shared_scratch(uint64_t(64) << 20);
    bool ok = true, alloc_ok = true, backend_ok = true;
    unsigned backend_runs = 0;
    double worst = -1e300;   // log2(|error| / 2^-bits): <= 0 required
    unsigned runs = 0;
    for (const series_term &st : terms) {
        series_facts F{};
        if (!series_analyze(st, F).ok()) continue;
        for (double bits : {300.0, 3000.0, slow ? 6000.0 : 20000.0}) {
            const uint64_t a = F.term.begin, n = series_terms(F, bits + 16);
            if (!n) continue;
            for (int q = 0; q < (slow ? 2 : 4); ++q) {
                // cuts: 1 .. 8 blocks
                const unsigned m = std::min<unsigned>(1 + unsigned(g.below(8)), unsigned(n - a));
                std::vector<uint64_t> cut = {a};
                for (unsigned i = 1; i < m; ++i) cut.push_back(a + 1 + g.below(n - a - 1));
                cut.push_back(n);
                std::sort(cut.begin(), cut.end());
                cut.erase(std::unique(cut.begin(), cut.end()), cut.end());
                const unsigned mb = unsigned(cut.size() - 1);
                const unsigned w = (q % 2 && tm) ? width : 1;
                const uint64_t qb = series_limited_bytes(F, cut.data(), mb, bits, 16, w);
                std::vector<uint8_t>(qb).swap(room);
                frame f(room.data(), qb);
                const exec e{f, w > 1 ? team_view{tm, 0, w} : team_view{}};
                const uint64_t lr = series_limited_room(F, cut.data(), mb, bits);
                nb.assign(lr, 0), db.assign(lr, 0);
                node_value out{};
                out.t.p = nb.data(), out.d.p = db.data();
                allocation_watch_start();
                series_limited(F, cut.data(), mb, bits, 16, e, out);
                alloc_ok = alloc_ok && allocation_watch_stop() == 0;
                // the exact sum of the same terms
                tb.assign(series_exact_room(F, part::t, a, n), 0), eb.assign(series_exact_room(F, part::d, a, n), 0);
                node_value ex{};
                ex.t.p = tb.data(), ex.d.p = eb.data();
                const uint64_t xb = series_exact_bytes(F, a, n, need_t | need_d, 16);
                std::vector<uint8_t> xroom(xb);
                frame xf(xroom.data(), xb);
                series_exact(F, a, n, need_t | need_d, 16, exec{xf}, ex);
                // the sums are 2^scale N / D' and 2^scale T / D (binary: scale = shift - stride (n - 1), else 0):
                // |N / D' - T / D| 2^scale <= 2^-bits  <=>  |N D - T D'| <= 2^(-bits - scale) |D D'|, values m 2^e
                const int64_t scale = F.kind == recipe::binary ? F.term.shift - int64_t(F.term.stride) * int64_t(n - 1) : 0;
                const int64_t e1 = out.t.e2 + ex.d.e2, e2v = ex.t.e2 + out.d.e2,
                              e3 = out.d.e2 + ex.d.e2 - int64_t(bits) - scale;
                const int64_t lo = std::min({e1, e2v, e3});
                const big A = shl(mul(mantissa(out.t), mantissa(ex.d)), unsigned(e1 - lo));
                const big B = shl(mul(mantissa(ex.t), mantissa(out.d)), unsigned(e2v - lo));
                big Bn = B;
                Bn.neg = !B.neg;
                if (Bn.w.empty()) Bn.neg = false;
                const big X = add(A, Bn);
                const big C = shl(mul(mantissa(out.d), mantissa(ex.d)), unsigned(e3 - lo));
                const bool within = cmp_mag(X, C) <= 0;
                if (!within)
                    std::fprintf(stderr, "chain: recipe %u, %u blocks, %.0f bits, [%llu, %llu): error above 2^-bits\n", unsigned(F.kind), mb, bits,
                                 (unsigned long long)a, (unsigned long long)n);
                ok = ok && within;
                if (!X.w.empty()) worst = std::max(worst, X.log2() - C.log2());
                ++runs;
                // the same chain on the test backend: bit for bit
                if (q % 2 == 0) {
                    test_backend tb2(&F, shared_scratch);
                    const series_backend B = tb2.backend();
                    const uint64_t room = series_chain_room(F, cut.data(), mb, bits);
                    const series_handle hn = B.make(&tb2, room), hd = B.make(&tb2, room);
                    series_chain(F, B, cut.data(), mb, bits, hn, hd);
                    std::vector<uint64_t> n2(room + 8), d2(room + 8);
                    value vn{n2.data(), 0, 0, 0, 0}, vd{d2.data(), 0, 0, 0, 0};
                    B.read(&tb2, hn, vn), B.read(&tb2, hd, vd);
                    B.release(&tb2, hd), B.release(&tb2, hn);
                    auto same = [](const value &x, const value &y) {
                        return x.n == y.n && x.e2 == y.e2 && x.neg == y.neg && std::equal(x.p, x.p + x.n, y.p);
                    };
                    const bool bit = tb2.ok && tb2.items.empty() && same(vn, out.t) && same(vd, out.d);
                    if (!bit) std::fprintf(stderr, "test backend: recipe %u, %u blocks, %.0f bits: differs\n", unsigned(F.kind), mb, bits);
                    backend_ok = backend_ok && bit;
                    ++backend_runs;
                }
            }
        }
    }
    // plans (series/plan.hpp): the rule's blocks (floors of 1 limb, fractions 1 and 0.5, the exact suffix on and off,
    // forks on the team), executed on a frame of exactly the quote: N / D within 2^-(bits + 1) of the exact sum of the
    // plan's terms (the tail below the rest by series_terms)
    unsigned plans = 0, multi = 0, ladders = 0, recorded = 0;
    bool plan_ok = true;
    for (const series_term &st : terms) {
        series_facts F{};
        if (!series_analyze(st, F).ok()) continue;
        for (double bits : {300.0, 3000.0, slow ? 6000.0 : 20000.0})
            for (int q = 0; q < 4; ++q) {
                series_switches sw;
                sw.tree.gcd_rule = q % 2 ? 0 : 1;   // half the plans cancel in every tree (series/cancel.hpp)
                sw.block_min_limbs = q < 3 ? 1 : 16384;
                sw.block_fraction = q % 2 ? 0.5 : 1.0;
                sw.exact_suffix = q != 2;
                series_limits lim;
                lim.threads = (q % 2 && tm) ? width : 1;
                series_plan pl;
                if (!series_query(F, bits, lim, sw, pl).ok()) {
                    plan_ok = false;
                    continue;
                }
                std::vector<uint8_t>(pl.frame_bytes).swap(room);
                frame f(room.data(), pl.frame_bytes);
                const exec e{f, lim.threads > 1 ? team_view{tm, 0, lim.threads} : team_view{}};
                nb.assign(pl.n_room, 0), db.assign(pl.d_room, 0);
                value vn{nb.data(), 0, 0, 0, 0}, vd{db.data(), 0, 0, 0, 0};
                allocation_watch_start();
                series_execute(pl, e, vn, vd);
                alloc_ok = alloc_ok && allocation_watch_stop() == 0;
                const uint64_t a = F.term.begin, n = pl.end;
                tb.assign(series_exact_room(F, part::t, a, n), 0), eb.assign(series_exact_room(F, part::d, a, n), 0);
                node_value ex{};
                ex.t.p = tb.data(), ex.d.p = eb.data();
                const uint64_t xb = series_exact_bytes(F, a, n, need_t | need_d, 16);
                std::vector<uint8_t> xroom(xb);
                frame xf(xroom.data(), xb);
                series_exact(F, a, n, need_t | need_d, 16, exec{xf}, ex);
                const double cb = bits + 1;
                const int64_t scale = F.kind == recipe::binary ? F.term.shift - int64_t(F.term.stride) * int64_t(n - 1) : 0;
                const int64_t e1 = vn.e2 + ex.d.e2, e2v = ex.t.e2 + vd.e2, e3 = vd.e2 + ex.d.e2 - int64_t(cb) - scale;
                const int64_t lo = std::min({e1, e2v, e3});
                const big A = shl(mul(mantissa(vn), mantissa(ex.d)), unsigned(e1 - lo));
                big B = shl(mul(mantissa(ex.t), mantissa(vd)), unsigned(e2v - lo));
                B.neg = !B.neg;
                if (B.w.empty()) B.neg = false;
                const big X = add(A, B);
                const big C = shl(mul(mantissa(vd), mantissa(ex.d)), unsigned(e3 - lo));
                const bool within = cmp_mag(X, C) <= 0 && series_tail_bits(F, n) >= cb;
                if (!within)
                    std::fprintf(stderr, "plan: recipe %u, %.0f bits, %u blocks (q %d): error above 2^-(bits + 1)\n",
                                 unsigned(F.kind), bits, pl.blocks, q);
                plan_ok = plan_ok && within;
                ++plans, multi += pl.blocks > 1;
                // a recorded block (series_small): the run with the record equals the one recomputing every decision,
                // value for value, on the same exact frame
                if (pl.small.on) {
                    ++recorded;
                    series_plan pr = pl;
                    pr.small.on = 0;
                    std::vector<uint64_t> nb2(pl.n_room, 0), db2(pl.d_room, 0);
                    frame f2(room.data(), pl.frame_bytes);
                    const exec e2{f2, lim.threads > 1 ? team_view{tm, 0, lim.threads} : team_view{}};
                    value wn{nb2.data(), 0, 0, 0, 0}, wd{db2.data(), 0, 0, 0, 0};
                    series_execute(pr, e2, wn, wd);
                    auto same = [](const value &x, const value &y) {
                        return x.n == y.n && x.e2 == y.e2 && x.neg == y.neg && std::equal(x.p, x.p + x.n, y.p);
                    };
                    const bool eq = same(vn, wn) && same(vd, wd);
                    if (!eq) std::fprintf(stderr, "plan: recipe %u, %.0f bits (q %d): the recorded run differs\n", unsigned(F.kind), bits, q);
                    plan_ok = plan_ok && eq;
                }
                // a limit below the quote: the ladder's next plan within it, or insufficient with the least quote
                if (q == 0 && pl.blocks > 1) {
                    series_limits tight = lim;
                    tight.memory_bytes = pl.frame_bytes - 1;
                    series_plan p2;
                    const status st = series_query(F, bits, tight, sw, p2);
                    const bool good = st.ok() ? p2.frame_bytes <= tight.memory_bytes
                                              : st.c == code::insufficient && st.needed > tight.memory_bytes;
                    plan_ok = plan_ok && good;
                    ladders += st.ok();
                }
            }
    }
    CHECK(plan_ok);
    CHECK(plans > 50 && multi > 10);
    CHECK(ladders > 0);
    CHECK(recorded > 10);
    CHECK(ok);
    CHECK(alloc_ok);
    CHECK(backend_ok && backend_runs > (slow ? 10u : 50u));
    CHECK(runs > (slow ? 20u : 100u));
    if (tm) team_destroy(tm);
    std::printf("series_limited_gate: %u chains (1 .. 8 blocks, 300 .. 20000 bits) within 2^-bits of the exact sums, the "
                "worst at 2^%.1f of the bound; %u plans (%u of several blocks) within 2^-(bits + 1); %.2f s\n",
                runs, worst, plans, multi, gate::seconds() - t0);
    return gate::finish("series_limited_gate");
}
