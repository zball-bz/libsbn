// SPDX-License-Identifier: LGPL-3.0-or-later
// The binary-splitting exact engine (series/engine.hpp): T, D, U of random nodes of the catalog's series and of random
// terms against exact nodes (support/series_ref.hpp), every value as (-1)^neg m 2^e2; leaves of 1, 3 and 16 terms;
// need masks (the root's T and D: U untouched); a frame of exactly series_exact_bytes, no allocation; on a team of up
// to 4 ranks the same values, forks included (cut at the mass and at the midpoint); a product slot's run at its bound.
#include "series/cancel/cancel.hpp"
#include "series/catalog.hpp"
#include "series/engine.hpp"
#include "plan/slot.hpp"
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

static big as_big(const value &v) {
    big b;
    b.w.assign(v.p, v.p + v.n);
    b.neg = v.neg;
    b.trim();
    return shl(b, unsigned(v.e2));
}
static bool same(const big &x, const big &y) { return x.neg == y.neg && x.w == y.w; }
// v canonical (mantissa odd, its trailing zeros in e2), then e2 and the sign: the value's one representation. The exact
// leaf batches (series_tree::words 2) strip their outputs, a merge's sum keeps the low zeros of equal exponents, so
// trees of other shapes (forks, routes' shared transforms) give the same value in other (m, e2) pairs (2026-11-03).
static std::vector<uint64_t> canonical(const value &v) {
    std::vector<uint64_t> c;
    uint64_t z = 0;
    while (z < v.n && !v.p[z]) ++z;
    const unsigned b = z < v.n ? unsigned(__builtin_ctzll(v.p[z])) : 0;
    for (uint64_t j = z; j < v.n; ++j) c.push_back(b ? (v.p[j] >> b) | (j + 1 < v.n ? v.p[j + 1] << (64 - b) : 0) : v.p[j]);
    while (!c.empty() && !c.back()) c.pop_back();
    c.push_back(c.empty() ? 0 : uint64_t(v.e2 + int64_t(64 * z + b))), c.push_back(c.size() > 1 ? v.neg : 0);
    return c;
}

int main() {
    const double t0 = gate::seconds();
    const bool slow = gate::asan || gate::tsan;
    gate::rng g(20261103);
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
    // (log 2, Catalan and Zuniga's zeta(3) since the exact leaf batches, 2026-11-03: multi-limb leaves, a(k) of degree
    // 1 .. 11, every recipe through exact_batch, series_tree::words 0, 1, 2, 3 (word groups) each against the exact node;
    // since the leaf parts by differences, 2026-11-03: words 2 with diffs 0, 1, 2 and words 3 with diffs 0, 2)
    std::vector<series_term> terms = {e_minus_one(), chudnovsky(), zeta3(), acoth(26), acoth(4801), log2_binary(),
                                      log2_zuniga(), catalan_pilehrood(), zeta3_zuniga(), acot(239),
                                      // Zuniga's log(u / v): wide a(k) (6 limbs), unfactored constant entries
                                      zuniga_log(2147483648, 2147483647), zuniga_log(18446744073709551557ull, 18446744073709551555ull),
                                      zuniga_log(614889782588491410ull, 614889782588491409ull), zuniga_log(144115188075855873ull, 144115188075855871ull)};
    for (int t = 0; t < 8; ++t) {
        series_term r = acoth(2 + g.below(50));
        r.R.nf = 0, r.Q.nf = 0;
        const unsigned dq = 1 + unsigned(g.below(3));
        for (unsigned i = 0; i < dq; ++i) r.Q.f[r.Q.nf++] = lin(1 + g.below(t % 2 ? 3 : 4000), int64_t(g.below(5)));
        for (unsigned i = 0; i < dq; ++i) r.R.f[r.R.nf++] = lin(1 + g.below(3), int64_t(g.below(5)));
        r.R.sign1 = unsigned(g.below(2)), r.P.sign1 = unsigned(g.below(2));
        r.P.f[r.P.nf++] = lin(1 + g.below(9), int64_t(g.below(9)));
        r.a[1] = int64_t(g.below(7)) - 3, r.a_degree = 1;
        if (r.a[0] + r.a[1] * int64_t(r.begin) == 0) r.a[0] = 2;
        terms.push_back(r);
    }
    {   // the Zuniga terms analyze: wide a(k) (narrowed at u = 128), an unfactored entry in the third's Q
        series_facts F{};
        CHECK(series_analyze(zuniga_log(128, 121), F).ok() && F.term.a_words == 0 && F.term.a[1] > 0);
        CHECK(series_analyze(zuniga_log(2147483648, 2147483647), F).ok() && F.term.a_words == 6);
        CHECK(series_analyze(zuniga_log(614889782588491410ull, 614889782588491409ull), F).ok() && F.term.a_words == 6);
        unsigned unf = 0;
        for (unsigned i = 0; i < F.term.Q.nc; ++i) unf += F.term.Q.c[i].unfactored;
        CHECK(unf > 0);
    }
    std::vector<uint8_t> room;
    std::vector<uint64_t> tbuf, dbuf, ubuf;
    bool ok = true, sizes_ok = true, mt_ok = true, stack_ok = true;
    uint64_t nodes = 0, forks = 0;
    for (const series_term &st : terms) {
        series_facts F{};
        if (!series_analyze(st, F).ok()) continue;
        for (int q = 0; q < (slow ? 4 : 12) && ok; ++q) {
            uint64_t a = F.term.begin + (q % 3 ? g.below(200) : 0);
            const uint64_t b = a + 1 + g.below(q % 4 ? 300 : (slow ? 400 : 1500));
            const uint64_t leaf = q % 3 == 0 ? 1 : q % 3 == 1 ? 3 : 16;
            const unsigned need = (q % 5 == 4 || F.kind != recipe::common) ? (need_t | need_d) : (need_t | need_d | need_u);
            const node want = exact(F, a, b);
            for (unsigned w : {1u, width})
            for (const auto [words, diffs] : {std::pair{0, 0}, {1, 0}, {2, 0}, {2, 1}, {2, 2}, {3, 0}, {3, 2}}) {
                if (w > 1 && (!tm || q % 2)) continue;
                series_tree tr;
                tr.leaf = uint32_t(leaf), tr.forks = 0, tr.gcd = 0, tr.words = uint8_t(words), tr.diffs = uint8_t(diffs);
                const uint64_t qb = series_exact_bytes(F, a, b, need, tr, w);
                std::vector<uint8_t>(qb).swap(room);
                frame f(room.data(), qb);
                const exec e{f, w > 1 ? team_view{tm, 0, w} : team_view{}};
                tbuf.assign(series_exact_room(F, part::t, a, b), 0);
                dbuf.assign(series_exact_room(F, part::d, a, b), 0);
                ubuf.assign(series_exact_room(F, part::u, a, b), 0);
                node_value out{};
                out.t.p = tbuf.data(), out.d.p = dbuf.data(), out.u.p = ubuf.data();
                out.u.n = 12345;   // untouched unless asked
                allocation_watch_start();
                series_exact(F, a, b, need, tr, e, out);
                sizes_ok = sizes_ok && allocation_watch_stop() == 0;
                const bool good = same(as_big(out.t), want.T) && same(as_big(out.d), want.D) &&
                                  (need & need_u ? same(as_big(out.u), want.U) : out.u.n == 12345);
                if (!good)
                    std::fprintf(stderr, "node [%llu, %llu) leaf %llu need %u width %u words %d diffs %d: T %d D %d U %d\n",
                                 (unsigned long long)a, (unsigned long long)b, (unsigned long long)leaf, need, w, words, diffs,
                                 same(as_big(out.t), want.T), same(as_big(out.d), want.D),
                                 need & need_u ? int(same(as_big(out.u), want.U)) : -1);
                (w > 1 ? mt_ok : ok) = (w > 1 ? mt_ok : ok) && good;
                ++nodes;
            }
        }
    }
    // the sums themselves: T / D of enough terms against the constants (long double)
    {
        auto ld = [](const value &v) {
            long double x = 0;
            for (uint64_t i = v.n; i-- > 0;) x = x * 18446744073709551616.0L + (long double)v.p[i];
            return (v.neg ? -x : x) * std::pow(2.0L, (long double)v.e2);
        };
        struct known { series_term t; uint64_t a, b; long double want; };
        const long double pi = 3.14159265358979323846264338327950288L;
        const known ks[] = {
            {e_minus_one(), 1, 25, 1.71828182845904523536028747135266250L},
            {chudnovsky(), 0, 3, 426880.0L * std::sqrt(10005.0L) / pi},
            {zeta3(), 0, 8, 64 * 1.20205690315959428539973816151144999L},
            {acoth(26), 0, 10, std::atanh(1.0L / 26) / 26},
            {log2_binary(), 1, 70, 0.693147180559945309417232121458176568L},
            {zuniga_log(128, 121), 1, 12, 2 * std::log(128.0L / 121) / 7},
            {zuniga_log(2147483648, 2147483647), 1, 4, 2 * std::log1p(1.0L / 2147483647)},
        };
        bool vok = true;
        for (const known &k : ks) {
            series_facts F{};
            CHECK(series_analyze(k.t, F).ok());
            const uint64_t qb = series_exact_bytes(F, k.a, k.b, need_t | need_d, 4);
            std::vector<uint8_t>(qb).swap(room);
            frame f(room.data(), qb);
            tbuf.assign(series_exact_room(F, part::t, k.a, k.b), 0);
            dbuf.assign(series_exact_room(F, part::d, k.a, k.b), 0);
            node_value out{};
            out.t.p = tbuf.data(), out.d.p = dbuf.data();
            series_exact(F, k.a, k.b, need_t | need_d, 4, exec{f}, out);
            long double v = ld(out.t) / ld(out.d);
            if (F.kind == recipe::binary) v *= std::pow(2.0L, (long double)(F.term.shift - int64_t(F.term.stride) * int64_t(k.b - 1)));
            const long double rel = std::fabs(v / k.want - 1);
            if (rel > 1e-17L) std::fprintf(stderr, "sum [%llu, %llu): %.21Lg against %.21Lg\n", (unsigned long long)k.a,
                                           (unsigned long long)k.b, v, k.want);
            vok = vok && rel <= 1e-17L;
        }
        CHECK(vok);
    }
    // the routes: large nodes (top merges of 10^4 .. 10^5 limbs) by products, on PQ16 and on NTT48 (shared spectra,
    // signed dots, exponent shifts), the same values (canonical()), each on a frame of exactly its quote
    {
        struct big_node { series_term t; uint64_t n; bool large; };   // large: products and automatic only (NTT48 there)
        // (e at 1.2M terms: its merges' shared D_R past PQ16, on NTT48 Flat and the team's plans, 2026-11-03)
        const big_node bn[] = {{chudnovsky(), 30000, false}, {zeta3(), 30000, false}, {e_minus_one(), 150000, false},
                               {acoth(26), 100000, false}, {log2_binary(), 100000, false}, {chudnovsky(), 60000, true},
                               {e_minus_one(), 1200000, true}};
        bool rok = true;
        for (const big_node &x : bn) {
            series_facts F{};
            CHECK(series_analyze(x.t, F).ok());
            const uint64_t a = F.term.begin, b = a + (slow ? x.n / 6 : x.n);
            const unsigned need = F.kind == recipe::common ? (need_t | need_d | need_u) : (need_t | need_d);
            std::vector<uint64_t> ref[3];
            for (merge_route rt : {merge_route::products, merge_route::pq16, merge_route::ntt48, merge_route::automatic}) {
                if (x.large && rt != merge_route::products && rt != merge_route::automatic) continue;
                for (unsigned w : {1u, width}) {
                    if (w > 1 && (!tm || rt != (x.large ? merge_route::automatic : merge_route::ntt48))) continue;
                    // the products' reference without a hyper merge's shared D_R (merge_shared), the routes with it
                    series_tree tr;
                    tr.leaf = 16, tr.route = rt, tr.forks = 0, tr.gcd = 0, tr.shared = rt != merge_route::products;
                    const uint64_t qb = series_exact_bytes(F, a, b, need, tr, w);
                    std::vector<uint8_t>(qb).swap(room);
                    frame f(room.data(), qb);
                    const exec e{f, w > 1 ? team_view{tm, 0, w} : team_view{}};
                    tbuf.assign(series_exact_room(F, part::t, a, b), 0);
                    dbuf.assign(series_exact_room(F, part::d, a, b), 0);
                    ubuf.assign(series_exact_room(F, part::u, a, b), 0);
                    node_value out{};
                    out.t.p = tbuf.data(), out.d.p = dbuf.data(), out.u.p = ubuf.data();
                    allocation_watch_start();
                    series_exact(F, a, b, need, tr, e, out);
                    sizes_ok = sizes_ok && allocation_watch_stop() == 0;
                    std::vector<uint64_t> got[3];
                    const value *vs[3] = {&out.t, &out.d, &out.u};
                    for (unsigned i = 0; i < 3; ++i)
                        if (need >> i & 1) got[i] = canonical(*vs[i]);
                    if (rt == merge_route::products) {
                        for (unsigned i = 0; i < 3; ++i) ref[i] = got[i];
                        continue;
                    }
                    const bool same_all = got[0] == ref[0] && got[1] == ref[1] && got[2] == ref[2];
                    if (!same_all) std::fprintf(stderr, "route %u width %u [%llu, %llu): differs from the products\n",
                                                unsigned(rt), w, (unsigned long long)a, (unsigned long long)b);
                    rok = rok && same_all;
                }
            }
            // forks (top nodes on parts of the team, each part's frame its account), cut at the mass and at the
            // midpoint: the same values, within the quote, workers' stacks within the quoted need
            for (tree_split sp : {tree_split::mass, tree_split::midpoint}) {
                if (!tm) break;
                series_tree tr;
                tr.split = sp, tr.gcd = 0;   // the exact nodes (the cancellation's own check below)
                series_tree serial = tr;
                serial.forks = 0;
                const bool forked = series_tree_ns(F, a, b, need, tr, width) < series_tree_ns(F, a, b, need, serial, width);
                forks += forked;
                uint64_t stack = 0;
                const uint64_t qb = series_exact_bytes(F, a, b, need, tr, width, &stack);
                stack_ok = stack_ok && stack <= (256u << 10);
                std::vector<uint8_t>(qb).swap(room);
                frame f(room.data(), qb);
                tbuf.assign(series_exact_room(F, part::t, a, b), 0);
                dbuf.assign(series_exact_room(F, part::d, a, b), 0);
                ubuf.assign(series_exact_room(F, part::u, a, b), 0);
                node_value out{};
                out.t.p = tbuf.data(), out.d.p = dbuf.data(), out.u.p = ubuf.data();
                allocation_watch_start();
                series_exact(F, a, b, need, tr, exec{f, team_view{tm, 0, width}}, out);
                sizes_ok = sizes_ok && allocation_watch_stop() == 0;
                std::vector<uint64_t> got[3];
                const value *vs[3] = {&out.t, &out.d, &out.u};
                for (unsigned i = 0; i < 3; ++i)
                    if (need >> i & 1) got[i] = canonical(*vs[i]);
                const bool same_all = got[0] == ref[0] && got[1] == ref[1] && got[2] == ref[2];
                if (!same_all) std::fprintf(stderr, "forks (split %u, forked %d) [%llu, %llu): differ from the products\n",
                                            unsigned(sp), int(forked), (unsigned long long)a, (unsigned long long)b);
                rok = rok && same_all;
            }
        }
        CHECK(rok);
        CHECK(!tm || slow || forks > 0);
        CHECK(stack_ok);
    }
    // the cancellation's exact divisions (cancel_div_many: divisors of 1 .. 40 limbs, the 64-bit and IFMA kernels, one
    // to three values of one divisor, of lengths below, at and past the divisor's, zeros among them) against q g = u
    {
        bool dok = true;
        unsigned divs = 0;
        for (uint64_t m : {1, 2, 3, 4, 5, 7, 8, 9, 16, 32, 33, 40})
            for (unsigned k = 1; k <= 3; ++k)
                for (int rep = 0; rep < 3; ++rep) {
                    big gb;
                    gb.w.resize(m);
                    for (auto &x : gb.w) x = g();
                    gb.w[0] |= 1, gb.w[m - 1] |= uint64_t(1) << (g() % 64);
                    big qs[3], us[3];
                    std::vector<uint64_t> buf[3];
                    limb *ps[3];
                    uint64_t ns[3];
                    for (unsigned j = 0; j < k; ++j) {
                        const uint64_t qn = (rep == 2 && j == 1) ? 0 : 1 + g.below(j == 2 ? 3 * m + 20 : 2 * m + 5);
                        qs[j].w.resize(qn);
                        for (auto &x : qs[j].w) x = g();
                        qs[j].trim();
                        us[j] = mul(qs[j], gb);
                        buf[j] = us[j].w;
                        buf[j].push_back(~uint64_t(0));   // (past the value: untouched)
                        ps[j] = buf[j].data(), ns[j] = us[j].w.size();
                    }
                    cancel_div_many(ps, ns, k, gb.w.data(), m);
                    for (unsigned j = 0; j < k; ++j) {
                        const bool fine = ns[j] == qs[j].w.size() &&
                                          std::equal(qs[j].w.begin(), qs[j].w.end(), buf[j].begin()) &&
                                          buf[j].back() == ~uint64_t(0);
                        if (!fine)
                            std::fprintf(stderr, "cancel_div_many: m %llu k %u value %u (%llu limbs): wrong\n",
                                         (unsigned long long)m, k, j, (unsigned long long)us[j].w.size());
                        dok = dok && fine;
                    }
                    ++divs;
                }
        CHECK(dok);
        std::printf("cancel_div_many: %u divisions\n", divs);
    }
    // the leaf chains' cancellation (series_tree::gcd, series/cancel.hpp): every ratio the exact node's (T D' = T' D,
    // U D' = U' D against the exact T', D', U'), D at most the exact one's and smaller somewhere; forks at the
    // midpoint on a team of even width with parts of more than the span the serial subtree's values (canonical()), else
    // (and at the mass) the exact ratios
    {
        struct cnode { series_term t; uint64_t n; };
        const cnode cn[] = {{chudnovsky(), 3000}, {zeta3(), 2000}, {acoth(26), 3000}, {log2_zuniga(), 4000},
                            {catalan_pilehrood(), 3000}, {zeta3_zuniga(), 1500}, {zuniga_log(128, 121), 3000},
                            {zuniga_log(614889782588491410ull, 614889782588491409ull), 1500}};
        bool cok = true;
        unsigned reduced = 0, cnodes = 0;
        auto run = [&](const series_facts &F, uint64_t a, uint64_t b, unsigned need, const series_tree &tr, unsigned w,
                       std::vector<uint64_t> *got, big *bg) {
            const uint64_t qb = series_exact_bytes(F, a, b, need, tr, w);
            std::vector<uint8_t>(qb).swap(room);
            frame f(room.data(), qb);
            tbuf.assign(series_exact_room(F, part::t, a, b), 0);
            dbuf.assign(series_exact_room(F, part::d, a, b), 0);
            ubuf.assign(series_exact_room(F, part::u, a, b), 0);
            node_value out{};
            out.t.p = tbuf.data(), out.d.p = dbuf.data(), out.u.p = ubuf.data();
            allocation_watch_start();
            series_exact(F, a, b, need, tr, exec{f, w > 1 ? team_view{tm, 0, w} : team_view{}}, out);
            sizes_ok = sizes_ok && allocation_watch_stop() == 0 && f.peak() <= qb;
            const value *vs[3] = {&out.t, &out.d, &out.u};
            for (unsigned i = 0; i < 3; ++i) got[i] = canonical(*vs[i]), bg[i] = as_big(*vs[i]);
        };
        for (const cnode &x : cn) {
            series_facts F{};
            CHECK(series_analyze(x.t, F).ok());
            for (int q = 0; q < (slow ? 1 : 3); ++q) {
                const uint64_t a = F.term.begin + (q ? g.below(5000) : 0), b = a + (slow ? x.n / 4 : x.n) + g.below(100);
                const unsigned need = need_t | need_d | need_u;
                const node want = exact(F, a, b);
                for (uint32_t leaf : {8u, 32u}) {
                    series_tree tr;
                    tr.leaf = leaf, tr.forks = 0, tr.gcd = leaf == 8 ? 6 : 8, tr.gcd_rule = 0;
                    std::vector<uint64_t> got[3], ser[3];
                    big bg[3];
                    run(F, a, b, need, tr, 1, ser, bg);
                    const bool ratio = same(mul(bg[0], want.D), mul(want.T, bg[1])) &&
                                       same(mul(bg[2], want.D), mul(want.U, bg[1])) && bg[1].bits() <= want.D.bits();
                    reduced += bg[1].bits() < want.D.bits();
                    ++cnodes;
                    if (!ratio)
                        std::fprintf(stderr, "cancel: %s [%llu, %llu) leaf %u: not the exact node's ratios\n",
                                     x.t.Q.nf > 2 ? "zeta3 Zuniga" : "?", (unsigned long long)a, (unsigned long long)b, leaf);
                    cok = cok && ratio;
                    if (!tm || width % 2 || leaf != 32) continue;
                    for (tree_split sp : {tree_split::midpoint, tree_split::mass}) {
                        series_tree ft = tr;
                        ft.forks = 1, ft.split = sp;
                        run(F, a, b, need, ft, width, got, bg);
                        // (parts of more than the span terms: no merge that cancels is a fork's)
                        const bool exact = sp == tree_split::midpoint && (b - a) / width > (uint64_t(1) << tr.gcd);
                        const bool fine = exact ? got[0] == ser[0] && got[1] == ser[1] && got[2] == ser[2]
                                              : same(mul(bg[0], want.D), mul(want.T, bg[1])) &&
                                                    same(mul(bg[2], want.D), mul(want.U, bg[1]));
                        if (!fine)
                            std::fprintf(stderr, "cancel: forks (split %u) [%llu, %llu): differ\n", unsigned(sp),
                                         (unsigned long long)a, (unsigned long long)b);
                        cok = cok && fine;
                    }
                }
            }
        }
        if (cok && reduced < cnodes / 2)
            std::fprintf(stderr, "cancel: %u of %u nodes reduced\n", reduced, cnodes);
        CHECK(cok);
        CHECK(reduced >= cnodes / 2);
    }
    // one merge (series_merge, the routes' measurement): the children's merge by products and by PQ16 equals the
    // node computed whole, on frames of exactly series_merge_bytes
    {
        bool mok = true;
        for (const series_term &st : {chudnovsky(), zeta3(), e_minus_one(), log2_binary()}) {
            series_facts F{};
            CHECK(series_analyze(st, F).ok());
            const uint64_t a = F.term.begin + 1000, b = a + (slow ? 3000 : 12000), m = a + (b - a) / 2;
            const unsigned need = F.kind == recipe::common ? 7u : 3u;
            const merge_program prog = merge_program_of(F.kind);
            std::vector<uint64_t> buf[9];
            node_value L{}, R{}, want{};
            value *vs[9] = {&L.t, &L.d, &L.u, &R.t, &R.d, &R.u, &want.t, &want.d, &want.u};
            const uint64_t lo[3] = {a, m, a}, hi[3] = {m, b, b};
            for (unsigned k = 0; k < 9; ++k) buf[k].assign(series_exact_room(F, part(k % 3), lo[k / 3], hi[k / 3]), 0), vs[k]->p = buf[k].data();
            for (unsigned side = 0; side < 3; ++side) {
                const unsigned nd = side == 2 ? need : child_need(prog, need, side == 1);
                std::vector<uint8_t>(series_exact_bytes(F, lo[side], hi[side], nd, 16)).swap(room);
                frame f(room.data(), room.size());
                series_exact(F, lo[side], hi[side], nd, 16, exec{f}, side == 0 ? L : side == 1 ? R : want);
            }
            for (merge_route rt : {merge_route::products, merge_route::pq16}) {
                std::vector<uint64_t> ob[3];
                node_value out{};
                value *os[3] = {&out.t, &out.d, &out.u};
                for (unsigned x = 0; x < 3; ++x) ob[x].assign(series_exact_room(F, part(x), a, b), 0), os[x]->p = ob[x].data();
                std::vector<uint8_t>(series_merge_bytes(F, a, m, b, need, rt, 1)).swap(room);
                frame f(room.data(), room.size());
                series_merge(F, L, R, a, m, b, need, rt, exec{f}, out);
                for (unsigned x = 0; x < 3; ++x)
                    if (need >> x & 1) mok = mok && same(as_big(*os[x]), as_big(*vs[6 + x]));
            }
        }
        CHECK(mok);
    }
    // the product slots' run at the bound (plan/slot.hpp): a shape whose own need is above its bound's, on a frame of
    // the bound's need alone, runs at the bound on its operands padded in their rooms: the same product
    {
        const plan::mul_rule rule{&plan::default_tuning(), 1, false};
        bool found = false, pok = true;
        for (size_t T = 4000; T < plan::slot_envelope_min && !found; T += T / 16)
            for (size_t t = T / 2; t < T && !found; t += t / 32 + 1) {
                const size_t an = T - T / 2, bn = T / 2, xa = t - t / 2, xb = t / 2;
                const plan::slot sl = plan::slot_of(an, bn, rule);
                if (plan::mul_need_of(xa, xb, false, rule).frame <= sl.need.frame) continue;
                found = true;
                std::vector<core::limb> A(an), B(bn), r(an + bn), want(xa + xb);
                for (auto &v : A) v = g();
                for (auto &v : B) v = g();   // garbage above xa, xb: the padded run zeroes it
                std::vector<uint8_t> fr(sl.need.frame + 64), big(plan::mul_need_of(xa, xb, false, rule).frame + 64);
                frame f1(fr.data(), fr.size()), f2(big.data(), big.size());
                plan::slot_product_in_rooms(exec{f1}, r.data(), A.data(), xa, B.data(), xb, sl, rule);
                plan::mul_by_rule(exec{f2}, want.data(), A.data(), xa, B.data(), xb, false, rule);
                pok = std::equal(want.begin(), want.end(), r.begin()) &&
                      std::all_of(r.begin() + long(xa + xb), r.end(), [](core::limb v) { return v == 0; });
                std::printf("series_engine_gate: slot %zu x %zu (need %llu B) ran %zu x %zu (need %llu B) at the bound\n", an, bn,
                            (unsigned long long)sl.need.frame, xa, xb,
                            (unsigned long long)plan::mul_need_of(xa, xb, false, rule).frame);
            }
        CHECK(found);
        CHECK(pok);
    }
    CHECK(ok);
    CHECK(mt_ok);
    CHECK(sizes_ok);
    CHECK(nodes > (slow ? 30u : 100u));
    if (tm) team_destroy(tm);
    std::printf("series_engine_gate: %llu nodes of the catalog's series and random terms against exact ones (leaves 1, "
                "3, 16; need masks; exact frames; team %u); %.2f s\n",
                (unsigned long long)nodes, width, gate::seconds() - t0);
    return gate::finish("series_engine_gate");
}
