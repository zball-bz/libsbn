// SPDX-License-Identifier: LGPL-3.0-or-later
// The product's blocked tier (docs/design/unbalanced.md): on a tuning with a hand-written unbalanced route (rows, u52
// and PQ16 kernels, rows of several ratios and chunk lengths, a row that never blocks), shapes on both sides of each
// row's ratio, at chunk boundaries (an = j c and j c +- 1), chunks shorter than bn and rows' ends: the tier the table
// names, the product bit for bit the default tuning's (the route by the total); the plan's frame of exactly its quote
// ending at a PROT_NONE page; nothing allocated; a limit of exactly the quote the same plan, one byte less
// insufficient; the one-call path on a region the same product; describe naming the kernel and the chunk.
#include "api/mul.hpp"
#include "core/pq16/pq16.hpp"
#include "gen/znver5/pq16_envelope.hpp"
#include "plan/mul.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <sched.h>
#include <cstring>
#include <sys/mman.h>
#include <vector>

namespace {

using sbn4::core::limb;
using namespace sbn4::plan;
using vec = std::vector<limb>;
gate::rng R(0x0b1a7ced);
uint8_t *guard = nullptr;   // a frame of exactly the quote ends at guard + guard_room, a PROT_NONE page
constexpr size_t guard_room = size_t(1) << 28;
unsigned blocked_u52 = 0, blocked_pq16 = 0, blocked_ntt48 = 0, rows = 0, whole = 0, team_blocked = 0, team_products = 0;
const tuning *product_tuning = nullptr;   // the width-4 route: each chunk's product on the team
sbn4::team *team_t = nullptr;
unsigned team_w = 0;

// The hand table: by bn, the last bn of each row, its first band and its further bands (version 13).
struct row {
    uint32_t last;
    unbal_entry e;
    unbal_entry more[3];
};
constexpr uint32_t never = UINT32_MAX;
constexpr uint8_t none = uint8_t(unbal_kernel::none), pq16 = uint8_t(unbal_kernel::pq16);
const row table_rows[] = {
    {8, {32, uint8_t(unbal_kernel::rows), 1, 0, 0}, {}},       // bn 3..8: the basecase rows from ratio 2
    {48, {48, uint8_t(unbal_kernel::u52), 16, 0, 0}, {}},      // u52 chunks of 16 bn from ratio 3
    {300, {64, uint8_t(unbal_kernel::u52), 2, 0, 0}, {}},      // u52 chunks of 2 bn (at most 2048) from ratio 4
    {1500, {64, pq16, 4, 0, 3}, {{128, none, 1, 0, 0}, {192, pq16, 8, 0, 0}, {384, pq16, 2, 0, 0}}},   // PQ16 spectra,
    // chunks of 4 bn from ratio 4, by the total from 8, chunks of 8 bn from 12 and of 2 bn from 24
    {9000, {96, pq16, 1, 0, 0}, {}},    // chunks of bn (shorter than bn after evening out)
    {200000, {48, uint8_t(unbal_kernel::ntt48), 2, 0, 0}, {}}, // NTT48 linear Flat, chunks of 2 bn from ratio 3
    {never, {never, none, 1, 0, 0}, {}},
};
constexpr size_t nrows = sizeof table_rows / sizeof table_rows[0];

// A key table over the rows (plan/tune.cpp make_table's layout), from bn 3, and the further bands.
uint16_t prefix[1024];
uint32_t keys[nrows + key_pad<uint32_t>];
unbal_entry data[nrows], more[3 * nrows];
uint16_t more_at[nrows];
uint32_t nmore = 0;
unbal_table hand_table() {
    const unsigned offset = key_class(8), last = key_class(table_rows[nrows - 2].last);
    nmore = 0;
    for (size_t i = 0; i < nrows; ++i) {
        keys[i] = table_rows[i].last, data[i] = table_rows[i].e, more_at[i] = uint16_t(nmore);
        for (unsigned k = 0; k < table_rows[i].e.more; ++k) more[nmore++] = table_rows[i].more[k];
    }
    for (size_t i = nrows; i < nrows + key_pad<uint32_t>; ++i) keys[i] = never;
    for (unsigned c = 0; c <= last - offset; ++c) {
        uint16_t j = 0;
        while (keys[j] < key_class_first(offset + c)) ++j;
        prefix[c] = j;
    }
    return {{uint16_t(offset), uint16_t(last - offset + 1), uint16_t(nrows), 4, uint8_t(sizeof(unbal_entry)), prefix, keys, data},
            more_at, more, nmore};
}

const row &row_of(size_t bn) {
    size_t i = 0;
    while (table_rows[i].last < bn) ++i;
    return table_rows[i];
}

// The reference band of an x bn: the row's last band whose ratio 16 an reaches, never below the first or in a band of
// the route by the total.
unbal_entry band_of(size_t an, size_t bn) {
    const row &r = row_of(bn);
    unbal_entry e{never, none, 1, 0, 0};
    for (unsigned k = 0; k <= r.e.more; ++k) {
        const unbal_entry &x = k ? r.more[k - 1] : r.e;
        if (x.ratio16 == never || uint64_t(an) * 16 < uint64_t(x.ratio16) * bn) break;
        e = x;
    }
    return e.kernel == none ? unbal_entry{never, none, 1, 0, 0} : e;
}

void fill(limb *p, size_t n, unsigned pattern) {
    for (size_t i = 0; i < n; ++i) p[i] = pattern % 4 == 1 ? ~limb(0) : pattern % 4 == 2 ? (R() | 0x8000800080008000ull) : R();
}

// On the team: whole chunks per rank (t's serial table), or each chunk's product on the team (product_tuning's width
// route); the same product, exact quotes, the one-call path.
void on_team(const tuning &t, size_t an, size_t bn, const vec &a, const vec &b, const vec &want, bool product) {
    mul_plan pt, q;
    CHECK(mul_query(an, bn, false, {0, team_w}, pt, t).ok() && pt.frame_bytes <= guard_room);
    if (mul_tier(pt.tier) != mul_tier::blocked) {
        CHECK_MSG(product, "%zu x %zu on %u ranks: not blocked", an, bn, team_w);   // a product mode's kernel may not split
        return;
    }
    const sbn4::team_view v{team_t, 0, team_w};
    CHECK_MSG(pt.worker_stack_bytes <= (192u << 10), "%zu x %zu on %u ranks: workers' stack %llu", an, bn, team_w,
              (unsigned long long)pt.worker_stack_bytes);   // within the team's 256 KiB worker stacks
    const size_t w = an + bn < team_min_total ? 1 : team_w;   // the width rule: none below team_min_total
    if (!product && unbal_kernel(pt.kernel) != unbal_kernel::u52)   // (u52: shorter chunks on a team, or the caller)
        CHECK_MSG(pt.width == std::min<size_t>(w, (an + pt.chunk - 1) / pt.chunk) && (pt.width < 2 || pt.worker_stack_bytes > 0),
                  "%zu x %zu on %u ranks: width %u", an, bn, team_w, unsigned(pt.width));
    gate::guarded<limb> rt(an + bn);
    sbn4::frame g(guard + guard_room - pt.frame_bytes, pt.frame_bytes);
    allocation_watch_start();
    mul_execute(pt, sbn4::exec{g, v}, rt.data(), a.data(), b.data(), t);
    CHECK(allocation_watch_stop() == 0);
    CHECK_MSG(!std::memcmp(rt.data(), want.data(), (an + bn) * sizeof(limb)) && rt.intact() && g.used() == 0,
              "%zu x %zu on %u ranks (%s): the product", an, bn, team_w, product ? "products" : "chunks");
    const sbn4::status s = mul_query(an, bn, false, {pt.frame_bytes - 1, team_w}, q, t);
    CHECK_MSG(s.c == sbn4::code::insufficient || mul_tier(q.tier) != mul_tier::blocked || q.width < pt.width,
              "%zu x %zu on %u ranks below the quote", an, bn, team_w);
    vec out(an + bn, 7);
    sbn4::frame h(guard + guard_room - pt.frame_bytes, pt.frame_bytes);
    CHECK(mul_fresh(sbn4::exec{h, v}, out.data(), a.data(), an, b.data(), bn, false, t).ok() && h.used() == 0);
    CHECK_MSG(out == want, "%zu x %zu on %u ranks: the one-call path", an, bn, team_w);
    if (pt.width > 1) ++(product ? team_products : team_blocked);
}

// One shape an x bn (an >= bn) under the hand tuning t.
void one(const tuning &t, size_t an, size_t bn, unsigned pattern) {
    vec a(an), b(bn), want(an + bn);
    fill(a.data(), an, pattern);
    fill(b.data(), bn, pattern + 1);
    {   // the route by the total: the default tuning
        sbn4::region reg;
        sbn4::region_options o;
        o.bytes = uint64_t(1) << 30;
        CHECK(reg.create(o).ok());
        CHECK(sbn4::mul(reg.exec(), want.data(), a.data(), an, b.data(), bn).ok());
    }
    mul_plan p, q;
    CHECK(mul_query(an, bn, false, {}, p, t).ok());
    const unbal_entry e = band_of(an, bn);
    // The table's verdict: by the total below the ratio (or the S tier) and in a band of the route by the total; in a
    // blocked band in chunks, except where one chunk would hold all of a (then by the total too): u52 within 2048 (one
    // u52 product, mul_route.inc); PQ16 within the ring the route's transform at the total (m + 1) bn has (a fold's ring
    // given to a direct shape: at most twice it), so there either.
    bool blocks = an >= 2 * bn && an > 225 && e.ratio16 != never;
    bool either = false;
    if (blocks && unbal_kernel(e.kernel) == unbal_kernel::u52) blocks = an > 2048;   // serially (plan/mul_route.inc)
    if (blocks && unbal_kernel(e.kernel) == unbal_kernel::ntt48) blocks = an > size_t(e.m) * bn;
    if (blocks && unbal_kernel(e.kernel) == unbal_kernel::pq16) {
        sbn4::core::pq16_shape sh{};
        const mul_tier rt = route_mul(size_t(e.m) * bn, bn, false, default_tuning(), &sh, 1);
        const size_t L = rt == mul_tier::pq16 || rt == mul_tier::pq16_fold ? sbn4::core::pq16_ring_limbs(sh) : 0;
        either = L > bn && an <= 2 * (L - bn);
    }
    const mul_info d = mul_describe(p);
    if (either && mul_tier(p.tier) != mul_tier::blocked) {
        ++whole;
    } else if (!blocks) {
        CHECK_MSG(mul_tier(p.tier) != mul_tier::blocked, "%zu x %zu blocked below its ratio", an, bn);
        ++whole;
    } else if (unbal_kernel(e.kernel) == unbal_kernel::rows) {
        CHECK_MSG(mul_tier(p.tier) == mul_tier::basecase, "%zu x %zu: rows", an, bn);
        ++rows;
    } else {
        CHECK_MSG(mul_tier(p.tier) == mul_tier::blocked && p.kernel == e.kernel && d.chunk == p.chunk && p.chunk >= 1,
                  "%zu x %zu: blocked by kernel %u (tier %u kernel %u)", an, bn, unsigned(e.kernel), unsigned(p.tier),
                  unsigned(p.kernel));
        // u52: q = ceil(an / cap) chunks of ceil(an / q) or one less; PQ16: chunks within the ring with b
        if (unbal_kernel(e.kernel) != unbal_kernel::pq16) {
            const size_t m = size_t(e.m) * bn;
            const size_t cap = unbal_kernel(e.kernel) == unbal_kernel::u52 ? std::min<size_t>(m, 2048) : m;
            const size_t chunks = (an + cap - 1) / cap;
            CHECK_MSG(p.chunk == (an + chunks - 1) / chunks, "%zu x %zu: chunk %zu", an, bn, size_t(p.chunk));
        } else {
            CHECK_MSG(d.ring >= p.chunk + bn && p.chunk < an, "%zu x %zu: chunk %zu, ring %zu", an, bn, size_t(p.chunk),
                      size_t(d.ring));
        }
        const unbal_kernel k = unbal_kernel(e.kernel);
        CHECK(std::strcmp(mul_algorithm_name(d.algorithm), k == unbal_kernel::u52    ? "blocked u52"
                                                           : k == unbal_kernel::pq16 ? "blocked PQ16"
                                                                                     : "blocked NTT48") == 0);
        ++(k == unbal_kernel::u52 ? blocked_u52 : k == unbal_kernel::pq16 ? blocked_pq16 : blocked_ntt48);
    }
    CHECK(p.frame_bytes <= guard_room);
    gate::guarded<limb> r(an + bn);
    sbn4::frame f(guard + guard_room - p.frame_bytes, p.frame_bytes);
    allocation_watch_start();
    mul_execute(p, sbn4::exec{f}, r.data(), a.data(), b.data(), t);
    CHECK(allocation_watch_stop() == 0);
    CHECK_MSG(!std::memcmp(r.data(), want.data(), (an + bn) * sizeof(limb)) && r.intact() && f.used() == 0,
              "%zu x %zu (tier %u): the product", an, bn, unsigned(p.tier));
    if (p.frame_bytes) {   // a limit of exactly the quote: the same plan; one byte less: a blocked plan insufficient
        CHECK_MSG(mul_query(an, bn, false, {p.frame_bytes, 1}, q, t).ok() && !std::memcmp(&p, &q, sizeof p),
                  "%zu x %zu at the quote", an, bn);
        const sbn4::status s = mul_query(an, bn, false, {p.frame_bytes - 1, 1}, q, t);
        if (mul_tier(p.tier) == mul_tier::blocked)   // (the L tier's own ladder may find another plan below its quote)
            CHECK_MSG(s.c == sbn4::code::insufficient && s.needed == p.frame_bytes, "%zu x %zu below the quote", an, bn);
    }
    {   // the one-call path, on a frame of exactly the quote
        vec out(an + bn, 7);
        sbn4::frame g(guard + guard_room - p.frame_bytes, p.frame_bytes);
        CHECK(mul_fresh(sbn4::exec{g}, out.data(), a.data(), an, b.data(), bn, false, t).ok() && g.used() == 0);
        CHECK_MSG(out == want, "%zu x %zu: the one-call path", an, bn);
    }
    if (team_t && mul_tier(p.tier) == mul_tier::blocked) {   // on a team, both modes
        on_team(t, an, bn, a, b, want, false);
        on_team(*product_tuning, an, bn, a, b, want, true);
    }
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    {   // the team (its first CPU the caller's)
        cpu_set_t set;
        CPU_ZERO(&set);
        std::vector<int> cpus;
        if (sched_getaffinity(0, sizeof set, &set) == 0)
            for (int c = 0; c < CPU_SETSIZE; ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        team_w = cpus.size() >= 4 ? 4 : cpus.size() >= 2 ? 2 : 0;
        if (team_w) {
            cpu_set_t self;
            CPU_ZERO(&self);
            CPU_SET(cpus[0], &self);
            CHECK(sched_setaffinity(0, sizeof self, &self) == 0);
            sbn4::team_options o;
            o.cpus = cpus.data();
            o.width = team_w;
            static std::vector<uint8_t> store(sbn4::team_storage_bytes(o));
            CHECK(sbn4::team_prepare(&team_t, o, store.data(), store.size()).ok());
        }
    }
    tuning t = default_tuning();
    t.bcost = {};   // the hand table alone (the cost planner: below)
    t.unbal = hand_table();
    for (auto &w : t.unbal_w) w = {};   // the hand table at every width (the default's own width routes left out)
    static unbal_entry product_data[nrows], product_more[3 * nrows];   // the same rows, each chunk's product on the team
    tuning tp = t;
    for (size_t i = 0; i < nrows; ++i) product_data[i] = data[i], product_data[i].team = uint8_t(unbal_team::product);
    for (size_t i = 0; i < nmore; ++i) product_more[i] = more[i], product_more[i].team = uint8_t(unbal_team::product);
    tp.unbal_w[tune_width_index(4)] = tp.unbal_w[tune_width_index(2)] = t.unbal;
    tp.unbal_w[tune_width_index(4)].row.data = tp.unbal_w[tune_width_index(2)].row.data = product_data;
    tp.unbal_w[tune_width_index(4)].more = tp.unbal_w[tune_width_index(2)].more = product_more;
    product_tuning = &tp;
    for (size_t bn = 3; bn < 300000; bn += 1 + bn / 3) {   // the query against the reference scan, every band
        const unbal_entry &e = row_of(bn).e;
        CHECK(query(t.unbal.row, bn).ratio16 == e.ratio16 && query_scalar(t.unbal.row, bn).ratio16 == e.ratio16);
        for (size_t an = 2 * bn; an < 40 * bn; an += 1 + an / 37) {
            const unbal_entry *u = unbal_band(t.unbal, an, bn), r = band_of(an, bn);
            CHECK_MSG(u ? !std::memcmp(u, &r, sizeof r) : r.ratio16 == never, "%zu x %zu: band", an, bn);
        }
    }
    const bool slow = gate::asan || gate::tsan;
    unsigned pattern = 0;
    const size_t bns[] = {3, 5, 8, 9, 20, 48, 49, 100, 300, 301, 700, 1500, 1501, 4000, 9000, 9001, 30000, 70001};
    for (size_t bn : bns) {
        const unbal_entry &e = row_of(bn).e;
        const size_t c = e.ratio16 == never ? 2 * bn : size_t(e.m) * bn;
        const size_t thr = e.ratio16 == never ? 4 * bn : (size_t(e.ratio16) * bn + 15) / 16;
        std::vector<size_t> ans = {2 * bn, thr > 0 ? thr - 1 : 1, thr, thr + 1, 3 * c, 3 * c + 1, 5 * c - 1, 7 * c + bn / 2};
        for (unsigned k = 0; k < e.more; ++k) {   // each further band's edge and middle
            const size_t f = (size_t(row_of(bn).more[k].ratio16) * bn + 15) / 16;
            ans.insert(ans.end(), {f - 1, f, f + bn});
        }
        if (bn <= 8) ans.insert(ans.end(), {226, 1000, 4099, 30001});   // rows: past the S tier's u52
        if (!slow) ans.push_back(std::min<size_t>(64 * bn, 600000));
        for (size_t an : ans) {
            if (an < bn || an > 1200000 || (slow && an > 200000)) continue;
            one(t, an, bn, pattern++);
        }
    }
    {   // the width-16 class: a call of more than 8 threads routes by unbal_w[3] (on up to 16 ranks), 8 by unbal_w[2]
        tuning tw = default_tuning();
        tw.bcost = {};
        tw.unbal = {};
        for (auto &w : tw.unbal_w) w = {};
        tw.unbal_w[unbal_width_index(16)] = hand_table();
        for (size_t bn : {1500u, 9000u}) {
            const size_t an = 64 * bn;
            mul_plan p16, p12, p8;
            CHECK(mul_query(an, bn, false, {0, 16}, p16, tw).ok() && mul_query(an, bn, false, {0, 12}, p12, tw).ok() &&
                  mul_query(an, bn, false, {0, 8}, p8, tw).ok());
            CHECK_MSG(mul_tier(p16.tier) == mul_tier::blocked && p16.wide == 16 && p16.width > 8 && p16.width <= 16 &&
                          mul_tier(p12.tier) == mul_tier::blocked && p12.wide == 12 && p12.width <= 12,
                      "%zu x %zu: 16 threads tier %u wide %u width %u, 12 threads width %u", an, bn, unsigned(p16.tier),
                      unsigned(p16.wide), unsigned(p16.width), unsigned(p12.width));
            CHECK_MSG(mul_tier(p8.tier) != mul_tier::blocked && p8.width <= 8, "%zu x %zu on 8 threads: tier %u", an, bn,
                      unsigned(p8.tier));
        }
    }
    {   // the default tables on a team (2026-10-28, bh mul_2d fresh-w8 2233 x 12, 25, 49 on the basecase rows): the short
        // sides of their u52 rows in u52 chunks at every ratio, one per rank of 8 at most at least (each at least bn)
        unsigned bad = 0, n = 0;
        for (size_t bn = 3; bn <= 75; bn += 1 + bn / 8)
            for (size_t an = std::max<size_t>(2 * bn, team_min_total); an <= 24000; an += 1 + an / 11)
                for (unsigned th : {2u, 4u, 8u, 16u}) {
                    mul_tier s;
                    mul_plan p;
                    if (route_mul_s(an, bn, false, s)) continue;
                    if (!mul_query(an, bn, false, {0, th}, p, default_tuning()).ok()) {
                        ++bad;
                        continue;
                    }
                    const size_t ranks = th, q = p.chunk ? (an + p.chunk - 1) / p.chunk : 0;
                    const bool good = mul_tier(p.tier) == mul_tier::blocked && unbal_kernel(p.kernel) == unbal_kernel::u52 &&
                                      p.chunk >= bn - 1 && q >= std::min<size_t>(std::min<size_t>(ranks, 8), an / bn) &&
                                      p.width == std::min(ranks, q);
                    if (!good && bad++ < 4)
                        std::fprintf(stderr, "%zu x %zu on %u threads: tier %u kernel %u chunk %llu width %u\n", an, bn, th,
                                     unsigned(p.tier), unsigned(p.kernel), (unsigned long long)p.chunk, unsigned(p.width));
                    ++n;
                }
        CHECK_MSG(!bad && n > 1000, "the default tables' u52 rows on a team: %u of %u off", bad, n);
    }
    if (team_t) {   // u52 chunks of a long bn on the team: shorter chunks within a worker's stack, or the caller
        static unbal_entry u52_all[1] = {{32, uint8_t(unbal_kernel::u52), 2, 0, 0}};
        static const uint16_t p1[1] = {0};
        static const uint32_t k1[3] = {never, never, never};
        tuning tu = default_tuning();
        tu.bcost = {};
        tu.unbal = {{uint16_t(key_class(8)), 1, 1, 4, 8, p1, k1, u52_all}};
        for (auto &w : tu.unbal_w) w = {};   // (the one row at every width: the default's width tables, since blob v17,
                                             //  route 6 bn by the total on 4 ranks: the sanitizers' shape failed there)
        for (size_t bn : {1448u, 2048u}) {
            const size_t an = slow ? 6 * bn : 40 * bn;
            vec a(an), b(bn), want(an + bn);
            fill(a.data(), an, 3);
            fill(b.data(), bn, 4);
            sbn4::region reg;
            sbn4::region_options o;
            o.bytes = uint64_t(1) << 30;
            CHECK(reg.create(o).ok());
            CHECK(sbn4::mul(reg.exec(), want.data(), a.data(), an, b.data(), bn).ok());
            on_team(tu, an, bn, a, b, want, false);
        }
    }
    {   // the PQ16 chunk capacity (the planner's): the longest chunk the codec runs beside bn, in closed form
        unsigned bad = 0;
        for (unsigned si = 0; si < sbn4::gen::pq16_envelope_count; ++si) {
            const auto &g = sbn4::gen::pq16_envelope_worst[si];
            const sbn4::core::pq16_shape s{g.nfull, g.branch, g.radix, false, sbn4::core::pq16::Recipe(g.recipe), g.bits, g.balanced};
            const size_t L = sbn4::core::pq16_ring_limbs(s);
            for (size_t bn = 1; bn <= L + 2; bn += 1 + bn / 7) {
                const size_t c = sbn4::core::pq16_linear_capacity(s, bn);
                bad += c ? !sbn4::core::pq16_code_supported(s, c, bn) || sbn4::core::pq16_code_supported(s, c + 1, bn)
                         : sbn4::core::pq16_code_supported(s, L > bn ? L - bn : 1, bn);
            }
        }
        CHECK_MSG(!bad, "capacity: %u shapes x short sides off", bad);
    }
    unsigned planned = 0, folded = 0, fold_runs = 0, planned_ntt = 0;
    if (default_tuning().bcost.nshape) {   // the cost planner (tuning::bcost) on the default tables: chunks the measured
        // costs pick, the product bit for bit the route by the total's, exact quotes, on a team the width tables
        const tuning &d = default_tuning();
        tuning byt = d;
        byt.bcost = {};
        byt.unbal = {};
        for (auto &w : byt.unbal_w) w = {};
        for (size_t bn : {76u, 99u, 117u, 166u, 215u, 304u, 609u, 1218u, 3444u, 9742u, 23170u, 46341u, 55108u, 77936u})
            for (double k : {2.0, 2.9, 4.4, 7.3, 11.3, 23.0, 61.0}) {
                const size_t an = size_t(double(bn) * k);
                if (an > (slow ? 200000u : bn > 55108 ? 900000u : 1200000u)) continue;
                vec a(an), b(bn), want(an + bn), got(an + bn);
                fill(a.data(), an, pattern), fill(b.data(), bn, pattern + 1), ++pattern;
                sbn4::region reg;
                sbn4::region_options o;
                o.bytes = uint64_t(1) << 31;
                CHECK(reg.create(o).ok());
                CHECK(mul_fresh(reg.exec(), want.data(), a.data(), an, b.data(), bn, false, byt).ok());
                mul_plan p, q;
                CHECK(mul_query(an, bn, false, {}, p, d).ok() && p.frame_bytes <= guard_room);
                if (mul_tier(p.tier) == mul_tier::blocked) {
                    ++planned;
                    const mul_info di = mul_describe(p);
                    const bool ntt = di.algorithm == mul_algorithm::blocked_ntt48;
                    folded += !ntt && p.chunk + bn > di.ring;
                    planned_ntt += ntt;
                    CHECK_MSG((ntt || di.algorithm == mul_algorithm::blocked_pq16) && p.chunk < an, "%zu x %zu: planned", an, bn);
                    const sbn4::status st = mul_query(an, bn, false, {p.frame_bytes - 1, 1}, q, d);
                    CHECK_MSG(st.c == sbn4::code::insufficient && st.needed == p.frame_bytes, "%zu x %zu below the quote", an, bn);
                }
                sbn4::frame f(guard + guard_room - p.frame_bytes, p.frame_bytes);
                mul_execute(p, sbn4::exec{f}, got.data(), a.data(), b.data(), d);
                CHECK_MSG(got == want && f.used() == 0, "%zu x %zu (tier %u): the planned product", an, bn, unsigned(p.tier));
                if (team_t) {
                    mul_plan pt;
                    CHECK(mul_query(an, bn, false, {0, team_w}, pt, d).ok());
                    vec r(an + bn, 7);
                    sbn4::frame g(guard + guard_room - pt.frame_bytes, pt.frame_bytes);
                    mul_execute(pt, sbn4::exec{g, sbn4::team_view{team_t, 0, team_w}}, r.data(), a.data(), b.data(), d);
                    CHECK_MSG(r == want, "%zu x %zu on %u ranks", an, bn, team_w);
                }
            }
        CHECK(planned >= 20);
        // folded chunks (version 15): every 8th shape the tables fold, 3 chunks of total ring + ring / 16 + 3 and the
        // shorter ones, at bn = ring / 5, bit for bit the route by the total's
        const auto &bc = d.bcost;
        for (unsigned i = 0, n = 0; bc.fold && i < bc.nshape; ++i) {
            const auto &f = bc.fold[i];
            if (!f.base_ns || n++ % 8 || f.ring > (slow ? 40000u : 300000u)) continue;
            const size_t bn = f.ring / 5, c = f.ring + std::min<size_t>(f.ring / 16 + 3, f.fold_hi - f.ring) - bn, an = 3 * c - 2;
            vec a(an), b(bn), want(an + bn), got(an + bn, 5);
            fill(a.data(), an, pattern), fill(b.data(), bn, pattern + 1), ++pattern;
            sbn4::region reg;
            sbn4::region_options o;
            o.bytes = uint64_t(1) << 31;
            CHECK(reg.create(o).ok());
            CHECK(mul_fresh(reg.exec(), want.data(), a.data(), an, b.data(), bn, false, byt).ok());
            const auto &g = sbn4::gen::pq16_envelope_worst[i];
            const sbn4::core::pq16_shape s{g.nfull, g.branch, g.radix, false, sbn4::core::pq16::Recipe(g.recipe), g.bits, g.balanced};
            CHECK_MSG(sbn4::plan::mul_blocked_on(reg.exec(), got.data(), a.data(), an, b.data(), bn, s, 3, d) && got == want,
                      "shape %u (ring %u): folded chunks %zu x %zu", i, f.ring, an, bn);
            ++fold_runs;
        }
        CHECK(!bc.fold || fold_runs >= 4);
        // NTT48 chunks by the offline loop (the planner's kernel for its rows): 3 chunks, the last two one limb shorter
        for (size_t bn : {40000u, 70001u}) {
            if (slow && bn > 40000) continue;
            const size_t an = 3 * (bn + bn / 3) - 2;
            vec a(an), b(bn), want(an + bn), got(an + bn, 5);
            fill(a.data(), an, pattern), fill(b.data(), bn, pattern + 1), ++pattern;
            sbn4::region reg;
            sbn4::region_options o;
            o.bytes = uint64_t(1) << 31;
            CHECK(reg.create(o).ok());
            CHECK(mul_fresh(reg.exec(), want.data(), a.data(), an, b.data(), bn, false, byt).ok());
            CHECK_MSG(sbn4::plan::mul_blocked_ntt48_on(reg.exec(), got.data(), a.data(), an, b.data(), bn, 3, d) && got == want,
                      "NTT48 chunks %zu x %zu", an, bn);
        }
    }
    CHECK(blocked_u52 >= (slow ? 5u : 10u) && blocked_pq16 >= 10 && blocked_ntt48 >= (slow ? 2u : 6u) && rows >= 5 && whole >= 10 &&
          (!team_t || (team_blocked >= 20 && team_products >= 10)));
    std::printf("unbal_gate: blocked u52 %u, blocked PQ16 %u, blocked NTT48 %u, rows %u, by the total %u; on a team of %u: "
                "%u chunks per rank, %u products on it; cost-planned %u (%u folded, %u NTT48), folded loops %u; %.2f s\n",
                blocked_u52, blocked_pq16, blocked_ntt48, rows, whole, team_w, team_blocked, team_products, planned, folded,
                planned_ntt, fold_runs, gate::seconds() - t0);
    if (team_t) sbn4::team_destroy(team_t);
    munmap(guard, guard_room + 4096);
    return gate::finish("unbal_gate");
}
