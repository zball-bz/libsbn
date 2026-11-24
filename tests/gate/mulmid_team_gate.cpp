// SPDX-License-Identifier: LGPL-3.0-or-later
// The middle product on a team (sbn4::mulmid with an exec holding a team view; docs/design/mulmid.md): on teams of
// 2, 4, 8 and 16 ranks (8 and 16 on the gate's 4 CPUs, two and four ranks a CPU), for keys across the width routes of the default table
// (team rings, the full product on the team, the serial route below team_min_total), the result is the exact window
// within the routed plan's [c_min, c_max], byte-identical to the serial call where both run the same plan, the value
// stack rewound; the query with a thread limit reports a width within it and the workers' stack (contracts 02, 05);
// a frame of exactly the quote ending at a PROT_NONE page holds the execution and the fresh call; NTT48 rings forced on
// the team (4 .. 10 primes, whole primes per rank) give the window within their error.
#include "api/mul.hpp"
#include "api/mulmid.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "team/team.hpp"
#include <cstring>
#include <sched.h>
#include <sys/mman.h>
#include <vector>

namespace {

using sbn4::core::limb;
using vec = std::vector<limb>;
gate::rng R(0x7ea3d1d);
sbn4::region reg;
sbn4::team *teams[17];
uint8_t *guard = nullptr;
constexpr size_t guard_room = size_t(1) << 28;
unsigned runs, wide, same, quotes;

sbn4::exec on(unsigned w, sbn4::frame &f) { return {f, sbn4::team_view{teams[w], 0, w}}; }

void fill(limb *p, size_t n, unsigned pattern) {
    for (size_t i = 0; i < n; ++i) p[i] = pattern % 3 == 0 ? R() : pattern % 3 == 1 ? ~limb(0) : (R() >> R.below(64));
}

// c with r = T + c mod B^len, or 2.
int window_error(const limb *r, const limb *t, size_t len) {
    vec d(len);
    limb borrow = 0;
    for (size_t i = 0; i < len; ++i) {
        const unsigned __int128 x = (unsigned __int128)r[i] - t[i] - borrow;
        d[i] = limb(x);
        borrow = limb(x >> 64) & 1;
    }
    bool zero = true, ones = true;
    for (size_t i = 1; i < len; ++i) zero &= d[i] == 0, ones &= d[i] == ~limb(0);
    if (zero && d[0] <= 1) return int(d[0]);
    if (ones && d[0] == ~limb(0)) return -1;
    return 2;
}

void middle(size_t an, size_t bn, unsigned pattern) {
    using namespace sbn4::plan;
    const size_t len = an - bn + 1;
    vec a(an), b(bn), p(an + bn), serial(len), got(len + 1);
    fill(a.data(), an, pattern);
    fill(b.data(), bn, pattern + 1);
    CHECK(sbn4::mul(reg.exec(), p.data(), a.data(), an, b.data(), bn).ok());
    const limb *t = p.data() + (bn - 1);
    CHECK(sbn4::mulmid(reg.exec(), serial.data(), a.data(), an, b.data(), bn).ok());
    mulmid_plan ps;
    CHECK(mulmid_query(an, bn, {0, 1}, ps).ok());
    sbn4::frame &f = reg.stack();
    const size_t used = f.used();
    for (unsigned w : {2u, 4u, 8u, 16u}) {
        // 16 ranks (four a CPU here) where its route leaves the PQ16 rings: the full product and NTT48 (not under tsan:
        // the 5 s budget; the forced 16-rank ring below still runs there)
        if (!teams[w] || (w == 16 && (an < 98304 || gate::tsan))) continue;
        got[len] = 0x1234;
        CHECK(sbn4::mulmid(on(w, f), got.data(), a.data(), an, b.data(), bn).ok());
        mulmid_plan pw;
        CHECK(mulmid_query(an, bn, {0, w}, pw).ok());
        const int c = window_error(got.data(), t, len);
        CHECK_MSG(c >= pw.c_min && c <= pw.c_max && got[len] == 0x1234 && f.used() == used,
                  "w%u %zu x %zu: c %d outside [%d, %d] (tier %u)", w, an, bn, c, pw.c_min, pw.c_max, unsigned(pw.tier));
        CHECK_MSG(pw.product.width <= w && (pw.product.width > 1) == (pw.product.worker_stack_bytes > 0),
                  "w%u %zu x %zu: width %u", w, an, bn, unsigned(pw.product.width));
        if (pw.product.width > 1) ++wide;
        // The same plan as the serial call's (tier, ring shape or NTT48 ring), split or not: the same bytes.
        if (pw.tier == ps.tier && pw.product.nfull == ps.product.nfull && pw.product.bits == ps.product.bits &&
            pw.product.ntt.row_log == ps.product.ntt.row_log && mulmid_tier(pw.tier) != mulmid_tier::full) {
            CHECK_MSG(!std::memcmp(got.data(), serial.data(), len * 8), "w%u %zu x %zu: differs from serial", w, an, bn);
            ++same;
        }
        ++runs;
    }
}

void quoted(size_t an, size_t bn, unsigned w, unsigned pattern) {
    using namespace sbn4::plan;
    if (!teams[w]) return;
    const size_t len = an - bn + 1;
    mulmid_plan p, q;
    CHECK(mulmid_query(an, bn, {0, w}, p).ok() && mulmid_query(an, bn, {0, w}, q).ok() && !std::memcmp(&p, &q, sizeof p));
    CHECK(p.frame_bytes <= guard_room);
    vec a(an), b(bn), prod(an + bn), r(len), s(len);
    fill(a.data(), an, pattern);
    fill(b.data(), bn, pattern + 2);
    CHECK(sbn4::mul(reg.exec(), prod.data(), a.data(), an, b.data(), bn).ok());
    sbn4::frame f(guard + guard_room - p.frame_bytes, p.frame_bytes);
    gate::watched([&] { mulmid_execute(p, on(w, f), r.data(), a.data(), b.data()); }, "mulmid_execute on the team");
    int c = window_error(r.data(), prod.data() + (bn - 1), len);
    CHECK_MSG(c >= p.c_min && c <= p.c_max && f.used() == 0, "quoted w%u %zu x %zu (tier %u)", w, an, bn, unsigned(p.tier));
    CHECK(sbn4::mulmid(on(w, f), s.data(), a.data(), an, b.data(), bn).ok());
    c = window_error(s.data(), prod.data() + (bn - 1), len);
    CHECK_MSG(c >= p.c_min && c <= p.c_max && f.used() == 0, "fresh in the quote w%u %zu x %zu", w, an, bn);
    if (p.frame_bytes) {
        CHECK_MSG(mulmid_query(an, bn, {p.frame_bytes, w}, q).ok() && !std::memcmp(&p, &q, sizeof p), "at the quote w%u %zu x %zu",
                  w, an, bn);
    }
    ++quotes;
}

// An NTT48 ring (middle: the transposed recipe) forced on a team of w (whole primes per rank; a ring's wrapped carry
// after the team's emit): the plan takes the width, the result is the window within its error, in a frame of exactly
// its quote; a middle's bytes are the serial plan's.
// bailey: the middle on Bailey's layout (its own team phases).
unsigned team_rings, team_middles, team_baileys;
void team_ring(size_t an, size_t bn, unsigned np, unsigned w, unsigned pattern, bool middle = false, bool bailey = false) {
    using namespace sbn4::plan;
    if (!teams[w]) return;
    const size_t len = an - bn + 1;
    mulmid_plan p;
    const mulmid_method m{bailey ? mulmid_tier::ntt48_middle_bailey : middle ? mulmid_tier::ntt48_middle : mulmid_tier::ntt48_ring, {}, np};
    if (!mulmid_query_method(an, bn, m, {0, w}, p).ok()) return;
    CHECK_MSG(p.product.width == w && p.product.worker_stack_bytes > 0 && p.frame_bytes <= guard_room,
              "ring np%u w%u %zu x %zu: width %u", np, w, an, bn, unsigned(p.product.width));
    vec a(an), b(bn), prod(an + bn), r(len);
    fill(a.data(), an, pattern);
    fill(b.data(), bn, pattern + 1);
    CHECK(sbn4::mul(reg.exec(), prod.data(), a.data(), an, b.data(), bn).ok());
    sbn4::frame f(guard + guard_room - p.frame_bytes, p.frame_bytes);
    gate::watched([&] { mulmid_execute(p, on(w, f), r.data(), a.data(), b.data()); }, "mulmid_execute on the team");
    const int c = window_error(r.data(), prod.data() + (bn - 1), len);
    CHECK_MSG(c >= p.c_min && c <= p.c_max && f.used() == 0, "%s np%u w%u %zu x %zu: c %d", middle ? "middle" : "ring", np, w,
              an, bn, c);
    if (middle) {
        mulmid_plan ps;
        CHECK(mulmid_query_method(an, bn, m, {0, 1}, ps).ok());
        vec s(len);
        sbn4::frame g(guard + guard_room - ps.frame_bytes, ps.frame_bytes);
        mulmid_execute(ps, sbn4::exec{g}, s.data(), a.data(), b.data());
        CHECK_MSG(!std::memcmp(r.data(), s.data(), len * 8), "middle np%u w%u %zu x %zu: differs from serial", np, w, an, bn);
        ++(bailey ? team_baileys : team_middles);
    } else ++team_rings;
}

// A PQ16 ring folded (rings shorter than an + 1) forced on a team of w: within its error, in its exact quote, the
// serial plan's bytes (the ring, the mullo and the tops' product are exact).
unsigned team_folds;
void team_fold(size_t an, size_t bn, sbn4::core::pq16_shape s, unsigned w, unsigned pattern) {
    using namespace sbn4::plan;
    if (!teams[w]) return;
    const size_t len = an - bn + 1;
    const mulmid_method m{mulmid_tier::pq16_fold, s, 0};
    mulmid_plan p, ps;
    if (!mulmid_query_method(an, bn, m, {0, w}, p).ok()) return;
    CHECK(mulmid_query_method(an, bn, m, {0, 1}, ps).ok() && p.frame_bytes <= guard_room);
    vec a(an), b(bn), prod(an + bn), r(len), sr(len);
    fill(a.data(), an, pattern);
    fill(b.data(), bn, pattern + 1);
    CHECK(sbn4::mul(reg.exec(), prod.data(), a.data(), an, b.data(), bn).ok());
    sbn4::frame f(guard + guard_room - p.frame_bytes, p.frame_bytes);
    gate::watched([&] { mulmid_execute(p, on(w, f), r.data(), a.data(), b.data()); }, "mulmid_execute on the team");
    const int c = window_error(r.data(), prod.data() + (bn - 1), len);
    CHECK_MSG(c >= p.c_min && c <= p.c_max && f.used() == 0, "fold w%u %zu x %zu: c %d", w, an, bn, c);
    sbn4::frame g(guard + guard_room - ps.frame_bytes, ps.frame_bytes);
    mulmid_execute(ps, sbn4::exec{g}, sr.data(), a.data(), b.data());
    CHECK_MSG(!std::memcmp(r.data(), sr.data(), len * 8), "fold w%u %zu x %zu: differs from serial", w, an, bn);
    ++team_folds;
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    cpu_set_t s;
    std::vector<int> cpus;
    if (sched_getaffinity(0, sizeof s, &s) == 0)
        for (int c = 0; c < CPU_SETSIZE && cpus.size() < 4; ++c)
            if (CPU_ISSET(c, &s)) cpus.push_back(c);
    cpu_set_t self;
    CPU_ZERO(&self);
    CPU_SET(cpus[0], &self);
    CHECK(sched_setaffinity(0, sizeof self, &self) == 0);
    sbn4::region_options ro;
    ro.bytes = uint64_t(1) << 31;
    CHECK(reg.create(ro).ok());
    std::vector<std::vector<uint8_t>> store;
    std::vector<int> ranks;
    for (unsigned w : {2u, 4u, 8u, 16u}) {
        if (cpus.size() < 2) break;
        ranks.clear();
        for (unsigned i = 0; i < w; ++i) ranks.push_back(cpus[i % cpus.size()]);   // 8, 16 ranks: two, four a CPU
        sbn4::team_options o;
        o.cpus = ranks.data();
        o.width = w;
        store.emplace_back(sbn4::team_storage_bytes(o));
        CHECK(sbn4::team_prepare(&teams[w], o, store.back().data(), store.back().size()).ok());
    }
    // Keys across the width routes: below team_min_total (serial), the team rings, both sides of route changes, the
    // full product above the rings.
    unsigned pattern = 0;
    for (size_t k : {1200ul, 1536ul, 1537ul, 2304ul, 2305ul, 2863ul, 2864ul, 4097ul, 8192ul, 8193ul, 16385ul, 32768ul,
                     49153ul, 98304ul, 98305ul, 140000ul}) {
        middle(k - 1, k / 2, pattern++);
        middle(k - 1, k / 7 + 1, pattern++);
    }
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    for (unsigned w : {2u, 4u, 8u})
        for (size_t k : {3000ul, 20000ul, 70000ul, 120000ul}) quoted(k - 1, k / 2, w, pattern++);
    for (unsigned w : {2u, 4u, 8u})
        for (unsigned np : {5u, 8u, 10u})
            for (size_t k : {9000ul, 70001ul}) {
                team_ring(k - 1, k / 2, np, w, pattern++);
                team_ring(k - 1, k / 9 + 1, np, w, pattern++);
            }
    team_ring(140000, 70001, 10, 16, pattern++);   // more ranks than primes, in its exact quote
    for (unsigned w : {2u, 4u, 8u})   // under tsan (the 5 s budget) 2 and 4 ranks, the smaller key, two prime counts
        for (unsigned np : {5u, 8u, 10u})
            for (size_t k : {9000ul, 70001ul}) {
                if (gate::tsan && (w > 4 || k > 9000 || np == 8)) continue;
                team_ring(k - 1, k / 2, np, w, pattern++, true);
                team_ring(k - 1, k / 9 + 1, np, w, pattern++, true);
            }
    if (!gate::tsan) {
        team_ring(140000, 70001, 6, 16, pattern++, true);
        // Cached Flat middle on 16 ranks (FlatTeamRun fallback when cached, np=6, w=16) bit-identical to serial
        sbn4::plan::ntt48_plan mp, mps;
        CHECK(sbn4::plan::ntt48_query_middle(140000, 70001, 6, mp, 16, false).ok() && mp.width == 16);
        CHECK(sbn4::plan::ntt48_query_middle(140000, 70001, 6, mps, 1, false).ok());
        const size_t len = 140000 - 70001 + 1;
        vec a(140000), b(70001), r_par(len), r_ser(len);
        fill(a.data(), a.size(), pattern++);
        fill(b.data(), b.size(), pattern++);
        const uint64_t sb = sbn4::plan::ntt48_spectrum_bytes(mp);
        const uint64_t need = sbn4::plan::ntt48_frame_takes(mp) + sbn4::plan::take_bytes(sb);
        const uint64_t sneed = sbn4::plan::ntt48_frame_takes(mps) + sbn4::plan::take_bytes(sb);
        CHECK(need <= guard_room && sneed <= guard_room);
        sbn4::frame f(guard + guard_room - need, need);
        sbn4::frame tf(f.take(mp.table_bytes, 64), mp.table_bytes);
        const void *h = sbn4::plan::ntt48_prepare(mp, tf, sbn4::team_view{teams[16], 0, 16});
        void *wbuf = f.take(mp.work_bytes, mp.work_alignment < 64 ? 64 : mp.work_alignment);
        void *spec = f.take(sb, 64);
        sbn4::plan::ntt48_forward(mp, h, spec, b.data(), wbuf, sbn4::team_view{teams[16], 0, 16});
        sbn4::plan::ntt48_apply(mp, h, r_par.data(), a.data(), spec, wbuf, sbn4::team_view{teams[16], 0, 16});
        sbn4::frame sf(guard + guard_room - sneed, sneed);
        sbn4::frame stf(sf.take(mps.table_bytes, 64), mps.table_bytes);
        const void *hs = sbn4::plan::ntt48_prepare(mps, stf);
        void *swbuf = sf.take(mps.work_bytes, mps.work_alignment < 64 ? 64 : mps.work_alignment);
        sbn4::plan::ntt48_apply(mps, hs, r_ser.data(), a.data(), spec, swbuf);
        CHECK_MSG(r_par == r_ser, "Cached Flat middle np 6 w 16 differs from serial");
        // Non-power-of-two mulmid_query widths (3, 6, 9, 10, 12, 16, 20, 24, 32): <= 16 scales, >= 16 caps at 16
        for (unsigned tw : {3u, 6u, 9u, 10u, 12u, 16u, 20u, 24u, 32u}) {
            const unsigned cap = tw >= 16 ? 16u : tw;
            sbn4::plan::mulmid_plan qp;
            CHECK(sbn4::plan::mulmid_query(200000, 100000, {0, tw}, qp).ok() && qp.product.width >= 2 &&
                  qp.product.width <= cap);
            CHECK(sbn4::plan::mulmid_query(2000000, 1000000, {0, tw}, qp).ok() &&
                  sbn4::plan::mulmid_tier(qp.tier) == sbn4::plan::mulmid_tier::ntt48_middle_bailey &&
                  qp.product.width == cap);
        }
        {   // Fill-first guards: W9..15 stay on W8 below an = 1M and widen from 1M
            sbn4::plan::mulmid_plan qp;
            CHECK(sbn4::plan::mulmid_query(524288, 262144, {0, 12}, qp).ok() &&
                  sbn4::plan::mulmid_tier(qp.tier) == sbn4::plan::mulmid_tier::ntt48_middle && qp.product.width == 8);
            CHECK(sbn4::plan::mulmid_query(800000, 400000, {0, 10}, qp).ok() &&
                  sbn4::plan::mulmid_tier(qp.tier) == sbn4::plan::mulmid_tier::ntt48_middle_bailey && qp.product.width == 8);
            CHECK(sbn4::plan::mulmid_query(800000, 400000, {0, 12}, qp).ok() &&
                  sbn4::plan::mulmid_tier(qp.tier) == sbn4::plan::mulmid_tier::ntt48_middle_bailey && qp.product.width == 8);
            CHECK(sbn4::plan::mulmid_query(1048576, 524288, {0, 10}, qp).ok() &&
                  sbn4::plan::mulmid_tier(qp.tier) == sbn4::plan::mulmid_tier::ntt48_middle_bailey && qp.product.width == 10);
            CHECK(sbn4::plan::mulmid_query(1048576, 524288, {0, 12}, qp).ok() &&
                  sbn4::plan::mulmid_tier(qp.tier) == sbn4::plan::mulmid_tier::ntt48_middle_bailey && qp.product.width == 12);
        }
    }
    if (!gate::tsan) {   // 8 ranks with A's spectrum packed (instance.hpp flat_middle_packed: 2^14 vectors, 16 MB)
        team_ring(2 * 100000 - 1, 100000, 8, 8, pattern++, true);
        team_ring(2 * 100000 - 1, 100000 / 9 + 1, 8, 8, pattern++, true);
    }
    for (unsigned w : {2u, 4u, 8u})   // Bailey middles (under tsan: 2 ranks, one prime count)
        for (unsigned np : {6u, 9u}) {
            if (gate::tsan && (w > 2 || np == 9)) continue;
            team_ring(2 * 30000 - 1, 30000, np, w, pattern++, true, true);
            team_ring(2 * 30000 - 1, 30000 / 7 + 1, np, w, pattern++, true, true);
        }
    if (!gate::tsan) team_ring(2 * 70001 - 1, 70001, 10, 16, pattern++, true, true);
    {   // folded rings: the 16-bit unsigned PFA M1 ring of 16384 limbs and the balanced CT M5 ring of 20480
        const sbn4::core::pq16_shape s1{32768, 32768, 1, false, sbn4::core::pq16::Recipe::PfaPQ, 16, false},
                                     s5{40960, 8192, 5, false, sbn4::core::pq16::Recipe::CooleyTukeyPQ, 16, true};
        for (unsigned w : {2u, 4u, 8u}) {
            if (gate::tsan && w > 2) continue;
            team_fold(16384 + 600, 8493, s1, w, pattern++);
            team_fold(20480 + 6000, 13241, s5, w, pattern++);
        }
    }
    munmap(guard, guard_room + 4096);
    for (unsigned w : {2u, 4u, 8u, 16u})
        if (teams[w]) sbn4::team_destroy(teams[w]);
    if (cpus.size() >= 2)
        CHECK(wide >= 10 && same >= 4 && team_rings >= 25 && team_middles >= (gate::tsan ? 8u : 25u) &&
              team_baileys >= (gate::tsan ? 2u : 12u) && team_folds >= (gate::tsan ? 2u : 6u));
    std::printf("mulmid_team_gate: %u runs on teams (%u split, %u the serial plan's bytes), %u quotes, %u team rings, "
                "%u team middles, %u Bailey middles, %.2f s\n", runs, wide, same, quotes, team_rings, team_middles,
                team_baileys, gate::seconds() - t0);
    return gate::finish("mulmid_team_gate");
}
