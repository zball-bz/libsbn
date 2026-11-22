// SPDX-License-Identifier: LGPL-3.0-or-later
// The routed product on a team (sbn4::mul and sbn4::sqr with an exec holding a team view): for sizes across the PQ16
// linear and
// fold routes (folds with the longest low parts, whose mullo runs PQ16 products itself; from the NTT48 team handover
// on, gen/ntt48_team_rule.hpp, the L tier on the team), balanced, unbalanced and
// squares, on teams of 2 and 4 of the gate's CPUs (and none), the product is byte-identical to the serial one, the
// word after it untouched and the value stack rewound; then the same with the workers parked between calls. The
// query with a thread limit (contracts 02, 05): the width it reports bounds the ranks the call ran on, a frame of
// exactly the quote ending at a PROT_NONE page holds the execution and the fresh call (its first-step path), one byte
// less takes the next ladder step, and the
// workers' stacks stay within the quoted stack (painted stacks). exec_fork: two products at once on the two halves
// of the team of 4, each with its own frame. mullo_rows (a short product in row blocks on the team) equals the serial
// low product for random and all-ones operands, products and squares, k from 1 to its maximum, within its frame
// quote. The fold's assembly on a team (plan::fold_bnm1_team) gives fold_bnm1's
// limbs: random parts, differences zero across segment boundaries (borrows passing whole segments), an all-ones
// residue, and a borrow that wraps past the ring. The loaded rule's products (a composite's, mul_by_rule) equal the
// unloaded ones, alone and on the teams, within their quotes.
#include "core/pq16/pq16.hpp"
#include "plan/fold.hpp"
#include "api/mul.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {

using sbn4::core::limb;
// CHECK's counters are not atomic: a fork part (on a worker) only counts its failures, the caller checks the count.
std::atomic<unsigned> part_failures{0};
#define CHECK_IN_PART(c) ((c) ? (void)0 : (void)part_failures.fetch_add(1))
gate::rng R(0x7ea3a11);
sbn4::region reg;
sbn4::team *teams[5];  // by width (2, 4 when the gate has the CPUs)
unsigned routes[6], checked, on_team[6], quotes, leaner, wider;   // by mul_tier (blocked: 5)
uint8_t *guard = nullptr;   // a frame of exactly a quote ends at guard + guard_room, a PROT_NONE page
constexpr size_t guard_room = size_t(1) << 28;

sbn4::exec on(unsigned w, sbn4::frame &f) { return {f, sbn4::team_view{teams[w], 0, w}}; }

std::vector<int> allowed_cpus() {
    cpu_set_t s;
    std::vector<int> out;
    if (sched_getaffinity(0, sizeof s, &s) == 0)
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &s)) out.push_back(c);
    return out;
}

void fill(limb *p, size_t n, unsigned pattern) {
    for (size_t i = 0; i < n; ++i) p[i] = pattern % 3 == 0 ? R() : pattern % 3 == 1 ? ~limb(0) : (R() >> R.below(64));
    if (n) p[n - 1] |= limb(1) << 63;
}

void product(size_t an, size_t bn, bool square, unsigned pattern) {
    if (square) bn = an;
    std::vector<limb> a(an), b(square ? 0 : bn), want(an + bn), got(an + bn + 1);
    fill(a.data(), an, pattern);
    if (!square) fill(b.data(), bn, pattern + 1);
    const limb *bp = square ? a.data() : b.data();
    const unsigned route = unsigned(sbn4::plan::route_mul(an, bn, square));
    ++routes[route];
    sbn4::frame &f = reg.stack();
    const size_t used = f.used();
    CHECK(sbn4::mul(reg.exec(), want.data(), a.data(), an, bp, bn).ok());
    for (unsigned w = 2; w <= 4; w *= 2) {
        if (!teams[w]) continue;
        got[an + bn] = 0x1234;
        const uint64_t regions = sbn4::team_regions(teams[w]);
        // Squares through the square entry on the team (the serial want went through mul with b == a).
        CHECK(gate::watched([&] { return square ? sbn4::sqr(on(w, f), got.data(), a.data(), an) : sbn4::mul(on(w, f), got.data(), a.data(), an, bp, bn); },
                            "mul / sqr on the team").ok());
        const bool ran = sbn4::team_regions(teams[w]) != regions;
        if (ran) ++on_team[route];
        sbn4::plan::mul_plan p;
        CHECK(sbn4::plan::mul_query(an, bn, square, {f.room(1), w}, p).ok());
        CHECK_MSG(p.width <= w && (p.width > 1 || !ran) && (p.width > 1) == (p.worker_stack_bytes > 0),
                  "width %u %zu x %zu", unsigned(p.width), an, bn);
        CHECK(!std::memcmp(got.data(), want.data(), (an + bn) * sizeof(limb)));
        CHECK(got[an + bn] == 0x1234);
        CHECK(f.used() == used);
        ++checked;
    }
}

// The quote on a team of w: the execution in exactly the quoted frame (guard page after it) gives the serial product;
// one byte less takes the next step of the ladder (the serial scratch on the team, then the caller alone).
void quoted(size_t an, size_t bn, bool square, unsigned w, unsigned pattern) {
    using namespace sbn4::plan;
    if (square) bn = an;
    mul_plan p, q;
    CHECK(mul_query(an, bn, square, {0, w}, p).ok());
    CHECK(mul_query(an, bn, square, {0, w}, q).ok() && !std::memcmp(&p, &q, sizeof p));
    CHECK(p.frame_bytes <= guard_room && p.threads == w);
    std::vector<limb> a(an), b(square ? 0 : bn), r(an + bn), want(an + bn);
    fill(a.data(), an, pattern);
    if (!square) fill(b.data(), bn, pattern + 1);
    const limb *bp = square ? a.data() : b.data();
    CHECK(sbn4::mul(reg.exec(), want.data(), a.data(), an, bp, bn).ok());
    sbn4::frame f(guard + guard_room - p.frame_bytes, p.frame_bytes);
    gate::watched([&] { mul_execute(p, on(w, f), r.data(), a.data(), bp); }, "mul_execute on the team");
    CHECK_MSG(r == want && f.used() == 0, "quoted w%u %zu x %zu (tier %u)", w, an, bn, unsigned(p.tier));
    std::fill(r.begin(), r.end(), 0);
    CHECK((square ? sbn4::sqr(on(w, f), r.data(), a.data(), an) : sbn4::mul(on(w, f), r.data(), a.data(), an, bp, bn)).ok());
    CHECK_MSG(r == want && f.used() == 0, "fresh in the quote w%u %zu x %zu", w, an, bn);
    CHECK(sbn4::mul_describe(p).width == (p.width > 1 ? p.width : 1));
    if (p.width > 1) ++wider;
    if (!p.frame_bytes) return;
    mul_plan s;
    CHECK_MSG(mul_query(an, bn, square, {p.frame_bytes, w}, s).ok() && !std::memcmp(&s, &p, sizeof p),
              "at the quote w%u %zu x %zu", w, an, bn);
    const sbn4::status st = mul_query(an, bn, square, {p.frame_bytes - 1, w}, s);
    if (st.ok()) {
        // (the PQ16 tiers' lean step, the caller alone, or the L tier's own ladder: a plan in prime groups)
        CHECK(s.frame_bytes < p.frame_bytes && (s.lean || s.threads == 1 || s.ntt.lean));
        if (s.lean) ++leaner;
        sbn4::frame g(guard + guard_room - s.frame_bytes, s.frame_bytes);
        std::fill(r.begin(), r.end(), 0);
        mul_execute(s, on(w, g), r.data(), a.data(), bp);
        CHECK_MSG(r == want, "ladder w%u %zu x %zu", w, an, bn);
    } else {
        CHECK(st.c == sbn4::code::insufficient && st.needed > p.frame_bytes - 1);
    }
    ++quotes;
}

unsigned rows_checked;
void rows_case(size_t k, unsigned w, bool square, bool ones) {
    std::vector<limb> a(k), b(k), want(k), got(k + 1);
    for (auto &x : a) x = ones ? ~limb(0) : R();
    for (auto &x : b) x = ones ? ~limb(0) : R();
    const limb *bp = square ? a.data() : b.data();
    sbn4::frame &f = reg.stack();
    sbn4::plan::mullo(reg.exec(), want.data(), a.data(), k, bp, k, k, square, {&sbn4::plan::default_tuning(), 1, false});
    got[k] = 0x5555;
    const size_t used = f.used();
    sbn4::frame g(f.base() + used, f.bytes() - used);
    sbn4::plan::mullo_rows(sbn4::exec{g}, got.data(), a.data(), bp, k, sbn4::team_view{teams[w], 0, w});
    CHECK_MSG(!std::memcmp(got.data(), want.data(), k * sizeof(limb)) && got[k] == 0x5555, "rows k %zu w %u %s%s", k, w,
              square ? "sqr" : "mul", ones ? " ones" : "");
    CHECK_MSG(g.peak() <= sbn4::plan::mullo_rows_bytes(k, w) && g.used() == 0, "rows frame k %zu w %u", k, w);
    ++rows_checked;
}

// exec_fork: the team of 4 split in two halves, each part a product on its own two ranks with its own frame.
struct fork_pair {
    size_t n;
    const limb *a[2], *b[2];
    limb *r[2];
};
void fork_products(void *p, unsigned part, const sbn4::exec &e) {
    const auto &x = *static_cast<fork_pair *>(p);
    CHECK_IN_PART(sbn4::mul(e, x.r[part], x.a[part], x.n, x.b[part], x.n).ok());
}
void forked(size_t n, unsigned pattern) {
    if (!teams[4]) return;
    sbn4::plan::mul_plan p;
    CHECK(sbn4::plan::mul_query(n, n, false, {0, 2}, p).ok());
    std::vector<limb> a0(n), b0(n), a1(n), b1(n), r0(2 * n), r1(2 * n), w0(2 * n), w1(2 * n);
    fill(a0.data(), n, pattern), fill(b0.data(), n, pattern + 1), fill(a1.data(), n, pattern + 2), fill(b1.data(), n, pattern + 3);
    CHECK(sbn4::mul(reg.exec(), w0.data(), a0.data(), n, b0.data(), n).ok());
    CHECK(sbn4::mul(reg.exec(), w1.data(), a1.data(), n, b1.data(), n).ok());
    fork_pair x{n, {a0.data(), a1.data()}, {b0.data(), b1.data()}, {r0.data(), r1.data()}};
    sbn4::frame &f = reg.stack();
    const size_t used = f.used();
    const uint64_t regions = sbn4::team_regions(teams[4]);
    sbn4::exec_fork(on(4, f), 2, p.frame_bytes, p.frame_bytes, fork_products, &x);
    CHECK(r0 == w0 && r1 == w1 && f.used() == used && sbn4::team_regions(teams[4]) > regions);
}

}  // namespace

unsigned folds_checked;
// R (c limbs) and lo (k limbs) laid out as mul_folded leaves them: lo at r + c. kind 0 random; 1 lo equal to R's low
// part except one limb (long zero runs, a borrow passing segments); 2 R all ones; 3 R's high part zero with R low < lo
// (the borrow wraps past the ring).
void fold_case(size_t c, size_t k, unsigned kind) {
    std::vector<limb> res(c), lo(k);
    for (auto &x : res) x = R();
    for (auto &x : lo) x = R();
    if (kind == 1) {
        for (size_t i = 0; i < k; ++i) lo[i] = res[i];
        lo[k / 5] = res[k / 5] + 1;   // res - lo: zeros, then one limb that borrows through every zero limb above it
    }
    if (kind == 2) std::fill(res.begin(), res.end(), ~limb(0));
    if (kind == 3) {
        std::fill(res.begin() + k, res.end(), 0);
        res[0] = 0, lo[0] = 1;
    }
    std::vector<limb> want(c + k);
    std::copy(res.begin(), res.end(), want.begin());
    std::copy(lo.begin(), lo.end(), want.begin() + c);
    const std::vector<limb> in = want;
    sbn4::plan::fold_bnm1(want.data(), want.data(), c, want.data() + c, k);
    for (unsigned w = 2; w <= 4; w *= 2) {
        if (!teams[w]) continue;
        std::vector<limb> got = in;
        sbn4::plan::fold_bnm1_team(got.data(), c, k, sbn4::team_view{teams[w], 0, w});
        CHECK(got == want);
        ++folds_checked;
    }
}

// The loaded rule (plan::mul_rule::loaded, plan/ntt48.hpp ntt48_loaded_candidate): a composite's product at sizes the
// rule covers, alone and on teams of 2 and 4, by mul_by_rule in a frame of exactly its mul_need_of quote (a guard page
// after it), byte-identical to the unloaded product; the loaded plans differ from the unloaded ones somewhere (their
// quotes).
unsigned loaded_checked, loaded_differs;
void loaded_case(size_t an, size_t bn, unsigned w, unsigned pattern) {
    if (w > 1 && !teams[w]) return;
    std::vector<limb> a(an), b(bn), want(an + bn), got(an + bn + 1);
    fill(a.data(), an, pattern);
    fill(b.data(), bn, pattern + 1);
    CHECK(sbn4::mul(reg.exec(), want.data(), a.data(), an, b.data(), bn).ok());
    const sbn4::plan::mul_rule lr{&sbn4::plan::default_tuning(), w, false, true}, ur{&sbn4::plan::default_tuning(), w, false, false};
    const sbn4::plan::mul_need n = sbn4::plan::mul_need_of(an, bn, false, lr), u = sbn4::plan::mul_need_of(an, bn, false, ur);
    loaded_differs += n.frame != u.frame;
    CHECK(n.frame <= guard_room && n.width <= w);
    sbn4::frame f(guard + guard_room - n.frame, n.frame);
    got[an + bn] = 0x1234;
    sbn4::plan::mul_by_rule(sbn4::exec{f, w > 1 ? sbn4::team_view{teams[w], 0, w} : sbn4::team_view{}}, got.data(), a.data(),
                            an, b.data(), bn, false, lr);
    CHECK_MSG(!std::memcmp(got.data(), want.data(), (an + bn) * sizeof(limb)), "loaded %zu x %zu on %u", an, bn, w);
    CHECK(got[an + bn] == 0x1234 && f.used() == 0);
    ++loaded_checked;
}

int main() {
    const double t0 = gate::seconds();
    std::vector<int> cpus = allowed_cpus();
    if (cpus.size() > 4) cpus.resize(4);
    cpu_set_t self;
    CPU_ZERO(&self);
    CPU_SET(cpus[0], &self);
    CHECK(sched_setaffinity(0, sizeof self, &self) == 0);
    sbn4::region_options ro;
    CHECK(reg.create(ro).ok());
    std::vector<std::vector<uint8_t>> store;
    for (unsigned w = 2; w <= cpus.size() && w <= 4; w *= 2) {
        sbn4::team_options o;
        o.cpus = cpus.data();
        o.width = w;
        o.park_us = 200;   // parks between the calls of the last pass
        o.paint_stacks = true;
        store.emplace_back(sbn4::team_storage_bytes(o));
        CHECK(sbn4::team_prepare(&teams[w], o, store.back().data(), store.back().size()).ok());
    }
    // Totals across the PQ16 linear and fold ranges of the default table, from where PQ16 starts to the FFT top.
    const size_t sizes[] = {1100, 2139, 2332, 2774, 3597, 4467, 4871, 5547, 7194, 8555, 9329, 12634, 14387,
                            17109, 19484, 21247, 27554, 32768, 37316, 44376, 52773, 60097, 71468};
    unsigned pattern = 0;
    for (size_t n : sizes) {
        product(n, n, false, pattern++);
        product(n, n, true, pattern++);
        product(n, n / 3 + 17, false, pattern++);
        product(n + n / 5, n - n / 5, false, pattern++);
    }
    for (size_t n : {4871ul, 19484ul, 71468ul}) {   // the workers parked before each call
        usleep(2000);
        product(n, n, false, pattern++);
        usleep(2000);
        product(n, n, true, pattern++);
    }
    for (unsigned kind = 0; kind < 4; ++kind)
        for (size_t k : {7ul, 4096ul, 28248ul}) fold_case(114688, k, kind);
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    for (unsigned w = 2; w <= 4; w *= 2) {
        if (!teams[w]) continue;
        for (size_t n : {1100ul, 2774ul, 8555ul, 19484ul, 37316ul, 71468ul}) {
            quoted(n, n, false, w, pattern++);
            quoted(n, n, true, w, pattern++);
        }
    }
    for (unsigned w : {1u, 2u, 4u})
        for (const auto [an, bn] : {std::pair<size_t, size_t>{90000, 90000}, {160000, 140000}, {300000, 300000}, {700000, 400000}})
            loaded_case(an, bn, w, pattern += 2);
    CHECK(loaded_checked >= 4 && loaded_differs > 0);
    munmap(guard, guard_room + 4096);
    for (size_t n : {4096ul, 9329ul, 27554ul}) forked(n, pattern += 4);
    for (unsigned w = 2; w <= 4; w *= 2)
        for (size_t k : {1ul, 2ul, 3ul, 7ul, 8ul, 9ul, 63ul, 64ul, 65ul, 200ul, 511ul, 777ul, size_t(sbn4::plan::mullo_rows_max)})
            for (int sq = 0; sq < 2; ++sq)
                for (int ones = 0; ones < 2; ++ones)
                    if (teams[w]) rows_case(k, w, sq, ones);
    CHECK(rows_checked >= 52 || !teams[4]);
    size_t stack_used = 0;   // the workers' stacks after every product above (painted at creation)
    for (unsigned w = 2; w <= 4; w *= 2)
        for (unsigned r = 1; teams[w] && r < w; ++r) stack_used = std::max(stack_used, sbn4::team_stack_used(teams[w], r));
    CHECK_MSG(stack_used > 0 && stack_used <= sbn4::plan::mullo_rows_stack_bytes(sbn4::plan::mullo_rows_max),
              "worker stack %zu", stack_used);
    for (auto *t : teams)
        if (t) sbn4::team_destroy(t);
    // Every fold here and most linear shapes have a split (wide-codec CT); PFA and narrow codecs run serially.
    CHECK(on_team[2] + on_team[4] > checked / 2);
    CHECK(folds_checked >= 12);   // 4 kinds x 3 lengths, on a team of 2 at least
    CHECK(wider > quotes / 2 && leaner > 0);
    {   // Non-power-of-two mul_cost_ns harmonic interpolation in the NTT48 range (>= 1M for W9..15, matching routes)
        const auto &tu = sbn4::plan::default_tuning();
        const double c4 = sbn4::plan::mul_cost_ns(tu, 600000, 600000, 4);
        const double c6 = sbn4::plan::mul_cost_ns(tu, 600000, 600000, 6);
        const double c8 = sbn4::plan::mul_cost_ns(tu, 600000, 600000, 8);
        const double c10 = sbn4::plan::mul_cost_ns(tu, 600000, 600000, 10);
        const double c12 = sbn4::plan::mul_cost_ns(tu, 600000, 600000, 12);
        const double c16 = sbn4::plan::mul_cost_ns(tu, 600000, 600000, 16);
        CHECK(c4 > c6 && c6 > c8 && c8 > c10 && c10 > c12 && c12 > c16);
        CHECK(sbn4::plan::mul_cost_ns(tu, 262144, 262144, 12) == sbn4::plan::mul_cost_ns(tu, 262144, 262144, 8));
        CHECK(sbn4::plan::mul_cost_ns(tu, 262144, 262144, 6) < sbn4::plan::mul_cost_ns(tu, 262144, 262144, 4));
    }
    CHECK(part_failures.load() == 0);
    std::printf("mul_team_gate: %u cpus, %u team products byte-identical (routes: pq16 %u, fold %u, blocked %u, others %u; "
                "ran regions: pq16 %u, fold %u, blocked %u); %u quotes (%u on a team, %u lean steps); %u row-block low "
                "products; %u loaded products (%u other plans); worker stack %zu bytes; %.2f s\n",
                unsigned(cpus.size()), checked, routes[2], routes[4], routes[5], routes[0] + routes[1] + routes[3], on_team[2],
                on_team[4], on_team[5], quotes, wider, leaner, rows_checked, loaded_checked, loaded_differs, stack_used, gate::seconds() - t0);
    return gate::finish("mul_team_gate");
}
