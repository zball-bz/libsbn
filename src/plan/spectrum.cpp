// SPDX-License-Identifier: LGPL-3.0-or-later
// Products with one operand stored as its spectrum (plan/spectrum.hpp, docs/design/spectrum.md).
#include "common/algo.hpp"
#include "plan/spectrum.hpp"
#include "common/query_count.hpp"
#include "gen/znver5/pq16_envelope.hpp"
#include "plan/fold.hpp"
#include "plan/mulmid.hpp"
#include <cstring>

namespace sbn4::plan {

#if SBN4_CHECKED
namespace {
// a spectrum query's uses as one key word (contract 05's repeat check, checked builds)
uint64_t uses_key(const spectrum_use *u, unsigned n) noexcept {
    uint64_t h = n;
    for (unsigned i = 0; i < n; ++i) h = ::sbn4::detail::key_mix(::sbn4::detail::key_mix(::sbn4::detail::key_mix(h, u[i].an), u[i].bn), unsigned(u[i].mode));
    return h;
}
}  // namespace
#endif


namespace {

using core::limb;

// One application's scratch on `width` ranks (the team's covers the caller's).
size_t scratch_of(core::pq16_shape s, size_t an, size_t bn, bool ring, unsigned width) noexcept {
    return width > 1 ? core::pq16_apply_team_scratch_bytes(s, an, bn, ring, width) : core::pq16_apply_scratch_bytes(s, an, bn, ring);
}

// The bytes one application of the use takes (its own takes, alignment included; deficit as spectrum_admits; a middle
// use's ring result or fold assembly in a's spare where spare_room holds it).
uint64_t apply_need(core::pq16_shape s, const spectrum_use &u, uint64_t deficit, unsigned width, const mul_rule &rule,
                    size_t spare_room = 0) noexcept {
    const uint64_t c = core::pq16_ring_limbs(s);
    const uint64_t ring = take_bytes(scratch_of(s, size_t(u.an), size_t(u.bn), true, width));
    switch (u.mode) {
    case spectrum_mode::linear:   // the short product into r's top, then the ring into r[0 .. c)
        if (!deficit) return take_bytes(scratch_of(s, size_t(u.an), size_t(u.bn), false, width));
        return sbn4::algo::max(mullo_need(size_t(u.an), size_t(u.bn), size_t(deficit), false, rule).frame, ring);
    case spectrum_mode::ring:
        return ring;
    case spectrum_mode::middle:   // the ring's result, then the window; or the fold's assembly
        if (!deficit) return (spare_room >= c ? 0 : take_bytes(c * sizeof(limb))) + ring;
        return mulmid_fold_window_need(size_t(u.an), size_t(u.bn), size_t(c),
                                       mul_need{take_bytes(scratch_of(s, size_t(c), size_t(u.bn), true, width)), width, 0},
                                       rule, spare_room >= u.an + 2).frame;
    }
    return 0;
}

// spectrum_admits; listed: s is an envelope entry, so admitted (pq16_supported's search of the envelope skipped).
bool admits(core::pq16_shape s, const spectrum_use &u, uint64_t &deficit, bool listed) noexcept {
    const uint64_t c = core::pq16_ring_limbs(s), t = u.an + u.bn;
    uint64_t lo = 0, hi = 0;
    deficit = 0;
    if (!u.an || !u.bn) return false;
    switch (u.mode) {
    case spectrum_mode::linear:
        if (t <= c) return listed ? core::pq16_code_supported(s, size_t(u.an), size_t(u.bn))
                                  : core::pq16_supported(s, size_t(u.an), size_t(u.bn));
        deficit = t - c;   // the fold: the low deficit limbs by a short product (below the longer operand)
        if (deficit > c / fold_deficit_div || deficit >= sbn4::algo::max(u.an, u.bn) || u.an > c || u.bn > c) return false;
        return core::pq16_cyclic_code_supported(s, size_t(u.an), size_t(u.bn)) && core::pq16_fold_range(s, lo, hi) &&
               t >= lo && t <= hi;
    case spectrum_mode::ring:
        if (u.an > c || u.bn > c || !core::pq16_cyclic_code_supported(s, size_t(u.an), size_t(u.bn))) return false;
        if (t <= c)   // no wrap: the linear admission
            return listed ? core::pq16_code_supported(s, size_t(u.an), size_t(u.bn))
                          : core::pq16_supported(s, size_t(u.an), size_t(u.bn));
        return core::pq16_fold_range(s, lo, hi) && t >= lo && t <= hi;
    case spectrum_mode::middle:
        if (u.an < u.bn) return false;
        if (u.an + 1 <= c) return mulmid_pq16_runs(s, size_t(u.an), size_t(u.bn));
        deficit = u.an + 1 - c;
        return deficit <= c / fold_deficit_div && mulmid_pq16_fold_runs(s, size_t(u.an), size_t(u.bn));
    }
    return false;
}

// The plan on the admitted shape w if it runs every use (cost, when asked: the model's; deficit: the folds' limbs).
bool plan_on(const gen::pq16_admitted &w, uint64_t ring, const spectrum_use *uses, unsigned nuses, double *cost,
             uint64_t &deficit) noexcept {
    const core::pq16_shape s{w.nfull, w.branch, w.radix, false, core::pq16::Recipe(w.recipe), w.bits, w.balanced};
    const uint64_t c = core::pq16_ring_limbs(s);
    if (c < ring) return false;
    if (cost) *cost = 0;
    deficit = 0;
    for (unsigned j = 0; j < nuses; ++j) {
        uint64_t d = 0;
        if (!admits(s, uses[j], d, true)) return false;
        deficit += d;
        if (cost) *cost += core::pq16::native_cost_of(s, size_t(sbn4::algo::min(uses[j].an, c)), size_t(uses[j].bn));
    }
    return true;
}

// The first envelope entry of at least n points (the envelope is sorted by points, then radix, recipe, bits and
// balance; spectrum_query scanned from the first entry: 150-480 ns a call at rings of 700-1150 limbs, 2026-10-27).
unsigned envelope_from(uint64_t n) noexcept {
    unsigned lo = 0, hi = gen::pq16_envelope_count;
    while (lo < hi) {
        const unsigned mid = (lo + hi) / 2;
        if (gen::pq16_envelope_worst[mid].nfull < n) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// spectrum_query's pick: the envelope index (-1: none), its cost and deficit; width > 1: among the shapes that split
// on as many ranks only. A shape of N points holds at most N 20 / 32 limbs, so the search starts at N = ring 32 / 20.
int query_pick(uint64_t ring, const spectrum_use *uses, unsigned nuses, double &best, uint64_t &best_deficit,
               unsigned width) noexcept {
    int pick = -1;
    uint32_t direct_n = UINT32_MAX;   // the points of the first shape that runs every use without a fold
    for (unsigned i = envelope_from((ring * 8 + 4) / 5); i < gen::pq16_envelope_count; ++i) {   // past direct_n the search ends
        const auto &w = gen::pq16_envelope_worst[i];
        if (w.nfull > direct_n) break;
        if (width > 1 && !core::pq16_team_splits({w.nfull, w.branch, w.radix, false, core::pq16::Recipe(w.recipe), w.bits,
                                                   w.balanced},
                                                  width))
            continue;
        double cost = 0;
        uint64_t deficit = 0;
        if (!plan_on(w, ring, uses, nuses, &cost, deficit) || deficit) continue;   // folds: on a route's shape only
        if (direct_n == UINT32_MAX) direct_n = w.nfull;
        if (pick < 0 || cost < best) pick = int(i), best = cost, best_deficit = deficit;
    }
    return pick;
}

void fill_plan(const gen::pq16_admitted &w, uint64_t deficit, const spectrum_use *uses, unsigned nuses, spectrum_plan &p,
               const tuning &tu, unsigned width, const size_t *spare_rooms = nullptr) noexcept;

// The product of x (xn limbs) by the stored spectrum into R (ring: the ring's limbs; else xn + bn), its scratch from
// e.stack, on the plan's ranks where the shape splits there.
void apply_into(const spectrum_plan &p, const core::pq16::Tables *t, const exec &e, limb *R, const limb *x, size_t xn,
                const void *spec, size_t bn, bool ring) noexcept {
    frame_scope scope(e.stack);
    const size_t bytes = scratch_of(spectrum_shape(p), xn, bn, ring, p.width);
    void *w = e.stack.take(bytes, 64);
    if (p.width > 1 && core::pq16_apply_team(R, x, xn, spec, bn, ring, *t, w, bytes, team_part(e.team, 0, p.width))) return;
    core::pq16_apply(R, x, xn, spec, bn, ring, *t, w, bytes);
}

struct fold_ring {
    const spectrum_plan *p;
    const core::pq16::Tables *t;
    const void *spec;
    size_t bn;
};
void fold_ring_product(void *ctx, const exec &e, limb *V, const limb *x) noexcept {
    const auto &q = *static_cast<const fold_ring *>(ctx);
    apply_into(*q.p, q.t, e, V, x, size_t(q.p->ring), q.spec, q.bn, true);
}

}  // namespace

bool spectrum_admits(core::pq16_shape s, const spectrum_use &u, uint64_t &deficit) noexcept {
    return admits(s, u, deficit, false);
}

status spectrum_query(uint64_t ring, const spectrum_use *uses, unsigned nuses, spectrum_plan &p, const tuning &tu,
                      unsigned width, const size_t *spare_rooms) noexcept {
    SBN4_COUNT_QUERY_KEY(spectrum, 1, ring, uses_key(uses, nuses), &tu, width);
    status u;
    u.c = code::unsupported;
    double best = 0;
    uint64_t best_deficit = 0;
    int pick = width > 1 ? query_pick(ring, uses, nuses, best, best_deficit, width) : -1;
    if (pick < 0) pick = query_pick(ring, uses, nuses, best, best_deficit, width = 1);
    if (pick < 0) return u;
    fill_plan(gen::pq16_envelope_worst[pick], best_deficit, uses, nuses, p, tu, width, spare_rooms);
    return ok_status();
}

status spectrum_query_dot(uint64_t an, uint64_t bn, spectrum_plan &p, const tuning &tu) noexcept {
    SBN4_COUNT_QUERY_KEY(spectrum, 2, an, bn, &tu);
    status u;
    u.c = code::unsupported;
    if (!an || !bn) return u;
    const uint64_t ring = an + bn + 1;
    const spectrum_use use{an, bn, spectrum_mode::linear};
    int pick = -1;
    double best = 0;
    uint32_t direct_n = UINT32_MAX;
    for (unsigned i = envelope_from((ring * 8 + 4) / 5); i < gen::pq16_envelope_count; ++i) {
        const auto &w = gen::pq16_envelope_worst[i];
        if (w.nfull > direct_n) break;   // the first shape that runs it and its points' peers, as query_pick
        const core::pq16_shape s{w.nfull, w.branch, w.radix, false, core::pq16::Recipe(w.recipe), w.bits, w.balanced};
        double cost = 0;
        uint64_t deficit = 0;
        if (!plan_on(w, ring, &use, 1, &cost, deficit) || deficit) continue;
        if (!core::pq16_dot_admits(s, size_t(sbn4::algo::min(an, bn)))) continue;
        if (direct_n == UINT32_MAX) direct_n = w.nfull;
        if (pick < 0 || cost < best) pick = int(i), best = cost;
    }
    if (pick < 0) return u;
    fill_plan(gen::pq16_envelope_worst[pick], 0, &use, 1, p, tu, 1);
    return ok_status();
}

status spectrum_query_dot_ring(uint64_t min_ring, uint64_t an, uint64_t bn, spectrum_plan &p, const tuning &tu) noexcept {
    SBN4_COUNT_QUERY_KEY(spectrum, 3, min_ring, an, bn, &tu);
    status u;
    u.c = code::unsupported;
    if (!an || !bn || !min_ring) return u;
    int pick = -1;
    double best = 0;
    uint32_t direct_n = UINT32_MAX;
    for (unsigned i = envelope_from((min_ring * 8 + 4) / 5); i < gen::pq16_envelope_count; ++i) {
        const auto &w = gen::pq16_envelope_worst[i];
        if (w.nfull > direct_n) break;   // the first shape that runs it and its points' peers, as query_pick
        const core::pq16_shape s{w.nfull, w.branch, w.radix, false, core::pq16::Recipe(w.recipe), w.bits, w.balanced};
        const uint64_t c = core::pq16_ring_limbs(s), a = sbn4::algo::min(an, c);
        if (c < min_ring || !core::pq16_dot_ring_admits(s, size_t(a), size_t(bn))) continue;
        if (direct_n == UINT32_MAX) direct_n = w.nfull;
        const double cost = core::pq16::native_cost_of(s, size_t(a), size_t(bn));
        if (pick < 0 || cost < best) pick = int(i), best = cost;
    }
    if (pick < 0) return u;
    const auto &w = gen::pq16_envelope_worst[pick];
    const core::pq16_shape s{w.nfull, w.branch, w.radix, false, core::pq16::Recipe(w.recipe), w.bits, w.balanced};
    const spectrum_use use{sbn4::algo::min(an, core::pq16_ring_limbs(s)), bn, spectrum_mode::ring};
    fill_plan(w, 0, &use, 1, p, tu, 1);
    return ok_status();
}

uint64_t spectrum_dot_bytes(const spectrum_plan &p, bool consume) noexcept {
    return take_bytes(core::pq16_dot_scratch_bytes(spectrum_shape(p), consume));
}

void spectrum_dot(const spectrum_plan &p, const void *tables, const exec &e, limb *r, size_t rn, void *a0, const void *b0,
                  void *a1, const void *b1, size_t terms, bool consume, bool ring) noexcept {
    SBN4_REQUIRE(p.kind == uint8_t(spectrum_kind::pq16) && (ring ? rn == p.ring : rn <= p.ring),
                 "spectrum_dot: a PQ16 plan, r within its ring");
    frame_scope scope(e.stack);
    const size_t bytes = core::pq16_dot_scratch_bytes(spectrum_shape(p), consume);
    void *w = e.stack.take(bytes, 64);
    core::pq16_dot(r, rn, a0, b0, a1, b1, terms, ring, consume, *static_cast<const core::pq16::Tables *>(tables), w,
                   bytes);
}

void spectrum_dot_rows(const spectrum_plan &p, const void *tables, const exec &e, limb *const r[2][2], size_t rn,
                       void *const a[2][2], const void *const b[2][2], unsigned rows, unsigned cols, size_t terms,
                       bool ring) noexcept {
    SBN4_REQUIRE(p.kind == uint8_t(spectrum_kind::pq16) && (ring ? rn == p.ring : rn <= p.ring) && rows >= 1 && rows <= 2 &&
                     cols >= 1 && cols <= 2,
                 "spectrum_dot_rows: a PQ16 plan, r within its ring, a 2 x 2 matrix's rows");
    frame_scope scope(e.stack);
    const size_t bytes = core::pq16_dot_scratch_bytes(spectrum_shape(p), true);
    void *w = e.stack.take(bytes, 64);
    core::pq16_dot_rows(r, rn, a, b, rows, cols, terms, ring, *static_cast<const core::pq16::Tables *>(tables), w, bytes);
}

void spectrum_dot_rows_pointwise(const spectrum_plan &p, const void *tables, void *const a[2][2], const void *const b[2][2],
                                 unsigned rows, unsigned cols, unsigned part, unsigned parts) noexcept {
    SBN4_REQUIRE(p.kind == uint8_t(spectrum_kind::pq16) && part < parts, "spectrum_dot_rows_pointwise: a PQ16 plan");
    core::pq16_dot_rows_pointwise(a, b, rows, cols, *static_cast<const core::pq16::Tables *>(tables), part, parts);
}

uint64_t spectrum_dot_tail_bytes(const spectrum_plan &p) noexcept {
    return take_bytes(core::pq16_dot_scratch_bytes(spectrum_shape(p), true), 64);
}

void spectrum_dot_tail(const spectrum_plan &p, const void *tables, const exec &e, limb *r, size_t rn, void *a,
                       size_t terms, bool ring) noexcept {
    SBN4_REQUIRE(p.kind == uint8_t(spectrum_kind::pq16) && (ring ? rn == p.ring : rn <= p.ring),
                 "spectrum_dot_tail: a PQ16 plan, r within its ring");
    frame_scope scope(e.stack);
    const size_t bytes = core::pq16_dot_scratch_bytes(spectrum_shape(p), true);
    void *w = e.stack.take(bytes, 64);
    core::pq16_dot_tail(r, rn, a, terms, ring, *static_cast<const core::pq16::Tables *>(tables), w, bytes);
}

status spectrum_query_on(core::pq16_shape s, const spectrum_use *uses, unsigned nuses, spectrum_plan &p,
                         const tuning &tu, unsigned width, const size_t *spare_rooms) noexcept {
    SBN4_COUNT_QUERY_KEY(spectrum, 4, s.nfull, s.branch, s.radix, unsigned(s.recipe), s.bits, s.balanced, uses_key(uses, nuses), &tu, width);
    status u;
    u.c = code::unsupported;
    if (s.centered) return u;
    for (unsigned i = envelope_from(s.nfull); i < gen::pq16_envelope_count && gen::pq16_envelope_worst[i].nfull == s.nfull; ++i) {
        const auto &w = gen::pq16_envelope_worst[i];
        if (w.branch != s.branch || w.radix != s.radix || core::pq16::Recipe(w.recipe) != s.recipe || w.bits != s.bits ||
            w.balanced != s.balanced)
            continue;
        uint64_t deficit = 0;
        if (!plan_on(w, 0, uses, nuses, nullptr, deficit)) return u;
        fill_plan(w, deficit, uses, nuses, p, tu, width > 1 && core::pq16_team_splits(s, width) ? width : 1, spare_rooms);
        return ok_status();
    }
    return u;
}

namespace {

// The fold deficit of an already-admitted use on a ring of c limbs (matches admits without re-checking tables).
uint64_t use_deficit(const spectrum_use &u, uint64_t c) noexcept {
    if (!u.an || !u.bn) return 0;
    if (u.mode == spectrum_mode::linear) return u.an + u.bn > c ? u.an + u.bn - c : 0;
    if (u.mode == spectrum_mode::middle) return u.an >= u.bn && u.an + 1 > c ? u.an + 1 - c : 0;
    return 0;
}

void fill_plan(const gen::pq16_admitted &w, uint64_t deficit, const spectrum_use *uses, unsigned nuses, spectrum_plan &p,
               const tuning &tu, unsigned width, const size_t *spare_rooms) noexcept {
    spectrum_plan q{};
    q.width = uint8_t(width);
    q.nfull = w.nfull, q.branch = w.branch, q.radix = uint8_t(w.radix), q.recipe = w.recipe, q.bits = w.bits;
    q.balanced = w.balanced;
    q.kind = uint8_t(spectrum_kind::pq16);
    q.folds = deficit > 0;
    const core::pq16_shape s = spectrum_shape(q);
    q.ring = core::pq16_ring_limbs(s);
    q.spectrum_bytes = core::pq16_spectrum_bytes(s);
    q.table_bytes = take_bytes(core::pq16_table_bytes(s), 128);
    const mul_rule rule{&tu, width, false};
    for (unsigned j = 0; j < nuses; ++j) {
        const uint64_t d = deficit ? use_deficit(uses[j], q.ring) : 0;
        q.apply_bytes = sbn4::algo::max(q.apply_bytes, apply_need(s, uses[j], d, width, rule, spare_rooms ? spare_rooms[j] : 0));
    }
    if (width > 1) q.forward_bytes = take_bytes(core::pq16_forward_team_scratch_bytes(s, width));
    p = q;
}

}  // namespace

bool spectrum_from_ntt48_middle(const ntt48_plan &n, spectrum_plan &p) noexcept {
    if (!n.middle || n.an < n.bn || !n.bn) return false;
    const uint64_t sb = ntt48_spectrum_bytes(n);
    if (!sb) return false;
    spectrum_plan q{};
    q.kind = uint8_t(spectrum_kind::ntt48);
    q.width = uint8_t(n.width > 1 ? n.width : 1);
    q.spectrum_bytes = sb;
    q.table_bytes = take_bytes(n.table_bytes);
    q.apply_bytes = q.forward_bytes = n.work_bytes + (n.work_alignment > 64 ? n.work_alignment : 64) - 1;
    q.ntt = n;
    p = q;
    return true;
}

bool spectrum_from_ntt48_linear(const ntt48_plan &n, spectrum_plan &p) noexcept {
    if (n.middle || n.square || n.ring || n.lean || !n.an || !n.bn) return false;
    const uint64_t sb = ntt48_spectrum_bytes(n);
    if (!sb) return false;
    spectrum_plan q{};
    q.kind = uint8_t(spectrum_kind::ntt48);
    q.width = uint8_t(n.width > 1 ? n.width : 1);
    q.spectrum_bytes = sb;
    q.table_bytes = take_bytes(n.table_bytes);
    q.apply_bytes = q.forward_bytes = n.work_bytes + (n.work_alignment > 64 ? n.work_alignment : 64) - 1;
    q.ntt = n;
    p = q;
    return true;
}

status spectrum_query_ntt48_middle(uint64_t an, uint64_t bn, unsigned np, unsigned width, bool bailey,
                                   spectrum_plan &p) noexcept {
    status u;
    u.c = code::unsupported;
    ntt48_plan n{};
    if (an < bn || !bn || !ntt48_query_middle(size_t(an), size_t(bn), np, n, width ? width : 1, bailey).ok()) return u;
    return spectrum_from_ntt48_middle(n, p) ? ok_status() : u;
}

uint64_t spectrum_use_bytes(const spectrum_plan &p, const spectrum_use &u, size_t spare_room, const tuning &tu) noexcept {
    if (p.kind == uint8_t(spectrum_kind::ntt48)) return p.apply_bytes;
    const core::pq16_shape s = spectrum_shape(p);
    const uint64_t deficit = p.folds ? use_deficit(u, p.ring) : 0;
    const unsigned w = p.width ? p.width : 1u;
    return apply_need(s, u, deficit, w, mul_rule{&tu, w, false}, spare_room);
}

mul_info spectrum_describe(const spectrum_plan &p) noexcept {
    mul_info d{};
    if (p.kind == uint8_t(spectrum_kind::ntt48)) {
        d.algorithm = p.ntt.flat ? mul_algorithm::ntt48_flat : mul_algorithm::ntt48_bailey;
        d.width = p.width ? p.width : 1;
        d.np = p.ntt.np;
        d.bits = p.ntt.trunk_bits;
        d.columns = p.ntt.flat ? 1 : uint32_t(1) << p.ntt.column_log;
        d.transform = 8 * d.columns << p.ntt.row_log;
        return d;
    }
    d.algorithm = mul_algorithm::pq16_fold;
    d.width = p.width ? p.width : 1;
    d.radix = p.radix;
    d.codec = uint8_t(p.recipe + (p.balanced ? 8 : 0));
    d.bits = p.bits;
    d.transform = p.nfull;
    d.ring = p.ring;
    return d;
}

const void *spectrum_tables(const spectrum_plan &p, frame &f, team_view team) noexcept {
    if (p.kind == uint8_t(spectrum_kind::ntt48)) {
        frame t(f.take(size_t(p.ntt.table_bytes), 64), size_t(p.ntt.table_bytes));
        const void *h = ntt48_prepare(p.ntt, t, p.width > 1 ? team_part(team, 0, p.width) : team_view{});
        return h;
    }
    return core::pq16_prepare(f, spectrum_shape(p));
}

namespace {
// NTT48's work: one take at the plan's alignment.
void *ntt48_work(const spectrum_plan &p, frame &f) noexcept {
    return f.take(size_t(p.ntt.work_bytes), p.ntt.work_alignment > 64 ? size_t(p.ntt.work_alignment) : 64);
}
}  // namespace

void spectrum_forward(const spectrum_plan &p, const void *tables, const exec &e, void *spec, const limb *b,
                      size_t bn) noexcept {
    if (p.kind == uint8_t(spectrum_kind::ntt48)) {
        SBN4_REQUIRE(bn == p.ntt.bn, "ntt48 stored spectrum: the plan's short side");
        frame_scope scope(e.stack);
        ntt48_forward(p.ntt, tables, spec, b, ntt48_work(p, e.stack), p.width > 1 ? team_part(e.team, 0, p.width) : team_view{});
        return;
    }
    const auto *t = static_cast<const core::pq16::Tables *>(tables);
    if (p.width > 1) {
        const team_view v = team_part(e.team, 0, p.width);
        team_wake(v);
        frame_scope scope(e.stack);
        const size_t bytes = size_t(p.forward_bytes) - 63;   // its take_bytes
        void *w = e.stack.take(bytes, 64);
        if (core::pq16_forward_team(spec, b, bn, *t, w, bytes, v)) return;
    }
    core::pq16_forward(spec, b, bn, *t);
}

void spectrum_apply(const spectrum_plan &p, const void *tables, const exec &e, limb *r, const limb *a, size_t an,
                    const void *spec, const limb *b, size_t bn, spectrum_mode mode, const tuning &tu, limb *spare,
                    size_t spare_room, size_t actual_an) noexcept {
    const size_t eff_an = actual_an ? actual_an : an;
    SBN4_REQUIRE(eff_an >= 1 && eff_an <= an, "spectrum_apply: actual_an within an");
    if (p.kind == uint8_t(spectrum_kind::ntt48)) {
        if (p.ntt.middle) {
            SBN4_REQUIRE(mode == spectrum_mode::middle && an == p.ntt.an && bn == p.ntt.bn,
                         "ntt48 stored spectrum: its middle product");
        } else {
            SBN4_REQUIRE(mode == spectrum_mode::linear && an <= p.ntt.an && bn == p.ntt.bn &&
                             (!p.ntt.flat || (uintptr_t(r) & 63) == 0),
                         "ntt48 stored spectrum: its linear product");
        }
        frame_scope scope(e.stack);
        ntt48_apply(p.ntt, tables, r, a, spec, ntt48_work(p, e.stack),
                    p.width > 1 ? team_part(e.team, 0, p.width) : team_view{}, eff_an);
        return;
    }
    const auto *t = static_cast<const core::pq16::Tables *>(tables);
    const size_t c = size_t(p.ring);
    const mul_rule rule{&tu, p.width ? p.width : 1u, false};
    frame_scope scope(e.stack);
    switch (mode) {
    case spectrum_mode::linear: {
        SBN4_REQUIRE(eff_an == an, "pq16 spectrum_apply linear: full operand");
        if (an + bn <= c) return apply_into(p, t, e, r, a, an, spec, bn, false);
        const size_t k = an + bn - c;   // P mod B^k into r's top, R into r[0 .. c), then P (plan/fold.hpp)
        mullo(e, r + c, a, an, b, bn, k, false, rule);
        apply_into(p, t, e, r, a, an, spec, bn, true);
        fold_bnm1(r, r, c, r + c, k);
        return;
    }
    case spectrum_mode::ring:
        SBN4_REQUIRE(eff_an == an, "pq16 spectrum_apply ring: full operand");
        apply_into(p, t, e, r, a, an, spec, bn, true);
        return;
    case spectrum_mode::middle: {
        if (an + 1 <= c) {   // the window of the ring's result (its wrap below the window: c in {0, 1})
            limb *R = spare && spare_room >= c ? spare : e.stack.take<limb>(c);   // a's spare: read before written
            apply_into(p, t, e, R, a, eff_an, spec, bn, true);
            std::memcpy(r, R + (bn - 1), (an - bn + 1) * sizeof(limb));
            return;
        }
        SBN4_REQUIRE(eff_an == an, "pq16 spectrum_apply middle fold: full operand");
        fold_ring q{&p, t, spec, bn};
        mulmid_fold_window(e, r, a, an, b, bn, c, fold_ring_product, &q, rule, spare && spare_room >= an + 2 ? spare : nullptr);
        return;
    }
    }
}

}  // namespace sbn4::plan
