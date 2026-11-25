// SPDX-License-Identifier: LGPL-3.0-or-later
// An estimate's verdict and residue (plan/residue.hpp; moved from plan/div.cpp, 2026-10-29).
#include "plan/residue.hpp"
#include "core/pq16/pq16.hpp"
#include "plan/fold.hpp"
#include "plan/linear.hpp"
#include "common/algo.hpp"
#include <cstring>

namespace sbn4::plan {

namespace {

using core::limb;

constexpr uint64_t limbs_bytes(uint64_t n) noexcept { return n ? take_bytes(n * sizeof(limb)) : 0; }

// x[0 .. L) = w[0 .. wn) mod (B^L - 1), either representative of zero.
void fold_ring(const exec &e, limb *x, const limb *w, size_t wn, size_t L) noexcept {
    const size_t first = sbn4::algo::min(wn, L);
    exec_copy(e, x, w, first);
    if (first < L) exec_zero(e, x + first, L - first);
    for (size_t at = L; at < wn; at += L) {
        const size_t len = sbn4::algo::min(L, wn - at);
        limb c = exec_add_on(e, x, len, w + at, len);
        if (c && len < L) c = core::add_1(x + len, L - len, c);
        while (c) c = core::add_1(x, L, c);   // B^L = 1 (mod B^L - 1)
    }
}

// A square ring's scratch (plan/fold.cpp's ring_scratch): the cyclic product's own, or the team's unless lean.
size_t square_scratch(const spectrum_plan &sp, unsigned width, bool lean) noexcept {
    const core::pq16_shape shape = spectrum_shape(sp);
    const size_t sb = core::pq16_cyclic_scratch_bytes(shape, true);   // one spectrum
    if (width < 2 || lean) return sb;
    const size_t want = core::pq16_cyclic_team_scratch_bytes(shape, width, true);
    return want > sb ? want : sb;
}

}  // namespace

void grid_limbs(const exec &e, limb *dst, size_t n, const limb *z, const fp::fxr &o, int64_t g) noexcept {
    const int64_t zn = fp::len(o.ns), z0 = o.e - zn, lo = sbn4::algo::max(g, z0), hi = sbn4::algo::min(g + int64_t(n), z0 + zn);
    if (!zn || lo >= hi) {
        exec_zero(e, dst, n);
        return;
    }
    exec_zero(e, dst, size_t(lo - g));
    exec_copy(e, dst + (lo - g), z + (lo - z0), size_t(hi - lo));
    exec_zero(e, dst + (hi - g), size_t(g + int64_t(n) - hi));
}

void grid_in_place(const exec &e, limb *z, size_t n, const fp::fxr &o, int64_t g) noexcept {
    const int64_t zn = fp::len(o.ns);
    SBN4_INVARIANT(!zn || (o.e - zn == g && zn <= int64_t(n)), "grid_in_place: the result at the grid");
    exec_zero(e, z + zn, n - size_t(zn));
}

void grid_limbs(limb *dst, size_t n, const limb *z, const fp::fxr &o, int64_t g) noexcept {
    frame none;
    grid_limbs(exec{none}, dst, n, z, o, g);
}

bool guard_settle(limb *Qe, size_t m) noexcept {
    const limb g = Qe[0];
    if (g >= guard_margin && g <= ~limb(0) - guard_margin) return true;
    if (g >> 63) (void)core::add_1(Qe + 1, m + 1, 1);
    return false;
}

void residue_low(residue_plan &p, size_t L) noexcept {
    p = residue_plan{};
    p.kind = uint8_t(residue_kind::low);
    p.ring = L;
}

bool residue_ring(residue_plan &p, size_t un, size_t vn, const tuning &tu, bool square, unsigned threads) noexcept {
    SBN4_REQUIRE(!square || un == vn, "residue_ring: a square of un = vn limbs");
    const spectrum_use use{uint64_t(un), uint64_t(vn), spectrum_mode::ring};
    // on a team: a shape that splits there
    const unsigned width = uint64_t(un) + vn < residue_team_min ? 1 : team_width_for(uint64_t(un) + vn, threads);
    spectrum_plan sp{};
    if (!spectrum_query(sbn4::algo::max<uint64_t>(vn, un), &use, 1, sp, tu, width).ok()) return false;
    p = residue_plan{};
    p.kind = uint8_t(residue_kind::ring);
    p.square = square;
    p.ring = sp.ring;
    p.sp = sp;
    return true;
}

// An NTT48 ring's cost: ntt48_flat_cost (plan/ntt48.hpp). np 2^r alone tied 4 primes at row 2^(r+1) with 8 at 2^r and
// took the 4 (1.06-1.10 of the best on one rank, up to 2.1 on 8 ranks); against each point's best ring, geomean 1.048
// -> 1.009 on one rank, 1.212 -> 1.012 on 8, 1.139 -> 1.008 on 16 (bench/runs/2026-10-30_divmt/rings1.tsv).
namespace {
uint64_t ntt48_ring_cost(const ntt48_plan &q, unsigned threads) noexcept { return ntt48_flat_cost(q, threads); }
}  // namespace

void ntt48_rings_of(ntt48_rings &out, size_t un, size_t vn, bool square, unsigned threads) noexcept {
    const size_t c0 = sbn4::algo::max(vn, un);
    for (unsigned np = 4; np <= 10; ++np)
        out.ok[np] = ntt48_query_ring(un, vn, c0, np, out.q[np], threads >= 2 ? threads : 1, square).ok();
}

bool residue_ntt48_ring(residue_plan &p, size_t un, size_t vn, bool square, unsigned threads,
                        const ntt48_rings *rings) noexcept {
    SBN4_REQUIRE(!square || un == vn, "residue_ntt48_ring: a square of un = vn limbs");
    ntt48_rings own;
    if (!rings) ntt48_rings_of(own, un, vn, square, threads), rings = &own;
    uint64_t best = UINT64_MAX;
    residue_plan out{};
    for (unsigned np = 4; np <= 10; ++np) {
        if (!rings->ok[np]) continue;
        const ntt48_plan &q = rings->q[np];
        const uint64_t cost = ntt48_ring_cost(q, threads);
        if (cost >= best) continue;
        best = cost;
        out.kind = uint8_t(residue_kind::ntt48_ring);
        out.square = square;
        out.ring = ntt48_ring_limbs(q);
        out.nt = q;
    }
    if (best == UINT64_MAX) return false;
    p = out;
    return true;
}

namespace {
// The cheapest NTT48 ring of at least `ring` limbs for un x vn on `threads` ranks, by ntt48_ring_cost (UINT64_MAX: none).
uint64_t ntt48_best_cost(size_t un, size_t vn, size_t ring, unsigned threads) noexcept {
    uint64_t best = UINT64_MAX;
    for (unsigned np = 4; np <= 10; ++np) {
        ntt48_plan q{};
        if (ntt48_query_ring(un, vn, ring, np, q, threads >= 2 ? threads : 1, false).ok())
            best = sbn4::algo::min(best, ntt48_ring_cost(q, threads));
    }
    return best;
}
}  // namespace

bool residue_split(residue_plan &p, size_t un, size_t vn, unsigned threads, bool force, const ntt48_rings *rings) noexcept {
    if (p.square && !force) return false;
    const unsigned w = threads >= 2 ? threads : 1;
    ntt48_rings own;
    if (!rings) ntt48_rings_of(own, un, vn, false, threads), rings = &own;
    uint64_t low_k[11] = {}, low_cost[11] = {};   // the low parts' costs by k (prime counts may meet the same k)
    unsigned lows = 0;
    uint64_t best = UINT64_MAX;   // forced: the cheapest split
    if (!force) {
        if (residue_kind(p.kind) != residue_kind::ntt48_ring || p.low) return false;
        best = ntt48_ring_cost(p.nt, threads);
    }
    residue_plan out{};
    for (unsigned np = 4; np <= 10; ++np) {   // each prime count's ring one row below the ring holding v
        ntt48_plan probe{}, q{};
        if (!rings->ok[np] || rings->q[np].row_log <= 4) continue;
        const ntt48_plan &full = rings->q[np];
        if (!ntt48_query_ring_at(un, un, np, full.row_log - 1u, probe, w).ok()) continue;   // its length for u
        const size_t c = ntt48_ring_limbs(probe), k = vn + 1 - c;
        if (c < un || c > vn || 2 * k > c || !ntt48_query_ring_at(un, c, np, full.row_log - 1u, q, w).ok()) continue;
        const uint64_t ring = ntt48_ring_cost(q, threads);
        if (ring >= best) continue;
        // the mullo of the low k limbs: the NTT48 ring holding k x k (0.7 of it took up to 1.24 times the full ring on 16
        // ranks, low parts of 0.4 c; bench/runs/2026-10-30_divmt/splitab1.tsv)
        uint64_t low = UINT64_MAX;
        bool known = false;
        for (unsigned i = 0; i < lows && !known; ++i)
            if (low_k[i] == k) low = low_cost[i], known = true;
        if (!known) low = ntt48_best_cost(k, k, 2 * k, threads), low_k[lows] = k, low_cost[lows++] = low;
        if (low == UINT64_MAX || ring + low >= best) continue;
        best = ring + low;
        out = residue_plan{};
        out.kind = uint8_t(residue_kind::ntt48_ring);
        out.ring = c;
        out.low = uint32_t(k);
        out.nt = q;
    }
    if (!out.low) return false;
    p = out;
    return true;
}

uint64_t residue_hold_bytes(const residue_plan &p) noexcept {
    const uint64_t vf = p.low ? limbs_bytes(p.ring) : 0;   // a split ring: v mod (B^c - 1)
    if (residue_kind(p.kind) == residue_kind::ntt48_ring)
        return take_bytes(p.nt.table_bytes) + (p.stored ? take_bytes(ntt48_spectrum_bytes(p.nt)) : 0) + vf;
    if (residue_kind(p.kind) != residue_kind::ring) return 0;
    return p.sp.table_bytes + (p.square ? 0 : take_bytes(p.sp.spectrum_bytes)) + vf;
}

uint64_t residue_prepare_bytes(const residue_plan &p) noexcept {
    if (residue_kind(p.kind) == residue_kind::ntt48_ring && p.stored)
        return p.nt.work_bytes + (p.nt.work_alignment > 64 ? p.nt.work_alignment : 64) - 1;
    return residue_kind(p.kind) == residue_kind::ring && !p.square ? p.sp.forward_bytes : 0;
}

uint64_t residue_step_bytes(const residue_plan &p, size_t un, size_t vn, const mul_rule &rule, bool square) noexcept {
    const size_t L = size_t(p.ring);
    if (p.low) {   // X + c holds Xl: the mullo (rewound), then the ring's product
        const uint64_t ring = limbs_bytes(L) + p.nt.work_bytes + (p.nt.work_alignment > 64 ? p.nt.work_alignment : 64) - 1;
        return sbn4::algo::max<uint64_t>(mullo_need(un, vn, p.low, false, rule).frame, ring);
    }
    if (residue_kind(p.kind) == residue_kind::low) return limbs_bytes(L) + mullo_need(un, vn, L, square, rule).frame;
    if (residue_kind(p.kind) == residue_kind::ntt48_ring)
        return limbs_bytes(L) + p.nt.work_bytes + (p.nt.work_alignment > 64 ? p.nt.work_alignment : 64) - 1;
    if (p.square) return limbs_bytes(L) + take_bytes(square_scratch(p.sp, team_width_for(uint64_t(un) + vn, rule.threads), rule.lean));
    return limbs_bytes(L) + p.sp.apply_bytes;
}

residue_engine residue_prepare(const residue_plan &p, const exec &e, const limb *v, size_t vn) noexcept {
    residue_engine R{residue_kind(p.kind), p.square != 0, size_t(residue_limbs(p)), nullptr, nullptr, nullptr, nullptr,
                     size_t(p.ring), size_t(p.low), nullptr};
    if (p.low) {   // v mod (B^c - 1), held: the ring's factor
        limb *vf = e.stack.take<limb>(size_t(p.ring));
        fold_ring(e, vf, v, vn, size_t(p.ring));
        R.vf = vf, v = vf, vn = size_t(p.ring);
    }
    if (R.kind == residue_kind::ntt48_ring) {
        R.nt = &p.nt;
        frame tables(e.stack.take(size_t(p.nt.table_bytes), 64), size_t(p.nt.table_bytes));
        R.tab = ntt48_prepare(p.nt, tables, e.team);
        if (p.stored) {
            SBN4_REQUIRE(!p.square && ntt48_spectrum_bytes(p.nt), "residue_prepare: stored NTT48 ring");
            R.vs = e.stack.take(ntt48_spectrum_bytes(p.nt), 64);
            frame_scope fwd(e.stack);
            void *work = e.stack.take(p.nt.work_bytes, p.nt.work_alignment < 64 ? 64 : p.nt.work_alignment);
            ntt48_forward(p.nt, R.tab, R.vs, v, work, e.team);
        }
        return R;
    }
    if (R.kind != residue_kind::ring) return R;
    R.sp = &p.sp;
    R.tab = spectrum_tables(p.sp, e.stack, e.team);
    if (R.square) return R;
    R.vs = e.stack.take(size_t(p.sp.spectrum_bytes), 64);
    spectrum_forward(p.sp, R.tab, e, R.vs, v, vn);
    return R;
}

void residue_of(const residue_engine &R, const exec &e, limb *X, const limb *W, size_t wn, const limb *u, size_t un,
                const limb *v, size_t vn, const mul_rule &rule, const tuning &tu) noexcept {
    const size_t L = R.L;
    frame_scope scope(e.stack);
    if (R.k) {   // a split ring: the low k limbs in X + c, the ring's c, joined (fold_bnm1_team: either zero of the ring)
        const size_t c = R.c, k = R.k;
        SBN4_REQUIRE(wn >= k && un <= c, "residue_of: a split ring's W holds its low limbs, u fits its ring");
        limb *Xl = X + c;
        {
            frame_scope low(e.stack);
            mullo(e, Xl, u, un, v, vn, k, false, rule);
        }
        (void)exec_rsub_on(e, Xl, W, k);
        SBN4_REQUIRE(R.kind == residue_kind::ntt48_ring, "residue_of: a split ring is an NTT48 one");
        limb *P = e.stack.take<limb>(c);
        fold_ring(e, X, W, wn, c);
        void *work = e.stack.take(R.nt->work_bytes, R.nt->work_alignment < 64 ? 64 : R.nt->work_alignment);
        if (R.vs) ntt48_apply(*R.nt, R.tab, P, u, R.vs, work, e.team, un);
        else ntt48_execute(*R.nt, R.tab, P, u, R.vf, work, e.team, un);
        if (exec_sub_on(e, X, c, P, c)) (void)core::sub_1(X, c, 1);
        if (e.team.t && rule.threads > 1 && k >= exec_copy_min)
            fold_bnm1_team(X, c, k, team_part(e.team, 0, sbn4::algo::min<unsigned>(e.team.width, exec_copy_width)));
        else
            fold_bnm1(X, X, c, Xl, k);
        return;
    }
    limb *P = e.stack.take<limb>(L);
    if (R.kind == residue_kind::low) {
        mullo(e, P, u, un, v, vn, L, u == v && un == vn, rule);
        const size_t w = sbn4::algo::min(wn, L);
        exec_copy(e, X, W, w);
        if (w < L) exec_zero(e, X + w, L - w);
        (void)exec_sub_on(e, X, L, P, L);
        return;
    }
    fold_ring(e, X, W, wn, L);
    if (R.kind == residue_kind::ntt48_ring) {
        void *work = e.stack.take(R.nt->work_bytes, R.nt->work_alignment < 64 ? 64 : R.nt->work_alignment);
        if (R.vs) ntt48_apply(*R.nt, R.tab, P, u, R.vs, work, e.team, un);
        else ntt48_execute(*R.nt, R.tab, P, u, v, work, e.team, un);
    } else if (R.square) {
        SBN4_REQUIRE(u == v && un == vn, "residue_of: a square plan's u is v");
        const unsigned w = team_width_for(uint64_t(un) + vn, rule.threads);
        const size_t sb = square_scratch(*R.sp, w, rule.lean);
        void *ws = e.stack.take(sb, 64);
        const auto &tab = *static_cast<const core::pq16::Tables *>(R.tab);
        if (w <= 1 || !core::mul_pq16_cyclic_team(P, u, un, u, un, tab, ws, sb, team_part(e.team, 0, w)))
            core::mul_pq16_cyclic(P, u, un, u, un, tab, ws, sb);
    } else {
        spectrum_apply(*R.sp, R.tab, e, P, u, un, R.vs, v, vn, spectrum_mode::ring, tu);
    }
    if (exec_sub_on(e, X, L, P, L)) (void)core::sub_1(X, L, 1);   // + B^L - 1: P < B^L - 1, so no second borrow
    size_t i = 0;
    while (i < L && X[i] == ~limb(0)) ++i;
    if (i == L) exec_zero(e, X, L);
}

}  // namespace sbn4::plan
