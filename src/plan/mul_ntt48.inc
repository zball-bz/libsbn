// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of plan/mul.cpp's translation unit (the integer product above the S tier: its routes, quotes and runs;
// plan/mul.hpp), included there at its place inside the file's anonymous namespace (not a header of its own). The L
// tier (NTT48; Bailey plans on a team): its quote with this entry's takes, its run, the fold-back plans, the plan
// inside a composite. Before it: plan/mul_route.inc; after it: the route types in plan/mul.cpp, then
// plan/mul_blocked.inc.

// ---- The L tier (NTT48; Bailey plans on a team): its quote with this entry's takes ----

// The frame bytes ntt48_run takes for a plan: tables and work (the L tier writes any r: no output copy since
// 2026-10-31, before it held 16 bytes per limb in every quote for outputs that are not 64-byte aligned).
// A fold-back plan (p.ring): the mullo of the excess runs first and rewinds, then the ring; the larger of the two.
uint64_t ntt48_frame(const ntt48_plan &p) noexcept {
    const uint64_t ring = ntt48_frame_takes(p);
    if (!p.ring) return ring;
    const size_t k = p.an + p.bn - ntt48_ring_limbs(p);
    return std::max(ring, mullo_need(p.an, p.bn, k, p.square, mul_rule{&default_tuning(), 1, false}).frame);
}

// Fold-back (2026-10-23): the prime count of the measured fold table at this total, 0 for none.
unsigned ntt48_fold_np(uint64_t total) noexcept {
    if (!gen::ntt48_fold_runs || total < gen::ntt48_fold_rule[0].first_total || total > gen::ntt48_rule_last_total) return 0;
    unsigned lo = 0, hi = gen::ntt48_fold_runs - 1;
    while (lo < hi) {
        const unsigned mid = (lo + hi + 1) / 2;
        if (gen::ntt48_fold_rule[mid].first_total <= total) lo = mid;
        else hi = mid - 1;
    }
    return gen::ntt48_fold_rule[lo].np;
}

// The L tier's query within a frame budget (0: none) and a team width: its own ladder prices each candidate as
// ntt48_run's frame (ntt48_frame: the tables and the work at the candidate's alignment), so a budget
// equal to a plan's quote gets that plan (before 2026-10-24 the ladder had the budget less the worst work padding,
// 2 MiB, and refused a limit of its own quote wherever the work was 64 or 4096 aligned).
// loaded (mul_rule::loaded): the loaded rule's candidate first, where it names one and it fits.
status ntt48_quote_all(size_t an, size_t bn, bool square, uint64_t budget, ntt48_plan &p, unsigned threads,
                       bool loaded) noexcept;
// lean (mul_rule::ntt_lean): the plan's prime groups of at most lean primes where it is a linear Bailey product (not a
// square), the same primes and width (ntt48_query_lean)
status ntt48_quote(size_t an, size_t bn, bool square, uint64_t budget, ntt48_plan &p, unsigned threads = 1,
                   bool loaded = false, unsigned lean = 0) noexcept {
    const status s = ntt48_quote_all(an, bn, square, budget, p, threads, loaded);
    if (!s.ok() || !lean || square || p.flat || p.ring || p.middle || p.np < 2) return s;
    ntt48_plan q;
    if (ntt48_query_lean(an, bn, p.np, lean < p.np ? lean : p.np - 1u, q, p.width > 1 ? p.width : 1).ok()) p = q;
    return s;
}
status ntt48_quote_all(size_t an, size_t bn, bool square, uint64_t budget, ntt48_plan &p, unsigned threads,
                       bool loaded) noexcept {
    if (loaded) {
        unsigned np = 0, width = 1;
        bool flat = false;
        if (ntt48_loaded_candidate(uint64_t(an) + (square ? an : bn), threads, np, flat, width) &&
            ntt48_query_candidate(an, bn, square, np, flat, p, width > threads ? threads : width).ok() &&
            (!budget || ntt48_frame(p) <= budget))
            return ok_status();
    }
    // The fold table first (measured on one thread; its ring is Flat): its ring when one fits the operands and the
    // budget, else the linear plans; none fits: insufficient with the smaller need of the ring and the linear ladder
    // (2026-10-26: the ladder's alone was reported, above the ring's own quote, so its quote less one byte asked for
    // more than the quote).
    uint64_t ring_need = 0;
    if (const unsigned np = threads > 1 ? 0 : ntt48_fold_np(an + (square ? an : bn)))
        if (ntt48_query_fold(an, bn, square, np, p).ok()) {
            if (!budget || ntt48_frame(p) <= budget) return ok_status();
            ring_need = ntt48_frame(p);
        }
    ntt48_limits limits;
    limits.threads = threads;
    limits.memory_bytes = budget;
    limits.frame_takes = true;
    status s = ntt48_query(an, bn, square, limits, p);
    if (s.c == code::insufficient && ring_need && ring_need < s.needed) s.needed = ring_need;
    return s;
}

// A fold-back plan: the mullo of the excess k into r[c ..), the ring product into r[0 .. c), fold_bnm1 in place.
void ntt48_fold_run(const exec &e, const ntt48_plan &p, limb *r, const limb *a, const limb *b) noexcept {
    const size_t c = ntt48_ring_limbs(p), k = p.an + p.bn - c;
    mullo(e, r + c, a, p.an, p.square ? a : b, p.bn, k, p.square, mul_rule{&default_tuning(), 1, false});
    {
        frame_scope scope(e.stack);
        frame tables(e.stack.take(p.table_bytes, 64), p.table_bytes);
        const void *h = ntt48_prepare(p, tables);
        SBN4_FRAME_RETIRED(tables);
        void *work = e.stack.take(p.work_bytes, p.work_alignment < 64 ? 64 : p.work_alignment);
        ntt48_execute(p, h, r, a, p.square ? nullptr : b, work);
    }
    fold_bnm1(r, r, c, r + c, k);
}

void ntt48_run(const exec &e, const ntt48_plan &p, limb *r, const limb *a, const limb *b) noexcept {
    if (p.ring) {
        ntt48_fold_run(e, p, r, a, b);
        return;
    }
    if (p.width > 1) team_wake(team_part(e.team, 0, p.width));   // parked workers come up while the frame is taken
    frame_scope scope(e.stack);
    frame tables(e.stack.take(p.table_bytes, 64), p.table_bytes);
    const void *h = ntt48_prepare(p, tables, e.team);
    SBN4_FRAME_RETIRED(tables);
    void *work = e.stack.take(p.work_bytes, p.work_alignment < 64 ? 64 : p.work_alignment);
    ntt48_execute(p, h, r, a, p.square ? nullptr : b, work, e.team);
}

// An NTT48 product inside a composite: its query without a budget (the composite's quote holds it), so the same plan
// at the query and at the execution. At execution its sizes are within the tier's limits (the composite's query
// refused the shapes whose products are not); at a composite's query (rule.beyond) a product past the tier records its
// status there and plans as nothing (false).
bool ntt48_inner(size_t an, size_t bn, bool square, const mul_rule &rule, ntt48_plan &p) noexcept {
    const status s = ntt48_quote(an, bn, square, 0, p, 1, rule.loaded, rule.ntt_lean);
    if (s.ok()) return true;
    SBN4_INVARIANT(rule.beyond, "an NTT48 product inside a composite within the tier's limits");
    if (rule.beyond->ok()) *rule.beyond = s;
    p = ntt48_plan{};
    return false;
}
// At execution: the same plan, past the tier the invariant.
ntt48_plan ntt48_inner_run(size_t an, size_t bn, bool square, const mul_rule &rule) noexcept {
    ntt48_plan p;
    mul_rule r{nullptr, 1, false, rule.loaded};
    r.ntt_lean = rule.ntt_lean;
    (void)ntt48_inner(an, bn, square, r, p);
    return p;
}
