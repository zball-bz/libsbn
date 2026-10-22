// SPDX-License-Identifier: LGPL-3.0-or-later
#include "plan/fold.hpp"
#include "common/check.hpp"
#include "core/u52.hpp"
#include "plan/mul.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cstring>
#include <immintrin.h>

namespace sbn4::plan {

using core::limb;

void fold_bnm1(limb *r, const limb *R, size_t c, const limb *lo, size_t k) noexcept {
    // All ones is the other representative of zero (almost always the first limb ends the scan).
    size_t j = 0;
    while (j < c && R[j] == ~limb(0)) ++j;
    if (j == c) {
        std::memset(r, 0, c * sizeof(limb));
        R = r;
    }
    // P = R - Q + Q 2^(64c) with Q = (R - lo) mod 2^(64k) (P = R + Q (2^(64c) - 1), Q < 2^(64k)).
    // The low k limbs of R - Q are lo itself, less a borrow b = [R_low < lo] into limb k: one
    // pass writes Q above and lo below (lo may already sit in the place of Q, owner 2026-10-20).
    limb *q = r + c;
    unsigned char b = 0;
    for (size_t i = 0; i < k; ++i) {
        const limb l = lo[i];
        unsigned long long d;
        b = _subborrow_u64(b, R[i], l, &d);
        q[i] = d;
        r[i] = l;
    }
    if (r != R) std::memcpy(r + k, R + k, (c - k) * sizeof(limb));
    if (core::sub_1(r + k, c - k, b)) core::sub_1(q, k, 1);   // R < Q: the low part wrapped by 2^(64c), one fewer above
}

namespace {

// One segment's pass over the borrow chain of fold_bnm1 (in place: lo sits where Q goes): Q = R - lo with borrow-in
// 0, lo moved below. Returns the borrow out; *zero tells whether R - lo was all zero there (then a borrow-in passes).
unsigned char fold_segment(limb *r, limb *q, size_t i0, size_t i1, bool *zero) noexcept {
    unsigned char b = 0;
    limb any = 0;
    for (size_t i = i0; i < i1; ++i) {
        const limb l = q[i];
        unsigned long long d;
        b = _subborrow_u64(b, r[i], l, &d);
        q[i] = d;
        r[i] = l;
        any |= d;
    }
    *zero = any == 0 && b == 0;
    return b;
}

struct fold_job {
    team_view v;
    limb *r, *q;
    size_t k;
    unsigned char out[team_max_width];   // per rank: its segment's borrow out with borrow-in 0
    bool zero[team_max_width];           // per rank: R - lo was all zero there
    unsigned char last;                  // the borrow out of limb k - 1 (rank width - 1)
};

void fold_ranks(void *p, unsigned rank, unsigned width) {
    auto &j = *static_cast<fold_job *>(p);
    const size_t i0 = j.k * rank / width, i1 = j.k * (rank + 1) / width;
    j.out[rank] = fold_segment(j.r, j.q, i0, i1, &j.zero[rank]);
    team_barrier(j.v, rank);
    unsigned char b = 0;   // this segment's borrow in: the segments before it, in order
    for (unsigned s = 0; s < rank; ++s) b = j.out[s] | (j.zero[s] & b);
    if (b) core::sub_1(j.q + i0, i1 - i0, 1);
    if (rank == width - 1) j.last = j.out[rank] | (j.zero[rank] & b);
}

}  // namespace

void fold_bnm1_team(limb *r, size_t c, size_t k, team_view v) noexcept {
    if (!v.t || v.width <= 1) return fold_bnm1(r, r, c, r + c, k);
    size_t j = 0;
    while (j < c && r[j] == ~limb(0)) ++j;
    if (j == c) std::memset(r, 0, c * sizeof(limb));   // the other representative of zero
    fold_job job{v, r, r + c, k, {}, {}, 0};
    team_run(v, fold_ranks, &job);
    if (core::sub_1(r + k, c - k, job.last)) core::sub_1(r + c, k, 1);
}

void fold_bnp1(limb *r, const limb *R, limb top, size_t c, const limb *lo, size_t k) noexcept {
    // P = R + top 2^(64c) + Q (2^(64c) + 1) with Q = (lo - R) mod 2^(64k).
    limb *q = r + c;
    core::sub_n(q, lo, R, k);
    limb carry = core::add_n(r, R, q, k);
    if (r != R) std::memcpy(r + k, R + k, (c - k) * sizeof(limb));
    carry = core::add_1(r + k, c - k, carry);
    core::add_1(q, k, carry + top);
}

namespace {

// The ranks a fold's parts may take: the rule's width for its total.
unsigned fold_width(size_t an, size_t bn, const mul_rule &rule) noexcept { return team_width_for(uint64_t(an) + bn, rule.threads); }
// The assembly on the team from k = 4096 (k 28248: 7.8 us serial at width 8, claude/plan/results.txt).
constexpr size_t fold_team_low = 4096;

// The ring's scratch: its own, or the team's unless lean.
size_t ring_scratch(core::pq16_shape shape, unsigned width, bool lean) noexcept {
    const size_t sb = core::pq16_cyclic_scratch_bytes(shape);
    if (width < 2 || lean) return sb;
    const size_t want = core::pq16_cyclic_team_scratch_bytes(shape, width);
    return want > sb ? want : sb;
}

}  // namespace

void mul_folded(const exec &ex, limb *r, const limb *a, size_t an, const limb *b, size_t bn, core::pq16_shape shape,
                const mul_rule &rule) noexcept {
    const bool square = a == b && an == bn;
    const size_t c = core::pq16_ring_limbs(shape), t = an + bn, k = t > c ? t - c : 0;
    SBN4_REQUIRE(an >= bn && k < c && k < an, "fold geometry");
    const unsigned w = fold_width(an, bn, rule);
    const team_view v = team_part(ex.team, 0, w);
    frame &stack = ex.stack;
    frame_scope scope(stack);
    // first, into the high limbs the ring product leaves free; its temporaries are gone before the ring product's
    if (k) mullo(ex, r + c, a, an, b, bn, k, square, rule);
    const limb *x = a;
    size_t xn = an;
    if (an > c) {   // a mod 2^(64c) - 1 (an - c < c: the product is at most 5/4 of the ring)
        limb *wr = stack.take<limb>(c);
        limb carry = core::add_n(wr, a, a + c, an - c);
        std::memcpy(wr + (an - c), a + (an - c), (c - (an - c)) * sizeof(limb));
        carry = core::add_1(wr + (an - c), c - (an - c), carry);
        while (carry) carry = core::add_1(wr, c, carry);
        x = wr;
        xn = c;
    }
    const size_t tb = core::pq16_table_bytes(shape);
    frame tables(stack.take(tb, 128), tb);
    const auto *pt = core::pq16_prepare(tables, shape);
    limb *R = t >= c ? r : stack.take<limb>(c);
    const size_t sb = ring_scratch(shape, w, rule.lean);
    void *ws = stack.take(sb, 64);
    if (w <= 1 || !core::mul_pq16_cyclic_team(R, x, xn, square ? x : b, square ? xn : bn, *pt, ws, sb, v))
        core::mul_pq16_cyclic(R, x, xn, square ? x : b, square ? xn : bn, *pt, ws, sb);
    if (!k) {
        if (R != r) std::memcpy(r, R, t * sizeof(limb));   // the high ring limbs are zero
        return;
    }
    if (w > 1 && k >= fold_team_low) fold_bnm1_team(r, c, k, v);
    else fold_bnm1(r, r, c, r + c, k);
}

mul_need folded_need(size_t an, size_t bn, bool square, core::pq16_shape shape, const mul_rule &rule) noexcept {
    const size_t c = core::pq16_ring_limbs(shape), t = an + bn, k = t > c ? t - c : 0;
    const unsigned w = fold_width(an, bn, rule);
    const mul_need low = k ? mullo_need(an, bn, k, square, rule) : mul_need{};
    const uint64_t ring = (an > c ? take_bytes(c * sizeof(limb)) : 0) + take_bytes(core::pq16_table_bytes(shape), 128) +
                         (t >= c ? 0 : take_bytes(c * sizeof(limb))) + take_bytes(ring_scratch(shape, w, rule.lean));
    const unsigned ring_width = w > 1 && core::pq16_team_splits(shape, w) ? w : 1;
    const unsigned assembly_width = w > 1 && k >= fold_team_low ? w : 1;
    return max_need(low, {ring, ring_width > assembly_width ? ring_width : assembly_width});
}

void mullo_by(const exec &ex, limb *r, const limb *a, const limb *b, size_t k, mullo_entry e, bool square,
              const mul_rule &rule) noexcept {
    // On a team the full product goes there whole, while Mulders' cross terms of k - p limbs run on the caller: at
    // width 8 full was the fastest at every k measured (k 2966: 13.8 us against the table's Mulders 0.90 18.2 us;
    // claude/plan/results.txt), so a team takes the full product wherever that product is on the team.
    if (rule.threads > 1 && 2 * k >= team_min_total && mullo_method(e.method) == mullo_method::mulders)
        e = mullo_entry{uint8_t(mullo_method::full), 0, {0, 0}};
    frame &stack = ex.stack;
    switch (mullo_method(e.method)) {
    case mullo_method::u52:
        if (k > core::u52_max_limbs) break;
        core::mullo_u52(r, a, b, k);
        return;
    case mullo_method::mulders: {
        if (k < 2) break;
        // low(a b) = low(a0 b0) + low(a1 b0 + a0 b1, q) B^p, a0 b0 a p x p product (2p >= k limbs).
        const size_t p = std::min(k - 1, (k * e.beta + 99) / 100), q = k - p;
        frame_scope scope(stack);
        limb *t = stack.take<limb>(2 * p);
        mul_by_rule(ex, t, a, p, b, p, square, rule);
        std::memcpy(r, t, k * sizeof(limb));
        limb *u = stack.take<limb>(q);
        const mullo_entry eq = tune_mullo(*rule.tu, false, q);
        mullo_by(ex, u, a + p, b, q, eq, false, rule);
        core::add_n(r + p, r + p, u, q);
        if (square) core::add_n(r + p, r + p, u, q);   // the cross term twice
        else {
            mullo_by(ex, u, a, b + p, q, eq, false, rule);
            core::add_n(r + p, r + p, u, q);
        }
        return;
    }
    default: break;
    }
    frame_scope scope(stack);   // full: the routed product, its low half kept
    limb *t = stack.take<limb>(2 * k);
    mul_by_rule(ex, t, a, k, b, k, square, rule);
    std::memcpy(r, t, k * sizeof(limb));
}

mul_need mullo_by_need(size_t k, mullo_entry e, bool square, const mul_rule &rule) noexcept {
    if (rule.threads > 1 && 2 * k >= team_min_total && mullo_method(e.method) == mullo_method::mulders)
        e = mullo_entry{uint8_t(mullo_method::full), 0, {0, 0}};
    switch (mullo_method(e.method)) {
    case mullo_method::u52:
        if (k > core::u52_max_limbs) break;
        return {};
    case mullo_method::mulders: {
        if (k < 2) break;
        const size_t p = std::min(k - 1, (k * e.beta + 99) / 100), q = k - p;
        const uint64_t t = take_bytes(2 * p * sizeof(limb));
        const mul_need full = mul_need_of(p, p, square, rule), cross = mullo_by_need(q, tune_mullo(*rule.tu, false, q), false, rule);
        return max_need({t + full.frame, full.width}, {t + take_bytes(q * sizeof(limb)) + cross.frame, cross.width});
    }
    default: break;
    }
    const mul_need full = mul_need_of(k, k, square, rule);
    return {take_bytes(2 * k * sizeof(limb)) + full.frame, full.width};
}

void mullo(const exec &ex, limb *r, const limb *a, size_t an, const limb *b, size_t bn, size_t k, bool square,
           const mul_rule &rule) noexcept {
    if (an >= k && bn >= k) return mullo_by(ex, r, a, b, k, tune_mullo(*rule.tu, square, k), square, rule);
    // The parts' product (only their low k limbs matter; high zero limbs are kept: the plan sees lengths only).
    an = std::min(an, k);
    bn = std::min(bn, k);
    frame_scope scope(ex.stack);
    limb *t = ex.stack.take<limb>(an + bn);
    mul_by_rule(ex, t, a, an, b, bn, square && an == bn, rule);
    const size_t n = std::min(k, an + bn);
    std::memcpy(r, t, n * sizeof(limb));
    if (n < k) std::memset(r + n, 0, (k - n) * sizeof(limb));
}

mul_need mullo_need(size_t an, size_t bn, size_t k, bool square, const mul_rule &rule) noexcept {
    if (an >= k && bn >= k) return mullo_by_need(k, tune_mullo(*rule.tu, square, k), square, rule);
    an = std::min(an, k);
    bn = std::min(bn, k);
    const mul_need n = mul_need_of(an, bn, square && an == bn, rule);
    return {take_bytes((an + bn) * sizeof(limb)) + n.frame, n.width};
}

}  // namespace sbn4::plan
