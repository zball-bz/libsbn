// SPDX-License-Identifier: LGPL-3.0-or-later
#include "plan/fold.hpp"
#include "common/machine.hpp"
#include "common/check.hpp"
#include "core/u52/u52.hpp"
#include "plan/mul.hpp"
#include "team/team.hpp"
#include "common/algo.hpp"
#include <cstring>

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
        uint64_t d;
        b = machine::subb(b, R[i], l, d);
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
        uint64_t d;
        b = machine::subb(b, r[i], l, d);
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

// The ring's scratch (a square's: one spectrum): its own, or the team's unless lean.
size_t ring_scratch(core::pq16_shape shape, bool square, unsigned width, bool lean) noexcept {
    const size_t sb = core::pq16_cyclic_scratch_bytes(shape, square);
    if (width < 2 || lean) return sb;
    const size_t want = core::pq16_cyclic_team_scratch_bytes(shape, width, square);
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
    const size_t sb = ring_scratch(shape, square, w, rule.lean);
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
                         (t >= c ? 0 : take_bytes(c * sizeof(limb))) + take_bytes(ring_scratch(shape, square, w, rule.lean));
    const unsigned ring_width = w > 1 && core::pq16_team_splits(shape, w) ? w : 1;
    const unsigned assembly_width = w > 1 && k >= fold_team_low ? w : 1;
    const unsigned width = ring_width > assembly_width ? ring_width : assembly_width;
    return max_need(low, {ring, width, width > 1 ? mul_worker_stack_bytes : 0});
}

namespace {

// The row-block starts of mullo_rows as fractions of k, for 2, 4 and 8 ranks: block j = a[s_j, s_{j+1}) times
// b[0, k - s_j) as a full product (its upper triangle wasted), every block the same rectangle work: with u = 1 - s,
// (u_j - u_{j+1}) u_j = c and the last block u^2 = c. Total work 1.53 / 1.28 / 1.16 times the low half's.
constexpr double rows_start2[2] = {0, 0.381966};
constexpr double rows_start4[4] = {0, 0.160520, 0.351735, 0.599350};
constexpr double rows_start8[8] = {0, 0.072200, 0.150019, 0.234962, 0.329337, 0.436992, 0.565233, 0.731299};

// s[0 .. T] for k limbs on T ranks (2, 4 or 8).
void rows_bounds(size_t k, unsigned T, size_t *s) {
    const double *f = T == 2 ? rows_start2 : T == 4 ? rows_start4 : rows_start8;
    for (unsigned j = 0; j < T; ++j) s[j] = size_t(f[j] * double(k) + 0.5);
    s[T] = k;
}

struct rows_job {
    team_view v;
    limb *r;
    const limb *a, *b;
    size_t k;
    size_t s[team_max_width + 1];
    limb *p[team_max_width];   // block j's product (L_j + k - s_j limbs)
    limb cout[team_max_width];   // per column slice: the carries out of its top
};

void rows_ranks(void *ctx, unsigned rank, unsigned width) {
    auto &j = *static_cast<rows_job *>(ctx);
    const size_t s0 = j.s[rank], L = j.s[rank + 1] - s0;
    if (L) core::mul_u52(j.p[rank], j.b, j.k - s0, j.a + s0, L);
    team_barrier(j.v, rank);
    // Column slice [c0, c1) of r: block b's low k - s_b limbs sit at columns [s_b, k).
    const size_t c0 = j.k * rank / width, c1 = j.k * (rank + 1) / width;
    limb carry = 0;
    if (c1 > c0) {
        std::memset(j.r + c0, 0, (c1 - c0) * sizeof(limb));
        for (unsigned b = 0; b < width; ++b) {
            const size_t sb = j.s[b];
            if (j.s[b + 1] == sb || sb >= c1) continue;
            const size_t lo = sbn4::algo::max(c0, sb);
            carry += core::add_n(j.r + lo, j.r + lo, j.p[b] + (lo - sb), c1 - lo);
        }
    }
    j.cout[rank] = carry;
}

}  // namespace

size_t mullo_rows_bytes(size_t k, unsigned width) noexcept {
    size_t s[team_max_width + 1], n = 0;
    rows_bounds(k, width, s);
    for (unsigned j = 0; j < width; ++j)
        if (s[j + 1] > s[j]) n += take_bytes((s[j + 1] - s[j] + k - s[j]) * sizeof(limb));
    return n;
}

size_t mullo_rows_stack_bytes(size_t k) noexcept { return core::u52_scratch_bytes(k, k) + (size_t(32) << 10); }

void mullo_rows(const exec &ex, limb *r, const limb *a, const limb *b, size_t k, team_view v) noexcept {
    SBN4_REQUIRE(v.t && (v.width == 2 || v.width == 4 || v.width == 8) && k >= 1 && k <= mullo_rows_max,
                 "mullo_rows on 2, 4 or 8 ranks within its range");
    frame_scope scope(ex.stack);
    rows_job j{v, r, a, b, k, {}, {}, {}};
    rows_bounds(k, v.width, j.s);
    for (unsigned t = 0; t < v.width; ++t)
        if (j.s[t + 1] > j.s[t]) j.p[t] = ex.stack.take<limb>(j.s[t + 1] - j.s[t] + k - j.s[t]);
    team_run(v, rows_ranks, &j);
    for (unsigned t = 0; t + 1 < v.width; ++t) {
        const size_t c = k * (t + 1) / v.width;
        if (j.cout[t] && c < k) core::add_1(r + c, k - c, j.cout[t]);
    }
}

namespace {

// The width a call's short products use their team at: its cap's split width (team_min_total does not apply: the row
// blocks split low products of a few hundred limbs); their table: that width's when the tuning has one.
unsigned low_width(const mul_rule &rule) noexcept { return team_width_for(team_min_total, rule.threads); }
const mullo_table &low_table(const mul_rule &rule, bool square) noexcept {
    return tune_mullo_table(*rule.tu, square, low_width(rule));
}
// On a team with only the serial table, the full product goes there whole while Mulders' cross terms of k - p limbs
// would run on the caller: at width 8 full was the fastest at k 2966 (13.8 us against the table's Mulders 0.90
// 18.2 us; claude/plan/results.txt), so it takes the full product wherever that product is on the team. A width's own
// table (measured: tuner) needs no such rule.
mullo_entry low_entry(mullo_entry e, size_t k, bool square, const mul_rule &rule) noexcept {
    const bool own = &low_table(rule, square) != &(square ? rule.tu->sqrlo : rule.tu->mullo);
    if (!own && rule.threads > 1 && 2 * k >= team_min_total && mullo_method(e.method) == mullo_method::mulders)
        e = mullo_entry{uint8_t(mullo_method::full), 0, {0, 0}};
    return e;
}
bool rows_runs(size_t k, const mul_rule &rule) noexcept { return low_width(rule) > 1 && k <= mullo_rows_max; }

}  // namespace

void mullo_by(const exec &ex, limb *r, const limb *a, const limb *b, size_t k, mullo_entry e, bool square,
              const mul_rule &rule) noexcept {
    e = low_entry(e, k, square, rule);
    frame &stack = ex.stack;
    switch (mullo_method(e.method)) {
    case mullo_method::rows:
        if (!rows_runs(k, rule)) break;
        mullo_rows(ex, r, a, b, k, team_part(ex.team, 0, low_width(rule)));
        return;
    case mullo_method::u52:
        if (k > core::u52_max_limbs) break;
        core::mullo_u52(r, a, b, k);
        return;
    case mullo_method::mulders: {
        if (k < 2) break;
        // low(a b) = low(a0 b0) + low(a1 b0 + a0 b1, q) B^p, a0 b0 a p x p product (2p >= k limbs).
        const size_t p = sbn4::algo::min(k - 1, (k * e.beta + 99) / 100), q = k - p;
        frame_scope scope(stack);
        limb *t = stack.take<limb>(2 * p);
        mul_by_rule(ex, t, a, p, b, p, square, rule);
        std::memcpy(r, t, k * sizeof(limb));
        limb *u = stack.take<limb>(q);
        const mullo_entry eq = query(low_table(rule, false), q);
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
    e = low_entry(e, k, square, rule);
    switch (mullo_method(e.method)) {
    case mullo_method::rows:
        if (!rows_runs(k, rule)) break;
        return {mullo_rows_bytes(k, low_width(rule)), low_width(rule), mullo_rows_stack_bytes(k)};
    case mullo_method::u52:
        if (k > core::u52_max_limbs) break;
        return {};
    case mullo_method::mulders: {
        if (k < 2) break;
        const size_t p = sbn4::algo::min(k - 1, (k * e.beta + 99) / 100), q = k - p;
        const uint64_t t = take_bytes(2 * p * sizeof(limb));
        const mul_need full = mul_need_of(p, p, square, rule), cross = mullo_by_need(q, query(low_table(rule, false), q), false, rule);
        return max_need({t + full.frame, full.width, full.stack}, {t + take_bytes(q * sizeof(limb)) + cross.frame, cross.width, cross.stack});
    }
    default: break;
    }
    const mul_need full = mul_need_of(k, k, square, rule);
    return {take_bytes(2 * k * sizeof(limb)) + full.frame, full.width, full.stack};
}

void mullo(const exec &ex, limb *r, const limb *a, size_t an, const limb *b, size_t bn, size_t k, bool square,
           const mul_rule &rule) noexcept {
    if (an >= k && bn >= k) return mullo_by(ex, r, a, b, k, query(low_table(rule, square), k), square, rule);
    // The parts' product (only their low k limbs matter; high zero limbs are kept: the plan sees lengths only).
    an = sbn4::algo::min(an, k);
    bn = sbn4::algo::min(bn, k);
    frame_scope scope(ex.stack);
    limb *t = ex.stack.take<limb>(an + bn);
    mul_by_rule(ex, t, a, an, b, bn, square && an == bn, rule);
    const size_t n = sbn4::algo::min(k, an + bn);
    std::memcpy(r, t, n * sizeof(limb));
    if (n < k) std::memset(r + n, 0, (k - n) * sizeof(limb));
}

mul_need mullo_need(size_t an, size_t bn, size_t k, bool square, const mul_rule &rule) noexcept {
    if (an >= k && bn >= k) return mullo_by_need(k, query(low_table(rule, square), k), square, rule);
    an = sbn4::algo::min(an, k);
    bn = sbn4::algo::min(bn, k);
    const mul_need n = mul_need_of(an, bn, square && an == bn, rule);
    return {take_bytes((an + bn) * sizeof(limb)) + n.frame, n.width, n.stack};
}

}  // namespace sbn4::plan
