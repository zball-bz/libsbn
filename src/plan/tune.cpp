// SPDX-License-Identifier: LGPL-3.0-or-later
#include "plan/tune.hpp"
#include "plan/fp.hpp"
#include "core/u52/u52.hpp"
#include "core/word.hpp"
#include "gen/znver5/pq16_envelope.hpp"
#include "plan/fold.hpp"
#include "plan/mul.hpp"
#include "plan/mulmid.hpp"
#include "plan/ntt48.hpp"
#include "plan/spectrum.hpp"
#include "common/algo.hpp"
#include <cmath>
#include <cstring>
#include <ctime>

namespace sbn4::plan {

namespace {

using core::limb;

constexpr uint64_t first_total = 256;
constexpr uint64_t u52_grid_hi = 2048;   // u52 never wins above (hand-over measured near 500-900)
constexpr uint64_t ntt_grid_lo = 8192, ntt_grid_hi = 131072;
constexpr uint64_t short_a_lo = 128, short_a_hi = 131072;
constexpr uint32_t short_b[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256};
constexpr size_t n_short_b = sizeof short_b / sizeof short_b[0];
constexpr uint32_t short_b_basecase_max = 64;   // above the u52 range (measured bounds 8-24)
constexpr size_t max_items = 16384, max_rounds = 15, max_intervals = 4096;
constexpr uint64_t mullo_u52_hi = 2048;                  // the u52 low kernel (quadratic) loses well before
constexpr uint64_t mulders_lo = 32, mulders_hi = 4096;   // Mulders measured 0.69..0.95 of full within
constexpr uint8_t mulders_beta[] = {60, 70, 80, 90};
constexpr uint64_t operand_limbs = ntt_grid_hi + 512;
constexpr uint64_t inf = UINT64_MAX;

double now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return 1e9 * double(t.tv_sec) + double(t.tv_nsec);
}

struct item {
    bool square;
    tune_kind kind;
    uint64_t an, bn;
    core::pq16_shape shape;
    size_t k;
    double reps[max_rounds];
    double ns;
    mullo_entry lo;   // mullo: the method at the top (an = bn = k)
    uint8_t role;     // fold: 0 just past the ring, 1 the in-place probe an eighth of a ring past it
    uint8_t width = 1;   // the team ranks it runs on (pq16: split; fold: its rule's width; mullo: C_w(k))
};

struct buffers {
    limb *a, *b, *r;
};

// The 1/16-octave grid of totals from lo: round(lo 2^(j/16)) up to hi.
template <class F> void grid(uint64_t lo, uint64_t hi, F &&f) {
    uint64_t prev = 0;
    for (unsigned j = 0;; ++j) {
        const uint64_t t = uint64_t(std::llround(double(lo) * std::exp2(j / 16.0)));
        if (t > hi) break;
        if (t != prev) f(t);
        prev = t;
    }
}

status call(frame &stack, const buffers &io, const item &it, const tuning &tu, team_view team) {
    const limb *a = io.a, *b = it.square ? io.a : io.b;
    const team_view v = team_part(team, 0, it.width);
    switch (it.kind) {
    case tune_kind::pq16: {   // at width > 1 as sbn4::mul runs it there: split, with the team's scratch
        frame_scope scope(stack);
        const size_t tb = core::pq16_table_bytes(it.shape);
        frame tables(stack.take(tb, 128), tb);
        const auto *t = core::pq16_prepare(tables, it.shape);
        size_t sb = core::pq16_scratch_bytes(it.shape, it.an, it.bn, it.square);
        if (it.width > 1) sb = sbn4::algo::max(sb, core::pq16_team_scratch_bytes(it.shape, it.an, it.bn, it.width, it.square));
        void *w = stack.take(sb, 64);
        if (it.width <= 1 || !core::mul_pq16_team(io.r, a, it.an, b, it.bn, *t, w, sb, v))
            core::mul_pq16(io.r, a, it.an, b, it.bn, *t, w, sb);
        return ok_status();
    }
    case tune_kind::u52:
        core::mul_u52(io.r, a, it.an, b, it.bn);
        return ok_status();
    case tune_kind::ntt48:
        return mul_ntt48(exec{stack}, io.r, a, it.an, b, it.bn, it.square);
    case tune_kind::small:
        if (it.an <= core::u52_max_limbs) core::mul_u52(io.r, a, it.an, b, it.bn);
        else core::mul_basecase(io.r, a, it.an, b, it.bn);
        return ok_status();
    case tune_kind::fold:
        mul_folded(exec{stack, v}, io.r, a, it.an, b, it.bn, it.shape, mul_rule{&tu, it.width, false});   // the pass's tables
        return ok_status();
    case tune_kind::mullo: {   // C(k) by one method: the low k limbs above a 2k-limb ring, then the assembly in place
        const size_t k = it.an;
        if (it.width > 1) {   // C_w(k) by one method on w ranks (rows: split there), the assembly as a fold does it
            mullo_by(exec{stack, v}, io.r + 2 * k, a, b, k, it.lo, it.square, mul_rule{&tu, it.width, false});
            if (k >= fold_team_low) fold_bnm1_team(io.r, 2 * k, k, v);
            else fold_bnm1(io.r, io.r, 2 * k, io.r + 2 * k, k);
            return ok_status();
        }
        mullo_by(exec{stack}, io.r + 2 * k, a, b, k, it.lo, tu);
        fold_bnm1(io.r, io.r, 2 * k, io.r + 2 * k, k);
        return ok_status();
    }
    default:   // the middle product's kinds are tune_mulmid's (mid_call)
        break;
    }
    return ok_status();
}

// The fold range of a shape clipped to the route (0, 0 when none).
void fold_range(core::pq16_shape s, uint64_t &lo, uint64_t &hi) {
    if (!core::pq16_fold_range(s, lo, hi)) lo = hi = 0;
    lo = sbn4::algo::max(lo, first_total);
}

// The largest total every split of which the shape runs (mul), or the largest 2n it runs as
// n x n (sqr); 0 below the first total.
uint64_t capacity(core::pq16_shape s, bool square) {
    const uint64_t upper = uint64_t(s.nfull) * s.bits / 32 + 2;
    if (square) {
        uint64_t n = upper / 2;
        while (2 * n >= first_total && !core::pq16_supported(s, n, n)) --n;
        return 2 * n >= first_total ? 2 * n : 0;
    }
    uint64_t t = upper;
    while (t >= first_total && !tune_pq16_covers(s, t)) --t;
    return t >= first_total ? t : 0;
}

tune_entry entry_of(core::pq16_shape s, tune_tier tier = tune_tier::pq16) {
    return {s.nfull, uint8_t(tier), uint8_t(s.radix), uint8_t(s.recipe), uint8_t(s.bits | (s.balanced ? 0x80 : 0))};
}

// A measured cost curve: linear between grid totals, non-decreasing; valid on [lo, hi] (NTT48:
// above its last point, proportional to the total).
struct curve {
    const item *const *pts = nullptr;
    size_t n = 0;
    double *ns = nullptr;   // running maximum of the medians
    uint64_t lo = 0, hi = 0;
    bool open_top = false;

    bool valid(uint64_t t) const { return n && t >= lo && (open_top || t <= hi); }
    double at(uint64_t t) const {
        const uint64_t last = pts[n - 1]->an + pts[n - 1]->bn;
        if (t >= last) return ns[n - 1] * double(t) / double(last);
        size_t i = 1;
        while (pts[i]->an + pts[i]->bn < t) ++i;
        const uint64_t t0 = pts[i - 1]->an + pts[i - 1]->bn, t1 = pts[i]->an + pts[i]->bn;
        return ns[i - 1] + (ns[i] - ns[i - 1]) * double(t - t0) / double(t1 - t0);
    }
};

// 4 classes per octave of the longer side (a >= 4), for the short-side measurements.
unsigned quarter(uint64_t a) {
    const unsigned e = 63 - unsigned(__builtin_clzll(a));
    return 4 * e + unsigned((a >> (e - 2)) & 3);
}
uint64_t quarter_first(unsigned q) { return uint64_t(4 + q % 4) << (q / 4 - 2); }

// A key table over intervals ending at ends[0..count) (the last inf: the open end), in `stack`.
template <class K, class T> key_table<K, T> make_table(frame &stack, unsigned offset, const uint64_t *ends, const T *data,
                                                       size_t count) {
    constexpr K top = K(~K(0));
    const unsigned last = count > 1 ? key_class(ends[count - 2]) : offset;
    key_table<K, T> t{uint16_t(offset), uint16_t(last - offset + 1), uint16_t(count), uint8_t(sizeof(K)), uint8_t(sizeof(T)),
                      nullptr, nullptr, nullptr};
    uint16_t *prefix = stack.take<uint16_t>(t.len);
    K *key = stack.take<K>(count + key_pad<K>);
    T *d = stack.take<T>(count);
    for (size_t i = 0; i < count; ++i) key[i] = ends[i] == UINT64_MAX ? top : K(ends[i]), d[i] = data[i];
    for (size_t i = count; i < count + key_pad<K>; ++i) key[i] = top;
    for (unsigned c = 0; c < t.len; ++c) {
        uint16_t j = 0;
        while (key[j] < key_class_first(offset + c)) ++j;
        prefix[c] = j;
    }
    t.prefix = prefix;
    t.key = key;
    t.data = d;
    return t;
}

struct interval {
    uint64_t last;
    tune_entry e;
    double pq_ns;    // pq16: the shape's time; pq16_fold: its ring time
    uint64_t ring;   // pq16_fold: the ring (the cost at t adds C(t - ring) and pen * k / pen_k past it)
    double pen;
    uint64_t pen_k;
};

struct built {
    tune_route r;
    interval *iv;
    size_t niv;
};

// One route from the measured items: the tolerance intervals, the index, the short-side bounds.
// The short-product table of one route from the mullo items: each method a curve over k (linear
// between its grid points, non-decreasing, valid on its measured range; full also above), the
// tolerance intervals from k = 8 (smaller k take the first interval) to kmax, then the full product;
// and ck[0 .. kmax], the fastest method's cost (made non-decreasing): the fold correction C(k).
status build_mullo(frame &stack, const tune_options &o, bool square, const item *items, size_t n_items, uint64_t kmax,
                   mullo_table &out, double *ck, unsigned width = 1) {
    struct cand {
        mullo_entry e;
        double *cost;   // [0, kmax], INFINITY where not measured
    };
    cand *cs = stack.take<cand>(8);
    size_t nc = 0;
    const item **pts = stack.take<const item *>(n_items);
    for (size_t i = 0; i < n_items; ++i) {
        const item &it = items[i];
        if (it.kind != tune_kind::mullo || it.square != square || it.width != width) continue;
        size_t c = 0;
        while (c < nc && (cs[c].e.method != it.lo.method || cs[c].e.beta != it.lo.beta)) ++c;
        if (c == nc && nc < 8) cs[nc++] = {it.lo, nullptr};
    }
    for (size_t c = 0; c < nc; ++c) {
        size_t np = 0;
        for (size_t i = 0; i < n_items; ++i)
            if (items[i].kind == tune_kind::mullo && items[i].square == square && items[i].width == width &&
                items[i].lo.method == cs[c].e.method && items[i].lo.beta == cs[c].e.beta)
                pts[np++] = &items[i];
        sbn4::algo::sort(pts, pts + np, [](const item *x, const item *y) { return x->an < y->an; });
        double *v = cs[c].cost = stack.take<double>(kmax + 1);
        double m = 0;
        for (uint64_t k = 0, j = 0; k <= kmax; ++k) {
            v[k] = INFINITY;
            if (!np || k < pts[0]->an) continue;
            while (j + 1 < np && pts[j + 1]->an <= k) ++j;
            double y = pts[j]->ns;
            if (pts[j]->an < k) {
                if (j + 1 < np) y += (pts[j + 1]->ns - y) * double(k - pts[j]->an) / double(pts[j + 1]->an - pts[j]->an);
                else if (mullo_method(cs[c].e.method) == mullo_method::full) y *= double(k) / double(pts[j]->an);
                else continue;
            }
            v[k] = m = sbn4::algo::max(m, y);
        }
    }
    // full covers every k from 1: the fastest is always finite.
    double *best = stack.take<double>(kmax + 1);
    for (uint64_t k = 0; k <= kmax; ++k) {
        best[k] = INFINITY;
        for (size_t c = 0; c < nc; ++c) best[k] = sbn4::algo::min(best[k], cs[c].cost[k]);
        if (!std::isfinite(best[k])) best[k] = k ? best[k - 1] : 0;
        ck[k] = k ? sbn4::algo::max(best[k], ck[k - 1]) : 0;
    }
    ck[0] = 0;
    const double tol = 1 + o.tolerance;
    uint64_t *ends = stack.take<uint64_t>(kmax + 2);
    mullo_entry *ent = stack.take<mullo_entry>(kmax + 2);
    size_t nv = 0;
    for (uint64_t k0 = sbn4::algo::min<uint64_t>(8, kmax); k0 <= kmax && kmax;) {
        uint64_t reach = 0;
        double at0 = INFINITY;
        mullo_entry pick{};
        for (size_t c = 0; c < nc; ++c) {
            const double *v = cs[c].cost;
            if (!(v[k0] <= tol * best[k0])) continue;
            uint64_t t = k0;
            while (t + 1 <= kmax && v[t + 1] <= tol * best[t + 1]) ++t;
            if (t > reach || (t == reach && v[k0] < at0)) reach = t, at0 = v[k0], pick = cs[c].e;
        }
        if (!reach) {   // cannot happen: the fastest qualifies
            status s;
            s.c = code::unsupported;
            return s;
        }
        if (nv && ent[nv - 1].method == pick.method && ent[nv - 1].beta == pick.beta) ends[nv - 1] = reach;
        else ends[nv] = reach, ent[nv++] = pick;
        k0 = reach + 1;
    }
    if (nv && mullo_method(ent[nv - 1].method) == mullo_method::full) ends[nv - 1] = inf;
    else ends[nv] = inf, ent[nv++] = mullo_entry{uint8_t(mullo_method::full), 0, {0, 0}};
    out = make_table<uint32_t>(stack, key_class(8), ends, ent, nv);
    return ok_status();
}

// width 1: the serial route (ck = C(k)); width > 1: the route at that width (ck_w = C_w(k), serial = the serial
// route, whose short-side bounds it takes): a shape or fold that splits there at its time on the team, every other
// at its serial time (a fold's correction at C_w either way: its mullo and assembly follow the rule's width).
status build(frame &stack, const tune_options &o, bool square, item *items, size_t n_items, const double *ck,
             uint64_t kmax, built &out, unsigned width = 1, const double *ck_w = nullptr,
             const tune_route *serial = nullptr) {
    const uint64_t first = width > 1 ? team_min_total : first_total;
    // Candidates.
    const item **u52p = stack.take<const item *>(n_items), **nttp = stack.take<const item *>(n_items);
    size_t nu = 0, nn = 0, nsh = 0;
    struct shape_c {
        uint64_t cap;
        double ns;
        tune_entry e;
    };
    shape_c *sh = stack.take<shape_c>(n_items);
    struct fold_c {
        uint64_t lo, hi, ring;
        double ns;
        tune_entry e;
        double pen;           // the in-place excess past the ring at pen_k over ring time + C(pen_k), from the probe
        uint64_t pen_k;
        const double *meas;   // the C its items were measured with (theirs: serial or at the width)
        const double *cost;   // the C it runs with (at the width when width > 1)
        uint8_t from;         // the width of its items
    };
    fold_c *fc = stack.take<fold_c>(n_items);
    size_t nfc = 0;
    // At width > 1 a shape that splits there counts at its time on the team, every other at its serial time.
    auto counts = [&](const item &it) {
        return it.width == width || (width > 1 && it.width == 1 && !core::pq16_team_splits(it.shape, width));
    };
    const double *cost = width > 1 ? ck_w : ck;
    for (size_t i = 0; i < n_items; ++i) {
        const item &it = items[i];
        if (it.square != square) continue;
        if (it.kind == tune_kind::u52 && it.width == 1) u52p[nu++] = &it;
        else if (it.kind == tune_kind::ntt48 && it.width == 1) nttp[nn++] = &it;
        else if (it.kind == tune_kind::pq16 && counts(it)) sh[nsh++] = {it.an + it.bn, it.ns, entry_of(it.shape)};
        else if (it.kind == tune_kind::fold && !it.role && counts(it)) {
            fold_c f{0, 0, core::pq16_ring_limbs(it.shape), it.ns, entry_of(it.shape, tune_tier::pq16_fold), 0, 0,
                     it.width > 1 ? ck_w : ck, cost, it.width};
            fold_range(it.shape, f.lo, f.hi);
            if (f.lo <= f.hi) fc[nfc++] = f;
        }
    }
    auto fold_k = [](const fold_c &f, uint64_t t) { return t > f.ring ? t - f.ring : 0; };
    // C(k) (ck, from build_mullo) covers every k up to the largest reach.
    {
        size_t m = 0;
        for (size_t i = 0; i < nfc; ++i)
            if (!fc[i].hi || fc[i].hi - sbn4::algo::min(fc[i].hi, fc[i].ring) <= kmax) fc[m++] = fc[i];
        nfc = ck && cost ? m : 0;
    }
    // The ring time: the folded product measured just past the ring, less C there.
    for (size_t i = 0; i < nfc; ++i) {
        const uint64_t t = square ? 2 * ((sbn4::algo::clamp(fc[i].ring + 2, fc[i].lo, fc[i].hi)) / 2) : sbn4::algo::clamp(fc[i].ring + 2, fc[i].lo, fc[i].hi);
        fc[i].ns -= fc[i].meas[sbn4::algo::min(fold_k(fc[i], t), kmax)];
    }
    // The in-place excess: a folded product past the ring costs more than ring time + C(k) measured
    // apart (mullo's work right before the ring's transform, 2026-10-20: 180 ns of 2.4 us at ring
    // 456), scaled linearly from 0 at the ring through the probe's k = pen_k (never below zero).
    for (size_t i = 0; i < n_items; ++i) {
        const item &it = items[i];
        if (it.kind != tune_kind::fold || !it.role || it.square != square) continue;
        const tune_entry e = entry_of(it.shape, tune_tier::pq16_fold);
        for (size_t j = 0; j < nfc; ++j)
            if (!std::memcmp(&fc[j].e, &e, sizeof e) && fc[j].from == it.width) {
                const uint64_t k = sbn4::algo::min(fold_k(fc[j], it.an + it.bn), kmax);
                fc[j].pen = sbn4::algo::max(0.0, it.ns - fc[j].ns - fc[j].meas[k]);
                fc[j].pen_k = k;
            }
    }
    auto fold_pen = [](uint64_t k, double pen, uint64_t pen_k) -> double {
        if (!k || pen <= 0.0) return 0.0;
        return pen_k ? pen * double(k) / double(pen_k) : pen;
    };
    auto fold_cost = [&](const fold_c &f, uint64_t t) {
        const uint64_t k = fold_k(f, t);
        return f.ns + f.cost[k] + fold_pen(k, f.pen, f.pen_k);
    };
    if (!nu || !nn || !nsh) {
        status s;
        s.c = code::unsupported;
        return s;
    }
    curve cu, cn;
    for (curve *c : {&cu, &cn}) {
        const bool u = c == &cu;
        // Points of one total are averaged: u52 products take two splits of each total (its time
        // moves 5-7 % between neighbouring shapes, 2026-10-20: 267 x 267 2023 ns, 268 x 267 2174 ns).
        const item *const *src = u ? u52p : nttp;
        const size_t ns = u ? nu : nn;
        const item **pts = stack.take<const item *>(ns);
        c->ns = stack.take<double>(ns);
        c->n = 0;
        double m = 0;
        for (size_t i = 0; i < ns;) {
            size_t j = i;
            double sum = 0;
            while (j < ns && src[j]->an + src[j]->bn == src[i]->an + src[i]->bn) sum += src[j++]->ns;
            pts[c->n] = src[i];
            c->ns[c->n++] = m = sbn4::algo::max(m, sum / double(j - i));
            i = j;
        }
        c->pts = pts;
        c->lo = c->pts[0]->an + c->pts[0]->bn;
        c->hi = u ? sbn4::algo::min<uint64_t>(c->pts[c->n - 1]->an + c->pts[c->n - 1]->bn, core::u52_max_limbs + 1)
                  : c->pts[c->n - 1]->an + c->pts[c->n - 1]->bn;
        c->open_top = !u;
    }
    for (size_t i = 0; i < nfc; ++i)   // past the shape's own linear capacity
        for (size_t j = 0; j < nsh; ++j)
            if (sh[j].e.nfull == fc[i].e.nfull && sh[j].e.radix == fc[i].e.radix && sh[j].e.recipe == fc[i].e.recipe &&
                sh[j].e.bits == fc[i].e.bits)
                fc[i].lo = sbn4::algo::max(fc[i].lo, sh[j].cap + 1);
    {
        size_t m = 0;
        for (size_t i = 0; i < nfc; ++i)
            if (fc[i].lo <= fc[i].hi) fc[m++] = fc[i];
        nfc = m;
    }
    sbn4::algo::sort(sh, sh + nsh, [](const shape_c &x, const shape_c &y) { return x.cap < y.cap; });
    uint64_t t_hi = sh[nsh - 1].cap;
    for (size_t i = 0; i < nfc; ++i) t_hi = sbn4::algo::max(t_hi, fc[i].hi);
    double *sufmin = stack.take<double>(nsh + 1);
    sufmin[nsh] = INFINITY;
    for (size_t i = nsh; i-- > 0;) sufmin[i] = sbn4::algo::min(sufmin[i + 1], sh[i].ns);
    const size_t nt = size_t(t_hi - first + 1);
    double *best = stack.take<double>(nt);
    size_t first_ok = 0;
    for (uint64_t t = first; t <= t_hi; ++t) {
        while (first_ok < nsh && sh[first_ok].cap < t) ++first_ok;
        double b = sufmin[first_ok];
        if (cu.valid(t)) b = sbn4::algo::min(b, cu.at(t));
        if (cn.valid(t)) b = sbn4::algo::min(b, cn.at(t));
        best[t - first] = b;
    }
    for (size_t i = 0; i < nfc; ++i)
        for (uint64_t t = sbn4::algo::max(fc[i].lo, first); t <= fc[i].hi; ++t) best[t - first] = sbn4::algo::min(best[t - first], fold_cost(fc[i], t));
    // best is the fastest at each total, not made non-decreasing: a fold candidate starts at its
    // range's lower end and can undercut what was fastest just below; a running maximum there
    // would loosen the tolerance for everything after.
    const double tol = 1 + o.tolerance;
    interval *iv = stack.take<interval>(max_intervals);
    size_t niv = 0;
    for (uint64_t t0 = first; t0 <= t_hi && niv + 1 < max_intervals;) {
        const double b0 = best[t0 - first];
        uint64_t reach = 0;
        double at0 = INFINITY;
        interval pick{};
        for (size_t i = 0; i < nsh; ++i)
            if (sh[i].cap >= t0 && sh[i].ns <= tol * b0 && (sh[i].cap > reach || (sh[i].cap == reach && sh[i].ns < at0))) {
                reach = sh[i].cap;
                at0 = sh[i].ns;
                pick = {0, sh[i].e, sh[i].ns, 0, 0, 0};
            }
        for (size_t i = 0; i < nfc; ++i) {
            const fold_c &f = fc[i];
            if (t0 < f.lo || t0 > f.hi || fold_cost(f, t0) > tol * b0) continue;
            uint64_t t = t0;
            while (t + 1 <= f.hi && fold_cost(f, t + 1) <= tol * best[t + 1 - first]) ++t;
            if (t > reach || (t == reach && fold_cost(f, t0) < at0)) {
                reach = t;
                at0 = fold_cost(f, t0);
                pick = {0, f.e, f.ns, f.ring, f.pen, f.pen_k};
            }
        }
        for (const curve *c : {&cu, &cn}) {
            if (!c->valid(t0) || c->at(t0) > tol * b0) continue;
            uint64_t t = t0;
            while (t + 1 <= t_hi && c->valid(t + 1) && c->at(t + 1) <= tol * best[t + 1 - first]) ++t;
            const uint64_t r = c == &cn && t == t_hi ? inf : t;
            if (r > reach || (r == reach && c->at(t0) < at0)) {
                reach = r;
                at0 = c->at(t0);
                pick = {0, {0, uint8_t(c == &cu ? tune_tier::u52 : tune_tier::ntt48), 0, 0, 0}, 0, 0, 0, 0};
            }
        }
        if (reach < t0) {   // the fastest candidate always qualifies; this cannot happen
            status s;
            s.c = code::unsupported;
            return s;
        }
        pick.last = reach == inf ? inf : sbn4::algo::min(reach, t_hi);
        if (niv && iv[niv - 1].e.tier == pick.e.tier && iv[niv - 1].e.nfull == pick.e.nfull &&
            iv[niv - 1].e.radix == pick.e.radix && iv[niv - 1].e.recipe == pick.e.recipe && iv[niv - 1].e.bits == pick.e.bits)
            iv[niv - 1].last = pick.last;
        else iv[niv++] = pick;
        if (pick.last == inf) break;
        t0 = pick.last + 1;
    }
    if (iv[niv - 1].last != inf) {
        if (iv[niv - 1].e.tier == uint8_t(tune_tier::ntt48)) iv[niv - 1].last = inf;
        else iv[niv++] = {inf, {0, uint8_t(tune_tier::ntt48), 0, 0, 0}, 0, 0, 0, 0};
    }
    uint64_t *last = stack.take<uint64_t>(niv);
    tune_entry *ent = stack.take<tune_entry>(niv);
    for (size_t i = 0; i < niv; ++i) last[i] = iv[i].last, ent[i] = iv[i].e;
    out.r.first_total = uint32_t(first);
    out.r.total = make_table<uint32_t>(stack, key_class(first), last, ent, niv);
    out.iv = iv;
    out.niv = niv;
    if (width > 1) {   // the serial route's short-side bounds (the small dispatch is serial at any width)
        out.r.short_side = serial->short_side;
        return ok_status();
    }
    // Short-side bounds (mul): per quarter octave of the longer side, the longest grid b with the
    // small dispatch never slower than the table's choice at a + b; as a key table over a.
    const unsigned q_lo = quarter(short_a_lo), q_hi = square ? q_lo : quarter(short_a_hi);
    uint64_t *skey = stack.take<uint64_t>(q_hi - q_lo + 1);
    uint32_t *sval = stack.take<uint32_t>(q_hi - q_lo + 1);
    size_t ns_runs = 0;
    for (unsigned q = q_lo; q <= q_hi; ++q) {
        uint32_t keep = 0;
        if (!square) {
            const uint64_t a = quarter_first(q);
            for (size_t j = 0; j < n_short_b && short_b[j] < a; ++j) {
                const uint64_t b = short_b[j], t = a + b;
                const item *sm = nullptr;
                for (size_t i = 0; i < n_items && !sm; ++i)
                    if (items[i].kind == tune_kind::small && items[i].an == a && items[i].bn == b) sm = &items[i];
                bool wins = t < first;
                if (!wins && sm) {
                    size_t k = 0;
                    while (last[k] < t) ++k;
                    const tune_tier tier = tune_tier(ent[k].tier);
                    if (tier == tune_tier::small || (tier == tune_tier::u52 && a <= core::u52_max_limbs)) wins = true;
                    else {
                        const double table = tier == tune_tier::pq16        ? iv[k].pq_ns
                                             : tier == tune_tier::pq16_fold ? iv[k].pq_ns + ck[t > iv[k].ring ? t - iv[k].ring : 0] +
                                                                                  fold_pen(t > iv[k].ring ? t - iv[k].ring : 0, iv[k].pen, iv[k].pen_k)
                                             : tier == tune_tier::u52       ? cu.at(t)
                                                                            : cn.at(t);
                        wins = sm->ns <= table;
                    }
                }
                if (!wins) break;
                keep = uint32_t(b);
            }
        }
        const uint64_t end = q == q_hi ? inf : quarter_first(q + 1) - 1;
        if (ns_runs && sval[ns_runs - 1] == keep) skey[ns_runs - 1] = end;
        else skey[ns_runs] = end, sval[ns_runs++] = keep;
    }
    out.r.short_side = make_table<uint32_t>(stack, key_class(short_a_lo), skey, sval, ns_runs);
    return ok_status();
}

}  // namespace

size_t tune_stack_bytes() noexcept {
    return 3 * (operand_limbs * 8 + 64) + max_items * (sizeof(item) + 64) + 24 * (size_t(1) << 20);
}

status tune(frame &stack, const tune_options &o, const char *machine, void *out, size_t cap, size_t &bytes,
            tune_report report, void *ctx) noexcept {
    frame_scope scope(stack);
    const unsigned rounds = sbn4::algo::min<unsigned>(sbn4::algo::max(o.rounds, 1u), max_rounds);
    buffers io{stack.take<limb>(operand_limbs), stack.take<limb>(operand_limbs), stack.take<limb>(2 * operand_limbs)};
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (uint64_t i = 0; i < operand_limbs; ++i) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        io.a[i] = x;
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        io.b[i] = x;
    }
    item *items = stack.take<item>(max_items);
    size_t n = 0;
    auto add = [&](bool sq, tune_kind k, uint64_t an, uint64_t bn, core::pq16_shape s) {
        if (sq) an = bn = (an + bn) / 2;   // squares: n x n
        if (n < max_items) items[n++] = {sq, k, an, bn, s, 1, {}, 0, {}, 0};
    };
    auto add_lo = [&](bool sq, uint64_t k, mullo_method m, uint8_t beta) {
        if (n < max_items) items[n++] = {sq, tune_kind::mullo, k, k, {}, 1, {}, 0, {uint8_t(m), beta, {0, 0}}, 0};
    };
    // The largest fold reach: the short products needed.
    uint64_t kmax = 0;
    for (unsigned i = 0; i < gen::pq16_envelope_count && o.fold; ++i) {
        const auto &w = gen::pq16_envelope_worst[i];
        const core::pq16_shape s{w.nfull, w.branch, w.radix, false, core::pq16::Recipe(w.recipe), w.bits, w.balanced};
        uint64_t lo, hi;
        fold_range(s, lo, hi);
        if (lo <= hi && hi > core::pq16_ring_limbs(s)) kmax = sbn4::algo::max(kmax, hi - core::pq16_ring_limbs(s));
    }
    // Groups of like work, by size within each. What ran before changes the core's state for
    // longer than a call: a PQ16 product after u52 (IFMA) work runs 11 % slower for over 0.6 ms,
    // after the scalar basecase 8 %, after NTT48 2 % (2026-10-20), while bh's fresh calls repeat
    // one product. So each group is timed after the same kind of work: a settling run of its
    // first item (about 1 ms), then its items in turn, rotated by round.
    auto group = [](const item &it) {
        if (it.width > 1) return it.kind == tune_kind::mullo ? 7 : 6;   // on the team: its own groups
        switch (it.kind) {
        case tune_kind::u52: return 0;
        case tune_kind::small: return it.an <= core::u52_max_limbs ? 0 : 1;
        case tune_kind::pq16:
        case tune_kind::fold: return 2;
        case tune_kind::mullo: return 3;
        case tune_kind::ntt48: return 4;
        default: break;
        }
        return 5;
    };
    // Calibrate (one warm call, one timed call), then the rounds over every group in turn; the
    // median per call counts.
    auto measure = [&](size_t first, size_t last, const tuning &tu) -> status {
        sbn4::algo::stable_sort(items + first, items + last, [&](const item &x, const item &y) {
            const int gx = group(x), gy = group(y);
            return gx != gy ? gx < gy : x.an + x.bn < y.an + y.bn;
        });
        for (size_t i = first; i < last; ++i) {
            const status s = call(stack, io, items[i], tu, o.team);
            if (!s.ok()) return s;
            const double t0 = now_ns();
            call(stack, io, items[i], tu, o.team);
            items[i].k = sbn4::algo::max<size_t>(sbn4::algo::max(o.min_calls, 1u), size_t(o.sample_ns / sbn4::algo::max(now_ns() - t0, 1.0)));
        }
        for (unsigned r = 0; r < rounds; ++r)
            for (size_t g0 = first; g0 < last;) {
                size_t g1 = g0;
                while (g1 < last && group(items[g1]) == group(items[g0])) ++g1;
                for (const double t0 = now_ns(); now_ns() - t0 < 1e6;) call(stack, io, items[g0], tu, o.team);   // settle
                for (size_t j = 0; j < g1 - g0; ++j) {
                    item &it = items[g0 + (j + size_t(r) * 997) % (g1 - g0)];
                    call(stack, io, it, tu, o.team);   // warm: the samples see the caches a repeated call sees (bh fresh)
                    const double t0 = now_ns();
                    for (size_t c = 0; c < it.k; ++c) call(stack, io, it, tu, o.team);
                    it.reps[r] = (now_ns() - t0) / double(it.k);
                }
                g0 = g1;
            }
        for (size_t i = first; i < last; ++i) {
            double s[max_rounds];
            sbn4::algo::copy(items[i].reps, items[i].reps + rounds, s);
            sbn4::algo::sort(s, s + rounds);
            items[i].ns = s[rounds / 2];
            if (report) report(ctx, {items[i].square, items[i].kind, items[i].an, items[i].bn, items[i].shape, items[i].ns,
                                     items[i].reps, rounds, items[i].lo, items[i].role, items[i].width});
        }
        return ok_status();
    };
    // Stage 1: the short products' base methods (the full product; the u52 low kernel).
    const tuning &def = default_tuning();
    for (int sq = 0; sq < 2 && kmax; ++sq) {
        grid(1, kmax, [&](uint64_t k) { add_lo(sq, k, mullo_method::full, 0); });
        if (items[n - 1].an < kmax) add_lo(sq, kmax, mullo_method::full, 0);
        if (o.mullo_kernels) grid(1, sbn4::algo::min(kmax, mullo_u52_hi), [&](uint64_t k) { add_lo(sq, k, mullo_method::u52, 0); });
    }
    const size_t stage1 = n;
    status s = measure(0, stage1, def);
    if (!s.ok()) return s;
    // Stage 2: Mulders, its cross terms by the base methods' tables (what stage 1 gives).
    mullo_table base[2];
    double *ck[2] = {stack.take<double>(kmax + 1), stack.take<double>(kmax + 1)};
    for (int sq = 0; sq < 2 && kmax; ++sq)
        if (!(s = build_mullo(stack, o, sq, items, stage1, kmax, base[sq], ck[sq])).ok()) return s;
    tuning provisional = def;
    if (kmax) provisional.mullo = base[0], provisional.sqrlo = base[1];
    for (int sq = 0; sq < 2 && kmax && o.mullo_kernels; ++sq)
        for (uint8_t beta : mulders_beta)
            grid(mulders_lo, sbn4::algo::min(kmax, mulders_hi), [&](uint64_t k) { add_lo(sq, k, mullo_method::mulders, beta); });
    const size_t stage2 = n;
    if (!(s = measure(stage1, stage2, provisional)).ok()) return s;
    // Stage 3: the products.
    for (int sq = 0; sq < 2; ++sq) {
        for (unsigned i = 0; i < gen::pq16_envelope_count; ++i) {
            const auto &w = gen::pq16_envelope_worst[i];
            const core::pq16_shape sh{w.nfull, w.branch, w.radix, false, core::pq16::Recipe(w.recipe), w.bits, w.balanced};
            const uint64_t c = capacity(sh, sq);
            if (c) add(sq, tune_kind::pq16, c - c / 2, c / 2, sh);
        }
        for (unsigned i = 0; i < gen::pq16_envelope_count && o.fold; ++i) {
            const auto &w = gen::pq16_envelope_worst[i];
            const core::pq16_shape sh{w.nfull, w.branch, w.radix, false, core::pq16::Recipe(w.recipe), w.bits, w.balanced};
            uint64_t lo, hi;
            fold_range(sh, lo, hi);
            if (lo > hi) continue;
            // Just past the ring (k = 2): at k <= 0 each operand is at most half the ring, and
            // the odd-radix forward skips the zero stripes of such inputs (2 % faster, measured
            // 2026-10-20), a cost no folded product has.
            const uint64_t ring = core::pq16_ring_limbs(sh), t = sbn4::algo::clamp(ring + 2, lo, hi);
            add(sq, tune_kind::fold, t - t / 2, t / 2, sh);
            const uint64_t p = sbn4::algo::min(hi, ring + sbn4::algo::max<uint64_t>(ring / 8, 4));   // the in-place probe
            if (p > t + 2) {
                add(sq, tune_kind::fold, p - p / 2, p / 2, sh);
                items[n - 1].role = 1;
            }
        }
        grid(first_total, u52_grid_hi, [&](uint64_t t) {
            add(sq, tune_kind::u52, t - t / 2, t / 2, {});
            if (!sq) add(sq, tune_kind::u52, t - t / 2 + 1, t / 2 - 1, {});   // the neighbouring split, averaged
        });
        grid(ntt_grid_lo, ntt_grid_hi, [&](uint64_t t) { add(sq, tune_kind::ntt48, t - t / 2, t / 2, {}); });
    }
    for (unsigned q = quarter(short_a_lo); q <= quarter(short_a_hi); ++q) {
        const uint64_t a = quarter_first(q);
        for (size_t j = 0; j < n_short_b && short_b[j] < a; ++j)   // the basecase rows lose long before b = 64
            if (a + short_b[j] >= first_total && (a <= core::u52_max_limbs || short_b[j] <= short_b_basecase_max))
                add(false, tune_kind::small, a, short_b[j], {});
    }
    if (!(s = measure(stage2, n, def)).ok()) return s;
    // Stage 4: with a team, the candidates at each width within it (tune.hpp), on its first ranks.
    const size_t stage3 = n;
    unsigned widths[3], nw = 0;
    for (unsigned w : tune_widths)
        if (o.team.t && w <= o.team.width) widths[nw++] = w;
    for (unsigned wi = 0; wi < nw; ++wi) {
        const unsigned w = widths[wi];
        for (int sq = 0; sq < 2; ++sq) {
            for (unsigned i = 0; i < gen::pq16_envelope_count; ++i) {
                const auto &e = gen::pq16_envelope_worst[i];
                const core::pq16_shape sh{e.nfull, e.branch, e.radix, false, core::pq16::Recipe(e.recipe), e.bits, e.balanced};
                if (!core::pq16_team_splits(sh, w)) continue;
                const uint64_t c = capacity(sh, sq);
                if (c >= team_min_total) {
                    add(sq, tune_kind::pq16, c - c / 2, c / 2, sh);
                    items[n - 1].width = uint8_t(w);
                }
                uint64_t lo, hi;
                fold_range(sh, lo, hi);
                if (!o.fold || lo > hi || hi < team_min_total) continue;
                const uint64_t ring = core::pq16_ring_limbs(sh), t = sbn4::algo::clamp(ring + 2, lo, hi);
                add(sq, tune_kind::fold, t - t / 2, t / 2, sh);
                items[n - 1].width = uint8_t(w);
                const uint64_t p = sbn4::algo::min(hi, ring + sbn4::algo::max<uint64_t>(ring / 8, 4));
                if (p > t + 2) {
                    add(sq, tune_kind::fold, p - p / 2, p / 2, sh);
                    items[n - 1].role = 1;
                    items[n - 1].width = uint8_t(w);
                }
            }
            if (!kmax) continue;   // the short products at w: the full product, u52's low kernel, the row blocks
            auto add_w = [&](uint64_t k, mullo_method m, uint8_t beta) {
                add_lo(sq, k, m, beta);
                items[n - 1].width = uint8_t(w);
            };
            grid(1, kmax, [&](uint64_t k) { add_w(k, mullo_method::full, 0); });
            if (items[n - 1].an < kmax) add_w(kmax, mullo_method::full, 0);
            if (o.mullo_kernels) {
                grid(1, sbn4::algo::min(kmax, mullo_u52_hi), [&](uint64_t k) { add_w(k, mullo_method::u52, 0); });
                grid(1, sbn4::algo::min<uint64_t>(kmax, mullo_rows_max), [&](uint64_t k) { add_w(k, mullo_method::rows, 0); });
            }
        }
    }
    // The width items run first with the serial routes and tables only (the build's own width routes and tables, if
    // any, play no part); Mulders at each width then with that width's provisional short-product table (its cross
    // terms take their methods from it); and once more all of them below with the first pass's width routes and
    // tables: a fold's mullo and its in-place probe run products whose shapes those routes pick (the serial route's
    // shapes often do not split; with them C_w(k) came out up to 25 % high).
    tuning serial_only = def;
    for (int i = 0; i < 3; ++i)
        serial_only.mul_w[i] = serial_only.sqr_w[i] = {}, serial_only.mullo_w[i] = serial_only.sqrlo_w[i] = {};
    if (n > stage3 && !(s = measure(stage3, n, serial_only)).ok()) return s;
    tuning provisional_w = serial_only;
    for (unsigned wi = 0; wi < nw && kmax; ++wi)
        for (int sq = 0; sq < 2; ++sq) {
            double *scratch_ck = stack.take<double>(kmax + 1);
            mullo_table &tab = sq ? provisional_w.sqrlo_w[tune_width_index(widths[wi])] : provisional_w.mullo_w[tune_width_index(widths[wi])];
            if (!(s = build_mullo(stack, o, sq, items, n, kmax, tab, scratch_ck, widths[wi])).ok()) return s;
        }
    const size_t stage4a = n;
    for (unsigned wi = 0; wi < nw && kmax && o.mullo_kernels; ++wi)
        for (int sq = 0; sq < 2; ++sq)
            for (uint8_t beta : mulders_beta)
                grid(mulders_lo, sbn4::algo::min(kmax, mulders_hi), [&](uint64_t k) {
                    add_lo(sq, k, mullo_method::mulders, beta);
                    items[n - 1].width = uint8_t(widths[wi]);
                });
    if (n > stage4a && !(s = measure(stage4a, n, provisional_w)).ok()) return s;
    // The tables.
    mullo_table lo[2] = {def.mullo, def.sqrlo};
    for (int sq = 0; sq < 2 && kmax; ++sq)
        if (!(s = build_mullo(stack, o, sq, items, stage2, kmax, lo[sq], ck[sq])).ok()) return s;
    built m, q;
    s = build(stack, o, false, items, n, kmax ? ck[0] : nullptr, kmax, m);
    if (s.ok()) s = build(stack, o, true, items, n, kmax ? ck[1] : nullptr, kmax, q);
    if (!s.ok()) return s;
    tuning t{tuning_vocabulary(), m.r, q.r, lo[0], lo[1], {}, {}, {}, {}, def.mulmid,
             {def.mulmid_w[0], def.mulmid_w[1], def.mulmid_w[2], def.mulmid_w[3]},
             {def.fp[0], def.fp[1], def.fp[2], def.fp[3], def.fp[4], def.fp[5]}, def.unbal,
             {def.unbal_w[0], def.unbal_w[1], def.unbal_w[2], def.unbal_w[3]}, def.bcost};
    for (int pass = 0; pass < 2 && nw; ++pass) {
        if (pass) {   // the width candidates again, their products routed by the first pass's width routes and tables
            tuning first = serial_only;
            for (int i = 0; i < 3; ++i)
                first.mul_w[i] = t.mul_w[i], first.sqr_w[i] = t.sqr_w[i], first.mullo_w[i] = t.mullo_w[i],
                first.sqrlo_w[i] = t.sqrlo_w[i];
            if (!(s = measure(stage3, n, first)).ok()) return s;
        }
        for (unsigned wi = 0; wi < nw; ++wi) {   // each width's short-product table and C_w(k), then its routes
            const int wx = tune_width_index(widths[wi]);
            double *ckw[2] = {nullptr, nullptr};
            for (int sq = 0; sq < 2 && kmax; ++sq) {
                ckw[sq] = stack.take<double>(kmax + 1);
                if (!(s = build_mullo(stack, o, sq, items, n, kmax, sq ? t.sqrlo_w[wx] : t.mullo_w[wx], ckw[sq], widths[wi])).ok())
                    return s;
            }
            built mw, qw;
            s = build(stack, o, false, items, n, kmax ? ck[0] : nullptr, kmax, mw, widths[wi], ckw[0], &m.r);
            if (s.ok()) s = build(stack, o, true, items, n, kmax ? ck[1] : nullptr, kmax, qw, widths[wi], ckw[1], &q.r);
            if (!s.ok()) return s;
            t.mul_w[tune_width_index(widths[wi])] = mw.r;
            t.sqr_w[tune_width_index(widths[wi])] = qw.r;
        }
    }
    bytes = tuning_serialize(t, machine, out, cap);
    if (bytes > cap) {
        status r;
        r.c = code::insufficient;
        r.about = subject::memory_bytes;
        r.needed = bytes;
        r.limit = cap;
        return r;
    }
    return ok_status();
}

// ---- The middle product's routes (tune.hpp tune_mulmid; docs/design/mulmid.md §5) ----

namespace {

constexpr uint64_t mid_first_key = 256;
constexpr uint64_t mid_u52_key_hi = 2 * 832 + 1;          // u52's Newton shapes: bn <= 832 (1024 digits)
constexpr uint64_t mid_ntt_key_lo = 8192;
// The Bailey middle recipe from these keys (on one rank Flat wins below its largest transforms; on a team Bailey's
// split wins from about 2^18, probe 2026-10-25: W8 0.36-0.88 of the Flat team middle from n = 300000).
constexpr uint64_t mid_bailey_key_lo = uint64_t(1) << 18, mid_bailey_key_lo_serial = uint64_t(1) << 21;
constexpr size_t mid_bn_lo = 4, mid_bn_hi = 64;           // the S tier's crossover
constexpr uint64_t mid_short_work = uint64_t(1) << 23;    // short-side probes up to this band (limb products)
// The middle product's short sides: short_b with steps of at most 1.25 from 32 (2026-10-26: u52 crosses the route
// between 64 and 96 at bn 512, where fp sqrt's km_root windows run).
constexpr uint32_t mid_short_b[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256};
constexpr size_t n_mid_short_b = sizeof mid_short_b / sizeof mid_short_b[0];
constexpr size_t mid_max_items = 16384;
constexpr uint64_t mid_operand = mid_ring_key_hi + 1024;
constexpr size_t mid_max_rings = 5 * 7 * 96;   // widths 1, 2, 4, 8, 16 by 4 .. 10 primes on the 1/8-octave grid to 2^23
constexpr uint8_t mid_u52 = 1, mid_probe_bn = 2, mid_probe_len = 4;   // tune_sample::role bits of mid items
// A short-side probe's reference: the route on the probe's own shape with no S-tier bound (a mid_full item, its plan
// the route's; role also the probe's bit)
constexpr uint8_t mid_route_ref = 16;
// mid_pq16: the ring timed at 3/4 of its top key too (2026-10-25, bench/runs/2026-10-25_mulmid-v: a ring is not a
// constant, at 0.85-0.9 of its top key it took 0.89 of its top time, and the constant made the Flat middle win keys
// 24577-47075 that the ring runs 0.87-0.93 of it in bh's same-run pairs); its cost interpolated between the two
constexpr uint8_t mid_ring_low = 8;

struct mid_item {
    tune_kind kind;
    uint8_t role, width, np;
    uint32_t id;       // the order of adding (items are sorted by the measurement)
    uint64_t an, bn;
    core::pq16_shape shape;
    size_t k;
    double reps[max_rounds];
    double ns;
    uint64_t key_hi;   // mid_pq16, mid_ntt48: the largest key its time stands for (its ring's)
    uint64_t hi;       // mid_pq16: the longest total the ring runs
    mulmid_plan plan;  // mid_pq16, mid_ntt48, mid_full: queried once
};

// An NTT48 ring candidate at a grid key: its prime count and the item that measures the ring the query takes there
// (one item for every grid key whose ring is the same: measured at the largest).
struct ring_ref {
    uint8_t np, width;
    uint64_t key;
    uint32_t id;
};

constexpr uint64_t newton_an(uint64_t k) { return k - 1; }
constexpr uint64_t newton_bn(uint64_t k) { return k / 2; }

void mid_call(frame &stack, const buffers &io, const mid_item &it, const tuning &tu, team_view team) {
    if (it.kind == tune_kind::mid_small) {
        if (it.role & mid_u52) core::mulmid_u52(io.r, io.a, it.an, io.b, it.bn);
        else core::mulmid_basecase(io.r, io.a, it.an, io.b, it.bn);
        return;
    }
    mulmid_execute(it.plan, exec{stack, team_part(team, 0, it.width)}, io.r, io.a, io.b, tu);
}

// tune's protocol: calibrate, then the rounds over groups of like work, each after a settling run, the items of a
// group in rotated order, each sample after one untimed call; the median per call counts.
status mid_measure(frame &stack, const tune_options &o, const buffers &io, mid_item *items, size_t first, size_t last,
                   const tuning &tu, unsigned rounds, tune_report report, void *ctx) {
    auto group = [](const mid_item &it) {
        if (it.width > 1) return 6;
        switch (it.kind) {
        case tune_kind::mid_small: return it.role & mid_u52 ? 0 : 1;
        case tune_kind::mid_pq16:
        case tune_kind::mid_pq16f: return 2;
        case tune_kind::mid_ntt48:
        case tune_kind::mid_ntt48m:
        case tune_kind::mid_ntt48mb: return 3;
        default: return 4;
        }
    };
    sbn4::algo::stable_sort(items + first, items + last, [&](const mid_item &x, const mid_item &y) {
        const int gx = group(x), gy = group(y);
        return gx != gy ? gx < gy : x.an + x.bn < y.an + y.bn;
    });
    for (size_t i = first; i < last; ++i) {
        mid_call(stack, io, items[i], tu, o.team);
        const double t0 = now_ns();
        mid_call(stack, io, items[i], tu, o.team);
        items[i].k = sbn4::algo::max<size_t>(sbn4::algo::max(o.min_calls, 1u), size_t(o.sample_ns / sbn4::algo::max(now_ns() - t0, 1.0)));
    }
    for (unsigned r = 0; r < rounds; ++r)
        for (size_t g0 = first; g0 < last;) {
            size_t g1 = g0;
            while (g1 < last && group(items[g1]) == group(items[g0])) ++g1;
            for (const double t0 = now_ns(); now_ns() - t0 < 1e6;) mid_call(stack, io, items[g0], tu, o.team);   // settle
            for (size_t j = 0; j < g1 - g0; ++j) {
                mid_item &it = items[g0 + (j + size_t(r) * 997) % (g1 - g0)];
                mid_call(stack, io, it, tu, o.team);
                const double t0 = now_ns();
                for (size_t c = 0; c < it.k; ++c) mid_call(stack, io, it, tu, o.team);
                it.reps[r] = (now_ns() - t0) / double(it.k);
            }
            g0 = g1;
        }
    for (size_t i = first; i < last; ++i) {
        double v[max_rounds];
        sbn4::algo::copy(items[i].reps, items[i].reps + rounds, v);
        sbn4::algo::sort(v, v + rounds);
        items[i].ns = v[rounds / 2];
        if (report) {
            tune_sample x{false, items[i].kind, items[i].an, items[i].bn, items[i].shape, items[i].ns, items[i].reps, rounds,
                          {}, items[i].role, items[i].width};
            x.np = items[i].np;
            report(ctx, x);
        }
    }
    return ok_status();
}

// A candidate of a route: its entry and its cost at a key (INFINITY where it does not run). kind 0: a curve (the S
// tier, the full product; linear between its keys, proportional above the last when open); 1: a constant (a PQ16
// ring); 2: steps (the NTT48 rings of a prime count: the first ring that holds the key).
struct mid_cand {
    mulmid_entry e;
    unsigned kind;
    double ns;
    uint64_t lo, hi;
    bool open;
    const uint64_t *keys;
    const double *vals;
    size_t n;
    double at(uint64_t k) const {
        if (k < lo || (!open && k > hi)) return INFINITY;
        if (kind == 1) return ns;
        const size_t j = size_t(sbn4::algo::lower_bound(keys, keys + n, k) - keys);
        if (kind == 2) return j < n ? vals[j] : INFINITY;
        if (j == n) return vals[n - 1] * double(k) / double(keys[n - 1]);
        if (j == 0 || keys[j] == k) return vals[j];
        return vals[j - 1] + (vals[j] - vals[j - 1]) * double(k - keys[j - 1]) / double(keys[j] - keys[j - 1]);
    }
};

// The points of the items selected, by key, made non-decreasing; false when none.
template <class Sel> bool points(frame &stack, const mid_item *items, size_t n, Sel &&sel, mid_cand &c) {
    const mid_item **pts = stack.take<const mid_item *>(n);
    size_t m = 0;
    for (size_t i = 0; i < n; ++i)
        if (sel(items[i])) pts[m++] = &items[i];
    if (!m) return false;
    sbn4::algo::sort(pts, pts + m, [](const mid_item *x, const mid_item *y) { return x->an < y->an; });
    uint64_t *keys = stack.take<uint64_t>(m);
    double *vals = stack.take<double>(m);
    double run = 0;
    size_t q = 0;
    for (size_t i = 0; i < m; ++i) {
        const uint64_t key = c.kind == 2 ? pts[i]->key_hi : pts[i]->an + 1;
        run = sbn4::algo::max(run, pts[i]->ns);
        if (q && keys[q - 1] == key) vals[q - 1] = run;
        else keys[q] = key, vals[q++] = run;
    }
    c.keys = keys;
    c.vals = vals;
    c.n = q;
    c.hi = keys[q - 1];
    return true;
}

// The S tier's kernel of a shape at the basecase bound (plan/mulmid.cpp small_tier).
bool mid_small_u52(uint64_t an, uint64_t bn, unsigned basecase_bn) {
    return an > 16 && bn > basecase_bn && core::mulmid_u52_supported(an, bn);
}

// The short-side bounds (tuning.hpp mulmid_route): per quarter octave of the longer side L, the longest short side s of
// the grid with the S tier never slower than the route on that shape with no bound (its reference; none: the route
// takes the S tier there itself; keys below `first` are the S tier's), as bn (short_side, by len) and as the window
// (short_window, by bn), each its own bound.
void mid_short_tables(frame &stack, const mid_item *items, size_t n, uint64_t first, mulmid_route &out) {
    const unsigned q_lo = quarter(short_a_lo), q_hi = quarter(short_a_hi);
    for (const uint8_t probe : {mid_probe_bn, mid_probe_len}) {
        uint64_t *skey = stack.take<uint64_t>(q_hi - q_lo + 1);
        uint32_t *sval = stack.take<uint32_t>(q_hi - q_lo + 1);
        size_t ns_runs = 0;
        for (unsigned q = q_lo; q <= q_hi; ++q) {
            const uint64_t L = quarter_first(q);
            uint32_t keep = 0;
            for (size_t j = 0; j < n_mid_short_b && mid_short_b[j] < L; ++j) {
                const uint64_t sb = mid_short_b[j], k = L + sb, bn = probe == mid_probe_bn ? sb : L;
                bool wins = k < first;
                if (!wins) {
                    const mid_item *pr = nullptr, *ref = nullptr;
                    for (size_t i = 0; i < n; ++i)
                        if ((items[i].role & probe) && items[i].an + 1 == k && items[i].bn == bn)
                            (items[i].role & mid_route_ref ? ref : pr) = &items[i];
                    wins = pr && (!ref || pr->ns <= ref->ns);
                }
                if (!wins) break;
                keep = uint32_t(sb);
            }
            const uint64_t end = q == q_hi ? inf : quarter_first(q + 1) - 1;
            if (ns_runs && sval[ns_runs - 1] == keep) skey[ns_runs - 1] = end;
            else skey[ns_runs] = end, sval[ns_runs++] = keep;
        }
        (probe == mid_probe_bn ? out.short_side : out.short_window) =
            make_table<uint32_t>(stack, key_class(short_a_lo), skey, sval, ns_runs);
    }
}

// One route from the measured items: at width 1 the serial route, at width > 1 the route there (the rings that split
// and the full product at that width, every other candidate serial); the short-side bounds later (mid_short_tables).
status mid_build(frame &stack, const tune_options &o, const mid_item *items, size_t n, const ring_ref *rr, size_t nr,
                 unsigned width, unsigned basecase_bn, mulmid_route &out) {
    const uint64_t first = width > 1 ? team_min_total : mid_first_key;
    // At a width: the full product there, a PQ16 ring split on min(width, 8) ranks where it splits (as the route runs
    // it), every other candidate serial.
    const unsigned pw = width > 8 ? 8 : width;
    auto counts = [&](const mid_item &it) {
        if (it.role & (mid_probe_bn | mid_probe_len)) return false;
        if (it.kind == tune_kind::mid_full) return it.width == width;
        if ((it.kind == tune_kind::mid_pq16 || it.kind == tune_kind::mid_pq16f) && pw > 1 && core::pq16_team_splits(it.shape, pw))
            return it.width == pw;
        return it.width == 1;
    };
    mid_cand *cs = stack.take<mid_cand>(n + 16);
    size_t nc = 0;
    {   // the S tier: the kernel it picks on the Newton shapes
        mid_cand c{{0, uint8_t(mulmid_tune_tier::small), 0, 0, 0, 0, 0, 0}, 0, 0, first, 0, false, nullptr, nullptr, 0};
        if (points(stack, items, n, [&](const mid_item &it) {
                return it.kind == tune_kind::mid_small && counts(it) && it.an + 1 >= first &&
                       bool(it.role & mid_u52) == mid_small_u52(it.an, it.bn, basecase_bn);
            }, c))
            cs[nc++] = c;
    }
    {   // the full product (measured to the rings' top key)
        mid_cand c{{0, uint8_t(mulmid_tune_tier::full), 0, 0, 0, 0, 0, 0}, 0, 0, first, 0, false, nullptr, nullptr, 0};
        if (points(stack, items, n, [&](const mid_item &it) { return it.kind == tune_kind::mid_full && counts(it); }, c))
            cs[nc++] = c;
    }
    // The NTT48 rings of each prime count: a key takes the ring of the next grid key (the ring the query takes there).
    double *ns_of = stack.take<double>(n);
    for (size_t i = 0; i < n; ++i) ns_of[items[i].id] = items[i].ns;
    // The NTT48 candidates at a width on its ranks; on 16 also those measured on 8 (one CCD: the entry names width 8).
    const unsigned nttw[2] = {width, width == 16 ? 8u : 0u};
    for (const unsigned cw : nttw) {
        if (!cw) continue;
        const uint16_t ew = uint16_t(cw == width ? 0 : cw);
        for (unsigned np = 4; np <= 10; ++np) {   // the rings (whole primes per rank)
            uint64_t *keys = stack.take<uint64_t>(nr + 1);
            double *vals = stack.take<double>(nr + 1);
            size_t m = 0;
            double run = 0;
            for (size_t i = 0; i < nr; ++i)
                if (rr[i].np == np && rr[i].width == cw) keys[m] = rr[i].key, vals[m++] = run = sbn4::algo::max(run, ns_of[rr[i].id]);
            if (m)
                cs[nc++] = {{0, uint8_t(mulmid_tune_tier::ntt48_ring), 0, 0, 0, 0, uint16_t(np), ew}, 2, 0, first, keys[m - 1], false,
                            keys, vals, m};
        }
        for (unsigned np = 4; np <= 10; ++np)   // the NTT48 middle recipe of each prime count
            for (const bool bailey : {false, true}) {
                const tune_kind kind = bailey ? tune_kind::mid_ntt48mb : tune_kind::mid_ntt48m;
                mid_cand c{{0, uint8_t(bailey ? mulmid_tune_tier::ntt48_middle_bailey : mulmid_tune_tier::ntt48_middle), 0, 0, 0, 0,
                            uint16_t(np), ew},
                           0, 0, first, 0, false, nullptr, nullptr, 0};
                if (points(stack, items, n, [&](const mid_item &it) {
                        return it.kind == kind && it.np == np && it.width == cw && it.an + 1 >= first;
                    }, c)) {
                    c.lo = c.keys[0];   // measured from its first key only (a curve holds its first value below it)
                    cs[nc++] = c;
                }
            }
    }
    for (size_t i = 0; i < n; ++i) {   // the PQ16 rings: linear between their two keys where both were timed
        const mid_item &it = items[i];
        if (it.kind != tune_kind::mid_pq16 || (it.role & mid_ring_low) || !counts(it) || it.key_hi < first) continue;
        const core::pq16_shape &s = it.shape;
        const mid_item *low = nullptr;
        for (size_t j = 0; j < n && !low; ++j) {
            const mid_item &o = items[j];
            if (o.kind == tune_kind::mid_pq16 && (o.role & mid_ring_low) && o.width == it.width && o.key_hi == it.key_hi &&
                o.shape.nfull == s.nfull && o.shape.branch == s.branch && o.shape.radix == s.radix &&
                o.shape.recipe == s.recipe && o.shape.bits == s.bits && o.shape.balanced == s.balanced)
                low = &o;
        }
        const mulmid_entry e{s.nfull, uint8_t(mulmid_tune_tier::pq16_ring), uint8_t(s.radix), uint8_t(s.recipe),
                             uint8_t(s.bits | (s.balanced ? 0x80 : 0)), uint32_t(it.hi), 0, 0};
        if (low) {
            uint64_t *keys = stack.take<uint64_t>(2);
            double *vals = stack.take<double>(2);
            keys[0] = low->an + 1, keys[1] = it.key_hi;
            vals[0] = sbn4::algo::min(low->ns, it.ns), vals[1] = it.ns;
            cs[nc++] = {e, 0, 0, first, it.key_hi, false, keys, vals, 2};
        } else cs[nc++] = {e, 1, it.ns, first, it.key_hi, false, nullptr, nullptr, 0};
    }
    for (size_t i = 0; i < n; ++i) {   // the folded rings: a curve over their measured keys (from the ring's key + 1)
        const mid_item &it = items[i];
        if (it.kind != tune_kind::mid_pq16f || !counts(it) || it.key_hi < first) continue;
        const core::pq16_shape &s = it.shape;
        bool seen = false;   // one candidate per shape and width: the first of its items builds it
        for (size_t j = 0; j < i && !seen; ++j) {
            const mid_item &o = items[j];
            seen = o.kind == tune_kind::mid_pq16f && counts(o) && o.width == it.width && o.key_hi == it.key_hi &&
                   o.shape.nfull == s.nfull && o.shape.radix == s.radix && o.shape.recipe == s.recipe &&
                   o.shape.bits == s.bits && o.shape.balanced == s.balanced && o.shape.branch == s.branch;
        }
        if (seen) continue;
        const mulmid_entry e{s.nfull, uint8_t(mulmid_tune_tier::pq16_fold), uint8_t(s.radix), uint8_t(s.recipe),
                             uint8_t(s.bits | (s.balanced ? 0x80 : 0)), uint32_t(it.key_hi), 0, 0};
        mid_cand c{e, 0, 0, first, 0, false, nullptr, nullptr, 0};
        if (points(stack, items, n, [&](const mid_item &o) {
                return o.kind == tune_kind::mid_pq16f && counts(o) && o.width == it.width && o.key_hi == it.key_hi &&
                       o.shape.nfull == s.nfull && o.shape.radix == s.radix && o.shape.recipe == s.recipe &&
                       o.shape.bits == s.bits && o.shape.balanced == s.balanced && o.shape.branch == s.branch;
            }, c)) {
            c.lo = sbn4::algo::max<uint64_t>(first, c.keys[0]);
            if (c.hi >= c.lo) cs[nc++] = c;
        }
    }
    if (!nc) {
        status s;
        s.c = code::unsupported;
        return s;
    }
    uint64_t top = first;
    for (size_t i = 0; i < nc; ++i) top = sbn4::algo::max(top, cs[i].hi);
    // The keys decided: every key to mid_key_hi, above it the rings' grid keys (each standing for the keys from the one
    // before; the costs there are steps at the grid keys).
    const uint64_t dense = sbn4::algo::min(top, mid_key_hi);
    size_t sparse = 1;
    for (size_t i = 0; i < nc; ++i) sparse += cs[i].n;
    uint64_t *dom = stack.take<uint64_t>(size_t(dense - first + 1) + sparse);
    size_t nd = 0;
    for (uint64_t k = first; k <= dense; ++k) dom[nd++] = k;
    {   // the candidates' own keys above (the rings' and the full product's grid)
        const size_t d0 = nd;
        for (size_t i = 0; i < nc; ++i)
            for (size_t j = 0; j < cs[i].n; ++j)
                if (cs[i].keys[j] > dense) dom[nd++] = cs[i].keys[j];
        sbn4::algo::sort(dom + d0, dom + nd);
        nd = size_t(sbn4::algo::unique(dom + d0, dom + nd) - dom);
        if (dom[nd - 1] < top) dom[nd++] = top;
    }
    double *best = stack.take<double>(nd);
    for (size_t d = 0; d < nd; ++d) {
        double b = INFINITY;
        for (size_t i = 0; i < nc; ++i) b = sbn4::algo::min(b, cs[i].at(dom[d]));
        best[d] = b;
    }
    const double tol = 1 + o.tolerance;
    uint64_t *ends = stack.take<uint64_t>(max_intervals);
    mulmid_entry *ent = stack.take<mulmid_entry>(max_intervals);
    size_t *who = stack.take<size_t>(max_intervals);
    size_t niv = 0;
    for (size_t d0 = 0; d0 < nd && niv + 1 < max_intervals;) {
        const double b0 = best[d0];
        if (!std::isfinite(b0)) {   // nothing measured runs here (no ring fits): the product from here on
            ends[niv] = inf, ent[niv] = {0, uint8_t(mulmid_tune_tier::full), 0, 0, 0, 0, 0, 0}, who[niv++] = nc;
            break;
        }
        size_t reach = 0;
        bool open = false;
        double at0 = INFINITY;
        size_t pick = nc;
        for (size_t i = 0; i < nc; ++i) {
            const double c0 = cs[i].at(dom[d0]);
            if (!(c0 <= tol * b0)) continue;
            size_t d = d0;
            while (d + 1 < nd && cs[i].at(dom[d + 1]) <= tol * best[d + 1]) ++d;
            const bool o2 = d + 1 == nd && cs[i].open;
            if (d > reach || pick == nc || (d == reach && (o2 > open || (o2 == open && c0 < at0))))
                reach = d, open = o2, at0 = c0, pick = i;
        }
        const uint64_t last = open ? inf : dom[reach];
        if (niv && who[niv - 1] == pick) ends[niv - 1] = last;
        else ends[niv] = last, ent[niv] = cs[pick].e, who[niv++] = pick;
        if (open) break;
        d0 = reach + 1;
    }
    if (ends[niv - 1] != inf) {   // above the last measured key: the last choice when it holds any size, else the product
        const mulmid_tune_tier t = mulmid_tune_tier(ent[niv - 1].tier);
        if (t == mulmid_tune_tier::full || t == mulmid_tune_tier::ntt48_ring) ends[niv - 1] = inf;
        else ends[niv] = inf, ent[niv] = {0, uint8_t(mulmid_tune_tier::full), 0, 0, 0, 0, 0, 0}, who[niv++] = nc;
    }
    out.first_key = uint32_t(first);
    out.basecase_bn = basecase_bn;
    out.key = make_table<uint32_t>(stack, key_class(first), ends, ent, niv);
    return ok_status();
}

}  // namespace

size_t tune_mulmid_stack_bytes() noexcept {
    return 3 * (mid_operand * 8 + 64) + mid_max_items * (sizeof(mid_item) + 64) + 10 * (mid_key_hi * 8 + 64) +
           (size_t(16) << 20);
}

status tune_mulmid(frame &stack, const tune_options &o, const tuning &base, const char *machine, void *out, size_t cap,
                   size_t &bytes, tune_report report, void *ctx) noexcept {
    frame_scope scope(stack);
    const unsigned rounds = sbn4::algo::min<unsigned>(sbn4::algo::max(o.rounds, 1u), max_rounds);
    buffers io{stack.take<limb>(mid_operand), stack.take<limb>(mid_operand), stack.take<limb>(mid_operand)};
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (uint64_t i = 0; i < mid_operand; ++i) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        io.a[i] = x;
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        io.b[i] = x;
    }
    mid_item *items = stack.take<mid_item>(mid_max_items);
    size_t n = 0;
    status s;
    auto add = [&](tune_kind kind, uint64_t an, uint64_t bn, uint8_t role, unsigned width, const mulmid_method *m) {
        if (n >= mid_max_items) return false;
        mid_item &it = items[n];
        it = mid_item{};
        it.id = uint32_t(n);
        it.kind = kind;
        it.role = role;
        it.width = uint8_t(width);
        it.an = an;
        it.bn = bn;
        if (m) {
            if (!mulmid_query_method(an, bn, *m, mul_limits{0, width}, it.plan, base).ok()) return false;
            it.shape = m->shape;
            it.np = uint8_t(m->np);
        }
        ++n;
        return true;
    };
    // The short sides: the S tier's kernel with the short side as bn and as the window.
    auto short_probes = [&](unsigned basecase_bn) {
        for (unsigned q = quarter(short_a_lo); q <= quarter(short_a_hi); ++q) {
            const uint64_t L = quarter_first(q);
            for (size_t j = 0; j < n_mid_short_b && mid_short_b[j] < L && mid_short_b[j] * L <= mid_short_work; ++j) {
                const uint64_t sb = mid_short_b[j], an = L + sb - 1;
                if (an + 1 < mid_first_key) continue;
                add(tune_kind::mid_small, an, sb, uint8_t(mid_probe_bn | (mid_small_u52(an, sb, basecase_bn) ? mid_u52 : 0)), 1, nullptr);
                add(tune_kind::mid_small, an, L, uint8_t(mid_probe_len | (mid_small_u52(an, L, basecase_bn) ? mid_u52 : 0)), 1, nullptr);
            }
        }
    };
    auto write = [&](const tuning &t) {
        bytes = tuning_serialize(t, machine, out, cap);
        if (bytes > cap) {
            status r;
            r.c = code::insufficient;
            r.about = subject::memory_bytes;
            r.needed = bytes;
            r.limit = cap;
            return r;
        }
        return ok_status();
    };
    // The short-side bounds of t's serial route (the width classes take them too): each probe's S tier against the
    // route t takes for that shape with no bound (2026-10-26: a window over a long bn has a longer total than its key's
    // Newton shape and takes a larger ring, at bn 512 about 1.3x the Newton shape's).
    auto short_stage = [&](tuning &t, unsigned basecase_bn) -> status {
        const size_t s0 = n;
        short_probes(basecase_bn);
        const size_t s1 = n;
        tuning nb = t;
        const uint64_t open = inf;
        const uint32_t none = 0;
        nb.mulmid.short_side = nb.mulmid.short_window = make_table<uint32_t>(stack, key_class(short_a_lo), &open, &none, 1);
        for (size_t i = s0; i < s1; ++i) {
            const mid_item p = items[i];
            if (!add(tune_kind::mid_full, p.an, p.bn, uint8_t(mid_route_ref | (p.role & (mid_probe_bn | mid_probe_len))), 1,
                     nullptr))
                break;
            mid_item &r = items[n - 1];
            const bool runs = mulmid_query(size_t(p.an), size_t(p.bn), mul_limits{0, 1}, r.plan, nb).ok();
            const mulmid_tier rt = mulmid_tier(r.plan.tier);
            if (!runs || rt == mulmid_tier::u52 || rt == mulmid_tier::basecase) --n;   // the S tier there anyway
        }
        if (n >= mid_max_items) {   // a probe without its reference would count as won
            status r;
            r.c = code::insufficient;
            return r;
        }
        status st = mid_measure(stack, o, io, items, s0, n, nb, rounds, report, ctx);
        if (!st.ok()) return st;
        mid_short_tables(stack, items + s0, n - s0, t.mulmid.first_key, t.mulmid);
        for (auto &m : t.mulmid_w)
            if (m.key.count) m.short_side = t.mulmid.short_side, m.short_window = t.mulmid.short_window;
        return ok_status();
    };
    if (o.mid_short) {   // only the short-side bounds, on base's routes
        tuning t = base;
        if (!t.mulmid.key.count) {
            status r;
            r.c = code::unsupported;
            return r;
        }
        if (!(s = short_stage(t, t.mulmid.basecase_bn)).ok()) return s;
        return write(t);
    }
    // Stage 1: the S tier's crossover, the basecase band against u52 on the Newton shapes (2 bn - 1) x bn.
    for (uint64_t bn = mid_bn_lo; bn <= mid_bn_hi; ++bn) {
        add(tune_kind::mid_small, 2 * bn - 1, bn, 0, 1, nullptr);
        add(tune_kind::mid_small, 2 * bn - 1, bn, mid_u52, 1, nullptr);
    }
    if (!(s = mid_measure(stack, o, io, items, 0, n, base, rounds, report, ctx)).ok()) return s;
    // The bound: below the smallest bn from which u52 is faster at every measured bn.
    unsigned basecase_bn = unsigned(mid_bn_hi);
    for (uint64_t bn = mid_bn_hi; bn >= mid_bn_lo; --bn) {
        double tb = INFINITY, tu = INFINITY;
        for (size_t i = 0; i < n; ++i)
            if (items[i].bn == bn) (items[i].role & mid_u52 ? tu : tb) = items[i].ns;
        if (!(tu < tb)) break;
        basecase_bn = unsigned(bn - 1);
    }
    const size_t stage1 = n;
    // Stage 2: the candidates of the serial route.
    grid(mid_first_key, mid_u52_key_hi, [&](uint64_t k) { add(tune_kind::mid_small, newton_an(k), newton_bn(k), mid_u52, 1, nullptr); });
    for (unsigned i = 0; i < gen::pq16_envelope_count; ++i) {
        const auto &w = gen::pq16_envelope_worst[i];
        const core::pq16_shape sh{w.nfull, w.branch, w.radix, false, core::pq16::Recipe(w.recipe), w.bits, w.balanced};
        uint64_t hi = 0;
        if (!tune_mulmid_ring(sh, hi)) continue;
        // The largest Newton key the ring holds: k <= ring and (k - 1) + floor(k / 2) <= hi.
        uint64_t k = sbn4::algo::min<uint64_t>(core::pq16_ring_limbs(sh), (2 * hi + 2) / 3 + 1);
        while (k >= mid_first_key && newton_an(k) + newton_bn(k) > hi) --k;
        if (k < mid_first_key) continue;
        const mulmid_method m{mulmid_tier::pq16_ring, sh, 0};
        if (add(tune_kind::mid_pq16, newton_an(k), newton_bn(k), 0, 1, &m)) items[n - 1].key_hi = k, items[n - 1].hi = hi;
        const uint64_t kl = sbn4::algo::max<uint64_t>(mid_first_key, 3 * k / 4);
        if (kl < k && add(tune_kind::mid_pq16, newton_an(kl), newton_bn(kl), mid_ring_low, 1, &m))
            items[n - 1].key_hi = k, items[n - 1].hi = hi;
        // Folded (2026-10-25): the Newton keys past the ring that its fold runs, timed at the first, the middle and the
        // last of them (the route interpolates).
        const uint64_t c = core::pq16_ring_limbs(sh);
        uint64_t kmax = 0;
        for (uint64_t kk = sbn4::algo::min<uint64_t>(2 * c, mid_key_hi); kk > c + 1; --kk)
            if (mulmid_pq16_fold_runs(sh, newton_an(kk), newton_bn(kk))) { kmax = kk; break; }
        if (kmax > c + 1 && mulmid_pq16_fold_runs(sh, newton_an(c + 1), newton_bn(c + 1))) {
            const mulmid_method f{mulmid_tier::pq16_fold, sh, 0};
            for (const uint64_t kk : {c + 1, (c + 1 + kmax) / 2, kmax})
                if (add(tune_kind::mid_pq16f, newton_an(kk), newton_bn(kk), 0, 1, &f)) items[n - 1].key_hi = kmax, items[n - 1].hi = kmax;
        }
    }
    // The NTT48 rings, serially and at each width within the team: at every 1/8-octave grid key from 8192 to 2^23 the
    // ring each prime count's query takes (the trunk narrows as the operands grow, so a count's rings do not simply
    // double), each distinct ring measured once, at the largest grid key that takes it.
    unsigned widths[4], nw = 0;
    for (unsigned w : mulmid_widths)
        if (o.team.t && w <= o.team.width) widths[nw++] = w;
    ring_ref *rr = stack.take<ring_ref>(mid_max_rings);
    size_t nr = 0;
    for (unsigned wi = 0; wi <= nw; ++wi) {
        const unsigned w = wi ? widths[wi - 1] : 1;
        for (unsigned np = 4; np <= 10; ++np) {
            const mulmid_method m{mulmid_tier::ntt48_ring, {}, np};
            size_t cur = SIZE_MAX;
            uint64_t cur_ring = 0, cur_trunk = 0, prev = 0;
            for (unsigned j = 0;; ++j) {
                const uint64_t k = uint64_t(std::llround(double(mid_ntt_key_lo) * std::exp2(j / 8.0)));
                if (k > mid_ring_key_hi) break;
                if (k == prev) continue;
                prev = k;
                ntt48_plan q;
                if (!ntt48_query_ring(newton_an(k), newton_bn(k), k, np, q, w).ok() || q.width != w) continue;
                const uint64_t c = ntt48_ring_limbs(q);
                if (cur != SIZE_MAX && c == cur_ring && q.trunk_bits == cur_trunk) {
                    mid_item &it = items[cur];
                    if (!mulmid_query_method(newton_an(k), newton_bn(k), m, mul_limits{0, w}, it.plan, base).ok()) continue;
                    it.an = newton_an(k), it.bn = newton_bn(k);
                } else {
                    if (!add(tune_kind::mid_ntt48, newton_an(k), newton_bn(k), 0, w, &m)) continue;
                    cur = n - 1, cur_ring = c, cur_trunk = q.trunk_bits;
                }
                if (nr < mid_max_rings) rr[nr++] = {uint8_t(np), uint8_t(w), k, items[cur].id};
            }
        }
    }
    // The NTT48 middle recipe (the transposed truncated transforms), serially and at each width: each prime count at the
    // rings' grid keys and at the last key before each doubling of its transform and the first after (its cost steps
    // there; the route interpolates between measured keys).
    // The same on Bailey's layout from mid_bailey_key_lo (serially from mid_bailey_key_lo_serial), the steps at the
    // doublings of its whole transform (columns times rows).
    for (unsigned wi = 0; wi <= nw; ++wi) {
        const unsigned w = wi ? widths[wi - 1] : 1;
        for (unsigned np = 4; np <= 10; ++np)
            for (const bool bailey : {false, true}) {
                const mulmid_method m{bailey ? mulmid_tier::ntt48_middle_bailey : mulmid_tier::ntt48_middle, {}, np};
                const tune_kind kind = bailey ? tune_kind::mid_ntt48mb : tune_kind::mid_ntt48m;
                const uint64_t lo_key = sbn4::algo::max<uint64_t>(o.middle_lo, !bailey ? mid_ntt_key_lo : w > 1 ? mid_bailey_key_lo : mid_bailey_key_lo_serial);
                auto row_log = [&](uint64_t k) {
                    ntt48_plan q;
                    return ntt48_query_middle(newton_an(k), newton_bn(k), np, q, w, bailey).ok() && q.width == w
                               ? int(q.row_log) + int(q.column_log) : -1;
                };
                uint64_t prev = 0;
                int prev_log = -1;
                for (unsigned j = 0;; ++j) {
                    const uint64_t k = uint64_t(std::llround(double(mid_ntt_key_lo) * std::exp2(j / 8.0)));
                    if (k > mid_ring_key_hi) break;
                    if (k == prev || k < lo_key) continue;
                    const int lg = row_log(k);
                    if (lg >= 0 && prev_log >= 0 && lg != prev_log) {
                        uint64_t lo = prev, hi = k;   // row_log(lo) == prev_log, row_log(hi) == lg
                        while (hi - lo > 1) {
                            const uint64_t mid = lo + (hi - lo) / 2;
                            (row_log(mid) == prev_log ? lo : hi) = mid;
                        }
                        if (lo != prev) add(kind, newton_an(lo), newton_bn(lo), 0, w, &m);
                        if (hi != k) add(kind, newton_an(hi), newton_bn(hi), 0, w, &m);
                    }
                    if (lg >= 0) add(kind, newton_an(k), newton_bn(k), 0, w, &m);
                    prev = k, prev_log = lg;
                }
            }
    }
    const mulmid_method full{mulmid_tier::full, {}, 0};
    // The full product on the 1/16-octave grid to mid_key_hi, then on the rings' 1/8-octave grid to their top key.
    auto full_grid = [&](uint64_t lo, unsigned w) {
        grid(lo, mid_key_hi, [&](uint64_t k) { add(tune_kind::mid_full, newton_an(k), newton_bn(k), 0, w, &full); });
        for (unsigned j = 1;; ++j) {
            const uint64_t k = uint64_t(std::llround(double(mid_key_hi) * std::exp2(j / 8.0)));
            if (k > mid_ring_key_hi) break;
            add(tune_kind::mid_full, newton_an(k), newton_bn(k), 0, w, &full);
        }
    };
    full_grid(mid_first_key, 1);
    // Stage 3: with a team, the PQ16 rings that split at each width and the full product there.
    for (unsigned wi = 0; wi < nw; ++wi) {
        const unsigned w = widths[wi];
        for (size_t i = stage1; i < n; ++i) {
            const mid_item it = items[i];
            if ((it.kind != tune_kind::mid_pq16 && it.kind != tune_kind::mid_pq16f) || it.width != 1 ||
                it.key_hi < team_min_total || !core::pq16_team_splits(it.shape, w))
                continue;
            const mulmid_method m{it.kind == tune_kind::mid_pq16f ? mulmid_tier::pq16_fold : mulmid_tier::pq16_ring, it.shape, 0};
            if (add(it.kind, it.an, it.bn, it.role, w, &m)) items[n - 1].key_hi = it.key_hi, items[n - 1].hi = it.hi;
        }
        full_grid(team_min_total, w);
    }
    if (n >= mid_max_items) {
        status r;
        r.c = code::insufficient;
        return r;
    }
    if (!(s = mid_measure(stack, o, io, items, stage1, n, base, rounds, report, ctx)).ok()) return s;
    // The routes.
    tuning t = base;
    t.mulmid = {};
    for (auto &m : t.mulmid_w) m = {};
    if (!(s = mid_build(stack, o, items, n, rr, nr, 1, basecase_bn, t.mulmid)).ok()) return s;
    for (unsigned wi = 0; wi < nw; ++wi)
        if (!(s = mid_build(stack, o, items, n, rr, nr, widths[wi], basecase_bn, t.mulmid_w[mulmid_width_index(widths[wi])])).ok())
            return s;
    if (!(s = short_stage(t, basecase_bn)).ok()) return s;
    return write(t);
}

// ---- The fp operations' routes (tune.hpp tune_fp; docs/design/fp-large.md steps 1-2) ----

namespace {

struct fp_item {
    uint8_t op, method;
    uint64_t k;
    fp_plan plan;
    size_t calls;
    double reps[max_rounds];
    double ns;
};
constexpr unsigned fp_nm = 9;   // plan/fp.hpp fp_method's values
static_assert(unsigned(fp_method::km_spec) + 1 == fp_nm);

// The methods an operation's route chooses among (plan/fp.hpp fp_method).
bool fp_candidate(fp_route_op op, fp_method m) {
    switch (op) {
    case fp_route_op::mul: return m == fp_method::s_kernel || m == fp_method::full || m == fp_method::middle;
    case fp_route_op::sqr: return m == fp_method::s_kernel || m == fp_method::full;
    case fp_route_op::inv: return m == fp_method::s_kernel || m == fp_method::newton || m == fp_method::newton_spec;
    case fp_route_op::rsqrt: return m == fp_method::s_kernel || m == fp_method::newton || m == fp_method::halley;
    case fp_route_op::div: return m == fp_method::s_kernel || m == fp_method::km || m == fp_method::km_spec;
    case fp_route_op::sqrt:
        return m == fp_method::s_kernel || m == fp_method::km || m == fp_method::km_root || m == fp_method::km_spec;
    }
    return false;
}

tune_kind fp_kind(fp_route_op op) {
    return op == fp_route_op::sqr ? tune_kind::fp_sqr : op == fp_route_op::inv ? tune_kind::fp_inv
         : op == fp_route_op::rsqrt ? tune_kind::fp_rsqrt : op == fp_route_op::div ? tune_kind::fp_div
         : op == fp_route_op::sqrt ? tune_kind::fp_sqrt : tune_kind::fp_mul;
}

// The ladders' grid ends where their methods stop competing: the S kernels' end 512 (a key of its own), and one key
// past it (the ladder only).
constexpr uint64_t fp_ladder_key_hi = 512;
static_assert(fp_ladder_key_hi == uint64_t(core::fp::div_max_limbs) && fp_ladder_key_hi == uint64_t(core::fp::root_max_limbs));
bool fp_ladder(fp_route_op op) { return op == fp_route_op::inv || op == fp_route_op::rsqrt; }
// The operations whose S kernel competes up to 512 (the grid's end there).
bool fp_s_end(fp_route_op op) { return op != fp_route_op::mul && op != fp_route_op::sqr; }
// The first lower level of a ladder's top level at k (plan/fp_inv.cpp, fp_rsqrt.cpp: inv n' <= 2n - 2, rsqrt Newton
// 2n - 3, Halley 3n - 4).
int64_t fp_ladder_below(fp_route_op op, fp_method m, uint64_t k) {
    return m == fp_method::halley ? int64_t(k + 6) / 3 : int64_t(k + (op == fp_route_op::inv ? 3 : 4)) / 2;
}
// The grid: the 1/16 octaves to fp_key_hi; the operations with an S kernel to 512 add its end, sqrt also km_root's end
// and one key past it (keys of their own).
template <class F> void fp_grid(fp_route_op op, F &&f) {
    if (!fp_s_end(op)) return grid(fp_first_k_min, fp_key_hi, f);
    const uint64_t own[3] = {fp_ladder_key_hi, uint64_t(fp_sqrt_root_max), uint64_t(fp_sqrt_root_max) + 1};
    const unsigned nown = op == fp_route_op::sqrt ? 3 : 1;
    unsigned i = 0;
    grid(fp_first_k_min, fp_key_hi, [&](uint64_t k) {
        while (i < nown && own[i] < k) f(own[i++]);
        if (i < nown && own[i] == k) ++i;
        f(k);
    });
    while (i < nown) f(own[i++]);
}
// The method a stored-spectrum method replaces, where one has (inv newton_spec, div and sqrt km_spec); the last key the
// operation's other methods compete to (the S kernel's end, km_root's).
fp_method fp_spec_method(fp_route_op op) {
    return op == fp_route_op::inv ? fp_method::newton_spec : op == fp_route_op::div || op == fp_route_op::sqrt ? fp_method::km_spec
                                                                                                             : fp_method::s_kernel;
}
uint64_t fp_others_end(fp_route_op op) {
    return op == fp_route_op::sqrt ? uint64_t(fp_sqrt_root_max) + 1 : fp_ladder_key_hi + 1;
}

}  // namespace

status tune_fp(frame &stack, const tune_options &o, const tuning &base, const char *machine, void *out, size_t cap,
               size_t &bytes, tune_report report, void *ctx) noexcept {
    frame_scope scope(stack);
    const unsigned rounds = sbn4::algo::min<unsigned>(sbn4::algo::max(o.rounds, 1u), max_rounds);
    constexpr size_t max_fp_items = 2048;
    constexpr fp_route_op ops[] = {fp_route_op::mul, fp_route_op::sqr, fp_route_op::inv, fp_route_op::rsqrt,
                                   fp_route_op::div, fp_route_op::sqrt};
    auto wanted = [&](fp_route_op op) { return (o.fp_ops >> unsigned(op)) & 1; };
    // the queries: products on the high shape; inv of a k-limb divisor (its ladder's lower levels by tu's inv route)
    auto query = [&](fp_item &it, const tuning &tu) {
        const fp_route_op op = fp_route_op(it.op);
        if (op == fp_route_op::inv)
            return fp_inv_query_method(int64_t(it.k), int64_t(it.k), fp_method(it.method), mul_limits{0, 1}, it.plan, tu).ok();
        if (op == fp_route_op::rsqrt)
            return fp_rsqrt_query_method(int64_t(it.k), int64_t(it.k), fp_method(it.method), mul_limits{0, 1}, it.plan, tu).ok();
        if (op == fp_route_op::div)
            return fp_div_query_method(int64_t(it.k), int64_t(it.k), fp_method(it.method), mul_limits{0, 1}, it.plan, tu).ok();
        if (op == fp_route_op::sqrt)
            return fp_sqrt_query_method(int64_t(it.k), int64_t(it.k), fp_method(it.method), mul_limits{0, 1}, it.plan, tu).ok();
        const fp::mulshape sh{int64_t(it.k), int64_t(it.k), int64_t(it.k), false};
        return fp_mul_query_method(sh, op == fp_route_op::sqr, fp_method(it.method), mul_limits{0, 1}, it.plan, tu).ok();
    };
    // the items: every grid k of each operation, every method that runs it
    fp_item *items = stack.take<fp_item>(max_fp_items);
    size_t n = 0;
    uint64_t frame_max = 0;
    for (const fp_route_op op : ops) {
        if (!wanted(op)) continue;
        auto add = [&](uint64_t k) {
            // a stored-spectrum method (fp_spec_method) where it runs on the spectrum, the one it replaces there and where
            // the other methods compete (elsewhere the two are the same code; the route keeps its method)
            const fp_method sm = fp_spec_method(op);
            const fp_method base_m = op == fp_route_op::inv ? fp_method::newton : fp_method::km;
            bool spectra = false;
            if (sm != fp_method::s_kernel) {
                fp_item probe{};
                probe.op = uint8_t(op), probe.method = uint8_t(sm), probe.k = k;
                spectra = query(probe, base) && fp_describe(probe.plan, base).spectra;
            }
            for (unsigned m = 0; m < fp_nm; ++m) {
                if (!fp_candidate(op, fp_method(m)) || n >= max_fp_items) continue;
                if (sm != fp_method::s_kernel && m == unsigned(sm) && !spectra) continue;
                if (sm != fp_method::s_kernel && m == unsigned(base_m) && !spectra && k > fp_others_end(op)) continue;
                fp_item &it = items[n];
                it = fp_item{};
                it.op = uint8_t(op), it.method = uint8_t(m), it.k = k;
                if (!query(it, base)) continue;
                frame_max = sbn4::algo::max(frame_max, it.plan.frame_bytes);
                ++n;
            }
        };
        fp_grid(op, add);
    }
    // operands: k limbs each at exponent 0 (mul / sqr: leps 64 (0 - k) + 2; inv, rsqrt: e_top 1, k result limbs), random,
    // top limbs nonzero
    const size_t ops_limbs = fp_key_hi + 8;
    if (stack.room(64) < 3 * (ops_limbs * 8 + 64) + frame_max + 4096) {
        status r;
        r.c = code::insufficient;
        r.about = subject::memory_bytes;
        r.needed = 3 * (ops_limbs * 8 + 64) + frame_max + 4096 + (max_fp_items * sizeof(fp_item) + 64);
        r.limit = stack.room(64);
        return r;
    }
    limb *A = stack.take<limb>(ops_limbs), *B = stack.take<limb>(ops_limbs), *Z = stack.take<limb>(ops_limbs);
    uint64_t x = 0x243f6a8885a308d3ull;
    for (size_t i = 0; i < ops_limbs; ++i) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        A[i] = x | 1;
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        B[i] = x | 1;
    }
    tuning t = base;   // the result; the ladders run on its routes once it has them (the second pass)
    const tuning *ladder_tu = &base;
    auto call = [&](const fp_item &it) {
        const fp_route_op op = fp_route_op(it.op);
        if (op == fp_route_op::inv) {
            const fp::fx b{B, 0, it.k};
            (void)fp_inv_execute(it.plan, exec{stack}, Z, b, *ladder_tu);
            return;
        }
        if (op == fp_route_op::rsqrt) {
            const fp::fx x{B, 0, it.k};
            (void)fp_rsqrt_execute(it.plan, exec{stack}, Z, x, *ladder_tu);
            return;
        }
        if (op == fp_route_op::div) {   // on base's inv route (tune div after inv: base holds it)
            const fp::fx a{A, 0, it.k}, b{B, 0, it.k};
            (void)fp_div_execute(it.plan, exec{stack}, Z, a, b, base);
            return;
        }
        if (op == fp_route_op::sqrt) {  // on base's rsqrt route
            const fp::fx x{B, 0, it.k};
            (void)fp_sqrt_execute(it.plan, exec{stack}, Z, x, base);
            return;
        }
        const fp::fx a{A, 0, it.k}, b{op == fp_route_op::sqr ? A : B, 0, it.k};
        (void)fp_mul_execute(it.plan, exec{stack}, Z, a, b, base);
    };
    // tune's protocol on items[0 .. n) where pick (all when null): calibrate, then the rounds over groups of like work
    // (by operation and method, then by k), each after a settling run, the items of a group in rotated order, each
    // sample after one untimed call; the median counts
    sbn4::algo::stable_sort(items, items + n, [](const fp_item &p, const fp_item &q) {
        return p.method != q.method ? p.method < q.method : p.op != q.op ? p.op < q.op : p.k < q.k;
    });
    auto measure = [&](const bool *pick) {
        for (size_t i = 0; i < n; ++i) {
            if (pick && !pick[i]) continue;
            call(items[i]);
            const double t0 = now_ns();
            call(items[i]);
            items[i].calls = sbn4::algo::max<size_t>(sbn4::algo::max(o.min_calls, 1u), size_t(o.sample_ns / sbn4::algo::max(now_ns() - t0, 1.0)));
        }
        for (unsigned r = 0; r < rounds; ++r)
            for (size_t g0 = 0; g0 < n;) {
                size_t g1 = g0;
                while (g1 < n && items[g1].method == items[g0].method && items[g1].op == items[g0].op) ++g1;
                size_t first = g1;
                for (size_t j = g0; j < g1 && first == g1; ++j)
                    if (!pick || pick[j]) first = j;
                if (first < g1)
                    for (const double t0 = now_ns(); now_ns() - t0 < 1e6;) call(items[first]);   // settle
                for (size_t j = 0; j < g1 - g0; ++j) {
                    fp_item &it = items[g0 + (j + size_t(r) * 997) % (g1 - g0)];
                    if (pick && !pick[size_t(&it - items)]) continue;
                    call(it);
                    const double t0 = now_ns();
                    for (size_t c = 0; c < it.calls; ++c) call(it);
                    it.reps[r] = (now_ns() - t0) / double(it.calls);
                }
                g0 = g1;
            }
        for (size_t i = 0; i < n; ++i) {
            if (pick && !pick[i]) continue;
            double v[max_rounds];
            sbn4::algo::copy(items[i].reps, items[i].reps + rounds, v);
            sbn4::algo::sort(v, v + rounds);
            items[i].ns = v[rounds / 2];
        }
    };
    // the intervals of one operation: at each grid k the methods' times (INFINITY where one does not run); keep the
    // current method while it is within tolerance of the fastest, else switch to the one that stays so longest
    auto intervals = [&](fp_route_op op) {
        uint64_t *keys = stack.take<uint64_t>(512);
        double(*cost)[fp_nm] = reinterpret_cast<double(*)[fp_nm]>(stack.take<double>(512 * fp_nm));
        size_t nk = 0;
        auto key = [&](uint64_t k) {
            if (nk >= 512) return;
            keys[nk] = k;
            for (unsigned m = 0; m < fp_nm; ++m) cost[nk][m] = INFINITY;
            ++nk;
        };
        fp_grid(op, key);
        for (size_t i = 0; i < n; ++i) {
            if (items[i].op != uint8_t(op)) continue;
            for (size_t j = 0; j < nk; ++j)
                if (keys[j] == items[i].k) cost[j][items[i].method] = items[i].ns;
        }
        auto within = [&](size_t j, unsigned m) {
            double best = INFINITY;
            for (unsigned c = 0; c < fp_nm; ++c) best = sbn4::algo::min(best, cost[j][c]);
            return cost[j][m] <= best * (1 + o.tolerance);
        };
        uint64_t *ends = stack.take<uint64_t>(512);
        fp_entry *data = stack.take<fp_entry>(512);
        size_t count = 0;
        unsigned cur = fp_nm;
        for (size_t j = 0; j < nk; ++j) {
            if (cur < fp_nm && within(j, cur)) continue;
            unsigned pick = 0;
            size_t reach = 0;
            for (unsigned m = 0; m < fp_nm; ++m) {
                size_t r = j;
                while (r < nk && within(r, m)) ++r;
                if (r > reach) reach = r, pick = m;
            }
            if (cur < fp_nm) ends[count - 1] = keys[j - 1];
            ends[count] = UINT64_MAX;
            data[count] = fp_entry{uint8_t(pick), {0, 0, 0}};
            ++count;
            cur = pick;
        }
        fp_route &rt = t.fp[unsigned(op)];
        rt.first_k = fp_first_k_min;
        rt.key = make_table<uint32_t, fp_entry>(stack, key_class(fp_first_k_min), ends, data, count);
    };
    measure(nullptr);
    for (const fp_route_op op : ops)
        if (wanted(op)) intervals(op);
    // the ladders' second pass: those whose first lower level the new route decides otherwise than base's (the levels
    // below it are re-measured only through it)
    if (wanted(fp_route_op::inv) || wanted(fp_route_op::rsqrt)) {
        bool *again = stack.take<bool>(max_fp_items);
        size_t count = 0;
        for (size_t i = 0; i < n; ++i) {
            again[i] = false;
            const fp_route_op op = fp_route_op(items[i].op);
            if (!fp_ladder(op) || (items[i].method != uint8_t(fp_method::newton) && items[i].method != uint8_t(fp_method::halley) &&
                                   items[i].method != uint8_t(fp_method::newton_spec)))
                continue;
            const int64_t below = fp_ladder_below(op, fp_method(items[i].method), items[i].k);
            if (fp_route_method(op, below, t) == fp_route_method(op, below, base)) continue;
            again[i] = true;
            ++count;
        }
        if (count) {
            ladder_tu = &t;
            for (size_t i = 0; i < n; ++i)
                if (again[i] && !query(items[i], t)) again[i] = false, items[i].ns = INFINITY;
            measure(again);
            for (const fp_route_op op : ops)
                if (fp_ladder(op) && wanted(op)) intervals(op);
        }
    }
    if (report)
        for (size_t i = 0; i < n; ++i) {
            const fp_route_op op = fp_route_op(items[i].op);
            tune_sample s{op == fp_route_op::sqr, fp_kind(op), items[i].k, items[i].k, {}, items[i].ns, items[i].reps, rounds,
                          {}, items[i].method, 1};
            report(ctx, s);
        }
    bytes = tuning_serialize(t, machine, out, cap);
    if (bytes > cap) {
        status r;
        r.c = code::insufficient;
        r.about = subject::memory_bytes;
        r.needed = bytes;
        r.limit = cap;
        return r;
    }
    return ok_status();
}

// ---- The unbalanced products' routes (tune.hpp tune_unbal; docs/design/unbalanced.md §8) ----

namespace {

constexpr uint64_t unbal_an_cap = uint64_t(1) << 22;   // the longer side measured up to this
constexpr uint64_t unbal_bn_hi = uint64_t(1) << 20;
constexpr unsigned unbal_ratios[] = {2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1024, 2048, 4096};
constexpr size_t unbal_max_rows = 96;
constexpr unsigned unbal_max_bands = 4;                 // a tuned row's ratio bands at most (the last: the row's m)
constexpr uint64_t unbal_band_an = uint64_t(1) << 20;   // the bands past the threshold's window: an up to this
constexpr int unbal_band_j = 96;                        // ... and ratios up to 2^(96/16) = 64

// A candidate's role in tune_sample: kernel << 4 | team << 3 | log2 m (0: the route by the total).
uint8_t unbal_role(const unbal_entry &e) {
    return uint8_t(e.kernel << 4 | e.team << 3 | unsigned(63 - __builtin_clzll(e.m)));
}

// The short sides tune_short tries: the full tune's to 32, then every 1/16 octave to 256 (2026-10-27: the grid
// 64, 96 put the bound at 64 where u52 wins to 87-91 limbs, so bh measured the route 1.2-1.5x slower at bn 67-87).
constexpr uint32_t short_fine_b[] = {1,   2,   3,   4,   6,   8,   12,  16,  24,  32,  33,  35,  36,  38,  39,  41,  43,
                                     45,  47,  49,  51,  54,  56,  59,  61,  64,  67,  70,  73,  76,  79,  83,  87,  91,
                                     95,  99,  103, 108, 112, 117, 123, 128, 134, 140, 146, 152, 159, 166, 173, 181, 189,
                                     197, 206, 215, 225, 235, 245, 256};

// tune's protocol for one shape by the one-call path under tu on `width` ranks: calibrate, then the rounds (an untimed
// call before each sample), the median per call.
double unbal_time(frame &stack, const tune_options &o, const buffers &io, const tuning &tu, unsigned width, uint64_t an,
                  uint64_t bn, unsigned rounds, double *reps) {
    const exec e{stack, team_part(o.team, 0, width)};
    auto call = [&] { (void)mul_fresh(e, io.r, io.a, size_t(an), io.b, size_t(bn), false, tu); };
    call();
    double t0 = now_ns();
    call();
    const size_t k = sbn4::algo::max<size_t>(sbn4::algo::max(o.min_calls, 1u), size_t(o.sample_ns / sbn4::algo::max(now_ns() - t0, 1.0)));
    double v[max_rounds];
    for (unsigned r = 0; r < rounds; ++r) {
        call();
        t0 = now_ns();
        for (size_t i = 0; i < k; ++i) call();
        reps[r] = v[r] = (now_ns() - t0) / double(k);
    }
    sbn4::algo::sort(v, v + rounds);
    return v[rounds / 2];
}

// The ratio bands of a PQ16 row [bn, last] (tune_unbal; pick: the row's kernel, its m from the largest ratio and its
// threshold on the coarse grid `ratios`; win16: the lowest coarse ratio where the kernel won, 16ths): per 1/16-octave
// short side b of the row, its own row up to the next one.
template <class Sample, class Emit>
void unbal_bands(frame &stack, const tune_options &o, const buffers &io, const tuning &whole, const tuning &forced,
                 unbal_entry &one, unsigned W, const unbal_entry &pick, uint32_t win16, uint64_t bn, uint64_t last,
                 const uint64_t *ratios, unsigned nr, unsigned rounds, double *reps, Sample &sample, Emit &emit) {
    const double tc = pick.ratio16 / 16.0;
    const int jlo = sbn4::algo::max(16, int(std::lround(16 * std::log2(win16 / 32.0)))), jw = int(std::lround(16 * std::log2(2 * tc)));
    const int jhi = sbn4::algo::max(jw, unbal_band_j);
    constexpr unsigned max_points = 256;
    struct point {
        uint64_t a;
        double t[4];   // the route by the total, then the chunks of at most 2, 4, 8 bn (INFINITY: not blocked)
        bool again;    // re-timed
    };
    point pt[max_points];
    unsigned route[max_points];
    auto measure = [&](uint64_t a, uint64_t b, unsigned rr, double *tv) {
        tv[0] = unbal_time(stack, o, io, whole, W, a, b, rr, reps);
        sample(a, b, unbal_entry{0, 0, 1, 0, 0}, tv[0]);
        mul_plan p[3];
        for (unsigned i = 0; i < 3; ++i) {
            tv[1 + i] = INFINITY;
            one = {32, uint8_t(unbal_kernel::pq16), uint8_t(2u << i), pick.team, 0};
            if (!mul_query(size_t(a), size_t(b), false, {0, W}, p[i], forced).ok() || mul_tier(p[i].tier) != mul_tier::blocked)
                continue;
            unsigned same = i;
            for (unsigned k = 0; k < i && same == i; ++k)
                if (tv[1 + k] < INFINITY && !std::memcmp(&p[k], &p[i], sizeof p[i])) same = k;
            if (same < i) {
                tv[1 + i] = tv[1 + same];
                continue;
            }
            tv[1 + i] = unbal_time(stack, o, io, forced, W, a, b, rr, reps);
            sample(a, b, one, tv[1 + i]);
        }
    };
    uint64_t prev_b = 0;
    for (unsigned kb = 0; kb < 4; ++kb) {
        const uint64_t b = uint64_t(std::llround(double(bn) * std::exp2(kb / 16.0)));
        if (b > last || b == prev_b) break;
        prev_b = b;
        const uint64_t next = uint64_t(std::llround(double(bn) * std::exp2((kb + 1) / 16.0)));
        const uint64_t end = kb + 1 < 4 && next <= last && next != b ? next - 1 : last;
        unsigned np = 0;
        for (int j = jlo; j <= jhi && np < max_points; ++j) {
            const uint64_t a = uint64_t(std::llround(double(b) * std::exp2(j / 16.0)));
            if (a > (j <= jw ? unbal_an_cap : unbal_band_an)) break;
            if (np && a == pt[np - 1].a) continue;
            pt[np].a = a, pt[np].again = false;
            measure(a, b, rounds, pt[np++].t);
        }
        if (!np) {
            emit(end, &pick, 1);
            continue;
        }
        // The threshold: the lowest point from which the fastest chunks stay within the tolerance of the route by the
        // total at every larger point and win there (a point that stops the scan re-timed with twice the rounds first:
        // one slow sample of a call of milliseconds moved a threshold 6.4 -> 12.9 on a rerun, 2026-10-27).
        const unsigned r2 = unsigned(sbn4::algo::min<size_t>(2 * rounds, max_rounds));
        auto blocked_best = [](const point &q) { return sbn4::algo::min(sbn4::algo::min(q.t[1], q.t[2]), q.t[3]); };
        unsigned t0 = np;
        for (unsigned k = np; k-- > 0;) {
            if (!(blocked_best(pt[k]) <= pt[k].t[0] * (1 + o.tolerance))) {
                if (pt[k].again) break;
                measure(pt[k].a, b, r2, pt[k].t);
                pt[k].again = true;
                if (!(blocked_best(pt[k]) <= pt[k].t[0] * (1 + o.tolerance))) break;
            }
            if (blocked_best(pt[k]) < pt[k].t[0]) t0 = k;
        }
        // Above it, the m by ratio band: at most unbal_max_bands - 1 bands (one kept for the row's m past the last point)
        // of the least summed loss log(t / the point's fastest chunks), a band costing 1e-4 more (fewer bands among
        // equal plans); where a band ends, that point re-timed with twice the rounds. 2026-10-27, on the tuner's own
        // points (27j, 27k): the fastest m changes at almost every 1/16-octave point and does not carry to the next
        // short side; bands of the route by the total too (27k) put 2.3 % of the next side's points 5 % behind it (bh:
        // 1328 x 166, 1117 x 117 1.20x), this threshold 1.0 % at 0.3 % of the mean; 27j's routes within the tolerance
        // the longest, widened past 8 bands, kept m 4 at bn 3444 where m 8 was 1.13-1.16x faster.
        constexpr unsigned K = unbal_max_bands - 1, ns = 3 * K;   // state 3 (k - 1) + r - 1: k bands, chunks of route r
        static uint8_t back[max_points][ns];
        auto cost = [&](const point &q, unsigned r) {   // a kernel that cannot: the route by the total
            return std::log((q.t[r] < INFINITY ? q.t[r] : q.t[0]) / sbn4::algo::min(blocked_best(q), q.t[0]));
        };
        auto select = [&] {
            constexpr double band = 1e-4;
            double f[ns], g[ns];
            for (unsigned s = 0; s < ns; ++s) f[s] = s < 3 ? cost(pt[t0], s + 1) : INFINITY;
            for (unsigned i = t0 + 1; i < np; ++i) {
                for (unsigned s = 0; s < ns; ++s) g[s] = INFINITY;
                for (unsigned s = 0; s < ns; ++s) {
                    if (f[s] == INFINITY) continue;
                    if (f[s] < g[s]) g[s] = f[s], back[i][s] = uint8_t(s);
                    if (s / 3 + 1 < K)
                        for (unsigned r = 0; r < 3; ++r) {
                            const unsigned to = 3 * (s / 3 + 1) + r;
                            if (r != s % 3 && f[s] + band < g[to]) g[to] = f[s] + band, back[i][to] = uint8_t(s);
                        }
                }
                for (unsigned s = 0; s < ns; ++s) f[s] = g[s] < INFINITY ? g[s] + cost(pt[i], s % 3 + 1) : INFINITY;
            }
            unsigned s = 0;
            for (unsigned x = 1; x < ns; ++x)
                if (f[x] < f[s]) s = x;
            for (unsigned i = 0; i < t0; ++i) route[i] = 0;
            for (unsigned i = np; i-- > t0;) {
                route[i] = s % 3 + 1;
                if (i > t0) s = back[i][s];
            }
        };
        if (t0 < np)
            for (unsigned pass = 0; pass < 4; ++pass) {
                select();
                bool again = false;
                for (unsigned k = t0 + 1; k < np; ++k)
                    if (route[k] != route[k - 1] && !pt[k].again) {
                        measure(pt[k].a, b, r2, pt[k].t);
                        pt[k].again = again = true;
                    }
                if (!again) break;
            }
        if (t0 < np) select();
        else
            for (unsigned i = 0; i < np; ++i) route[i] = 0;
        // a band from the geometric middle between its first point and the one before
        unbal_entry bd[unbal_max_bands];
        unsigned n = 0;
        for (unsigned k = t0; k < np; ++k) {
            if (k > t0 && route[k] == route[k - 1]) continue;
            uint32_t from = uint32_t(16 * pt[k].a / b);
            if (k) from = sbn4::algo::min(from, uint32_t(std::ceil(16 * std::sqrt(double(pt[k - 1].a) * double(pt[k].a)) / double(b))));
            bd[n++] = {from, uint8_t(unbal_kernel::pq16), uint8_t(1u << route[k]), pick.team, 0};
        }
        // past the last point the row's m; after the route by the total, from the first coarse ratio past it at the
        // earliest
        const unsigned rl = route[np - 1];
        if (!rl || (1u << rl) != pick.m) {
            uint32_t from = uint32_t(std::ceil(16 * double(pt[np - 1].a) * std::exp2(1 / 32.0) / double(b)));
            if (!rl)
                for (unsigned i = 0; i < nr; ++i)
                    if (ratios[i] * b > pt[np - 1].a) {
                        from = sbn4::algo::max(from, uint32_t(16 * ratios[i]));
                        break;
                    }
            bd[n++] = {from, uint8_t(unbal_kernel::pq16), pick.m, pick.team, 0};
        }
        emit(end, bd, n);
    }
}

}  // namespace

size_t tune_short_stack_bytes() noexcept {
    return (2 * short_a_hi + 2 * 256 + 64) * sizeof(limb) + 3 * 64 + (size_t(16) << 20);
}

status tune_short(frame &stack, const tune_options &o, const tuning &base, const char *machine, void *out, size_t cap,
                  size_t &bytes, tune_report report, void *ctx) noexcept {
    frame_scope scope(stack);
    const unsigned rounds = sbn4::algo::min<unsigned>(sbn4::algo::max(o.rounds, 1u), max_rounds);
    buffers io{stack.take<limb>(short_a_hi), stack.take<limb>(256), stack.take<limb>(short_a_hi + 256)};
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (uint64_t i = 0; i < short_a_hi; ++i) x ^= x << 13, x ^= x >> 7, x ^= x << 17, io.a[i] = x;
    for (uint64_t i = 0; i < 256; ++i) x ^= x << 13, x ^= x >> 7, x ^= x << 17, io.b[i] = x;
    // base without the unbalanced routes, its serial mul route's short side 0 (every shape by its total) or the whole
    // longer side (every shape to the small dispatch)
    static const uint16_t one_prefix[1] = {0};
    static const uint32_t one_key[3] = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
    static const uint32_t none[1] = {0}, all[1] = {UINT32_MAX};
    tuning total = base;
    total.unbal = {};
    for (auto &w : total.unbal_w) w = {};
    total.bcost = {};
    tuning small = total;
    total.mul.short_side = {uint16_t(key_class(short_a_lo)), 1, 1, 4, 4, one_prefix, one_key, none};
    small.mul.short_side = {uint16_t(key_class(short_a_lo)), 1, 1, 4, 4, one_prefix, one_key, all};
    double reps[max_rounds];
    auto timed = [&](const tuning &tu, uint64_t a, uint64_t b, bool route) {
        const double ns = unbal_time(stack, o, io, tu, 1, a, b, rounds, reps);
        if (report) {
            tune_sample t{false, tune_kind::small, a, b, {}, ns, reps, rounds, {}, uint8_t(route), 1};
            report(ctx, t);
        }
        return ns;
    };
    // classes of 1/16 octave of a (a quarter octave was too coarse: the bound falls from 170 to 97 over a = 279..395)
    // (and one more boundary at u52_max_limbs: the small dispatch is u52 up to it, the basecase rows past it)
    const unsigned j_lo = 16 * 7, j_hi = 16 * 17;   // a from 128 to 2^17
    uint64_t firsts[j_hi - j_lo + 2];
    size_t nc = 0;
    for (unsigned j = j_lo; j <= j_hi; ++j) {
        const uint64_t f = uint64_t(std::llround(std::exp2(j / 16.0)));
        if (nc && firsts[nc - 1] <= core::u52_max_limbs && f > core::u52_max_limbs + 1) firsts[nc++] = core::u52_max_limbs + 1;
        firsts[nc++] = f;
    }
    uint64_t *skey = stack.take<uint64_t>(nc);
    uint32_t *sval = stack.take<uint32_t>(nc);
    size_t ns_runs = 0;
    for (size_t q = 0; q < nc; ++q) {
        // the longest grid b from which the small dispatch is never more than `tolerance` slower than the route by the
        // total at every smaller grid b (totals below the route's first go to the small dispatch anyway)
        const uint64_t a = firsts[q];
        uint32_t keep = 0;
        for (uint32_t b : short_fine_b) {
            if (b >= a || (a > core::u52_max_limbs && b > short_b_basecase_max)) break;
            // timed only where the two route differently (the S tier's basecase, or a total the table gives to u52: the
            // same call twice, whose noise ended a class at b = 1)
            if (a + b >= base.mul.first_total && route_mul(a, b, false, small) != route_mul(a, b, false, total) &&
                !(timed(small, a, b, false) <= timed(total, a, b, true) * (1 + o.tolerance)))
                break;
            keep = b;
        }
        const uint64_t end = q + 1 == nc ? inf : firsts[q + 1] - 1;
        if (ns_runs && sval[ns_runs - 1] == keep) skey[ns_runs - 1] = end;
        else skey[ns_runs] = end, sval[ns_runs++] = keep;
    }
    tuning t = base;
    // the serial route only: a width route's bound decides between the serial small dispatch and that width's table (a
    // product on the team), which this does not measure; base's stay
    t.mul.short_side = make_table<uint32_t>(stack, key_class(short_a_lo), skey, sval, ns_runs);
    bytes = tuning_serialize(t, machine, out, cap);
    if (bytes > cap) {
        status r;
        r.c = code::insufficient;
        r.about = subject::memory_bytes;
        r.needed = bytes;
        r.limit = cap;
        return r;
    }
    return ok_status();
}

size_t tune_unbal_stack_bytes() noexcept {
    return (unbal_an_cap + 2 * unbal_bn_hi + unbal_an_cap + 64) * sizeof(limb) + 3 * 64 + (size_t(16) << 20);
}

status tune_unbal(frame &stack, const tune_options &o, const tuning &base, const char *machine, void *out, size_t cap,
                  size_t &bytes, tune_report report, void *ctx) noexcept {
    frame_scope scope(stack);
    const unsigned rounds = sbn4::algo::min<unsigned>(sbn4::algo::max(o.rounds, 1u), max_rounds);
    buffers io{stack.take<limb>(unbal_an_cap), stack.take<limb>(unbal_bn_hi), stack.take<limb>(unbal_an_cap + unbal_bn_hi)};
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (uint64_t i = 0; i < unbal_an_cap; ++i) x ^= x << 13, x ^= x >> 7, x ^= x << 17, io.a[i] = x;
    for (uint64_t i = 0; i < unbal_bn_hi; ++i) x ^= x << 13, x ^= x >> 7, x ^= x << 17, io.b[i] = x;
    // The rows: the quarter-octave grid from 8 to unbal_bn_hi (the first row's interval also holds bn 3..7: the key
    // tables' keys start at 8).
    uint64_t rows[unbal_max_rows];
    size_t nrows = 0;
    for (unsigned j = 0;; ++j) {
        const uint64_t bn = uint64_t(std::llround(8.0 * std::exp2(j / 4.0)));
        if (bn > unbal_bn_hi || nrows == unbal_max_rows) break;
        if (!nrows || bn != rows[nrows - 1]) rows[nrows++] = bn;
    }
    tuning whole = base;   // the route by the total
    whole.unbal = {};
    for (auto &w : whole.unbal_w) w = {};
    whole.bcost = {};
    tuning t = base;   // the result
    unsigned widths[5] = {}, nw = 0;
    for (unsigned w : {1u, 2u, 4u, 8u, 16u})   // the products' widths and 16 (unbal_width_index)
        if ((w == 1 || (o.team.t && w <= o.team.width)) && (!o.unbal_width || o.unbal_width == w)) widths[nw++] = w;
    // One candidate forced: a one-row table at ratio 2 in the width's slot.
    static const uint16_t one_prefix[1] = {0};
    static const uint32_t one_key[3] = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
    static unbal_entry one_entry[1];
    tuning forced = whole;
    const unbal_entry never{UINT32_MAX, uint8_t(unbal_kernel::none), 1, 0, 0};
    for (unsigned wi = 0; wi < nw; ++wi) {
        const unsigned W = widths[wi];
        const int slot = W > 1 ? unbal_width_index(W) : -1;
        unbal_table &ft = slot < 0 ? forced.unbal : forced.unbal_w[slot];
        ft = {{uint16_t(key_class(8)), 1, 1, 4, uint8_t(sizeof(unbal_entry)), one_prefix, one_key, one_entry}};
        const unbal_table &bt = slot < 0 ? base.unbal : base.unbal_w[slot];
        // the rows: four per quarter octave at most (the PQ16 rows' bands), and base's within an unmeasured one
        const size_t cap_rows = 4 * nrows + bt.row.count, cap_more = (unbal_max_bands - 1) * 4 * nrows + bt.nmore + 255;
        uint64_t *ends = stack.take<uint64_t>(cap_rows);
        unbal_entry *ent = stack.take<unbal_entry>(cap_rows), *more = stack.take<unbal_entry>(cap_more);
        uint16_t *more_at = stack.take<uint16_t>(cap_rows);
        size_t niv = 0, nmore = 0;
        // A row up to `end` of nb bands (none: never in chunks), the previous one's interval when the same.
        auto emit = [&](uint64_t end, const unbal_entry *bd, unsigned nb) {
            unbal_entry first = nb ? bd[0] : never;
            first.more = uint8_t(nb ? nb - 1 : 0);
            if (niv && !std::memcmp(&ent[niv - 1], &first, sizeof first) &&
                (!first.more || !std::memcmp(more + more_at[niv - 1], bd + 1, first.more * sizeof(unbal_entry)))) {
                ends[niv - 1] = end;
                return;
            }
            ends[niv] = end, ent[niv] = first, more_at[niv] = uint16_t(nmore);
            for (unsigned k = 1; k < nb; ++k) more[nmore] = bd[k], more[nmore++].more = 0;
            ++niv;
        };
        double reps[max_rounds];
        auto sample = [&](uint64_t an, uint64_t bn, const unbal_entry &e, double ns) {
            if (!report) return;
            tune_sample s{false, tune_kind::unbal, an, bn, {}, ns, reps, rounds, {}, unbal_role(e), uint8_t(W)};
            report(ctx, s);
        };
        for (size_t ri = 0; ri < nrows; ++ri) {
            const uint64_t bn = rows[ri], last = ri + 1 < nrows ? rows[ri + 1] - 1 : inf;
            unsigned nr = 0;
            uint64_t ratios[sizeof unbal_ratios / sizeof unbal_ratios[0]];
            for (unsigned r : unbal_ratios)
                if (uint64_t(r) * bn <= unbal_an_cap) ratios[nr++] = r;
            unbal_entry pick = never;
            if ((o.unbal_rows_hi && bn > o.unbal_rows_hi) || (o.unbal_rows_lo && last < o.unbal_rows_lo)) {
                // base's rows within this one, unmeasured
                if (!bt.row.count) {
                    emit(last, nullptr, 0);
                    continue;
                }
                for (const unbal_entry *e = &query(bt.row, bn);; ++e) {
                    const size_t i = size_t(e - bt.row.data);
                    unbal_entry bd[256];
                    unsigned nb = 0;
                    if (e->ratio16 != UINT32_MAX) {
                        bd[nb++] = *e;
                        for (unsigned k = 0; k < e->more; ++k) bd[nb++] = bt.more[bt.more_at[i] + k];
                    }
                    const uint64_t top = bt.row.key[i] == UINT32_MAX ? inf : bt.row.key[i];
                    emit(sbn4::algo::min(top, last), bd, nb);
                    if (top >= last) break;
                }
                continue;
            }
            if (nr) {
                // The candidates at the largest ratio: the fastest per limb (the asymptote) is the row's kernel.
                const uint64_t an_big = ratios[nr - 1] * bn;
                double best = INFINITY;
                auto consider = [&](unbal_kernel k, unsigned m, unbal_team tm) {
                    one_entry[0] = {32, uint8_t(k), uint8_t(m), uint8_t(tm), 0};
                    mul_plan p;
                    if (!mul_query(size_t(an_big), size_t(bn), false, {0, W}, p, forced).ok()) return;
                    const bool blocked = mul_tier(p.tier) == mul_tier::blocked || (k == unbal_kernel::rows && mul_tier(p.tier) == mul_tier::basecase);
                    if (!blocked) return;
                    const double ns = unbal_time(stack, o, io, forced, W, an_big, bn, rounds, reps);
                    sample(an_big, bn, one_entry[0], ns);
                    if (ns < best) best = ns, pick = one_entry[0];
                };
                if (bn <= 16) consider(unbal_kernel::rows, 1, unbal_team::chunks);
                if (last <= core::u52_max_limbs) {
                    uint64_t prev_c = 0;
                    for (unsigned m : {2u, 4u, 8u, 16u, 32u, 64u, 128u, 255u}) {   // to the cap (2026-10-27: 32 was the pick at every short row)
                        const uint64_t c = sbn4::algo::min<uint64_t>(m * bn, core::u52_max_limbs);
                        if (c != prev_c) consider(unbal_kernel::u52, m, unbal_team::chunks);
                        prev_c = c;
                    }
                }
                for (unbal_team tm : {unbal_team::chunks, unbal_team::product}) {
                    if (tm == unbal_team::product && W == 1) continue;
                    if (bn >= 64 && bn <= 65536)
                        for (unsigned m : {2u, 4u, 8u}) consider(unbal_kernel::pq16, m, tm);   // caps of the kernel's m
                    if (bn >= 2048)
                        for (unsigned m : {2u, 4u, 8u}) consider(unbal_kernel::ntt48, m, tm);
                }
                // The kernel against the route by the total on the ratio grid: from the first ratio where it wins and
                // stays within the tolerance at every larger one.
                // u52 chunks: only the ratios past its range (within it the route takes one u52 product, mul_route.inc: the
                // two are the same call, and their noise set the threshold); winning at every one of them, from ratio 2
                // (2026-10-27: thresholds of 96-192 left an 2049-2303 x 11-12 to the basecase rows, 4x slower).
                // On a team the route takes a u52 row at every ratio (mul_route.inc route_mul): ratio 2, not timed.
                if (pick.kernel == uint8_t(unbal_kernel::u52) && W > 1) pick.ratio16 = 32;
                else if (pick.kernel != uint8_t(unbal_kernel::none)) {
                    one_entry[0] = pick;
                    pick.ratio16 = UINT32_MAX;
                    unsigned i0 = 0;
                    if (pick.kernel == uint8_t(unbal_kernel::u52) && W == 1)   // (on a team the chunks run in parallel)
                        while (i0 < nr && ratios[i0] * bn <= core::u52_max_limbs) ++i0;
                    double wt[sizeof unbal_ratios / sizeof unbal_ratios[0]], bt_[sizeof unbal_ratios / sizeof unbal_ratios[0]];
                    for (unsigned i = i0; i < nr; ++i) {
                        const uint64_t an = ratios[i] * bn;
                        wt[i] = unbal_time(stack, o, io, whole, W, an, bn, rounds, reps);
                        sample(an, bn, unbal_entry{0, 0, 1, 0, 0}, wt[i]);
                        bt_[i] = unbal_time(stack, o, io, forced, W, an, bn, rounds, reps);
                        sample(an, bn, one_entry[0], bt_[i]);
                    }
                    bool every = true;
                    for (unsigned i = nr; i-- > i0;) {
                        if (!(bt_[i] <= wt[i] * (1 + o.tolerance))) {
                            every = false;
                            break;
                        }
                        if (bt_[i] < wt[i]) pick.ratio16 = uint32_t(16 * ratios[i]);
                    }
                    uint32_t first_win = UINT32_MAX;   // the lowest coarse ratio where the kernel wins (the bands' start)
                    for (unsigned i = i0; i < nr && first_win == UINT32_MAX; ++i)
                        if (bt_[i] < wt[i]) first_win = uint32_t(16 * ratios[i]);
                    if (pick.ratio16 == UINT32_MAX) pick = never;
                    else pick.ratio16 = every && i0 ? 32 : sbn4::algo::max<uint32_t>(pick.ratio16, 32);
                    // PQ16: ratio bands (owner 2026-10-27: the chunks' m and the threshold by ratio band) on the
                    // 1/16-octave grid of ratios from half the lowest coarse ratio where the kernel wins to twice the
                    // coarse threshold and on to 64 (an within unbal_band_an; 2026-10-27: at bn 181 the chunks won by
                    // 2 % at 8 and 12, the threshold 32), at the row's 1/16-octave short sides, each its own row: per point the route by the
                    // total and the chunks of at most 2, 4, 8 bn (the same plan timed once); the bands those that stay
                    // within the tolerance of the point's fastest the longest (2026-10-27: one threshold and one m per
                    // quarter octave left 1.1-1.2x at 77936 x 9742, 311744 x 9742, 8192 x 215 against the fastest).
                    // Past the last point the row's m from the largest ratio.
                    if (o.unbal_dense && pick.kernel == uint8_t(unbal_kernel::pq16) && pick.ratio16 != UINT32_MAX) {
                        unbal_bands(stack, o, io, whole, forced, one_entry[0], W, pick, sbn4::algo::min(first_win, pick.ratio16), bn, last, ratios,
                                    nr, rounds, reps, sample, emit);
                        continue;
                    }
                }
            }
            emit(last, &pick, pick.ratio16 != UINT32_MAX ? 1 : 0);
        }
        (slot < 0 ? t.unbal : t.unbal_w[slot]) = {make_table<uint32_t>(stack, key_class(8), ends, ent, niv), more_at, more,
                                                  uint32_t(nmore)};
    }
    bytes = tuning_serialize(t, machine, out, cap);
    if (bytes > cap) {
        status r;
        r.c = code::insufficient;
        r.about = subject::memory_bytes;
        r.needed = bytes;
        r.limit = cap;
        return r;
    }
    return ok_status();
}


// ---- The cost-planned blocked products' tables (tune.hpp tune_costs; docs/design/unbalanced.md §14) ----

namespace {

constexpr uint64_t cost_an = uint64_t(6) << 20, cost_bn = uint64_t(1) << 21;   // (an + bn of kladder-v2's unbalanced shapes)

core::pq16_shape cost_shape(unsigned i) {
    const auto &g = gen::pq16_envelope_worst[i];
    return {g.nfull, g.branch, g.radix, false, core::pq16::Recipe(g.recipe), g.bits, g.balanced};
}

// The longest total the shape runs at every split (its digits within 2 nfull for any an + bn = T; the codec's caps).
uint64_t total_capacity(core::pq16_shape s) {
    uint64_t t;
    if (s.bits == 16 && !s.balanced) t = s.nfull / 2;
    else if (s.balanced) t = (2 * uint64_t(s.nfull) * s.bits - 1) / 64;
    else t = 2 * uint64_t(s.nfull) * s.bits / 64;
    if (s.balanced || s.bits > 16) t = sbn4::algo::min<uint64_t>(t, s.bits == 16 ? 262144 : 16384);
    return core::pq16_linear_capacity(s, sbn4::algo::max<uint64_t>(t / 2, 1)) ? t : 0;
}

// The frame layouts every cost is timed at, the median over them: the stack's take before the call (2026-10-28: one
// shape's 6-chunk loop took 57.9 us at one offset of its tables and spectrum from the operands and 41.1-43.3 us at 15
// others; at the tuner's one layout a few shapes' A came out 11-55 % high and folds won where they lost 6-15 %).
constexpr size_t cost_pads[3] = {64, 4096 + 5 * 64, 3 * 4096 + 13 * 64};
template <class Time> double cost_median(frame &stack, Time &&time) {
    double v[3];
    for (unsigned k = 0; k < 3; ++k) {
        frame_scope scope(stack);
        stack.take(cost_pads[k], 64);
        v[k] = time();
    }
    sbn4::algo::sort(v, v + 3);
    return v[1];
}

// By a chunk's total, the shape of least metric (INFINITY: not a candidate) among those whose ring holds the total at
// every split (an interval per capacity, from the previous one); none beyond every ring.
key_table<uint32_t, uint32_t> holder_table(frame &stack, const double *metric, unsigned ns) {
    unsigned *order = stack.take<unsigned>(ns);
    uint64_t *tcap = stack.take<uint64_t>(ns);
    unsigned no = 0;
    for (unsigned i = 0; i < ns; ++i)
        if (metric[i] < INFINITY && (tcap[i] = total_capacity(cost_shape(i)))) order[no++] = i;
    sbn4::algo::sort(order, order + no, [&](unsigned a, unsigned b) { return tcap[a] < tcap[b]; });
    uint64_t he[512];
    uint32_t hd[512];
    size_t nh = 0;
    for (unsigned k = 0; k < no && nh + 1 < 512; ++k) {
        if (k + 1 < no && tcap[order[k + 1]] == tcap[order[k]]) continue;   // the last of equal capacities ends the interval
        unsigned pick = order[k];
        double v = INFINITY;
        for (unsigned m = 0; m < no; ++m)   // every shape holding the totals up to tcap[order[k]]
            if (tcap[order[m]] >= tcap[order[k]] && metric[order[m]] < v) v = metric[order[m]], pick = order[m];
        if (nh && hd[nh - 1] == pick) he[nh - 1] = tcap[order[k]];
        else he[nh] = tcap[order[k]], hd[nh++] = pick;
    }
    he[nh] = inf, hd[nh++] = 0xffffffffu;   // beyond every ring: none
    return make_table<uint32_t>(stack, key_class(8), he, hd, nh);
}

// tune's protocol for one call (an untimed call before each sample, a sample calibrated to o.sample_ns, the median).
template <class Call> double cost_time(const tune_options &o, unsigned rounds, double *reps, Call &&call) {
    call();
    double t0 = now_ns();
    call();
    const size_t k = sbn4::algo::max<size_t>(sbn4::algo::max(o.min_calls, 1u), size_t(o.sample_ns / sbn4::algo::max(now_ns() - t0, 1.0)));
    double v[max_rounds];
    for (unsigned r = 0; r < rounds; ++r) {
        call();
        t0 = now_ns();
        for (size_t i = 0; i < k; ++i) call();
        reps[r] = v[r] = (now_ns() - t0) / double(k);
    }
    sbn4::algo::sort(v, v + rounds);
    return v[rounds / 2];
}

// A loop's chunk cost and the rest from its times at qx and qy chunks, timed in alternation by tune's protocol (each
// round both, the order alternating; 2026-10-28: a folded loop's 2-chunk rounds ran 18.4-24.4 us while its 6-chunk
// ones held, and the difference of the two medians put its chunk 27 % low): per round A = (Ty - Tx) / (qy - qx),
// F = Tx - qx A, each the median over the rounds.
template <class Two, class Six> void cost_loop(const tune_options &o, unsigned rounds, unsigned qx, unsigned qy, Two &&two,
                                               Six &&six, double &A, double &F, double *t2, double *t6) {
    two(), six();
    double t0 = now_ns();
    two();
    const size_t k2 = sbn4::algo::max<size_t>(sbn4::algo::max(o.min_calls, 1u), size_t(o.sample_ns / sbn4::algo::max(now_ns() - t0, 1.0)));
    t0 = now_ns();
    six();
    const size_t k6 = sbn4::algo::max<size_t>(sbn4::algo::max(o.min_calls, 1u), size_t(o.sample_ns / sbn4::algo::max(now_ns() - t0, 1.0)));
    double a[max_rounds], f[max_rounds];
    for (unsigned r = 0; r < rounds; ++r) {
        for (unsigned j = 0; j < 2; ++j) {
            if ((r + j) % 2 == 0) {
                two();
                t0 = now_ns();
                for (size_t i = 0; i < k2; ++i) two();
                t2[r] = (now_ns() - t0) / double(k2);
            } else {
                six();
                t0 = now_ns();
                for (size_t i = 0; i < k6; ++i) six();
                t6[r] = (now_ns() - t0) / double(k6);
            }
        }
        a[r] = (t6[r] - t2[r]) / double(qy - qx), f[r] = t2[r] - double(qx) * a[r];
    }
    sbn4::algo::sort(a, a + rounds);
    sbn4::algo::sort(f, f + rounds);
    A = a[rounds / 2], F = f[rounds / 2];
}

}  // namespace

size_t tune_costs_stack_bytes() noexcept {
    return (cost_an + cost_bn + cost_an + cost_bn + 64) * sizeof(limb) + 3 * 64 + (size_t(64) << 20);
}

status tune_costs(frame &stack, const tune_options &o, const tuning &base, const char *machine, void *out, size_t cap,
                  size_t &bytes, tune_report report, void *ctx) noexcept {
    frame_scope scope(stack);
    const unsigned rounds = sbn4::algo::min<unsigned>(sbn4::algo::max(o.rounds, 1u), max_rounds);
    buffers io{stack.take<limb>(cost_an), stack.take<limb>(cost_bn), stack.take<limb>(cost_an + cost_bn)};
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (uint64_t i = 0; i < cost_an; ++i) x ^= x << 13, x ^= x >> 7, x ^= x << 17, io.a[i] = x;
    for (uint64_t i = 0; i < cost_bn; ++i) x ^= x << 13, x ^= x >> 7, x ^= x << 17, io.b[i] = x;
    const exec e{stack, team_view{}};
    double reps[max_rounds];
    auto sample = [&](uint64_t an, uint64_t bn, core::pq16_shape s, uint8_t role, unsigned q, double ns, unsigned width = 1) {
        if (!report) return;
        tune_sample t{false, tune_kind::cost, an, bn, s, ns, reps, rounds, {}, role, uint8_t(width), uint8_t(sbn4::algo::min(q, 255u))};
        report(ctx, t);
    };
    // base without the unbalanced routes, the cost planner and the short-side bound: every product by its total
    static const uint16_t one_prefix[1] = {0};
    static const uint32_t one_key[3] = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
    static const uint32_t none[1] = {0};
    tuning whole = base;
    whole.unbal = {};
    for (auto &w : whole.unbal_w) w = {};
    whole.bcost = {};
    whole.mul.short_side = {uint16_t(key_class(short_a_lo)), 1, 1, 4, 4, one_prefix, one_key, none};
    // A shape's blocked loop at 2 and 6 chunks of c limbs beside bn (cost_loop), the median of A and of F over the frame
    // layouts; the samples the two loops' medians.
    double t2[max_rounds], t6[max_rounds];
    auto loop_costs = [&](core::pq16_shape s, uint64_t bn, uint64_t c, uint8_t role, bool &ran, double &A, double &F) {
        double a[3], f[3], s2[3], s6[3];
        for (unsigned k = 0; k < 3; ++k) {
            frame_scope scope(stack);
            stack.take(cost_pads[k], 64);
            cost_loop(o, rounds, 2, 6,
                      [&] { ran = mul_blocked_on(e, io.r, io.a, size_t(2 * c), io.b, size_t(bn), s, 2, whole) && ran; },
                      [&] { ran = mul_blocked_on(e, io.r, io.a, size_t(6 * c), io.b, size_t(bn), s, 6, whole) && ran; }, a[k], f[k],
                      t2, t6);
            sbn4::algo::sort(t2, t2 + rounds), sbn4::algo::sort(t6, t6 + rounds);
            s2[k] = t2[rounds / 2], s6[k] = t6[rounds / 2];
        }
        sbn4::algo::sort(a, a + 3), sbn4::algo::sort(f, f + 3), sbn4::algo::sort(s2, s2 + 3), sbn4::algo::sort(s6, s6 + 3);
        A = a[1], F = f[1];
        std::memcpy(reps, t2, rounds * sizeof(double));
        sample(2 * c, bn, s, role, 2, s2[1]);
        std::memcpy(reps, t6, rounds * sizeof(double));
        sample(6 * c, bn, s, role, 6, s6[1]);
    };
    const unsigned ns = gen::pq16_envelope_count;
    // With a team (version 17): the team widths only, base's other tables kept (its serial planner's shapes, frontier
    // and range). Per width of tune_widths within the team (o.unbal_width: that one alone; the width-16 class keeps its
    // width table: bench/runs/2026-10-28_more), per shape the serial planner priced: its loop at bn = ring / 6 with whole
    // chunks per rank at w and 2 w chunks (a round = T2w - Tw, the rest Tw - a round), chunks at 31/32 of the capacity
    // (at most what the buffers hold); the holder by a chunk's total; the route by the total on those ranks 1/16 inside
    // each piece (the serial pieces). One frame layout each.
    if (o.team.t && o.team.width >= 2) {
        if (!base.bcost.nshape) {   // (the team's planner takes the serial one's frontier and range)
            status r;
            r.c = code::unsupported;
            return r;
        }
        tuning t = base;
        double ta[max_rounds], tb[max_rounds];
        for (unsigned k = 0; k < 3; ++k) {
            const unsigned w = tune_widths[k];
            if (w > o.team.width || (o.unbal_width && o.unbal_width != w)) continue;
            const exec ew{stack, team_part(o.team, 0, w)};
            blocked_team_cost *tcs = stack.take<blocked_team_cost>(ns);
            double *mr = stack.take<double>(ns);
            for (unsigned i = 0; i < ns; ++i) {
                tcs[i] = {0, 0};
                mr[i] = INFINITY;
                if (!base.bcost.shape[i].apply_ns) continue;
                const core::pq16_shape s = cost_shape(i);
                const uint64_t L = core::pq16_ring_limbs(s), bn = sbn4::algo::max<uint64_t>(L / 6, 1);
                const uint64_t cap = core::pq16_linear_capacity(s, bn), c = sbn4::algo::min<uint64_t>(cap - cap / 32, cost_an / (2 * w));
                if (c < bn || bn > cost_bn) continue;
                bool ran = true;
                double A = 0, F = 0;
                {
                    frame_scope scope(stack);
                    stack.take(cost_pads[0], 64);
                    cost_loop(o, rounds, w, 2 * w,
                              [&] { ran = mul_blocked_team_on(ew, io.r, io.a, size_t(w * c), io.b, size_t(bn), i, w, w, whole) && ran; },
                              [&] { ran = mul_blocked_team_on(ew, io.r, io.a, size_t(2 * w * c), io.b, size_t(bn), i, 2 * w, w, whole) && ran; },
                              A, F, ta, tb);
                }
                std::memcpy(reps, ta, rounds * sizeof(double));
                sbn4::algo::sort(ta, ta + rounds);
                sample(w * c, bn, s, 5, w, ta[rounds / 2], w);
                std::memcpy(reps, tb, rounds * sizeof(double));
                sbn4::algo::sort(tb, tb + rounds);
                sample(2 * w * c, bn, s, 5, 2 * w, tb[rounds / 2], w);
                if (!ran || !(A > 0)) continue;
                const double round = A * w, rest = sbn4::algo::max(F, 0.02 * round);   // a round of w chunks, the rest
                tcs[i] = {uint32_t(std::lround(round)), uint32_t(std::lround(rest))};
                mr[i] = round + rest / 3;
            }
            const key_table<uint32_t, uint32_t> rh = holder_table(stack, mr, ns);
            // the route by the total on these ranks
            const uint64_t t_lo = sbn4::algo::max<uint64_t>(base.mul.first_total, 3 * tune_bcost_bn_lo), t_hi = cost_an;
            const size_t max_pieces = 1024;
            uint64_t *pe = stack.take<uint64_t>(max_pieces);
            cost_line *pd = stack.take<cost_line>(max_pieces);
            size_t np = 0;
            auto w_at = [&](uint64_t tt) {
                const uint64_t bn = sbn4::algo::max<uint64_t>(tt / 4, 1), an = tt - bn;
                frame_scope scope(stack);
                stack.take(cost_pads[0], 64);
                const double v = cost_time(o, rounds, reps, [&] { (void)mul_fresh(ew, io.r, io.a, size_t(an), io.b, size_t(bn), false, whole); });
                sample(an, bn, {}, 7, 0, v, w);
                return v;
            };
            for (uint64_t lo = t_lo; lo <= t_hi && np + 1 < max_pieces;) {
                const tune_entry &en = tune_lookup(base.mul, lo);
                uint64_t hi = base.mul.total.key[&en - base.mul.total.data];
                hi = hi == UINT32_MAX ? t_hi : sbn4::algo::min<uint64_t>(hi, t_hi);
                int j = int(std::floor(std::log2(double(lo)) * 8));
                while (uint64_t(std::llround(std::exp2(j / 8.0))) <= lo) ++j;
                const uint64_t oct = uint64_t(std::llround(std::exp2(j / 8.0)));
                if (oct - 1 < hi) hi = oct - 1;
                const uint64_t d = (hi - lo) / 16, tl = lo + d, th = hi - d;
                const double wl = w_at(tl), wh = th > tl ? w_at(th) : wl;
                const double per = th > tl ? sbn4::algo::max(0.0, (wh - wl) / double(th - tl)) : 0.0;
                pd[np] = {float(wl - per * double(tl)), float(per)};
                pe[np++] = hi;
                lo = hi + 1;
            }
            pe[np - 1] = inf;
            t.bcost_w[k] = {tcs, w, rh, make_table<uint32_t>(stack, key_class(8), pe, pd, np)};
        }
        bytes = tuning_serialize(t, machine, out, cap);
        if (bytes > cap) {
            status r;
            r.c = code::insufficient;
            r.about = subject::memory_bytes;
            r.needed = bytes;
            r.limit = cap;
            return r;
        }
        return ok_status();
    }
    // The shapes' costs: the blocked loop at bn = ring / 6 with chunks at capacity, at 2 and 6 chunks.
    blocked_shape_cost *sc = stack.take<blocked_shape_cost>(ns);
    for (unsigned i = 0; i < ns; ++i) {
        sc[i] = {0, 0};
        const core::pq16_shape s = cost_shape(i);
        const uint64_t L = core::pq16_ring_limbs(s), bn = sbn4::algo::max<uint64_t>(L / 6, 1);
        const uint64_t cap = core::pq16_linear_capacity(s, bn), c = cap - cap / 32;   // (off the full ring's edge)
        if (c < bn || 6 * c > cost_an || bn > cost_bn) continue;
        bool ran = true;
        double A = 0, F = 0;
        loop_costs(s, bn, c, 0, ran, A, F);
        F = sbn4::algo::max(F, 0.02 * A);
        if (!ran || !(A > 0)) continue;
        sc[i] = {uint32_t(std::lround(A)), uint32_t(std::lround(F))};
    }
    // The short product's cost (a folded chunk's low limbs; version 15): the k x k mullo on the 1/8-octave grid of k from
    // 8 to the deepest fold (the largest ring / fold_deficit_div), a line per piece between grid points (the first and
    // the last extended).
    const unsigned max_mlo = 8 * 16;
    uint64_t *me = stack.take<uint64_t>(max_mlo);
    cost_line *md = stack.take<cost_line>(max_mlo);
    size_t nm = 0;
    {
        uint64_t pk = 0;
        double pm = 0;
        for (int j = 24; nm + 1 < max_mlo; ++j) {
            const uint64_t k = uint64_t(std::llround(std::exp2(j / 8.0)));
            if (k == pk) continue;
            if (k > (uint64_t(1) << 18) / fold_deficit_div) break;
            const double m = cost_median(stack, [&] {
                return cost_time(o, rounds, reps, [&] { mullo(e, io.r, io.a, size_t(k), io.b, size_t(k), size_t(k), whole); });
            });
            sample(k, k, {}, 3, 0, m);
            const double per = pk ? sbn4::algo::max(0.0, (m - pm) / double(k - pk)) : 0.0;
            md[nm] = {float(m - per * double(k)), float(per)};
            me[nm++] = k;
            pk = k, pm = m;
        }
        me[nm - 1] = inf;
    }
    auto mullo_at = [&](uint64_t k) {
        size_t j = 0;
        while (me[j] < k) ++j;
        return sbn4::algo::max(0.0, double(md[j].base) + double(md[j].per_limb) * double(k));
    };
    // The folded chunks (version 15): per priced shape with a fold range, its blocked loop at bn = ring / 6 with chunks of
    // total ring + ring / 16 (their low ring / 16 limbs by the short product), at 2 and 6 chunks; a chunk's cost less its
    // short product's is the shape's base; the window up to min(the fold range's end, ring + ring / fold_deficit_div).
    blocked_fold_cost *fc = stack.take<blocked_fold_cost>(ns);
    for (unsigned i = 0; i < ns; ++i) {
        fc[i] = {0, 0, 0, 0};
        uint64_t lo = 0, hi = 0;
        const core::pq16_shape s = cost_shape(i);
        if (!sc[i].apply_ns || !core::pq16_fold_range(s, lo, hi)) continue;
        const uint64_t L = core::pq16_ring_limbs(s), top = sbn4::algo::min<uint64_t>(hi, L + L / fold_deficit_div);
        const uint64_t bn = sbn4::algo::max<uint64_t>(L / 6, 1), k = sbn4::algo::min<uint64_t>(L / 16, top > L ? (top - L) / 2 : 0);
        const uint64_t c = L + k - bn;
        if (k < 2 || 6 * c > cost_an || bn > cost_bn) continue;
        bool ran = true;
        double A = 0, F = 0;
        loop_costs(s, bn, c, 2, ran, A, F);
        if (!ran || !(A > 0)) continue;
        // a folded chunk is the ring's product and more: its base at least the shape's direct chunk
        fc[i] = {uint32_t(std::lround(sbn4::algo::max(A - mullo_at(k), double(sc[i].apply_ns)))), uint32_t(L), uint32_t(top), 0};
    }
    // The fold holder: by a chunk's total, the folded shape of least base + short product + F / 3 whose window holds it;
    // the windows' ends and the 1/32-octave grid cut the totals, each interval priced at its middle.
    const size_t max_ev = 2 * size_t(ns) + 32 * 20;
    uint64_t *ev = stack.take<uint64_t>(max_ev + 1);
    size_t nev = 0;
    uint64_t ev_top = 0;
    for (unsigned i = 0; i < ns; ++i)
        if (fc[i].base_ns) ev[nev++] = fc[i].ring + 1, ev[nev++] = fc[i].fold_hi, ev_top = sbn4::algo::max<uint64_t>(ev_top, fc[i].fold_hi);
    for (int j = 256; nev < max_ev; ++j) {   // from 2^8
        const uint64_t g = uint64_t(std::llround(std::exp2(j / 32.0)));
        if (g >= ev_top) break;
        ev[nev++] = g;
    }
    sbn4::algo::sort(ev, ev + nev);
    nev = size_t(sbn4::algo::unique(ev, ev + nev) - ev);
    uint64_t *ge = stack.take<uint64_t>(nev + 1);
    uint32_t *gd = stack.take<uint32_t>(nev + 1);
    size_t ngh = 0;
    for (size_t j = 0; j <= nev; ++j) {   // (ev[j - 1], ev[j]]; the first and the one past the last hold none
        uint32_t pick = 0xffffffffu;
        if (j && j < nev) {
            const uint64_t a = ev[j - 1] + 1, b = ev[j], mid = (a + b) / 2;
            double v = INFINITY;
            for (unsigned i = 0; i < ns; ++i) {
                const blocked_fold_cost &f = fc[i];
                if (!f.base_ns || uint64_t(f.ring) + 2 > a || f.fold_hi < b) continue;
                const double w = f.base_ns + mullo_at(mid - f.ring) + sc[i].forward_ns / 3.0;
                if (w < v) v = w, pick = i;
            }
        }
        const uint64_t end = j < nev ? ev[j] : inf;
        if (ngh && gd[ngh - 1] == pick) ge[ngh - 1] = end;
        else ge[ngh] = end, gd[ngh++] = pick;
    }
    // The frontier: on the 1/32-octave grid of bn, the 4 priced shapes of least A / capacity; a grid point's interval
    // up to the next one (the first from bn 8, the last open), equal neighbours merged.
    const unsigned max_grid = 32 * 20;
    uint64_t *gb = stack.take<uint64_t>(max_grid), *fe = stack.take<uint64_t>(max_grid);
    blocked_frontier *gf = stack.take<blocked_frontier>(max_grid), *fd = stack.take<blocked_frontier>(max_grid);
    unsigned ng = 0;
    for (unsigned j = 0; ng < max_grid; ++j) {
        const uint64_t b = uint64_t(std::llround(tune_bcost_bn_lo * std::exp2(j / 32.0)));
        if (b > tune_bcost_bn_hi) break;
        if (ng && b == gb[ng - 1]) continue;
        // per band of capacity (below 2 b, 2-4 b, 4-8 b, 8 b and more) its shape of least A / capacity, the bands' in
        // order of it (the first: the tangent). 2026-10-27: the 4 least overall at bn 140-240 were rings of 1536-3072
        // in 2-4 chunks, within 1 % per limb of rings of 608-1216 whose 5-12 chunks filled them (1.09-1.12x).
        blocked_frontier f{{0xff, 0xff, 0xff, 0xff}, 0};
        double best[blocked_frontier_width];
        unsigned pick[blocked_frontier_width];
        for (unsigned k = 0; k < blocked_frontier_width; ++k) best[k] = INFINITY, pick[k] = 0xff;
        for (unsigned i = 0; i < ns; ++i) {
            if (!sc[i].apply_ns) continue;
            const uint64_t u = core::pq16_linear_capacity(cost_shape(i), b);
            if (!u) continue;
            const double slope = double(sc[i].apply_ns) / double(u);
            const unsigned band = u < 2 * b ? 0 : u < 4 * b ? 1 : u < 8 * b ? 2 : 3;
            if (slope < best[band]) best[band] = slope, pick[band] = i;
        }
        for (unsigned n = 0; n < blocked_frontier_width; ++n) {   // the bands by slope
            unsigned k = blocked_frontier_width;
            for (unsigned m = 0; m < blocked_frontier_width; ++m)
                if (pick[m] != 0xff && (k == blocked_frontier_width || best[m] < best[k])) k = m;
            if (k == blocked_frontier_width) break;
            f.shape[n] = uint8_t(pick[k]);
            pick[k] = 0xff;
        }
        gb[ng] = b, gf[ng++] = f;
    }
    auto merge = [&] {   // neighbours of the same shapes and prefilter merged
        size_t n = 0;
        for (unsigned j = 0; j < ng; ++j) {
            const uint64_t end = j + 1 < ng ? gb[j + 1] - 1 : inf;
            if (n && !std::memcmp(fd[n - 1].shape, gf[j].shape, sizeof gf[j].shape) && fd[n - 1].ratio16 == gf[j].ratio16)
                fe[n - 1] = end;
            else fe[n] = end, fd[n++] = gf[j];
        }
        return n;
    };
    size_t nf = merge();
    // The holder: by a chunk's total, the cheapest (A + F / 3) priced shape whose ring holds it at every split.
    double *metric = stack.take<double>(ns);
    for (unsigned i = 0; i < ns; ++i) metric[i] = sc[i].apply_ns ? sc[i].apply_ns + sc[i].forward_ns / 3.0 : INFINITY;
    const key_table<uint32_t, uint32_t> holder = holder_table(stack, metric, ns);
    // The route by the total: a line per piece (its intervals cut at every 1/8 octave), from both ends.
    const uint64_t t_lo = sbn4::algo::max<uint64_t>(base.mul.first_total, 3 * tune_bcost_bn_lo), t_hi = cost_an;
    const size_t max_pieces = 1024;
    uint64_t *pe = stack.take<uint64_t>(max_pieces);
    cost_line *pd = stack.take<cost_line>(max_pieces);
    size_t np = 0;
    auto w_at = [&](uint64_t t) {
        const uint64_t bn = sbn4::algo::max<uint64_t>(t / 4, 1), an = t - bn;
        const double v = cost_median(stack, [&] {
            return cost_time(o, rounds, reps, [&] { (void)mul_fresh(e, io.r, io.a, size_t(an), io.b, size_t(bn), false, whole); });
        });
        sample(an, bn, {}, 1, 0, v);
        return v;
    };
    for (uint64_t lo = t_lo; lo <= t_hi && np + 1 < max_pieces;) {
        const tune_entry &en = tune_lookup(base.mul, lo);
        uint64_t hi = base.mul.total.key[&en - base.mul.total.data];
        hi = hi == UINT32_MAX ? t_hi : sbn4::algo::min<uint64_t>(hi, t_hi);
        int j = int(std::floor(std::log2(double(lo)) * 8));   // the next 1/8-octave point above lo starts a piece
        while (uint64_t(std::llround(std::exp2(j / 8.0))) <= lo) ++j;
        const uint64_t oct = uint64_t(std::llround(std::exp2(j / 8.0)));
        if (oct - 1 < hi) hi = oct - 1;
        // 1/16 of the piece inside its ends (2026-10-27: at a ring's last total, 8704, the route took 53.9 us for
        // 42.7 us at 8705 and 38 us at 8689; the line through it put the whole piece 30 % high and chunks won there)
        const uint64_t d = (hi - lo) / 16, tl = lo + d, th = hi - d;
        const double wl = w_at(tl), wh = th > tl ? w_at(th) : wl;
        const double per = th > tl ? sbn4::algo::max(0.0, (wh - wl) / double(th - tl)) : 0.0;
        pd[np] = {float(wl - per * double(tl)), float(per)};
        pe[np++] = hi;
        lo = hi + 1;
    }
    pe[np - 1] = inf;
    // The NTT48 chunks (version 16): per row its loop at c = 2^(j/2) bn (the row's bn), at 2 and 3 chunks in alternation,
    // at one frame layout (chunks of 0.1-2 M limbs: tens of pages each); the rows by bn, none below the first.
    const unsigned nr = tune_bcost_ntt_rows;
    blocked_ntt_row *rows = stack.take<blocked_ntt_row>(nr);
    uint64_t *re = stack.take<uint64_t>(nr + 1);
    uint32_t *rd = stack.take<uint32_t>(nr + 1);
    re[0] = tune_bcost_ntt_lo - 1, rd[0] = 0xffffffffu;
    for (unsigned i = 0; i < nr; ++i) {
        blocked_ntt_row &row = rows[i];
        row = {};
        const uint64_t bn = uint64_t(std::llround(tune_bcost_ntt_lo * std::exp2(i / 2.0)));
        row.bn = uint32_t(bn);
        for (unsigned j = 0; j < blocked_ntt_ratios && bn <= cost_bn; ++j) {
            const uint64_t c = uint64_t(std::llround(double(bn) * std::exp2(j / 2.0)));
            if (3 * c > cost_an) break;
            bool ran = true;
            double A = 0, F = 0;
            {
                frame_scope scope(stack);
                stack.take(cost_pads[0], 64);
                cost_loop(o, rounds, 2, 3,
                          [&] { ran = mul_blocked_ntt48_on(e, io.r, io.a, size_t(2 * c), io.b, size_t(bn), 2, whole) && ran; },
                          [&] { ran = mul_blocked_ntt48_on(e, io.r, io.a, size_t(3 * c), io.b, size_t(bn), 3, whole) && ran; }, A,
                          F, t2, t6);
            }
            std::memcpy(reps, t2, rounds * sizeof(double));
            sbn4::algo::sort(t2, t2 + rounds);
            sample(2 * c, bn, {}, 4, 2, t2[rounds / 2]);
            std::memcpy(reps, t6, rounds * sizeof(double));
            sbn4::algo::sort(t6, t6 + rounds);
            sample(3 * c, bn, {}, 4, 3, t6[rounds / 2]);
            if (!ran || !(A > 0)) break;
            row.apply[j] = float(A / double(c));
            row.forward[j] = float(sbn4::algo::max(F, 0.02 * A) / double(c + bn));
        }
        re[i + 1] = i + 1 < nr ? uint64_t(std::llround(tune_bcost_ntt_lo * std::exp2((i + 1) / 2.0))) - 1 : inf;
        rd[i + 1] = i;
    }
    tuning t = base;
    const key_table<uint32_t, cost_line> lines = make_table<uint32_t>(stack, key_class(8), pe, pd, np);
    t.bcost = {sc, ns, tune_bcost_bn_lo, tune_bcost_bn_hi, make_table<uint32_t>(stack, key_class(8), fe, fd, nf), holder, lines,
               fc, make_table<uint32_t>(stack, key_class(8), ge, gd, ngh), make_table<uint32_t>(stack, key_class(8), me, md, nm),
               rows, nr, make_table<uint32_t>(stack, key_class(8), re, rd, nr + 1)};
    // The planning a blocked call adds (its query against the route by the total's, 2026-10-27: ~170 ns, 5-9 % of the
    // 3-5 us products at bn 140-256 the planner then blocked): measured where these tables block, into every F.
    {
        double ex[8];
        unsigned nex = 0;
        for (uint64_t b : {100u, 160u, 300u, 1000u, 3000u, 10000u}) {
            for (int i = 32; i <= 96 && nex < 8; ++i) {
                const uint64_t an = uint64_t(std::llround(double(b) * std::exp2(i / 16.0)));
                if (route_mul(size_t(an), size_t(b), false, t) != mul_tier::blocked) continue;
                double tq[2];
                for (int k = 0; k < 2; ++k) {
                    const tuning &tu = k ? whole : t;
                    mul_plan p;
                    double v[5];
                    for (unsigned r = 0; r < 5; ++r) {
                        const double t0 = now_ns();
                        for (unsigned c = 0; c < 2000; ++c) (void)mul_query(size_t(an), size_t(b), false, {}, p, tu);
                        v[r] = (now_ns() - t0) / 2000;
                    }
                    sbn4::algo::sort(v, v + 5);
                    tq[k] = v[2];
                }
                ex[nex++] = sbn4::algo::max(0.0, tq[0] - tq[1]);
                break;
            }
        }
        sbn4::algo::sort(ex, ex + nex);
        const double plan_ns = nex ? ex[nex / 2] : 0;
        for (unsigned i = 0; i < ns; ++i)
            if (sc[i].apply_ns) sc[i].forward_ns += uint32_t(std::lround(plan_ns));
    }
    // The prefilter: per grid point, the least 1/16-octave ratio (2 .. 64) at which the planner (these tables, no
    // prefilter) chooses chunks at the point and at its interval's end (the next point's less one), a step lower; none:
    // 64. Kept per grid point (2026-10-28: the least over a merged interval, two steps lower, priced 3-5 us products at
    // bn 140-170 the planner then left to the route by the total, 100 ns or 2.5-4 % each).
    for (unsigned j = 0; j < ng; ++j) {
        uint32_t r16 = 16 * 64;
        const uint64_t ends[2] = {gb[j], j + 1 < ng ? gb[j + 1] - 1 : gb[j]};
        for (uint64_t b : ends)
            for (int i = 16; i <= 96; ++i) {
                const uint64_t an = uint64_t(std::llround(double(b) * std::exp2(i / 16.0)));
                if (an > cost_an) break;
                if (route_mul(size_t(an), size_t(b), false, t) == mul_tier::blocked) {
                    r16 = sbn4::algo::min(r16, uint32_t(16 * std::exp2((i - 1) / 16.0)));
                    break;
                }
            }
        gf[j].ratio16 = sbn4::algo::max<uint32_t>(r16, 32);
    }
    nf = merge();
    t.bcost.frontier = make_table<uint32_t>(stack, key_class(8), fe, fd, nf);
    // the NTT48 rows' prefilter likewise (their bn past the frontier's; at and below it the frontier's is asked)
    for (unsigned i = 0; i < nr; ++i) {
        uint32_t r16 = 16 * 64;
        const uint64_t lo = uint64_t(std::llround(tune_bcost_ntt_lo * std::exp2(i / 2.0)));
        const uint64_t ends[2] = {lo, re[i + 1] == inf ? lo + lo / 2 : re[i + 1]};
        for (uint64_t b : ends)
            for (int k = 16; k <= 96; ++k) {
                const uint64_t an = uint64_t(std::llround(double(b) * std::exp2(k / 16.0)));
                if (an > cost_an) break;
                if (route_mul(size_t(an), size_t(b), false, t) == mul_tier::blocked) {
                    r16 = sbn4::algo::min(r16, uint32_t(16 * std::exp2((k - 1) / 16.0)));
                    break;
                }
            }
        rows[i].ratio16 = sbn4::algo::max<uint32_t>(r16, 32);
    }
    bytes = tuning_serialize(t, machine, out, cap);
    if (bytes > cap) {
        status r;
        r.c = code::insufficient;
        r.about = subject::memory_bytes;
        r.needed = bytes;
        r.limit = cap;
        return r;
    }
    return ok_status();
}

}  // namespace sbn4::plan
