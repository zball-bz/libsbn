// SPDX-License-Identifier: LGPL-3.0-or-later
#include "plan/mulmid.hpp"
#include "common/query_count.hpp"
#include "core/pq16/pq16.hpp"
#include "core/u52/u52.hpp"
#include "core/word.hpp"
#include "plan/fold.hpp"
#include "plan/ntt48.hpp"
#include "team/team.hpp"
#include "common/algo.hpp"
#include <cstring>

namespace sbn4::plan {

using core::limb;

namespace {

// A route: the tier, for pq16_ring the shape and the ranks its ring runs on, for ntt48_ring and ntt48_middle the primes.
struct mid_route {
    mulmid_tier tier;
    core::pq16_shape shape;
    unsigned np;
    unsigned width;
};

// The S tier (an >= bn): the basecase band to the bound, u52 above it where it runs (docs/design/mulmid.md §4).
// Up to 16 limbs the basecase (sbn4::mulmid's inline path): register windows from bn = 3, else the whole product.
mulmid_tier small_tier(size_t an, size_t bn, unsigned basecase_bn) noexcept {
    return an > 16 && bn > basecase_bn && core::mulmid_u52_supported(an, bn) ? mulmid_tier::u52 : mulmid_tier::basecase;
}

unsigned basecase_bound(const tuning &tu) noexcept {
    return tu.mulmid.key.count ? tu.mulmid.basecase_bn : mulmid_basecase_bn_default;
}

// The window error of a tier (docs/proofs/mulmid-error.md).
void set_error(mulmid_plan &p, mulmid_tier t, size_t bn) noexcept {
    switch (t) {
    case mulmid_tier::basecase: p.c_min = bn <= 3 ? 0 : -1, p.c_max = 0; break;
    case mulmid_tier::u52: p.c_min = -1, p.c_max = 0; break;
    case mulmid_tier::pq16_ring:
    case mulmid_tier::ntt48_ring: p.c_min = 0, p.c_max = 1; break;
    case mulmid_tier::pq16_fold: p.c_min = -1, p.c_max = 1; break;
    case mulmid_tier::ntt48_middle:
    case mulmid_tier::ntt48_middle_bailey: p.c_min = -1, p.c_max = 0; break;
    case mulmid_tier::full: p.c_min = p.c_max = 0; break;
    }
}

// The width class of a middle product of key k with `threads` ranks: none below team_min_total, else the widest of
// mulmid_widths within threads (its PQ16 rings on at most 8: the product's split widths).
constexpr unsigned mid_threads(unsigned threads) noexcept {
    return threads < 1 ? 1 : threads >= 16 ? 16 : threads;
}
constexpr unsigned mid_width(uint64_t k, unsigned threads) noexcept {
    return k < team_min_total || threads < 2 ? 1 : threads >= 16 ? 16 : threads >= 8 ? 8 : threads >= 4 ? 4 : 2;
}
constexpr unsigned pq16_width(unsigned w) noexcept { return w > 8 ? 8 : w; }

// Non-power-of-two routing for NTT48 middle and ring tiers:
// - Bailey uses all rule_threads (already capped at <= 16 by mid_threads to avoid SMT regressions on 16C/32T),
//   except W9..15 stay on W8 until an >= 1M so fill-first 8+k ladders (including fp_inv/div/sqrt) never regress
//   below 1M from cross-CCD traffic between 1-CCD steps.
// - Dual-CCD widths (W9..16) keep the table's Flat W8 / Bailey split; direct callers requesting width >= 2 * np
//   still use DualFlatTeamRun.
// - Single-CCD non-po2 widths (W3, W5..7) match prime count to width up to an <= 400000 and promote to Bailey above.
// - Stored-spectrum plans (for_spectrum) keep the table's Flat/Bailey split without non-po2 Bailey promotion.
mid_route ntt48_mid_route(size_t an, mulmid_tier tier, unsigned np, unsigned e_width, unsigned w,
                          unsigned rule_threads, bool for_spectrum) noexcept {
    if (w <= 1 || rule_threads <= 1) return {tier, {}, np, e_width ? e_width : 1u};
    if (tier == mulmid_tier::ntt48_middle_bailey) {
        const unsigned bw = (rule_threads >= 9 && rule_threads < 16 && an < 1048576) ? w : rule_threads;
        return {tier, {}, np, e_width ? e_width : bw};
    }
    if (for_spectrum) {
        if (rule_threads >= 5 && rule_threads <= 7 && an <= 400000) return {tier, {}, rule_threads, rule_threads};
        if (rule_threads == 3 && an <= 400000) return {tier, {}, 6u, 3u};
        return {tier, {}, np, e_width ? e_width : w};
    }
    if (tier == mulmid_tier::ntt48_middle) {
        if (rule_threads >= 5 && rule_threads <= 7) {
            if (an <= 400000) return {tier, {}, rule_threads, rule_threads};
            return {mulmid_tier::ntt48_middle_bailey, {}, np, rule_threads};
        }
        if (rule_threads == 3) {
            if (an <= 400000) return {tier, {}, 6u, 3u};
            return {mulmid_tier::ntt48_middle_bailey, {}, np, 3u};
        }
        return {tier, {}, np, e_width ? e_width : w};
    }
    // ntt48_ring
    if (rule_threads >= 5 && rule_threads <= 7 && an <= 400000) return {tier, {}, rule_threads, rule_threads};
    if (rule_threads == 3 && an <= 400000) return {tier, {}, 6u, 3u};
    return {tier, {}, np, e_width ? e_width : w};
}

// The route under a rule (an >= bn): the window's transform is about an limbs, so the width rule and the table take
// k = an + 1 (= len + bn).
// How many intervals past the key route_rule looks for an entry that runs a shape the key's does not.
constexpr size_t mid_probe_max = 8;

mid_route route_rule(size_t an, size_t bn, const mul_rule &rule, bool for_spectrum = false) noexcept {
    const tuning &tu = *rule.tu;
    const size_t len = an - bn + 1;
    const uint64_t k = uint64_t(an) + 1;
    const mid_route small{small_tier(an, bn, basecase_bound(tu)), {}, 0, 1}, full{mulmid_tier::full, {}, 0, 1};
    if (bn <= 3) return {mulmid_tier::basecase, {}, 0, 1};   // exact, linear in len
    const unsigned w = mid_width(k, rule.threads);
    const mulmid_route *r = mulmid_route_for(tu, w, k);
    if (!r) return k < mulmid_first_key_min ? small : full;
    // A short bn or a narrow window: the S tier to its own bound (tuning.hpp mulmid_route).
    if (k < r->first_key || (len < bn ? len <= query(r->short_window, bn) : bn <= query(r->short_side, len))) return small;
    const mulmid_entry &e = query(r->key, k);
    const unsigned pw = pq16_width(w);
    auto ring = [&](mulmid_tier t, const core::pq16_shape &s) {
        return mid_route{t, s, 0, pw > 1 && core::pq16_team_splits(s, pw) ? pw : 1u};
    };
    // A shape the key's PQ16 entry does not run (a short side longer than the Newton shapes' the table was measured
    // on, e.g. fp rsqrt's (3n, 2n)): the first of the next mid_probe_max intervals' entries that runs it (a larger
    // PQ16 ring, or an NTT48 tier: its own query decides), else the full product (2026-10-26: at the (3n, 2n) shapes
    // the full product is about 3 M(n), a larger ring 1.8).
    auto larger = [&]() -> mid_route {
        const size_t i0 = size_t(&e - r->key.data);
        for (size_t i = i0 + 1; i < r->key.count && i <= i0 + mid_probe_max; ++i) {
            const mulmid_entry &f = r->key.data[i];
            switch (mulmid_tune_tier(f.tier)) {
            case mulmid_tune_tier::pq16_ring:
                if (uint64_t(an) + bn <= f.hi && mulmid_pq16_runs(mulmid_shape(f), an, bn))
                    return ring(mulmid_tier::pq16_ring, mulmid_shape(f));
                break;
            case mulmid_tune_tier::pq16_fold:
                if (mulmid_pq16_fold_runs(mulmid_shape(f), an, bn)) return ring(mulmid_tier::pq16_fold, mulmid_shape(f));
                break;
            case mulmid_tune_tier::ntt48_ring:
                return ntt48_mid_route(an, mulmid_tier::ntt48_ring, f.np, f.width, w, rule.threads, for_spectrum);
            case mulmid_tune_tier::ntt48_middle:
                return ntt48_mid_route(an, mulmid_tier::ntt48_middle, f.np, f.width, w, rule.threads, for_spectrum);
            case mulmid_tune_tier::ntt48_middle_bailey:
                return ntt48_mid_route(an, mulmid_tier::ntt48_middle_bailey, f.np, f.width, w, rule.threads, for_spectrum);
            default: return full;
            }
        }
        return full;
    };
    switch (mulmid_tune_tier(e.tier)) {
    case mulmid_tune_tier::small:
        return small;
    case mulmid_tune_tier::pq16_ring: {
        // A checked table's entry has a ring of at least its interval's keys and runs every total to hi
        // (tuning_check); a total above hi (a short side longer than the Newton shapes') takes a larger ring.
        if (uint64_t(an) + bn > e.hi) return larger();
        const core::pq16_shape s = mulmid_shape(e);
        SBN4_CHECKED_INVARIANT(mulmid_pq16_runs(s, an, bn), "a checked table's ring runs its interval to hi");
        return ring(mulmid_tier::pq16_ring, s);
    }
    case mulmid_tune_tier::pq16_fold: {   // a ring shorter than an + 1, folded (a checked table's runs the Newton shapes)
        const core::pq16_shape s = mulmid_shape(e);
        if (!mulmid_pq16_fold_runs(s, an, bn)) return larger();
        return ring(mulmid_tier::pq16_fold, s);
    }
    case mulmid_tune_tier::ntt48_ring:   // on the rule's width or the entry's narrower one (whole primes per rank)
        return ntt48_mid_route(an, mulmid_tier::ntt48_ring, e.np, e.width, w, rule.threads, for_spectrum);
    case mulmid_tune_tier::ntt48_middle:   // likewise
        return ntt48_mid_route(an, mulmid_tier::ntt48_middle, e.np, e.width, w, rule.threads, for_spectrum);
    case mulmid_tune_tier::ntt48_middle_bailey:   // on Bailey's layout (on a team: rows, tile and transposed rows by items)
        return ntt48_mid_route(an, mulmid_tier::ntt48_middle_bailey, e.np, e.width, w, rule.threads, for_spectrum);
    case mulmid_tune_tier::full:
        // Past the table's last measured key (the tuner's range, 2^23): its open end said the full product, 1.47-1.55
        // M(n) at the fp ladders' (2n + 3) x n from n 6.5M to 26M (one rank and 16), Bailey's middle 1.02-1.06 M(n)
        // (bench/runs/2026-11-03_div: np 9 on one rank, 10 on a team, the others within 2 %). Where the last measured
        // entry is an NTT48 middle tier, its Bailey layout; its query falls back to the full product where the primes
        // cannot run it.
        if (r->key.count >= 2 && &e == r->key.data + (r->key.count - 1) && k > r->key.key[r->key.count - 2]) {
            const mulmid_tune_tier last = mulmid_tune_tier(r->key.data[r->key.count - 2].tier);
            if (last == mulmid_tune_tier::ntt48_middle || last == mulmid_tune_tier::ntt48_middle_bailey)
                return {mulmid_tier::ntt48_middle_bailey, {}, w > 1 ? 0u : 9u, w > 1 ? rule.threads : 1u};
        }
        break;
    }
    return full;
}

// ---- PQ16: the minus ring, then the window ----

uint64_t ring_scratch(core::pq16_shape s, unsigned width, bool lean) noexcept {
    const size_t sb = core::pq16_cyclic_scratch_bytes(s);
    if (width < 2 || lean) return sb;
    const size_t team = core::pq16_cyclic_team_scratch_bytes(s, width);
    return team > sb ? team : sb;
}

// The takes of pq16_run in order: the tables, the scratch, and the ring where the ring's own scratch cannot hold it
// (core::pq16_cyclic_out_in_scratch).
bool ring_in_scratch(core::pq16_shape s) noexcept { return s.recipe == core::pq16::Recipe::CooleyTukeyPQ || s.bits > 16 || s.balanced; }
uint64_t pq16_frame(core::pq16_shape s, uint64_t sb) noexcept {
    return take_bytes(core::pq16_table_bytes(s), 128) + take_bytes(sb) +
           (ring_in_scratch(s) ? 0 : take_bytes(core::pq16_ring_limbs(s) * sizeof(limb)));
}

void window(limb *r, const limb *R, size_t an, size_t bn) noexcept { std::memcpy(r, R + (bn - 1), (an - bn + 1) * sizeof(limb)); }

// The window's copy on the first `width` ranks of the exec's team from window_team_min limbs on: one thread copies
// about 10 GB/s, 3 ms for 4M limbs beside a 16-rank product of about 25 ms (bh v4-1025c: W16 1.09x the full product).
constexpr size_t window_team_min = size_t(1) << 15;
struct window_job {
    limb *r;
    const limb *src;
    size_t len;
};
void window_ranks(void *ctx, unsigned rank, unsigned width) {
    const auto &j = *static_cast<const window_job *>(ctx);
    const size_t lo = j.len * rank / width, hi = j.len * (rank + 1) / width;
    std::memcpy(j.r + lo, j.src + lo, (hi - lo) * sizeof(limb));
}
void window_on(const exec &e, unsigned width, limb *r, const limb *R, size_t an, size_t bn) noexcept {
    const size_t len = an - bn + 1;
    if (width < 2 || len < window_team_min) return window(r, R, an, bn);
    window_job j{r, R + (bn - 1), len};
    team_run(team_part(e.team, 0, width), window_ranks, &j);
}

void pq16_run(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, core::pq16_shape s,
              unsigned width, size_t tb, size_t sb, size_t actual_an = 0) noexcept {
    const size_t eff_an = actual_an ? actual_an : an;
    const team_view v = team_part(e.team, 0, width);
    if (width > 1) team_wake(v);   // parked workers come up while the tables are made
    frame_scope scope(e.stack);
    frame tables(e.stack.take(tb, 128), tb);
    const auto *t = core::pq16_prepare(tables, s);
    void *w = e.stack.take(sb, 64);
    limb *R = core::pq16_cyclic_out_in_scratch(s, w);   // the ring's result in its dead second spectrum
    SBN4_INVARIANT(!R == !ring_in_scratch(s), "mulmid: the ring's place as quoted");
    if (!R) R = e.stack.take<limb>(core::pq16_ring_limbs(s));
    if (width <= 1 || !core::mul_pq16_cyclic_team(R, a, eff_an, b, bn, *t, w, sb, v)) core::mul_pq16_cyclic(R, a, eff_an, b, bn, *t, w, sb);
    window_on(e, width, r, R, an, bn);
}

// ---- PQ16: the folded minus ring (2026-10-25; docs/proofs/mulmid-error.md, "PQ16 fold") ----
// A ring of c <= an limbs, d = an + 1 - c: R = (a mod M) b mod M (M = B^c - 1, the long operand a full ring), lo =
// P mod B^d (mullo), H = the top d + 1 limbs of P rounded up (the full product of the top d + 2 limbs of a and b, its
// low d + 3 limbs dropped, plus one); X' = (R - lo) mod B^d, V = R - B^(bn-2) H - X' + B^c X' mod B^an: V = P + e mod
// B^an with |e| < B^(bn-1), whether or not R wrapped, so the window V[bn - 1 .. an) has c in [-1, 1].

struct fold_geometry {
    size_t d, h, k;   // the deficit, H's limbs (without its carry), the tops' length
};
fold_geometry fold_of(size_t c, size_t an) noexcept {
    const size_t d = an + 1 - c;
    return {d, d + 1, d + 2};
}

// The PQ16 ring's part of a fold: the tables, the scratch, its ranks.
struct pq16_ring_ctx {
    core::pq16_shape s;
    const limb *b;
    size_t bn, tb, sb;
    unsigned width;
};
void pq16_ring_product(void *ctx, const exec &e, limb *V, const limb *x) noexcept {
    const auto &q = *static_cast<const pq16_ring_ctx *>(ctx);
    const size_t c = core::pq16_ring_limbs(q.s);
    frame tables(e.stack.take(q.tb, 128), q.tb);
    const auto *t = core::pq16_prepare(tables, q.s);
    void *w = e.stack.take(q.sb, 64);
    if (q.width <= 1 || !core::mul_pq16_cyclic_team(V, x, c, q.b, q.bn, *t, w, q.sb, team_part(e.team, 0, q.width)))
        core::mul_pq16_cyclic(V, x, c, q.b, q.bn, *t, w, q.sb);
}

mul_need fold_need(size_t an, size_t bn, core::pq16_shape s, unsigned width, uint64_t sb, const mul_rule &rule,
                   bool spare = false) noexcept {
    const mul_need ring{take_bytes(core::pq16_table_bytes(s), 128) + take_bytes(sb), width,
                        width > 1 ? mul_worker_stack_bytes : 0};
    return mulmid_fold_window_need(an, bn, core::pq16_ring_limbs(s), ring, rule, spare);
}

void pq16_fold_run(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, core::pq16_shape s,
                   unsigned width, size_t tb, size_t sb, const mul_rule &rule, limb *spare = nullptr) noexcept {
    if (width > 1) team_wake(team_part(e.team, 0, width));
    pq16_ring_ctx q{s, b, bn, tb, sb, width};
    mulmid_fold_window(e, r, a, an, b, bn, core::pq16_ring_limbs(s), pq16_ring_product, &q, rule, spare);
}

// ---- NTT48: the Flat ring (on a team: whole primes per rank), then the window ----

uint64_t ntt48_frame(const ntt48_plan &p) noexcept { return ntt48_frame_takes(p) + take_bytes(ntt48_ring_limbs(p) * sizeof(limb)); }

// spare: a's buffer (the Flat ring decodes a before it emits R: R in it).
void ntt48_run(const exec &e, const ntt48_plan &p, limb *r, const limb *a, const limb *b, limb *spare = nullptr) noexcept {
    if (p.width > 1) team_wake(team_part(e.team, 0, p.width));   // parked workers come up while the frame is taken
    frame_scope scope(e.stack);
    frame tables(e.stack.take(p.table_bytes, 64), p.table_bytes);
    const void *h = ntt48_prepare(p, tables, e.team);
    void *work = e.stack.take(p.work_bytes, p.work_alignment < 64 ? 64 : p.work_alignment);
    limb *R = spare ? spare : e.stack.take<limb>(ntt48_ring_limbs(p));   // 64-byte aligned, as the L tier writes
    ntt48_execute(p, h, R, a, b, work, e.team);
    window_on(e, p.width, r, R, p.an, p.bn);
}

// ---- NTT48: the transposed truncated transforms (ntt48_query_middle; on a team whole primes per rank), the window
// written by the plan itself ----

void ntt48_middle_run(const exec &e, const ntt48_plan &p, limb *r, const limb *a, const limb *b,
                      size_t actual_an = 0) noexcept {
    if (p.width > 1) team_wake(team_part(e.team, 0, p.width));
    frame_scope scope(e.stack);
    frame tables(e.stack.take(p.table_bytes, 64), p.table_bytes);
    const void *h = ntt48_prepare(p, tables, e.team);
    void *work = e.stack.take(p.work_bytes, p.work_alignment < 64 ? 64 : p.work_alignment);
    ntt48_execute(p, h, r, a, b, work, e.team, actual_an);
}

// ---- The full product, then the window ----

// The product's own query within what its buffer leaves of the budget (its ladder; the L tier on up to
// ntt48_max_width ranks).
status full_query(size_t an, size_t bn, const mul_limits &limits, mulmid_plan &p, const tuning &tu) noexcept {
    const uint64_t buffer = take_bytes((uint64_t(an) + bn) * sizeof(limb));
    mul_limits inner = limits;
    if (limits.memory_bytes) {
        if (limits.memory_bytes <= buffer) inner.memory_bytes = 1;   // nothing left: the product's smallest need
        else inner.memory_bytes = limits.memory_bytes - buffer;
    }
    mul_plan m;
    status s = mul_query(an, bn, false, inner, m, tu);
    if (!s.ok()) {
        if (s.c == code::insufficient) s.needed += buffer, s.limit = limits.memory_bytes;
        return s;
    }
    if (limits.memory_bytes && buffer + m.frame_bytes > limits.memory_bytes) {   // the product's smallest fit, but not both
        status r;
        r.c = code::insufficient;
        r.about = subject::memory_bytes;
        r.needed = buffer + m.frame_bytes;
        r.limit = limits.memory_bytes;
        return r;
    }
    p.product = m;
    p.frame_bytes = buffer + m.frame_bytes;
    p.tier = uint8_t(mulmid_tier::full);
    set_error(p, mulmid_tier::full, bn);
    return ok_status();
}

void full_run(const exec &e, const mul_plan &m, limb *r, const limb *a, const limb *b, const tuning &tu) noexcept {
    frame_scope scope(e.stack);
    limb *P = e.stack.take<limb>(m.an + m.bn);
    mul_execute(m, e, P, a, b, tu);
    window_on(e, m.width, r, P, m.an, m.bn);
}

// One ladder step's placement of an S-tier or PQ16 route: true with the plan when its need is within the budget (0:
// none), else false with the need.
bool place(size_t an, size_t bn, const mid_route &rt, const mul_rule &rule, uint64_t budget, mulmid_plan &p, uint64_t &need,
           size_t spare_room = 0) noexcept {
    if (rt.tier == mulmid_tier::basecase || rt.tier == mulmid_tier::u52) {   // the machine stack only
        p.tier = uint8_t(rt.tier);
        p.frame_bytes = 0;
        set_error(p, rt.tier, bn);
        return true;
    }
    const uint64_t sb = ring_scratch(rt.shape, rt.width, rule.lean);
    const bool fold = rt.tier == mulmid_tier::pq16_fold, in_spare = fold && spare_room >= an + 2;   // V in a's spare
    const mul_need fn = fold ? fold_need(an, bn, rt.shape, rt.width, sb, rule, in_spare) : mul_need{};
    need = fold ? fn.frame : pq16_frame(rt.shape, sb);
    if (budget && need > budget) return false;
    const core::pq16_shape &s = rt.shape;
    mul_plan &m = p.product;
    m.nfull = s.nfull;
    m.branch = s.branch;
    m.radix = uint8_t(s.radix);
    m.centered = s.centered;
    m.recipe = uint8_t(s.recipe);
    m.bits = uint8_t(s.bits);
    m.balanced = s.balanced;
    m.table_bytes = core::pq16_table_bytes(s);
    m.scratch_bytes = sb;
    m.width = uint8_t(fold ? fn.width : rt.width);   // a fold: its ring's, its mullo's or its tops' ranks, the most
    m.threads = uint8_t(rule.threads);
    m.lean = rule.lean;
    m.worker_stack_bytes = fold ? fn.stack : rt.width > 1 ? mul_worker_stack_bytes : 0;
    m.frame_bytes = need;
    p.frame_bytes = need;
    p.tier = uint8_t(fold ? mulmid_tier::pq16_fold : mulmid_tier::pq16_ring);
    p.spare = in_spare;
    set_error(p, mulmid_tier(p.tier), bn);
    return true;
}

// Past the tuned mulmid table (> 2^23 limbs) on a team, pick np in {8, 9, 10} with the smallest Bailey row_log
// (breaking ties by smaller np so we avoid 10-prime overhead unless it drops row_log, e.g. L1-fitting M2=4096 vs 8192).
status ntt48_query_middle_auto(size_t an, size_t bn, unsigned width, ntt48_plan &out) noexcept {
    bool found = false;
    status last{};
    last.c = code::unsupported;
    for (unsigned np : {8u, 9u, 10u}) {
        ntt48_plan cand{};
        const status s = ntt48_query_middle(an, bn, np, cand, width, true);
        if (s.ok()) {
            if (!found || cand.row_log < out.row_log) out = cand, found = true;
        } else {
            last = s;
        }
    }
    return found ? ok_status() : last;
}

// One ladder step's NTT48 ring (middle: the transposed recipe) on `width` ranks: ok with the plan within the budget
// (0: none); insufficient with its need otherwise; unsupported when no ring (no plan) of these primes fits the operands.
status ntt48_place(size_t an, size_t bn, unsigned np, unsigned width, uint64_t budget, mulmid_plan &p, uint64_t &need,
                   mulmid_tier t, size_t spare_room = 0) noexcept {
    const bool middle = t != mulmid_tier::ntt48_ring;
    ntt48_plan q;
    const status s = !middle ? ntt48_query_ring(an, bn, an + 1, np, q, width)
                     : (!np && t == mulmid_tier::ntt48_middle_bailey)
                         ? ntt48_query_middle_auto(an, bn, width, q)
                         : ntt48_query_middle(an, bn, np, q, width, t == mulmid_tier::ntt48_middle_bailey);
    if (!s.ok()) return s;
    const bool in_spare = !middle && spare_room >= ntt48_ring_limbs(q);   // R in a's spare
    need = middle ? ntt48_frame_takes(q) : in_spare ? ntt48_frame_takes(q) : ntt48_frame(q);
    if (budget && need > budget) {
        status r;
        r.c = code::insufficient;
        return r;
    }
    p.product.ntt = q;
    p.product.width = p.product.threads = q.width > 1 ? q.width : 1;
    p.product.worker_stack_bytes = q.width > 1 ? q.stack_bytes : 0;   // the workers run the passes execute runs
    p.product.frame_bytes = need;
    p.frame_bytes = need;
    p.tier = uint8_t(t);
    p.spare = in_spare;
    set_error(p, t, bn);
    return ok_status();
}

// The query for a route chosen per ladder step (route: the rule's, or a forced method's at that step's width).
template <class Route> status query_by(size_t an, size_t bn, const mul_limits &limits, mulmid_plan &p, const tuning &tu,
                                       Route &&route, bool forced, size_t spare_room = 0) noexcept {
    SBN4_REQUIRE(an >= bn && bn >= 1, "mulmid operands an >= bn >= 1");
    p = mulmid_plan{};
    p.product.an = an;
    p.product.bn = bn;
    const unsigned cap = mid_threads(limits.threads);
    const struct {
        unsigned threads;
        bool lean;
    } steps[3] = {{cap, false}, {cap, true}, {1, false}};
    uint64_t smallest = UINT64_MAX;
    for (unsigned i = 0; i < (cap > 1 ? 3u : 1u); ++i) {
        const mul_rule rule{&tu, steps[i].threads, steps[i].lean};
        const mid_route rt = route(rule);
        if (rt.tier == mulmid_tier::full) return full_query(an, bn, limits, p, tu);
        uint64_t need = 0;
        if (rt.tier == mulmid_tier::ntt48_ring || rt.tier == mulmid_tier::ntt48_middle || rt.tier == mulmid_tier::ntt48_middle_bailey) {
            const status s = ntt48_place(an, bn, rt.np, rt.width, limits.memory_bytes, p, need, rt.tier, spare_room);
            if (s.ok()) return s;
            if (s.c != code::insufficient) return forced ? s : full_query(an, bn, limits, p, tu);   // no ring: the product
            smallest = need < smallest ? need : smallest;
            continue;
        }
        if (place(an, bn, rt, rule, limits.memory_bytes, p, need, spare_room)) return ok_status();
        smallest = need < smallest ? need : smallest;
    }
    if (!forced && limits.memory_bytes) {
        const status fs = full_query(an, bn, limits, p, tu);
        if (fs.ok()) return ok_status();
        if (fs.c == code::insufficient && fs.needed < smallest) smallest = fs.needed;
    }
    status s;
    s.c = code::insufficient;
    s.about = subject::memory_bytes;
    s.needed = smallest;
    s.limit = limits.memory_bytes;
    return s;
}

}  // namespace

// The takes of mulmid_fold_window: V (unless a's spare holds it), lo, H, then the largest of the mullo, the tops'
// product and the ring's own (x in V: the ring reads x in its forward transform and writes V in its emit).
mul_need mulmid_fold_window_need(size_t an, size_t bn, size_t c, mul_need ring, const mul_rule &rule, bool spare) noexcept {
    const fold_geometry g = fold_of(c, an);
    const uint64_t held = (spare ? 0 : take_bytes((an + 2) * sizeof(limb))) + take_bytes(g.d * sizeof(limb)) +
                          take_bytes((g.h + 1) * sizeof(limb));
    mul_need tops = mul_need_of(g.k, g.k, false, rule);
    tops.frame += take_bytes(2 * g.k * sizeof(limb));
    mul_need n = max_need(max_need(mullo_need(an, bn, g.d, false, rule), tops), ring);
    n.frame += held;
    return n;
}

void mulmid_fold_window(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, size_t c,
                        mulmid_ring_fn ring, void *ctx, const mul_rule &rule, limb *spare) noexcept {
    const fold_geometry g = fold_of(c, an);
    const size_t d = g.d, h = g.h, k = g.k, len = an - bn + 1;
    frame_scope scope(e.stack);
    limb *V = spare ? spare : e.stack.take<limb>(an + 2), *lo = e.stack.take<limb>(d), *H = e.stack.take<limb>(h + 1);
    mullo(e, lo, a, an, b, bn, d, false, rule);   // P mod B^d
    {   // H: the tops' product's high h limbs, plus one (P's top h limbs or one more)
        frame_scope q(e.stack);
        limb *Q = e.stack.take<limb>(2 * k);
        mul_by_rule(e, Q, a + (an - k), k, b + (bn - k), k, false, rule);
        std::memcpy(H, Q + (k + 1), h * sizeof(limb));
        H[h] = core::add_1(H, h, 1);
    }
    {   // R = (a mod M) b mod M into V, x = a mod M in V's place (the ring reads it before it writes V)
        limb *x = V;   // an - c = d - 1 < c limbs above the ring
        limb carry = core::add_n(x, a, a + c, an - c);   // in place when V is a's spare (lo and H are made)
        if (x != a) std::memcpy(x + (an - c), a + (an - c), (c - (an - c)) * sizeof(limb));
        carry = core::add_1(x + (an - c), c - (an - c), carry);
        while (carry) carry = core::add_1(x, c, carry);
        ring(ctx, e, V, x);
    }
    std::memset(V + c, 0, (an - c) * sizeof(limb));
    core::sub_n(lo, V, lo, d);   // X' = (R - lo) mod B^d, into lo
    {   // V -= B^(bn-2) H, mod B^an (bn - 2 + h + 1 = bn + d <= an)
        const size_t at = bn - 2;
        const limb br = core::sub_n(V + at, V + at, H, h + 1);
        if (at + h + 1 < an) core::sub_1(V + at + h + 1, an - at - h - 1, br);
    }
    {   // V -= X'
        const limb br = core::sub_n(V, V, lo, d);
        core::sub_1(V + d, an - d, br);
    }
    if (d > 1) core::add_n(V + c, V + c, lo, d - 1);   // V += B^c X' (its top limb and the carry past B^an dropped)
    std::memcpy(r, V + (bn - 1), len * sizeof(limb));
}

bool mulmid_pq16_fold_runs(core::pq16_shape s, size_t an, size_t bn) noexcept {
    const uint64_t c = core::pq16_ring_limbs(s);
    if (bn > an || an < c || an - c >= c) return false;
    const uint64_t d = an + 1 - c;
    uint64_t rest = 0;
    return bn >= d + 2 && c >= bn + d + 1 && core::pq16_ring_rest(s, rest) && bn <= rest &&
           core::pq16_cyclic_code_supported(s, size_t(c), bn);
}

bool mulmid_pq16_runs(core::pq16_shape s, size_t an, size_t bn) noexcept {
    const uint64_t c = core::pq16_ring_limbs(s), t = uint64_t(an) + bn;
    if (bn > an || c < uint64_t(an) + 1) return false;
    if (core::pq16_supported(s, an, bn)) return true;   // within the linear envelope (no wrap)
    // The fold sweep admits every total of the range for the even split, its worst, and (ring, rest); the error falls
    // with the shorter support, so every split between them runs too (docs/proofs/pq16-envelope.md §7.5).
    uint64_t lo = 0, hi = 0;
    return core::pq16_fold_range(s, lo, hi) && t >= lo && t <= hi;
}

status mulmid_query(size_t an, size_t bn, const mul_limits &limits, mulmid_plan &p, const tuning &tu, size_t spare_room) noexcept {
    SBN4_COUNT_QUERY_KEY(mulmid, an, bn, limits.memory_bytes, limits.threads, &tu, spare_room);
    return query_by(an, bn, limits, p, tu, [&](const mul_rule &rule) { return route_rule(an, bn, rule); }, false, spare_room);
}

mulmid_spec_route mulmid_route_spec(size_t an, size_t bn, unsigned threads, const tuning &tu) noexcept {
    SBN4_REQUIRE(an >= bn && bn >= 1, "mulmid operands an >= bn >= 1");
    const unsigned cap = mid_threads(threads);
    const mul_rule rule{&tu, cap, false};
    const mid_route rt = route_rule(an, bn, rule, true);
    if (rt.tier == mulmid_tier::pq16_ring) return {rt.tier, rt.shape, 0, rt.width};
    if (rt.tier == mulmid_tier::pq16_fold) {
        const unsigned max_pq = cap > 8 ? 8u : cap;
        if (cap <= 1 || rt.width >= max_pq) return {rt.tier, rt.shape, 0, rt.width};
        const uint64_t sb = ring_scratch(rt.shape, rt.width, false);
        return {rt.tier, rt.shape, 0, fold_need(an, bn, rt.shape, rt.width, sb, rule, false).width};
    }
    if (rt.tier == mulmid_tier::ntt48_middle || rt.tier == mulmid_tier::ntt48_middle_bailey) {
        ntt48_plan q;
        const status s = (!rt.np && rt.tier == mulmid_tier::ntt48_middle_bailey)
                             ? ntt48_query_middle_auto(an, bn, rt.width, q)
                             : ntt48_query_middle(an, bn, rt.np, q, rt.width, rt.tier == mulmid_tier::ntt48_middle_bailey);
        if (s.ok())
            return {rt.tier, {}, q.np, q.width > 1 ? unsigned(q.width) : 1u, q};
        return {mulmid_tier::full, {}, 0, 1};
    }
    return {rt.tier, {}, 0, 1};
}

status mulmid_query_method(size_t an, size_t bn, const mulmid_method &m, const mul_limits &limits, mulmid_plan &p,
                           const tuning &tu) noexcept {
    SBN4_COUNT_QUERY_KEY(mulmid, 2, an, bn, unsigned(m.tier), m.shape.nfull, m.shape.branch, m.shape.radix, unsigned(m.shape.recipe), m.shape.bits, m.shape.balanced, m.np, limits.memory_bytes, limits.threads, &tu);
    status unsupported;
    unsupported.c = code::unsupported;   // (a forced method that cannot run the shape: not a limit)
    switch (m.tier) {
    case mulmid_tier::u52:
        if (!core::mulmid_u52_supported(an, bn)) return unsupported;
        break;
    case mulmid_tier::pq16_ring:
        if (!mulmid_pq16_runs(m.shape, an, bn)) return unsupported;
        break;
    case mulmid_tier::pq16_fold:
        if (!mulmid_pq16_fold_runs(m.shape, an, bn)) return unsupported;
        break;
    case mulmid_tier::full:
        p = mulmid_plan{};
        return full_query(an, bn, limits, p, tu);
    default:
        break;
    }
    const uint64_t k = uint64_t(an) + 1;
    return query_by(an, bn, limits, p, tu, [&](const mul_rule &rule) {
        const unsigned w = mid_width(k, rule.threads), pw = pq16_width(w);
        if (m.tier == mulmid_tier::pq16_ring || m.tier == mulmid_tier::pq16_fold)
            return mid_route{m.tier, m.shape, 0, pw > 1 && core::pq16_team_splits(m.shape, pw) ? pw : 1u};
        const bool ntt = m.tier == mulmid_tier::ntt48_ring || m.tier == mulmid_tier::ntt48_middle ||
                         m.tier == mulmid_tier::ntt48_middle_bailey;
        return mid_route{m.tier, m.shape, m.np, ntt && k >= team_min_total ? rule.threads : 1u};
    }, true);
}

void mulmid_execute(const mulmid_plan &p, const exec &e, limb *r, const limb *a, const limb *b, const tuning &tu,
                    limb *spare) noexcept {
    SBN4_EXECUTION_SCOPE();
    const mul_plan &m = p.product;
    SBN4_REQUIRE(!p.spare || spare, "mulmid: a spare for a plan quoted with one");
    SBN4_REQUIRE(disjoint_limbs(r, m.an - m.bn + 1, a, m.an) && disjoint_limbs(r, m.an - m.bn + 1, b, m.bn),
                 "mulmid_execute: r overlaps neither operand");
    if (!p.spare) spare = nullptr;
    SBN4_REQUIRE(m.width <= 1 || (e.team.t && e.team.width >= m.width), "the exec's team holds the plan's width");
    SBN4_REQUIRE(e.stack.room(1) >= p.frame_bytes, "the frame holds the plan's quote");
    switch (mulmid_tier(p.tier)) {
    case mulmid_tier::basecase:
        core::mulmid_basecase(r, a, m.an, b, m.bn);
        return;
    case mulmid_tier::u52:
        core::mulmid_u52(r, a, m.an, b, m.bn);
        return;
    case mulmid_tier::pq16_ring:
        pq16_run(e, r, a, m.an, b, m.bn, plan_shape(m), m.width, m.table_bytes, m.scratch_bytes);
        return;
    case mulmid_tier::pq16_fold: {   // the ring's ranks: the route's (the rule's width where the shape splits)
        const core::pq16_shape s = plan_shape(m);
        const unsigned pw = pq16_width(mid_width(m.an + 1, m.threads));
        pq16_fold_run(e, r, a, m.an, b, m.bn, s, pw > 1 && core::pq16_team_splits(s, pw) ? pw : 1u, m.table_bytes,
                      m.scratch_bytes, mul_rule{&tu, m.threads, m.lean != 0}, spare);
        return;
    }
    case mulmid_tier::ntt48_ring:
        ntt48_run(e, m.ntt, r, a, b, spare);
        return;
    case mulmid_tier::ntt48_middle:
    case mulmid_tier::ntt48_middle_bailey:
        ntt48_middle_run(e, m.ntt, r, a, b);
        return;
    case mulmid_tier::full:
        full_run(e, m, r, a, b, tu);
        return;
    }
}

status mulmid_fresh(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, const tuning &tu, limb *spare,
                    size_t spare_room, size_t actual_an) noexcept {
    if (!spare) spare_room = 0;
    const size_t eff_an = actual_an ? actual_an : an;
    SBN4_REQUIRE(an >= bn && bn >= 1 && eff_an >= 1 && eff_an <= an, "mulmid operands an >= bn >= 1");
    auto pad_in_spare = [&](limb *dst, const limb *src) noexcept {
        SBN4_REQUIRE(spare && spare_room >= an, "mulmid_fresh actual_an: spare holds padded operand");
        if (dst != src) exec_copy(e, dst, src, eff_an);
        exec_zero(e, dst + eff_an, an - eff_an);
        return dst;
    };
    // Below every route's first key the route is the S tier (route_rule, small_tier; no team below team_min_total):
    // its kernels, no rule.
    const mulmid_route &sr = tu.mulmid;
    if (an < mulmid_first_key_min - 1 || (sr.key.count && uint64_t(an) + 1 < sbn4::algo::min<uint64_t>(sr.first_key, team_min_total))) {
        const limb *ap = eff_an < an ? pad_in_spare(spare, a) : a;
        if (small_tier(an, bn, basecase_bound(tu)) == mulmid_tier::u52) core::mulmid_u52(r, ap, an, b, bn);
        else core::mulmid_basecase(r, ap, an, b, bn);
        return ok_status();
    }
    const uint64_t room = e.stack.room(1);
    const unsigned threads = e.team.t ? e.team.width : 1;
    // mulmid_query's first step, run where it fits: the same route and quote, no plan value.
    const mul_rule rule{&tu, mid_threads(threads), false};
    const mid_route rt = route_rule(an, bn, rule);
    switch (rt.tier) {
    case mulmid_tier::basecase: {
        const limb *ap = eff_an < an ? pad_in_spare(spare, a) : a;
        core::mulmid_basecase(r, ap, an, b, bn);
        return ok_status();
    }
    case mulmid_tier::u52: {
        const limb *ap = eff_an < an ? pad_in_spare(spare, a) : a;
        core::mulmid_u52(r, ap, an, b, bn);
        return ok_status();
    }
    case mulmid_tier::pq16_ring: {
        const uint64_t sb = ring_scratch(rt.shape, rt.width, false);
        if (pq16_frame(rt.shape, sb) > room) break;
        pq16_run(e, r, a, an, b, bn, rt.shape, rt.width, core::pq16_table_bytes(rt.shape), sb, eff_an);
        return ok_status();
    }
    case mulmid_tier::pq16_fold: {
        const uint64_t sb = ring_scratch(rt.shape, rt.width, false);
        const bool in_spare = spare_room >= an + 2;
        if (fold_need(an, bn, rt.shape, rt.width, sb, rule, in_spare).frame > room) break;
        const limb *ap = eff_an < an ? pad_in_spare(spare, a) : a;
        pq16_fold_run(e, r, ap, an, b, bn, rt.shape, rt.width, core::pq16_table_bytes(rt.shape), sb, rule,
                      in_spare ? spare : nullptr);
        return ok_status();
    }
    default:
        break;
    }
    // The L tier, the full product and the ladder's later steps.
    mulmid_plan p;
    const status s = mulmid_query(an, bn, mul_limits{room ? room : 1, threads}, p, tu, spare_room);
    if (!s.ok()) return s;
    if (eff_an < an) {
        const mulmid_tier t = mulmid_tier(p.tier);
        if (t == mulmid_tier::pq16_ring) {
            const mul_plan &m = p.product;
            pq16_run(e, r, a, m.an, b, m.bn, plan_shape(m), m.width, m.table_bytes, m.scratch_bytes, eff_an);
            return ok_status();
        }
        if (t == mulmid_tier::ntt48_middle || t == mulmid_tier::ntt48_middle_bailey) {
            ntt48_middle_run(e, p.product.ntt, r, a, b, eff_an);
            return ok_status();
        }
        mulmid_execute(p, e, r, pad_in_spare(spare, a), b, tu, spare);
        return ok_status();
    }
    mulmid_execute(p, e, r, a, b, tu, spare);
    return ok_status();
}

mulmid_info mulmid_describe(const mulmid_plan &p) noexcept {
    mulmid_info d{};
    d.c_min = p.c_min;
    d.c_max = p.c_max;
    const mul_plan &m = p.product;
    d.product.width = 1;
    switch (mulmid_tier(p.tier)) {
    case mulmid_tier::basecase:
        d.algorithm = mulmid_algorithm::basecase;
        d.product.algorithm = mul_algorithm::basecase;
        break;
    case mulmid_tier::u52:
        d.algorithm = mulmid_algorithm::u52;
        d.product.algorithm = mul_algorithm::u52;
        break;
    case mulmid_tier::pq16_ring:
        d.algorithm = mulmid_algorithm::pq16_ring;
        d.product.algorithm = mul_algorithm::pq16_fold;
        d.product.width = m.width > 1 ? m.width : 1;
        d.product.radix = m.radix;
        d.product.codec = uint8_t(m.recipe + (m.balanced ? 8 : 0));
        d.product.bits = m.bits;
        d.product.transform = m.nfull;
        d.product.ring = core::pq16_ring_limbs(plan_shape(m));
        break;
    case mulmid_tier::pq16_fold:
        d.algorithm = mulmid_algorithm::pq16_fold;
        d.product.algorithm = mul_algorithm::pq16_fold;
        d.product.width = m.width > 1 ? m.width : 1;
        d.product.radix = m.radix;
        d.product.codec = uint8_t(m.recipe + (m.balanced ? 8 : 0));
        d.product.bits = m.bits;
        d.product.transform = m.nfull;
        d.product.ring = core::pq16_ring_limbs(plan_shape(m));
        break;
    case mulmid_tier::ntt48_ring:
        d.algorithm = mulmid_algorithm::ntt48_ring;
        d.product.algorithm = mul_algorithm::ntt48_fold;
        d.product.width = m.width > 1 ? m.width : 1;
        d.product.np = m.ntt.np;
        d.product.bits = m.ntt.trunk_bits;
        d.product.columns = 1;
        d.product.transform = 8u << m.ntt.row_log;
        d.product.ring = ntt48_ring_limbs(m.ntt);
        break;
    case mulmid_tier::ntt48_middle:
    case mulmid_tier::ntt48_middle_bailey: {
        const bool flat = mulmid_tier(p.tier) == mulmid_tier::ntt48_middle;
        d.algorithm = flat ? mulmid_algorithm::ntt48_middle : mulmid_algorithm::ntt48_middle_bailey;
        d.product.algorithm = flat ? mul_algorithm::ntt48_flat : mul_algorithm::ntt48_bailey;
        d.product.width = m.width > 1 ? m.width : 1;
        d.product.np = m.ntt.np;
        d.product.bits = m.ntt.trunk_bits;
        d.product.columns = 1u << m.ntt.column_log;
        d.product.transform = (8u << m.ntt.row_log) << m.ntt.column_log;
        break;
    }
    case mulmid_tier::full:
        d.algorithm = mulmid_algorithm::full;
        d.product = mul_describe(m);
        break;
    }
    return d;
}

const char *mulmid_algorithm_name(mulmid_algorithm a) noexcept {
    switch (a) {
    case mulmid_algorithm::basecase: return "basecase";
    case mulmid_algorithm::u52: return "u52";
    case mulmid_algorithm::pq16_ring: return "PQ16 ring";
    case mulmid_algorithm::ntt48_ring: return "NTT48 ring";
    case mulmid_algorithm::full: return "full";
    case mulmid_algorithm::ntt48_middle: return "NTT48 middle";
    case mulmid_algorithm::ntt48_middle_bailey: return "NTT48 middle (Bailey)";
    case mulmid_algorithm::pq16_fold: return "PQ16 fold";
    }
    return "?";
}

}  // namespace sbn4::plan
