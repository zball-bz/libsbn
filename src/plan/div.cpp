// SPDX-License-Identifier: LGPL-3.0-or-later
// Integer division by fdiv_residue (plan/div.hpp, docs/design/div.md).
#include "plan/div.hpp"
#include "common/query_count.hpp"
#include "plan/fp.hpp"
#include "core/div_school.hpp"
#include "core/bdiv.hpp"
#include "core/div_short.hpp"
#include "plan/bdiv.hpp"
#include "plan/fold.hpp"
#include "plan/linear.hpp"
#include "plan/mulmid.hpp"
#include "common/algo.hpp"
#include <cstring>

namespace sbn4::plan {

namespace {

using core::limb;
using fp::fx;
using fp::fxr;

// A block's estimate is one guard limb below the integer grid (plan/residue.hpp guard_settle), within E / B of W / b
// (fdiv E = 4; blocks: 1/b 4 and the S kernel's high product 4, or 1/b 4, the cut window 1 and the floor 1); guard_margin
// covers each.

constexpr uint64_t limbs_bytes(uint64_t n) noexcept { return n ? take_bytes(n * sizeof(limb)) : 0; }

status insufficient(uint64_t needed, uint64_t limit) noexcept {
    status r;
    r.c = code::insufficient;
    r.about = subject::memory_bytes;
    r.needed = needed;
    r.limit = limit;
    return r;
}
status unsupported() noexcept {
    status u;
    u.c = code::unsupported;
    return u;
}

// The block's quotient and remainder from the verdict and X = (W - qc b) mod M (the engine's): certain, or X <= M / 2
// (the top bit clear), R = X; else the nearest integer was one too large: qc - 1 and R = b - (M - X) = b + X (+ 1 on a
// ring, + B^k on a split one) - B^L. qc of qcn limbs in place; R into Rout (nb limbs).
void settle_residue(const exec &e, limb *qc, size_t qcn, limb *Rout, const limb *X, const residue_engine &eng,
                    bool certain, const limb *b, size_t nb) noexcept {
    const size_t L = eng.L;
    if (certain || !(X[L - 1] >> 63)) {
        const size_t m = sbn4::algo::min(L, nb);
        exec_copy(e, Rout, X, m);
        if (m < nb) exec_zero(e, Rout + m, nb - m);
        return;
    }
    (void)core::sub_1(qc, qcn, 1);
    if (eng.k) {   // M = B^L - B^k, L > nb
        if (e.team.t && nb >= exec_copy_min) {
            exec_copy(e, Rout, b, nb);
            (void)exec_add_on(e, Rout, nb, X, nb);
        } else {
            (void)core::add_n(Rout, b, X, nb, 0);
        }
        if (eng.k < nb) (void)core::add_1(Rout + eng.k, nb - eng.k, 1);
        return;
    }
    const limb c = eng.kind != residue_kind::low ? 1 : 0;
    if (L >= nb) {   // the limbs at nb and above only take carries upward: mod B^nb
        if (e.team.t && nb >= exec_copy_min) {
            exec_copy(e, Rout, b, nb);
            (void)exec_add_on(e, Rout, nb, X, nb);
            if (c) (void)core::add_1(Rout, nb, c);
        } else {
            (void)core::add_n(Rout, b, X, nb, c);
        }
        return;
    }
    exec_copy(e, Rout + L, b + L, nb - L);
    const limb cy = core::add_n(Rout, b, X, L, c);
    if (cy) (void)core::add_1(Rout + L, nb - L, cy);
    (void)core::sub_1(Rout + L, nb - L, 1);
}

// The residue's plan (plan/residue.hpp): low for a short divisor or a short estimate; a ring of at least max(nb, qcn)
// limbs (no fold of the estimate) where a PQ16 shape runs it; where none does, an NTT48 Flat ring for estimates of at
// least nb / 2 limbs (no stored b on this ring: a short estimate stays low).
void residue_plan_for(div_plan &p, size_t qcn, const tuning &tu, int force, bool multi_use = false) noexcept {
    const size_t nb = size_t(p.nb);
    residue_low(p.res, nb);
    auto store_if = [&]() noexcept {
        if (multi_use && residue_kind(p.res.kind) == residue_kind::ntt48_ring && !p.res.square &&
            ntt48_spectrum_bytes(p.res.nt))
            p.res.stored = 1;
    };
    if (force >= 2) {   // a split NTT48 ring, forced (gates; the low product where none runs)
        (void)residue_split(p.res, qcn, nb, p.threads, true);
        store_if();
        return;
    }
    if (force == 0 || (force < 0 && (nb < div_ring_min || qcn * (nb >= div_ring_short ? 8 : 4) < nb))) return;
    if (residue_ring(p.res, qcn, nb, tu, false, p.threads)) return;
    if (nb < div_ntt48_ring_min || 2 * qcn < nb) return;
    ntt48_rings rings;   // (the full ring's candidates and the split's: one query each)
    ntt48_rings_of(rings, qcn, nb, false, p.threads);
    if (residue_ntt48_ring(p.res, qcn, nb, false, p.threads, &rings)) (void)residue_split(p.res, qcn, nb, p.threads, false, &rings);
    store_if();
}

// The fp entries' frame (api/fp.hpp: the S kernel inline to fp_inline_max, the short division for a divisor of at most
// fp_short_limbs limbs, else the route's first choice, which the query quotes).
status fp_div_need(int64_t k, size_t nb, unsigned threads, uint64_t &bytes, const tuning &tu) noexcept {
    bytes = 0;
    if (k <= fp_inline_max || int64_t(nb) <= fp_short_limbs) return ok_status();
    fp_plan fpp{};
    const status st = fp_div_query(k, int64_t(nb), mul_limits{0, threads}, fpp, tu);
    bytes = fpp.frame_bytes;
    return st;
}
status fp_inv_need(int64_t k, size_t nb, unsigned threads, uint64_t &bytes, const tuning &tu) noexcept {
    bytes = 0;
    if (k <= fp_inline_max || int64_t(nb) <= fp_short_limbs) return ok_status();
    fp_plan fpp{};
    const status st = fp_inv_query(k, int64_t(nb), mul_limits{0, threads}, fpp, tu);
    bytes = fpp.frame_bytes;
    return st;
}

// Blocks above the S kernel's range: the estimate's products on Y's stored spectrum where the (s + 3) x (s + 2)
// product's route is PQ16 (directly or folded) on its shape, or NTT48 using middle (2 s + 5) x (s + 3) with virtual
// high zeros.
void estimate_plan(div_plan &p, size_t s0, const tuning &tu, size_t s0_extra = 0) noexcept {
    const size_t s = size_t(p.s);
    p.yspec = 0;
    p.ysp = spectrum_plan{};
    if (s + 3 <= size_t(fp_inline_max)) return;
    core::pq16_shape shape{};
    unsigned width = 1;   // a team: the product's route on its ranks, the spectrum on the route's split
    bool try_ntt48 = false;
    if (p.threads >= 2) {
        mul_plan mp;
        if (!mul_query(s + 3, s + 2, false, mul_limits{0, p.threads}, mp, tu).ok()) return;
        if (mp.tier == uint8_t(mul_tier::pq16) || mp.tier == uint8_t(mul_tier::pq16_fold)) {
            shape = plan_shape(mp);
            width = mp.width >= 8 ? 8 : mp.width >= 4 ? 4 : mp.width >= 2 ? 2 : 1;
        } else if (mp.tier == uint8_t(mul_tier::ntt48)) {
            try_ntt48 = true;
        } else {
            return;
        }
    } else {
        const mul_tier tier = route_mul(s + 3, s + 2, false, tu, &shape);
        if (tier == mul_tier::ntt48) try_ntt48 = true;
        else if (tier != mul_tier::pq16 && tier != mul_tier::pq16_fold) return;
    }
    if (try_ntt48) {
        const mulmid_spec_route rt = mulmid_route_spec(2 * s + 5, s + 3, p.threads, tu);
        const bool bailey = rt.tier == mulmid_tier::ntt48_middle_bailey;
        spectrum_plan sp{};
        if ((bailey || rt.tier == mulmid_tier::ntt48_middle) && spectrum_from_ntt48_middle(rt.ntt, sp)) {
            if (bailey) sp.ntt.rows_stored = 1;
            p.yspec = 1;
            p.ysp = sp;
        }
        return;
    }
    const spectrum_use uses[3] = {{uint64_t(s + 2), uint64_t(s + 3), spectrum_mode::linear},
                                  {uint64_t(s0 + 2), uint64_t(s + 3), spectrum_mode::linear},
                                  {uint64_t(s0_extra + 2), uint64_t(s + 3), spectrum_mode::linear}};
    const unsigned nuses = (s0_extra && s0_extra != s0 && s0_extra != s) ? 3u : 2u;
    spectrum_plan sp{};
    if (!spectrum_query_on(shape, uses, nuses, sp, tu, width).ok()) return;
    p.yspec = 1;
    p.ysp = sp;
}

// The blocks: t of them for qn limbs (plan/div.hpp's targets).
uint64_t block_count(size_t qn, size_t nb, residue_want want) noexcept {
    uint64_t target;
    if (want != residue_want::remainder && nb >= div_ring_min && qn <= nb + 1) return 1;   // no last residue; na <= 2 nb
    if (nb >= div_block_long) {   // the residue on an NTT48 ring (or the low product): fewer, longer blocks
        if (qn <= nb || (want != residue_want::remainder && 10 * uint64_t(qn) <= 11 * uint64_t(nb))) return 1;
        target = qn <= 2 * nb ? 3 * uint64_t(nb) / 5 : 3 * uint64_t(nb) / 4;
    } else if (nb < div_block_mid) {
        target = sbn4::algo::max<uint64_t>(nb, div_block_min);
        if (qn <= 2 * target) return 1;
    } else if (nb < div_ring_min) {
        target = 3 * uint64_t(nb) / 2;
    } else {
        target = qn <= 3 * nb ? uint64_t(nb) / 2 : qn <= 6 * nb ? 2 * uint64_t(nb) / 3 : 3 * uint64_t(nb) / 4;
    }
    return sbn4::algo::max<uint64_t>(1, (2 * uint64_t(qn) + target) / (2 * target));
}

// hensel: a short quotient, a small area or a short divisor's mid-length quotient that the blocks would take (above
// 2 div_block_min quotient limbs; plan/div.hpp).
bool hensel_fits(size_t qn, size_t nb) noexcept {
    return qn <= div_hensel_qn || qn * nb <= div_hensel_area ||
           (nb <= div_hensel_nb && qn > 2 * div_block_min && qn <= div_hensel_mid);
}

// halves: the Hensel limbs of the dispatch's split, 0 outside its range (plan/div.hpp; probe halves, pinned clock: the split
// at qn / 2 0.75 of the fdiv alone for 200..1500 quotient limbs to nb, 0.95 above; qn / 3 to 2 nb on short divisors).
size_t halves_split(size_t qn, size_t nb) noexcept {
    if (qn < div_halves_qn) return 0;
    if (qn <= nb + 1 || (nb < div_halves_mid && 2 * qn <= 3 * nb)) return (qn + 1) / 2;   // qn <= nb + 1: na <= 2 nb
    return nb < div_halves_short && qn <= 2 * nb ? (qn + 2) / 3 : 0;
}

// ---- the methods' quotes ----

// single: Qe (qn + 2: the fp division's result, at its grid in place), then the fp division or, after it, X (L), R (nb,
// when the caller has none), the ring's hold and the larger of its forward and the residue step.
status single_quote(div_plan &p, const tuning &tu, int force, status *beyond) noexcept {
    const size_t nb = size_t(p.nb), qn = size_t(p.na - p.nb + 1);
    const int64_t k = int64_t(qn) + 1;
    uint64_t fpb = 0;
    const status st = fp_div_need(k, nb, p.threads, fpb, tu);
    if (!st.ok()) return st;
    residue_plan_for(p, qn + 1, tu, force);
    const mul_rule rule{&tu, p.threads, false, false, beyond};
    const uint64_t res = limbs_bytes(residue_limbs(p.res)) + limbs_bytes(nb) + residue_hold_bytes(p.res) +
                         sbn4::algo::max<uint64_t>(residue_prepare_bytes(p.res),
                                            residue_step_bytes(p.res, qn + 1, nb, rule));
    p.frame_bytes = limbs_bytes(qn + 2) + sbn4::algo::max(fpb, res);
    return ok_status();
}

// blocks: Y (s + 3), then Z (s + 2) and the fp inverse or, after them, W (s + nb), P (2 s + 6), Qe (s + 3), X (L), R
// (nb), the ring's hold and the largest of its forward, a block's product (the top block's and the others'; none for the
// S kernel's high product) and the residue step. Both savings that moved these takes cost W16 divrem 2n / n in the same
// band (bench/runs/2026-10-30_mem): P scoped to the estimate, on top of the ring's hold (2 s + 6 limbs, +5-9 % at
// 100K-230K), and the residue's product in the spent W (residue_of's spare, L limbs; +3-7 % at 110K-230K).
status blocks_quote(div_plan &p, const tuning &tu, int force, status *beyond, size_t s0_extra = 0) noexcept {
    const size_t nb = size_t(p.nb), qn = size_t(p.na - p.nb + 1), s = size_t(p.s), t = size_t(p.t);
    const size_t s0 = qn - (t - 1) * s;
    uint64_t fpb = 0;
    const status st = fp_inv_need(int64_t(s) + 2, nb, p.threads, fpb, tu);
    if (!st.ok()) return st;
    const bool multi = s0_extra > 0 || t >= 3 || (t == 2 && residue_want(p.want) == residue_want::remainder);
    residue_plan_for(p, s + 1, tu, force, multi);
    const mul_rule rule{&tu, p.threads, false, false, beyond};
    estimate_plan(p, s0, tu, s0_extra);
    const bool ymid = p.yspec && p.ysp.kind == uint8_t(spectrum_kind::ntt48) && p.ysp.ntt.middle;
    uint64_t prod = 0;
    if (s + 3 > size_t(fp_inline_max)) {
        if (p.yspec) {
            prod = p.ysp.apply_bytes;
        } else {
            prod = sbn4::algo::max(mul_need_of(s + 3, s + 2, false, rule).frame, mul_need_of(s + 3, s0 + 2, false, rule).frame);
            if (s0_extra && s0_extra != s0 && s0_extra != s)
                prod = sbn4::algo::max(prod, mul_need_of(s + 3, s0_extra + 2, false, rule).frame);
        }
    }
    const uint64_t step = sbn4::algo::max(sbn4::algo::max<uint64_t>(residue_prepare_bytes(p.res), p.yspec ? p.ysp.forward_bytes : 0),
                                   sbn4::algo::max(prod, residue_step_bytes(p.res, s + 1, nb, rule)));
    const uint64_t res = limbs_bytes(s + nb) + (ymid ? 0 : limbs_bytes(2 * s + 6)) + limbs_bytes(s + 3) +
                         limbs_bytes(residue_limbs(p.res)) + limbs_bytes(nb) + residue_hold_bytes(p.res) +
                         (p.yspec ? p.ysp.table_bytes + take_bytes(p.ysp.spectrum_bytes) : 0) + step;
    p.frame_bytes = limbs_bytes(s + 3) + sbn4::algo::max(limbs_bytes(s + 2) + fpb, res);
    return ok_status();
}

// halves: the Hensel part (a', b': s and min(s, nb) limbs, the Hensel division), then the top's Z (qn - s + 1),
// Qt (qn - s + 2) and the fp division.
status halves_quote(div_plan &p, const tuning &tu, status *beyond) noexcept {
    const size_t nb = size_t(p.nb), qn = size_t(p.na - p.nb + 1), h = size_t(p.s);
    const mul_rule rule{&tu, p.threads, false, false, beyond};
    const uint64_t low = limbs_bytes(h) + limbs_bytes(sbn4::algo::min(h, nb)) + bdiv_q_bytes(h, sbn4::algo::min(h, nb), rule);
    uint64_t top = 0;
    if (h < qn) {
        uint64_t fpb = 0;
        const status st = fp_div_need(int64_t(qn - h) + 1, nb, p.threads, fpb, tu);
        if (!st.ok()) return st;
        top = limbs_bytes(qn - h + 1) + limbs_bytes(qn - h + 2) + fpb;
    }
    p.frame_bytes = sbn4::algo::max(low, top);
    return ok_status();
}

// ---- execution ----

void run_word(const div_plan &p, limb *q, limb *r, const limb *a, const limb *b) noexcept {
    const size_t na = size_t(p.na), nb = size_t(p.nb);
    limb rr[2] = {nb == 2 ? a[na - 1] : 0, 0};   // the first remainder: a's top nb - 1 limbs
    core::div_short(q, rr, a, na - (nb - 1), 0, b, nb);
    if (r) std::memcpy(r, rr, nb * sizeof(limb));
}

void run_school(const div_plan &p, limb *q, limb *r, const limb *a, const limb *b, limb *work) noexcept {
    const size_t na = size_t(p.na), nb = size_t(p.nb), qn = na - nb + 1;
    std::memcpy(r, a + qn, (nb - 1) * sizeof(limb));
    r[nb - 1] = 0;
    core::div_school(q, r, a, qn, b, nb, work);
}

void run_single(const div_plan &p, const exec &e, limb *q, limb *r, const limb *a, const limb *b, const tuning &tu) noexcept {
    const size_t na = size_t(p.na), nb = size_t(p.nb), qn = na - nb + 1;
    const residue_want want = residue_want(p.want);
    frame_scope scope(e.stack);
    limb *Qe = e.stack.take<limb>(qn + 2);   // the fp division's qn + 1 limbs at grid -1, a zero limb above
    fxr o{};
    const status st = fp_div_call(e, o, Qe, fx{a, int64_t(na), uint64_t(na)}, fx{b, int64_t(nb), uint64_t(nb)}, guard_leps, tu);
    SBN4_INVARIANT(st.ok(), "div single: the fp division within the plan's quote");
    (void)st;
    grid_in_place(e, Qe, qn + 2, o, -1);
    const bool certain = guard_settle(Qe, qn);
    limb *qc = Qe + 1;
    if (want == residue_want::exact || (want == residue_want::quotient && certain)) {
        exec_copy(e, q, qc, qn);
        return;
    }
    limb *X = e.stack.take<limb>(size_t(residue_limbs(p.res))), *R = r ? r : e.stack.take<limb>(nb);
    const residue_engine eng = residue_prepare(p.res, e, b, nb);
    residue_of(eng, e, X, a, na, qc, qn + 1, b, nb, mul_rule{&tu, p.threads, false}, tu);
    settle_residue(e, qc, qn + 1, R, X, eng, certain, b, nb);
    exec_copy(e, q, qc, qn);
}

// dst[0 .. n) = (src >> v) mod B^n for src of sn limbs (zero above), v < 64.
void shift_down(limb *dst, const limb *src, size_t sn, size_t n, unsigned v) noexcept {
    for (size_t i = 0; i < n; ++i) {
        const limb lo = i < sn ? src[i] : 0, hi = i + 1 < sn ? src[i + 1] : 0;
        dst[i] = v ? lo >> v | hi << (64 - v) : lo;
    }
}

void run_hensel(const div_plan &p, limb *q, const limb *a, const limb *b) noexcept {
    const size_t na = size_t(p.na), nb = size_t(p.nb), qn = na - nb + 1, bn = sbn4::algo::min(qn, nb);
    limb bb[div_hensel_nb];   // min(qn, nb) <= div_hensel_nb (plan/div.hpp)
    size_t z = 0;
    while (!b[z]) ++z;
    const unsigned v = unsigned(__builtin_ctzll(b[z]));
    shift_down(bb, b + z, nb - z, bn, v);
    shift_down(q, a + z, na - z, qn, v);
    // probe hu52 (pinned clock): the IFMA kernel 0.6-0.9 of the scalar one from 10 divisor limbs on 64 quotient limbs and
    // more, 1.0-1.5x slower on short quotients (its setup)
    if (bn >= div_hensel_u52_nb && qn >= div_hensel_u52_qn) core::bdiv_q_u52(q, qn, bb, bn);
    else core::bdiv_q_school(q, q, bb, bn, qn, core::binvert_limb(bb[0]));
}

void run_halves(const div_plan &p, const exec &e, limb *q, const limb *a, const limb *b, const tuning &tu) noexcept {
    const size_t na = size_t(p.na), nb = size_t(p.nb), qn = na - nb + 1, h = size_t(p.s);
    {   // q mod B^h from the bottom: a / b = a' / b' with b' = b / 2^j odd (b | a: a has the factor too); b' of the
        // plan's min(h, nb) limbs (zero above b's), as quoted
        frame_scope scope(e.stack);
        size_t z = 0;
        while (!b[z]) ++z;
        const unsigned v = unsigned(__builtin_ctzll(b[z]));
        const size_t bn = sbn4::algo::min(h, nb);
        limb *A = e.stack.take<limb>(h), *Bv = e.stack.take<limb>(bn);
        shift_down(A, a + z, na - z, h, v);
        shift_down(Bv, b + z, nb - z, bn, v);
        bdiv_q(e, q, A, Bv, bn, h, mul_rule{&tu, p.threads, false});
    }
    if (h == qn) return;
    // the top qn - h limbs at grid h - 1: Qt within 5 of q / B^(h - 1) = q_hi B + q[h - 1] + [0, 1), so Qt - q[h - 1] is
    // within 6 of q_hi B: round at its low limb
    frame_scope scope(e.stack);
    const size_t m = qn - h;
    limb *Z = e.stack.take<limb>(m + 1), *Qt = e.stack.take<limb>(m + 2);
    fxr o{};
    const status st = fp_div_call(e, o, Z, fx{a, int64_t(na), uint64_t(na)}, fx{b, int64_t(nb), uint64_t(nb)},
                              guard_leps + 64 * int64_t(h), tu);
    SBN4_INVARIANT(st.ok(), "div halves: the fp division within the plan's quote");
    (void)st;
    grid_limbs(e, Qt, m + 2, Z, o, int64_t(h) - 1);
    (void)core::sub_1(Qt, m + 2, q[h - 1]);
    if (Qt[0] >> 63) (void)core::add_1(Qt + 1, m + 1, 1);
    exec_copy(e, q + h, Qt + 1, m);
}

void run_blocks(const div_plan &p, const exec &e, limb *q, limb *r, const limb *a, const limb *b, const tuning &tu) noexcept {
    const size_t na = size_t(p.na), nb = size_t(p.nb), qn = na - nb + 1, s = size_t(p.s), t = size_t(p.t);
    const residue_want want = residue_want(p.want);
    const mul_rule rule{&tu, p.threads, false};
    frame_scope scope(e.stack);
    // Y = B^(nb + s + 1) / b within 4 (s + 3 limbs: at most B^(s + 2) + 3): 1/b at grid -(nb + s + 1)
    limb *Y = e.stack.take<limb>(s + 3);
    const int64_t gy = -int64_t(nb + s + 1);
    {
        frame_scope inverse(e.stack);   // Z, released for the blocks
        limb *Z = e.stack.take<limb>(s + 2);
        fxr o{};
        const status st = fp_inv_call(e, o, Z, fx{b, int64_t(nb), uint64_t(nb)}, 64 * gy + 2, tu);
        SBN4_INVARIANT(st.ok(), "div blocks: the fp inverse within the plan's quote");
        (void)st;
        grid_limbs(e, Y, s + 3, Z, o, gy);
    }
    const bool ymid = p.yspec && p.ysp.kind == uint8_t(spectrum_kind::ntt48) && p.ysp.ntt.middle;
    limb *W = e.stack.take<limb>(s + nb), *P = ymid ? nullptr : e.stack.take<limb>(2 * s + 6);
    limb *Qe = e.stack.take<limb>(s + 3);
    limb *X = e.stack.take<limb>(size_t(residue_limbs(p.res))), *R = e.stack.take<limb>(nb);
    // the estimate by the S kernel's high product where it runs inline (s + 3 <= fp_inline_max: about half the full
    // product, no frame), Y at its grid
    const bool high = s + 3 <= size_t(fp_inline_max);
    const void *ytab = nullptr;
    void *ys = nullptr;
    if (p.yspec) {   // Y's spectrum once (its tables, its forward)
        ytab = spectrum_tables(p.ysp, e.stack, e.team);
        ys = e.stack.take(size_t(p.ysp.spectrum_bytes), 64);
        spectrum_forward(p.ysp, ytab, e, ys, Y, s + 3);
    }
    size_t yl = s + 3;
    while (yl > 1 && !Y[yl - 1]) --yl;
    const fx yf{Y, gy + int64_t(yl), uint64_t(yl)};
    const residue_engine eng = residue_prepare(p.res, e, b, nb);
    // the first remainder: a's top nb - 1 limbs; the top block takes what the others leave
    exec_copy(e, R, a + qn, nb - 1);
    R[nb - 1] = 0;
    size_t pos = qn;
    for (size_t j = 0; j < t; ++j) {
        const size_t sj = j ? s : qn - (t - 1) * s;
        const bool last = j + 1 == t;
        exec_copy(e, W, a + (pos - sj), sj);
        exec_copy(e, W + sj, R, nb);
        // the estimate W Y / B^(nb + s + 1) at grid -1 into Qe (s + 3 limbs: the guard, the queried s + 1 and a carry):
        // the S kernel's high product of W and Y; else W's top sj + 2 limbs (W / B^(nb - 2)) times Y, its limbs from
        // s + 2 (zero above a short top block's product)
        if (high) {
            size_t wl = sj + nb;
            while (wl && !W[wl - 1]) --wl;
            if (!wl) {
                std::memset(Qe, 0, (s + 3) * sizeof(limb));
            } else {
                const fx wf{W, int64_t(wl), uint64_t(wl)};
                const fxr po = sbn4_fp_mul(P, &wf, &yf, guard_leps);
                grid_limbs(Qe, s + 3, P, po, -1);
            }
        } else {
            if (ymid) {
                spectrum_apply(p.ysp, ytab, e, Qe, W + (nb - 2), 2 * s + 5, ys, Y, s + 3, spectrum_mode::middle, tu,
                               nullptr, 0, sj + 2);
                if (Qe[s + 2] == ~limb(0)) std::memset(Qe, 0, (s + 3) * sizeof(limb));
            } else {
                if (p.yspec) spectrum_apply(p.ysp, ytab, e, P, W + (nb - 2), sj + 2, ys, Y, s + 3, spectrum_mode::linear, tu);
                else mul_by_rule(e, P, Y, s + 3, W + (nb - 2), sj + 2, false, rule);
                if (sj < s) exec_zero(e, P + (s + sj + 5), s - sj);
                exec_copy(e, Qe, P + (s + 2), s + 3);
            }
        }
        const bool certain = guard_settle(Qe, s + 1);
        limb *qc = Qe + 1;
        if (last && (want == residue_want::exact || (want == residue_want::quotient && certain))) {
            exec_copy(e, q + (pos - sj), qc, sj);
            break;
        }
        residue_of(eng, e, X, W, sj + nb, qc, s + 1, b, nb, rule, tu);
        settle_residue(e, qc, s + 1, R, X, eng, certain, b, nb);
        exec_copy(e, q + (pos - sj), qc, sj);
        pos -= sj;
    }
    if (r) exec_copy(e, r, R, nb);
}

void run_blocks_pair(const div_plan &p, const exec &e, limb *q0, const limb *a0, size_t na0,
                     limb *q1, const limb *a1, size_t na1, const limb *b, const tuning &tu) noexcept {
    const size_t nb = size_t(p.nb), s = size_t(p.s);
    const mul_rule rule{&tu, p.threads, false};
    frame_scope scope(e.stack);
    limb *Y = e.stack.take<limb>(s + 3);
    const int64_t gy = -int64_t(nb + s + 1);
    {
        frame_scope inverse(e.stack);
        limb *Z = e.stack.take<limb>(s + 2);
        fxr o{};
        const status st = fp_inv_call(e, o, Z, fx{b, int64_t(nb), uint64_t(nb)}, 64 * gy + 2, tu);
        SBN4_INVARIANT(st.ok(), "div blocks pair: the fp inverse within the plan's quote");
        (void)st;
        grid_limbs(e, Y, s + 3, Z, o, gy);
    }
    const bool ymid = p.yspec && p.ysp.kind == uint8_t(spectrum_kind::ntt48) && p.ysp.ntt.middle;
    limb *W = e.stack.take<limb>(s + nb), *P = ymid ? nullptr : e.stack.take<limb>(2 * s + 6);
    limb *Qe = e.stack.take<limb>(s + 3);
    limb *X = e.stack.take<limb>(size_t(residue_limbs(p.res))), *R = e.stack.take<limb>(nb);
    const bool high = s + 3 <= size_t(fp_inline_max);
    const void *ytab = nullptr;
    void *ys = nullptr;
    if (p.yspec) {
        ytab = spectrum_tables(p.ysp, e.stack, e.team);
        ys = e.stack.take(size_t(p.ysp.spectrum_bytes), 64);
        spectrum_forward(p.ysp, ytab, e, ys, Y, s + 3);
    }
    size_t yl = s + 3;
    while (yl > 1 && !Y[yl - 1]) --yl;
    const fx yf{Y, gy + int64_t(yl), uint64_t(yl)};
    const residue_engine eng = residue_prepare(p.res, e, b, nb);

    auto run_one = [&](limb *q, const limb *a, size_t na) {
        const size_t qn = na - nb + 1;
        const size_t t = (qn + s - 1) / s;
        exec_copy(e, R, a + qn, nb - 1);
        R[nb - 1] = 0;
        size_t pos = qn;
        for (size_t j = 0; j < t; ++j) {
            const size_t sj = j ? s : qn - (t - 1) * s;
            const bool last = j + 1 == t;
            exec_copy(e, W, a + (pos - sj), sj);
            exec_copy(e, W + sj, R, nb);
            if (high) {
                size_t wl = sj + nb;
                while (wl && !W[wl - 1]) --wl;
                if (!wl) {
                    std::memset(Qe, 0, (s + 3) * sizeof(limb));
                } else {
                    const fx wf{W, int64_t(wl), uint64_t(wl)};
                    const fxr po = sbn4_fp_mul(P, &wf, &yf, guard_leps);
                    grid_limbs(Qe, s + 3, P, po, -1);
                }
            } else {
                if (ymid) {
                    spectrum_apply(p.ysp, ytab, e, Qe, W + (nb - 2), 2 * s + 5, ys, Y, s + 3, spectrum_mode::middle, tu,
                                   nullptr, 0, sj + 2);
                    if (Qe[s + 2] == ~limb(0)) std::memset(Qe, 0, (s + 3) * sizeof(limb));
                } else {
                    if (p.yspec) spectrum_apply(p.ysp, ytab, e, P, W + (nb - 2), sj + 2, ys, Y, s + 3, spectrum_mode::linear, tu);
                    else mul_by_rule(e, P, Y, s + 3, W + (nb - 2), sj + 2, false, rule);
                    if (sj < s) exec_zero(e, P + (s + sj + 5), s - sj);
                    exec_copy(e, Qe, P + (s + 2), s + 3);
                }
            }
            const bool certain = guard_settle(Qe, s + 1);
            limb *qc = Qe + 1;
            if (last) {
                exec_copy(e, q + (pos - sj), qc, sj);
                break;
            }
            residue_of(eng, e, X, W, sj + nb, qc, s + 1, b, nb, rule, tu);
            settle_residue(e, qc, s + 1, R, X, eng, certain, b, nb);
            exec_copy(e, q + (pos - sj), qc, sj);
            pos -= sj;
        }
    };
    run_one(q0, a0, na0);
    run_one(q1, a1, na1);
}

}  // namespace

div_method div_method_for(size_t na, size_t nb, residue_want want) noexcept {
    if (nb <= 2) return div_method::word;
    const size_t qn = na - nb + 1;
    if (want == residue_want::exact) {
        if (hensel_fits(qn, nb)) return div_method::hensel;
        if (halves_split(qn, nb)) return div_method::halves;
    }
    // the schoolbook's remainder is free: without one (the quotient) the single block wins earlier (probe qapi, the one-call
    // paths: the frameless schoolbook ahead on divisors to 10 limbs, to qn nb <= 48 on 11..16, behind from 18 limbs)
    const bool quotient_small = nb <= div_school_quotient_nb || (nb <= 16 && qn * nb <= div_school_quotient_area);
    const bool small = qn <= div_school_area / nb && (want == residue_want::remainder || quotient_small);
    if (small || (nb <= div_school_nb && qn <= div_school_qn)) return div_method::school;
    return block_count(qn, nb, want) > 1 ? div_method::blocks : div_method::single;
}

status div_query_method(size_t na, size_t nb, residue_want want, div_method m, size_t s,
                        const mul_limits &lim, div_plan &out, const tuning &tu, int residue) noexcept {
    SBN4_COUNT_QUERY_KEY(div, na, nb, unsigned(want), unsigned(m), s, lim.memory_bytes, lim.threads, &tu, uint64_t(int64_t(residue)));
    SBN4_REQUIRE(nb >= 1 && na >= nb, "div query: na >= nb >= 1");
    div_plan p{};
    p.na = na, p.nb = nb;
    p.threads = lim.threads ? lim.threads : 1;
    p.method = uint8_t(m);
    p.want = uint8_t(want);
    const size_t qn = na - nb + 1;
    p.s = qn, p.t = 1;
    status st = ok_status(), beyond = ok_status();   // beyond: an inner product past the L tier (mul_rule)
    switch (m) {
    case div_method::word:
        if (nb > 2) return unsupported();
        break;
    case div_method::school:
        if (nb < 3) return unsupported();
        p.frame_bytes = limbs_bytes(core::div_school_work(nb)) + (want == residue_want::remainder ? 0 : limbs_bytes(nb));
        break;
    case div_method::single:
        st = single_quote(p, tu, residue, &beyond);
        break;
    case div_method::blocks: {
        if (nb < 3) return unsupported();
        // s from the count (blocks of equal length), then the count of s (the top block takes the rest: 1 .. s limbs)
        const uint64_t t0 = s ? (qn + s - 1) / s : block_count(qn, nb, want);
        p.s = (qn + t0 - 1) / t0;
        p.t = (qn + p.s - 1) / p.s;
        if (p.t < 2) return unsupported();
        st = blocks_quote(p, tu, residue, &beyond);
        break;
    }
    case div_method::halves:
        if (want != residue_want::exact) return unsupported();
        p.s = s ? sbn4::algo::min(s, qn) : halves_split(qn, nb) ? halves_split(qn, nb) : (qn + 1) / 2;
        st = halves_quote(p, tu, &beyond);
        break;
    case div_method::hensel:
        if (want != residue_want::exact || !hensel_fits(qn, nb)) return unsupported();
        break;
    }
    if (!st.ok()) return st;
    if (!beyond.ok()) return beyond;
    if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes) return insufficient(p.frame_bytes, lim.memory_bytes);
    out = p;
    return ok_status();
}

status div_query(size_t na, size_t nb, residue_want want, const mul_limits &lim, div_plan &p,
                 const tuning &tu) noexcept {
    return div_query_method(na, nb, want, div_method_for(na, nb, want), 0, lim, p, tu);
}

// Contract 01: q (na - nb + 1 limbs) and r (nb, when given) overlap neither each other nor a, b (the checked build's
// test; inline: unused in release builds).
inline bool div_apart(const limb *q, const limb *r, const limb *a, size_t na, const limb *b, size_t nb) noexcept {
    const size_t qn = na - nb + 1, rn = r ? nb : 0;
    return disjoint_limbs(q, qn, a, na) && disjoint_limbs(q, qn, b, nb) && disjoint_limbs(r, rn, a, na) &&
           disjoint_limbs(r, rn, b, nb) && disjoint_limbs(q, qn, r, rn);
}

void div_execute(const div_plan &p, const exec &e, limb *q, limb *r, const limb *a, const limb *b, const tuning &tu) noexcept {
    SBN4_EXECUTION_SCOPE();
    SBN4_REQUIRE(a[p.na - 1] != 0 && b[p.nb - 1] != 0, "div execute: normalized operands");
    SBN4_REQUIRE(div_apart(q, r, a, size_t(p.na), b, size_t(p.nb)), "div execute: q and r overlap neither each other nor a, b");
    SBN4_REQUIRE(r || residue_want(p.want) != residue_want::remainder, "div execute: r for the remainder");
    switch (div_method(p.method)) {
    case div_method::word:
        return run_word(p, q, r, a, b);
    case div_method::school: {
        frame_scope scope(e.stack);
        limb *work = e.stack.take<limb>(core::div_school_work(size_t(p.nb)));
        limb *R = r ? r : e.stack.take<limb>(size_t(p.nb));
        return run_school(p, q, R, a, b, work);
    }
    case div_method::single:
        return run_single(p, e, q, r, a, b, tu);
    case div_method::blocks:
        return run_blocks(p, e, q, r, a, b, tu);
    case div_method::halves:
        return run_halves(p, e, q, a, b, tu);
    case div_method::hensel:
        return run_hensel(p, q, a, b);
    }
}

status div_pair_query(size_t na0, size_t na1, size_t nb, const mul_limits &lim, div_pair_plan &out,
                      const tuning &tu) noexcept {
    SBN4_REQUIRE(nb >= 1 && na0 >= nb && na1 >= nb, "div pair query: na0, na1 >= nb >= 1");
    div_pair_plan pp{};
    pp.na0 = na0, pp.na1 = na1;
    const size_t na_max = sbn4::algo::max(na0, na1);
    const div_method m = div_method_for(na_max, nb, residue_want::exact);
    if (m == div_method::blocks && nb >= 3) {
        const size_t qn_max = na_max - nb + 1;
        const uint64_t t0 = block_count(qn_max, nb, residue_want::exact);
        div_plan p{};
        p.na = na_max, p.nb = nb;
        p.threads = lim.threads ? lim.threads : 1;
        p.method = uint8_t(div_method::blocks);
        p.want = uint8_t(residue_want::exact);
        p.s = (qn_max + t0 - 1) / t0;
        p.t = (qn_max + p.s - 1) / p.s;
        if (p.t >= 2) {
            const size_t na_min = sbn4::algo::min(na0, na1);
            const size_t qn_min = na_min - nb + 1;
            const size_t t_min = (qn_min + size_t(p.s) - 1) / size_t(p.s);
            const size_t s0_extra = qn_min - (t_min - 1) * size_t(p.s);
            status beyond = ok_status();
            const status st = blocks_quote(p, tu, -1, &beyond, s0_extra);
            if (!st.ok()) return st;
            if (!beyond.ok()) return beyond;
            if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes) return insufficient(p.frame_bytes, lim.memory_bytes);
            pp.p0 = p;
            pp.frame_bytes = p.frame_bytes;
            pp.shared = 1;
            out = pp;
            return ok_status();
        }
    }
    const mul_limits unlim{0, lim.threads};
    const status s0 = div_query(na0, nb, residue_want::exact, unlim, pp.p0, tu);
    if (!s0.ok()) return s0;
    if (na1 == na0) {
        pp.p1 = pp.p0;
    } else {
        const status s1 = div_query(na1, nb, residue_want::exact, unlim, pp.p1, tu);
        if (!s1.ok()) return s1;
    }
    pp.frame_bytes = sbn4::algo::max(pp.p0.frame_bytes, pp.p1.frame_bytes);
    if (lim.memory_bytes && pp.frame_bytes > lim.memory_bytes) return insufficient(pp.frame_bytes, lim.memory_bytes);
    out = pp;
    return ok_status();
}

void divexact_pair_execute(const div_pair_plan &pp, const exec &e, limb *q0, const limb *a0, size_t na0,
                           limb *q1, const limb *a1, size_t na1, const limb *b, const tuning &tu) noexcept {
    SBN4_EXECUTION_SCOPE();
    const size_t nb = size_t(pp.p0.nb);
    SBN4_REQUIRE(na0 == pp.na0 && na1 == pp.na1 && na0 >= nb && na1 >= nb, "divexact pair: lengths match plan");
    SBN4_REQUIRE(a0[na0 - 1] != 0 && a1[na1 - 1] != 0 && b[nb - 1] != 0, "divexact pair: normalized operands");
    if (pp.shared) {
        run_blocks_pair(pp.p0, e, q0, a0, na0, q1, a1, na1, b, tu);
        return;
    }
    div_execute(pp.p0, e, q0, nullptr, a0, b, tu);
    div_execute(pp.p1, e, q1, nullptr, a1, b, tu);
}

status fdiv_residue(const exec &e, limb *q, limb *r, const limb *a, size_t na, const limb *b, size_t nb,
                    residue_want want, const tuning &tu) noexcept {
    SBN4_REQUIRE(nb >= 1 && na >= nb && b[nb - 1] != 0, "fdiv_residue: na >= nb >= 1, b's top limb nonzero");
    SBN4_REQUIRE(r || want != residue_want::remainder, "fdiv_residue: r for the remainder");
    SBN4_REQUIRE(div_apart(q, r, a, na, b, nb), "fdiv_residue: q and r overlap neither each other nor a, b");
    const size_t qn = na - nb + 1;
    size_t n = na;
    while (n && !a[n - 1]) --n;
    if (n < nb) {   // a < B^(nb - 1) <= b
        std::memset(q, 0, qn * sizeof(limb));
        if (r) {
            std::memcpy(r, a, n * sizeof(limb));
            std::memset(r + n, 0, (nb - n) * sizeof(limb));
        }
        return ok_status();
    }
    const size_t qn1 = n - nb + 1;
    const div_method m = div_method_for(n, nb, want);
    if (m == div_method::word || m == div_method::school || m == div_method::hensel) {
        div_plan p{};
        p.na = n, p.nb = nb, p.s = qn1, p.t = 1, p.threads = 1;
        p.method = uint8_t(m), p.want = uint8_t(want);
        if (m == div_method::word) {
            run_word(p, q, r, a, b);
        } else if (m == div_method::hensel) {
            run_hensel(p, q, a, b);
        } else {
            limb work[core::div_school_work(div_school_area)], rr[div_school_area];
            run_school(p, q, r ? r : rr, a, b, work);
        }
    } else {
        div_plan p;
        const uint64_t room = e.stack.room(1);
        const status st = div_query(n, nb, want, mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu);
        if (!st.ok()) return st;
        div_execute(p, e, q, r, a, b, tu);
    }
    if (qn1 < qn) std::memset(q + qn1, 0, (qn - qn1) * sizeof(limb));
    return ok_status();
}

div_info div_describe(const div_plan &p) noexcept {
    return {div_method(p.method), residue_kind(p.res.kind), p.yspec != 0, p.s, p.t, p.res.ring};
}

const char *div_method_name(div_method m) noexcept {
    switch (m) {
    case div_method::word: return "word";
    case div_method::school: return "school";
    case div_method::single: return "single";
    case div_method::blocks: return "blocks";
    case div_method::halves: return "halves";
    case div_method::hensel: return "hensel";
    }
    return "?";
}

}  // namespace sbn4::plan
