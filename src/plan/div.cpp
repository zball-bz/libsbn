// SPDX-License-Identifier: LGPL-3.0-or-later
// Integer division by fdiv_residue (plan/div.hpp, docs/design/div.md).
#include "plan/div.hpp"
#include "api/fp.hpp"
#include "core/div_school.hpp"
#include "core/bdiv.hpp"
#include "core/div_short.hpp"
#include "plan/bdiv.hpp"
#include "plan/fold.hpp"
#include <algorithm>
#include <cstring>

namespace sbn4::plan {

namespace {

using core::limb;
using fp::fx;
using fp::fxr;

// A block's estimate is one guard limb below the integer grid, within E / B of W / b (fdiv E = 4; blocks: 1/b 4 and the
// S kernel's high product 4, or 1/b 4, the cut window 1 and the floor 1). A guard limb in [G, B - 1 - G] decides the floor
// and a positive residue; G covers each.
constexpr limb guard_margin = 16;
constexpr int64_t guard_leps = -62;   // the fp entries' grid L2 = floor((leps - 2) / 64) = -1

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

// dst[0 .. n) = the limbs of an fp result (z, o) at grids g .. g + n (zero outside z).
void grid_limbs(limb *dst, size_t n, const limb *z, const fxr &o, int64_t g) noexcept {
    const int64_t zn = fp::len(o.ns), z0 = o.e - zn, lo = std::max(g, z0), hi = std::min(g + int64_t(n), z0 + zn);
    std::memset(dst, 0, n * sizeof(limb));
    if (zn && lo < hi) std::memcpy(dst + (lo - g), z + (lo - z0), size_t(hi - lo) * sizeof(limb));
}

// The verdict on an estimate Qe[0 .. m + 2) (Qe[0] the guard limb, the integer part above it, its top limb free for a
// carry): true when the guard limb decides the floor (the integer part); else Qe's integer part becomes the nearest
// integer.
bool settle(limb *Qe, size_t m) noexcept {
    const limb g = Qe[0];
    if (g >= guard_margin && g <= ~limb(0) - guard_margin) return true;
    if (g >> 63) (void)core::add_1(Qe + 1, m + 1, 1);
    return false;
}

// x[0 .. L) = w[0 .. wn) mod (B^L - 1), either representative of zero.
void fold_ring(limb *x, const limb *w, size_t wn, size_t L) noexcept {
    const size_t first = std::min(wn, L);
    std::memcpy(x, w, first * sizeof(limb));
    if (first < L) std::memset(x + first, 0, (L - first) * sizeof(limb));
    for (size_t at = L; at < wn; at += L) {
        const size_t len = std::min(L, wn - at);
        limb c = core::add_n(x, x, w + at, len);
        if (c && len < L) c = core::add_1(x + len, L - len, c);
        while (c) c = core::add_1(x, L, c);   // B^L = 1 (mod B^L - 1)
    }
}

// The residue's product (plan/div.hpp residue_kind): its modulus' limbs and, on a PQ16 ring, b's spectrum; on an
// NTT48 ring its tables.
struct residue_engine {
    residue_kind kind;
    size_t L;
    const spectrum_plan *sp;
    const void *tab;
    void *bs;
    const ntt48_plan *nt;
};

// What residue_of takes from the frame, alignment included (qcn: the estimate's limbs).
uint64_t residue_step_bytes(const div_plan &p, size_t qcn, const mul_rule &rule) noexcept {
    const size_t L = size_t(p.ring);
    if (residue_kind(p.residue) == residue_kind::low)
        return limbs_bytes(L) + mullo_need(qcn, size_t(p.nb), L, false, rule).frame;
    if (residue_kind(p.residue) == residue_kind::ntt48_ring)
        return limbs_bytes(L) + p.nt.work_bytes + (p.nt.work_alignment > 64 ? p.nt.work_alignment : 64) - 1;
    return limbs_bytes(L) + p.sp.apply_bytes;
}

// X[0 .. L) = (W - qc b) mod M, canonical (M = B^L, resp. B^L - 1): W of wn limbs, qc of qcn limbs (qcn <= L on a ring).
void residue_of(const residue_engine &R, const exec &e, limb *X, const limb *W, size_t wn, const limb *qc, size_t qcn,
                const limb *b, size_t nb, const mul_rule &rule, const tuning &tu) noexcept {
    const size_t L = R.L;
    frame_scope scope(e.stack);
    limb *P = e.stack.take<limb>(L);
    if (R.kind == residue_kind::low) {
        mullo(e, P, qc, qcn, b, nb, L, false, rule);
        const size_t w = std::min(wn, L);
        std::memcpy(X, W, w * sizeof(limb));
        if (w < L) std::memset(X + w, 0, (L - w) * sizeof(limb));
        (void)core::sub_n(X, X, P, L);
        return;
    }
    fold_ring(X, W, wn, L);
    if (R.kind == residue_kind::ntt48_ring) {
        void *work = e.stack.take(R.nt->work_bytes, R.nt->work_alignment < 64 ? 64 : R.nt->work_alignment);
        ntt48_execute(*R.nt, R.tab, P, qc, b, work, e.team);
    } else {
        spectrum_apply(*R.sp, R.tab, e, P, qc, qcn, R.bs, b, nb, spectrum_mode::ring, tu);
    }
    if (core::sub_n(X, X, P, L)) (void)core::sub_1(X, L, 1);   // + B^L - 1: P < B^L - 1, so no second borrow
    size_t i = 0;
    while (i < L && X[i] == ~limb(0)) ++i;
    if (i == L) std::memset(X, 0, L * sizeof(limb));
}

// The block's quotient and remainder from the verdict and X = (W - qc b) mod M: certain, or X <= M / 2 (the top bit
// clear), R = X; else the nearest integer was one too large: qc - 1 and R = b - (M - X) = b + X (+ 1 on a ring) - B^L.
// qc of qcn limbs in place; R into Rout (nb limbs).
void settle_residue(limb *qc, size_t qcn, limb *Rout, const limb *X, size_t L, bool certain, residue_kind kind,
                    const limb *b, size_t nb) noexcept {
    if (certain || !(X[L - 1] >> 63)) {
        const size_t m = std::min(L, nb);
        std::memcpy(Rout, X, m * sizeof(limb));
        if (m < nb) std::memset(Rout + m, 0, (nb - m) * sizeof(limb));
        return;
    }
    (void)core::sub_1(qc, qcn, 1);
    const limb c = kind != residue_kind::low ? 1 : 0;
    if (L >= nb) {   // the limbs at nb and above only take carries upward: mod B^nb
        (void)core::add_n(Rout, b, X, nb, c);
        return;
    }
    std::memcpy(Rout + L, b + L, (nb - L) * sizeof(limb));
    const limb cy = core::add_n(Rout, b, X, L, c);
    if (cy) (void)core::add_1(Rout + L, nb - L, cy);
    (void)core::sub_1(Rout + L, nb - L, 1);
}

// The residue's plan: low for a short divisor or a short estimate; a ring of at least max(nb, qcn) limbs (no fold of
// the estimate) where a PQ16 shape runs it.
void residue_plan(div_plan &p, size_t qcn, const tuning &tu, int force) noexcept {
    const size_t nb = size_t(p.nb);
    p.sp = spectrum_plan{};
    p.residue = uint8_t(residue_kind::low);
    p.ring = nb;
    if (force == 0 || (force < 0 && (nb < div_ring_min || qcn * (nb >= div_ring_short ? 8 : 4) < nb))) return;
    const spectrum_use use{uint64_t(qcn), uint64_t(nb), spectrum_mode::ring};
    spectrum_plan sp{};
    if (spectrum_query(std::max<uint64_t>(nb, qcn), &use, 1, sp, tu).ok()) {
        p.residue = uint8_t(residue_kind::ring);
        p.ring = sp.ring;
        p.sp = sp;
        return;
    }
    // no PQ16 shape holds it: an NTT48 Flat ring of at least max(nb, qcn) limbs, of the primes whose ring costs least
    // (primes times slots: a ring of 2^l slots per prime; with the L tier rule's primes alone the ring doubled at some
    // lengths, nb 142935: 278528 limbs where 6 primes hold 147456, a +39 % spike)
    if (nb < div_ntt48_ring_min || 2 * qcn < nb) return;   // a short estimate: the low product (no stored b on this ring)
    const uint64_t c0 = std::max<uint64_t>(nb, qcn);
    uint64_t best = UINT64_MAX;
    for (unsigned np = 4; np <= 10; ++np) {
        ntt48_plan q{};
        if (!ntt48_query_ring(qcn, nb, size_t(c0), np, q).ok()) continue;
        const uint64_t cost = uint64_t(np) << q.row_log;
        if (cost >= best) continue;
        best = cost;
        p.residue = uint8_t(residue_kind::ntt48_ring);
        p.ring = ntt48_ring_limbs(q);
        p.nt = q;
    }
}

// What a ring engine holds while its blocks run (tables, b's spectrum) and its forward's frame.
uint64_t engine_hold_bytes(const div_plan &p) noexcept {
    if (residue_kind(p.residue) == residue_kind::ntt48_ring) return take_bytes(p.nt.table_bytes);
    if (residue_kind(p.residue) != residue_kind::ring) return 0;
    return p.sp.table_bytes + take_bytes(p.sp.spectrum_bytes);
}
residue_engine engine_prepare(const div_plan &p, const exec &e, const limb *b) noexcept {
    residue_engine R{residue_kind(p.residue), size_t(p.ring), nullptr, nullptr, nullptr, nullptr};
    if (R.kind == residue_kind::ntt48_ring) {
        R.nt = &p.nt;
        frame tables(e.stack.take(size_t(p.nt.table_bytes), 64), size_t(p.nt.table_bytes));
        R.tab = ntt48_prepare(p.nt, tables, e.team);
        return R;
    }
    if (R.kind != residue_kind::ring) return R;
    R.sp = &p.sp;
    R.tab = spectrum_tables(p.sp, e.stack, e.team);
    R.bs = e.stack.take(size_t(p.sp.spectrum_bytes), 64);
    spectrum_forward(p.sp, R.tab, e, R.bs, b, size_t(p.nb));
    return R;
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
// product's route is PQ16 (directly or folded) and its shape runs both blocks' products (the top block's W has s0 + 2
// limbs).
void estimate_plan(div_plan &p, size_t s0, const tuning &tu) noexcept {
    const size_t s = size_t(p.s);
    p.yspec = 0;
    p.ysp = spectrum_plan{};
    if (s + 3 <= size_t(fp_inline_max)) return;
    core::pq16_shape shape{};
    const mul_tier tier = route_mul(s + 3, s + 2, false, tu, &shape);
    if (tier != mul_tier::pq16 && tier != mul_tier::pq16_fold) return;
    const spectrum_use uses[2] = {{uint64_t(s + 2), uint64_t(s + 3), spectrum_mode::linear},
                                  {uint64_t(s0 + 2), uint64_t(s + 3), spectrum_mode::linear}};
    spectrum_plan sp{};
    if (!spectrum_query_on(shape, uses, 2, sp, tu).ok()) return;
    p.yspec = 1;
    p.ysp = sp;
}

// The blocks: t of them for qn limbs (plan/div.hpp's targets).
uint64_t block_count(size_t qn, size_t nb, residue_want want) noexcept {
    uint64_t target;
    if (want != residue_want::remainder && nb >= div_ring_min && qn <= nb + 1) return 1;   // no last residue; na <= 2 nb
    if (nb < div_block_mid) {
        target = std::max<uint64_t>(nb, div_block_min);
        if (qn <= 2 * target) return 1;
    } else if (nb < div_ring_min) {
        target = 3 * uint64_t(nb) / 2;
    } else {
        target = qn <= 3 * nb ? uint64_t(nb) / 2 : qn <= 6 * nb ? 2 * uint64_t(nb) / 3 : 3 * uint64_t(nb) / 4;
    }
    return std::max<uint64_t>(1, (2 * uint64_t(qn) + target) / (2 * target));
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

// single: Z (k), Qe (qn + 2), then the fp division or, after it, X (L), R (nb, when the caller has none), the ring's
// hold and the larger of its forward and the residue step.
status single_quote(div_plan &p, const tuning &tu, int force) noexcept {
    const size_t nb = size_t(p.nb), qn = size_t(p.na - p.nb + 1);
    const int64_t k = int64_t(qn) + 1;
    uint64_t fpb = 0;
    const status st = fp_div_need(k, nb, p.threads, fpb, tu);
    if (!st.ok()) return st;
    residue_plan(p, qn + 1, tu, force);
    const mul_rule rule{&tu, p.threads, false};
    const uint64_t res = limbs_bytes(p.ring) + limbs_bytes(nb) + engine_hold_bytes(p) +
                         std::max<uint64_t>(residue_kind(p.residue) == residue_kind::ring ? p.sp.forward_bytes : 0,
                                            residue_step_bytes(p, qn + 1, rule));
    p.frame_bytes = limbs_bytes(uint64_t(k)) + limbs_bytes(qn + 2) + std::max(fpb, res);
    return ok_status();
}

// blocks: Z (s + 2), Y (s + 3), then the fp inverse or, after it, W (s + nb), P (2 s + 6), Qe (s + 3), X (L), R (nb),
// the ring's hold and the largest of its forward, a block's product (the top block's and the others'; none for the S
// kernel's high product) and the residue step.
status blocks_quote(div_plan &p, const tuning &tu, int force) noexcept {
    const size_t nb = size_t(p.nb), qn = size_t(p.na - p.nb + 1), s = size_t(p.s), t = size_t(p.t);
    const size_t s0 = qn - (t - 1) * s;
    uint64_t fpb = 0;
    const status st = fp_inv_need(int64_t(s) + 2, nb, p.threads, fpb, tu);
    if (!st.ok()) return st;
    residue_plan(p, s + 1, tu, force);
    const mul_rule rule{&tu, p.threads, false};
    estimate_plan(p, s0, tu);
    const uint64_t prod = s + 3 <= size_t(fp_inline_max) ? 0   // the S kernel's high product (machine stack)
                          : p.yspec ? std::max(p.ysp.forward_bytes, p.ysp.apply_bytes)
                          : std::max(mul_need_of(s + 3, s + 2, false, rule).frame, mul_need_of(s + 3, s0 + 2, false, rule).frame);
    const uint64_t step = std::max(std::max<uint64_t>(residue_kind(p.residue) == residue_kind::ring ? p.sp.forward_bytes : 0,
                                                      prod),
                                   residue_step_bytes(p, s + 1, rule));
    const uint64_t res = limbs_bytes(s + nb) + limbs_bytes(2 * s + 6) + limbs_bytes(s + 3) + limbs_bytes(p.ring) +
                         limbs_bytes(nb) + engine_hold_bytes(p) +
                         (p.yspec ? p.ysp.table_bytes + take_bytes(p.ysp.spectrum_bytes) : 0) + step;
    p.frame_bytes = limbs_bytes(s + 2) + limbs_bytes(s + 3) + std::max(fpb, res);
    return ok_status();
}

// halves: the Hensel part (a', b': s and min(s, nb) limbs, the Hensel division), then the top's Z (qn - s + 1),
// Qt (qn - s + 2) and the fp division.
status halves_quote(div_plan &p, const tuning &tu) noexcept {
    const size_t nb = size_t(p.nb), qn = size_t(p.na - p.nb + 1), h = size_t(p.s);
    const mul_rule rule{&tu, p.threads, false};
    const uint64_t low = limbs_bytes(h) + limbs_bytes(std::min(h, nb)) + bdiv_q_bytes(h, std::min(h, nb), rule);
    uint64_t top = 0;
    if (h < qn) {
        uint64_t fpb = 0;
        const status st = fp_div_need(int64_t(qn - h) + 1, nb, p.threads, fpb, tu);
        if (!st.ok()) return st;
        top = limbs_bytes(qn - h + 1) + limbs_bytes(qn - h + 2) + fpb;
    }
    p.frame_bytes = std::max(low, top);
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
    limb *Z = e.stack.take<limb>(qn + 1), *Qe = e.stack.take<limb>(qn + 2);
    fxr o{};
    const status st = fp::div(e, o, Z, fx{a, int64_t(na), uint64_t(na)}, fx{b, int64_t(nb), uint64_t(nb)}, guard_leps, tu);
    SBN4_INVARIANT(st.ok(), "div single: the fp division within the plan's quote");
    (void)st;
    grid_limbs(Qe, qn + 2, Z, o, -1);
    const bool certain = settle(Qe, qn);
    limb *qc = Qe + 1;
    if (want == residue_want::exact || (want == residue_want::quotient && certain)) {
        std::memcpy(q, qc, qn * sizeof(limb));
        return;
    }
    limb *X = e.stack.take<limb>(size_t(p.ring)), *R = r ? r : e.stack.take<limb>(nb);
    const residue_engine eng = engine_prepare(p, e, b);
    residue_of(eng, e, X, a, na, qc, qn + 1, b, nb, mul_rule{&tu, p.threads, false}, tu);
    settle_residue(qc, qn + 1, R, X, eng.L, certain, eng.kind, b, nb);
    std::memcpy(q, qc, qn * sizeof(limb));
}

// dst[0 .. n) = (src >> v) mod B^n for src of sn limbs (zero above), v < 64.
void shift_down(limb *dst, const limb *src, size_t sn, size_t n, unsigned v) noexcept {
    for (size_t i = 0; i < n; ++i) {
        const limb lo = i < sn ? src[i] : 0, hi = i + 1 < sn ? src[i + 1] : 0;
        dst[i] = v ? lo >> v | hi << (64 - v) : lo;
    }
}

void run_hensel(const div_plan &p, limb *q, const limb *a, const limb *b) noexcept {
    const size_t na = size_t(p.na), nb = size_t(p.nb), qn = na - nb + 1, bn = std::min(qn, nb);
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
        const size_t bn = std::min(h, nb);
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
    const status st = fp::div(e, o, Z, fx{a, int64_t(na), uint64_t(na)}, fx{b, int64_t(nb), uint64_t(nb)},
                              guard_leps + 64 * int64_t(h), tu);
    SBN4_INVARIANT(st.ok(), "div halves: the fp division within the plan's quote");
    (void)st;
    grid_limbs(Qt, m + 2, Z, o, int64_t(h) - 1);
    (void)core::sub_1(Qt, m + 2, q[h - 1]);
    if (Qt[0] >> 63) (void)core::add_1(Qt + 1, m + 1, 1);
    std::memcpy(q + h, Qt + 1, m * sizeof(limb));
}

void run_blocks(const div_plan &p, const exec &e, limb *q, limb *r, const limb *a, const limb *b, const tuning &tu) noexcept {
    const size_t na = size_t(p.na), nb = size_t(p.nb), qn = na - nb + 1, s = size_t(p.s), t = size_t(p.t);
    const residue_want want = residue_want(p.want);
    const mul_rule rule{&tu, p.threads, false};
    frame_scope scope(e.stack);
    // Y = B^(nb + s + 1) / b within 4 (s + 3 limbs: at most B^(s + 2) + 3): 1/b at grid -(nb + s + 1)
    limb *Z = e.stack.take<limb>(s + 2), *Y = e.stack.take<limb>(s + 3);
    fxr o{};
    const int64_t gy = -int64_t(nb + s + 1);
    const status st = fp::inv(e, o, Z, fx{b, int64_t(nb), uint64_t(nb)}, 64 * gy + 2, tu);
    SBN4_INVARIANT(st.ok(), "div blocks: the fp inverse within the plan's quote");
    (void)st;
    grid_limbs(Y, s + 3, Z, o, gy);
    limb *W = e.stack.take<limb>(s + nb), *P = e.stack.take<limb>(2 * s + 6), *Qe = e.stack.take<limb>(s + 3);
    limb *X = e.stack.take<limb>(size_t(p.ring)), *R = e.stack.take<limb>(nb);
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
    const residue_engine eng = engine_prepare(p, e, b);
    // the first remainder: a's top nb - 1 limbs; the top block takes what the others leave
    std::memcpy(R, a + qn, (nb - 1) * sizeof(limb));
    R[nb - 1] = 0;
    size_t pos = qn;
    for (size_t j = 0; j < t; ++j) {
        const size_t sj = j ? s : qn - (t - 1) * s;
        const bool last = j + 1 == t;
        std::memcpy(W, a + (pos - sj), sj * sizeof(limb));
        std::memcpy(W + sj, R, nb * sizeof(limb));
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
            if (p.yspec) spectrum_apply(p.ysp, ytab, e, P, W + (nb - 2), sj + 2, ys, Y, s + 3, spectrum_mode::linear, tu);
            else mul_by_rule(e, P, Y, s + 3, W + (nb - 2), sj + 2, false, rule);
            if (sj < s) std::memset(P + (s + sj + 5), 0, (s - sj) * sizeof(limb));
            std::memcpy(Qe, P + (s + 2), (s + 3) * sizeof(limb));
        }
        const bool certain = settle(Qe, s + 1);
        limb *qc = Qe + 1;
        if (last && (want == residue_want::exact || (want == residue_want::quotient && certain))) {
            std::memcpy(q + (pos - sj), qc, sj * sizeof(limb));
            break;
        }
        residue_of(eng, e, X, W, sj + nb, qc, s + 1, b, nb, rule, tu);
        settle_residue(qc, s + 1, R, X, eng.L, certain, eng.kind, b, nb);
        std::memcpy(q + (pos - sj), qc, sj * sizeof(limb));
        pos -= sj;
    }
    if (r) std::memcpy(r, R, nb * sizeof(limb));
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
    SBN4_REQUIRE(nb >= 1 && na >= nb, "div query: na >= nb >= 1");
    div_plan p{};
    p.na = na, p.nb = nb;
    p.threads = lim.threads ? lim.threads : 1;
    p.method = uint8_t(m);
    p.want = uint8_t(want);
    const size_t qn = na - nb + 1;
    p.s = qn, p.t = 1;
    status st = ok_status();
    switch (m) {
    case div_method::word:
        if (nb > 2) return unsupported();
        break;
    case div_method::school:
        if (nb < 3) return unsupported();
        p.frame_bytes = limbs_bytes(core::div_school_work(nb)) + (want == residue_want::remainder ? 0 : limbs_bytes(nb));
        break;
    case div_method::single:
        st = single_quote(p, tu, residue);
        break;
    case div_method::blocks: {
        if (nb < 3) return unsupported();
        // s from the count (blocks of equal length), then the count of s (the top block takes the rest: 1 .. s limbs)
        const uint64_t t0 = s ? (qn + s - 1) / s : block_count(qn, nb, want);
        p.s = (qn + t0 - 1) / t0;
        p.t = (qn + p.s - 1) / p.s;
        if (p.t < 2) return unsupported();
        st = blocks_quote(p, tu, residue);
        break;
    }
    case div_method::halves:
        if (want != residue_want::exact) return unsupported();
        p.s = s ? std::min(s, qn) : halves_split(qn, nb) ? halves_split(qn, nb) : (qn + 1) / 2;
        st = halves_quote(p, tu);
        break;
    case div_method::hensel:
        if (want != residue_want::exact || !hensel_fits(qn, nb)) return unsupported();
        break;
    }
    if (!st.ok()) return st;
    if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes) return insufficient(p.frame_bytes, lim.memory_bytes);
    out = p;
    return ok_status();
}

status div_query(size_t na, size_t nb, residue_want want, const mul_limits &lim, div_plan &p,
                 const tuning &tu) noexcept {
    return div_query_method(na, nb, want, div_method_for(na, nb, want), 0, lim, p, tu);
}

void div_execute(const div_plan &p, const exec &e, limb *q, limb *r, const limb *a, const limb *b, const tuning &tu) noexcept {
    SBN4_REQUIRE(a[p.na - 1] != 0 && b[p.nb - 1] != 0, "div execute: normalized operands");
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

status fdiv_residue(const exec &e, limb *q, limb *r, const limb *a, size_t na, const limb *b, size_t nb,
                    residue_want want, const tuning &tu) noexcept {
    SBN4_REQUIRE(nb >= 1 && na >= nb && b[nb - 1] != 0, "fdiv_residue: na >= nb >= 1, b's top limb nonzero");
    SBN4_REQUIRE(r || want != residue_want::remainder, "fdiv_residue: r for the remainder");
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
    return {div_method(p.method), residue_kind(p.residue), p.yspec != 0, p.s, p.t, p.ring};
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
