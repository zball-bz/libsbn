// SPDX-License-Identifier: LGPL-3.0-or-later
// The block-tail chain on a backend (series/ops.hpp; docs/design/bsplit.md 3.4, 3.5, 3.9): generic code, handles and
// bounds only.
#include "common/check.hpp"
#include "series/engine.hpp"
#include "series/ops.hpp"
#include "common/algo.hpp"
namespace sbn4::series {
namespace {

// the kept words at block i: the rule, at most the exact tail's length (truncation past it does nothing), N's by T's
// room and D's by D's own (docs/proofs/series.md#limited: D cut to T's room when that was below the rule and D's)
uint64_t words(const series_facts &F, const uint64_t *cut, unsigned m, double bits, unsigned i, bounds_memo *mm) noexcept {
    return sbn4::algo::min(series_kept_words(F, bits, cut[i], m, mm), series_exact_room(F, part::t, cut[i], cut[m], mm));
}
uint64_t words_d(const series_facts &F, const uint64_t *cut, unsigned m, double bits, unsigned i, bounds_memo *mm) noexcept {
    return sbn4::algo::min(series_kept_words(F, bits, cut[i], m, mm), series_exact_room(F, part::d, cut[i], cut[m], mm));
}
// the tail's N and D at block i (the chain from cut[i]) at most these limbs
uint64_t tail_n(const series_facts &F, const uint64_t *cut, unsigned m, double bits, unsigned i, bounds_memo *mm) noexcept {
    return words(F, cut, m, bits, i, mm);
}
uint64_t tail_d(const series_facts &F, const uint64_t *cut, unsigned m, double bits, unsigned i, bounds_memo *mm) noexcept {
    return words_d(F, cut, m, bits, i, mm);
}
// N's room: the last block's exact T, a merge's sum (w + 3 limbs of window, + 2) and its spare; D's: the last block's
// exact D and the kept words
void rooms(const series_facts &F, const uint64_t *cut, unsigned m, double bits, uint64_t &nroom, uint64_t &droom,
           bounds_memo *mm) noexcept {
    nroom = series_exact_room(F, part::t, cut[m - 1], cut[m], mm), droom = series_exact_room(F, part::d, cut[m - 1], cut[m], mm);
    for (unsigned i = 0; i + 1 < m; ++i) {
        nroom = sbn4::algo::max(nroom, words(F, cut, m, bits, i, mm) + 6);
        droom = sbn4::algo::max(droom, words_d(F, cut, m, bits, i, mm));
    }
}

// The tail merge's shape (merge.hpp): N's first product reads the tail's D (rd), its second product or added operand the
// tail's N (rt), D's one product the tail's D: true for the three recipes' programs.
bool tail_shape(const merge_program &p) noexcept {
    const merge_output &n = p.out[0], &d = p.out[1];
    auto reads = [&](int8_t q, operand o) { return q >= 0 && (p.prod[q].a == o || p.prod[q].b == o); };
    return n.prod[0] >= 0 && reads(n.prod[0], operand::rd) && !reads(n.prod[0], operand::rt) &&
           (n.prod[1] >= 0 ? reads(n.prod[1], operand::rt) && !reads(n.prod[1], operand::rd) : n.plus == operand::rt) &&
           d.prod[0] >= 0 && d.prod[1] < 0 && d.plus == operand::none && reads(d.prod[0], operand::rd) &&
           !reads(d.prod[0], operand::rt);
}

}  // namespace

uint64_t series_chain_room(const series_facts &F, const uint64_t *cut, unsigned m, double bits, bounds_memo *mm) noexcept {
    uint64_t nroom, droom;
    rooms(F, cut, m, bits, nroom, droom, mm);
    return sbn4::algo::max(nroom, droom);
}

void series_chain(const series_facts &F, const series_backend &B, const uint64_t *cut, unsigned m, double bits,
                  series_handle n, series_handle d, bounds_memo *mm) noexcept {
    SBN4_REQUIRE(m >= 1, "series_chain: at least one block");
    const merge_program prog = merge_program_of(F.kind);
    SBN4_INVARIANT(tail_shape(prog), "series_chain: the recipe's tail merge");
    void *const X = B.ctx;
    // the last block into n and d
    B.node(X, cut[m - 1], cut[m], need_t | need_d, n, d, n);
    {
        B.truncate(X, n, words(F, cut, m, bits, m - 1, mm)), B.truncate(X, d, words_d(F, cut, m, bits, m - 1, mm));
    }
    const unsigned nb = F.kind == recipe::common ? (need_t | need_d | need_u) : (need_t | need_d);
    const merge_output &oN = prog.out[0], &oD = prog.out[1];
    for (unsigned i = m - 1; i-- > 0;) {
        const uint64_t lo = cut[i], mid = cut[i + 1], hi = cut[m], w = words(F, cut, m, bits, i, mm),
                       wd = words_d(F, cut, m, bits, i, mm);
        // the block (exact, a resident subtree) and its bounds; the tail's
        const uint64_t bt = series_exact_room(F, part::t, lo, mid, mm), bd = series_exact_room(F, part::d, lo, mid, mm);
        const uint64_t bu = nb & need_u ? series_exact_room(F, part::u, lo, mid, mm) : 1;
        const series_handle T = B.make(X, bt), D = B.make(X, bd), U = B.make(X, bu);
        B.node(X, lo, mid, nb, T, D, U);
        const uint64_t tnb = tail_n(F, cut, m, bits, i + 1, mm), tdb = tail_d(F, cut, m, bits, i + 1, mm);
        auto op = [&](operand o) { return o == operand::lt ? T : o == operand::ld ? D : o == operand::lu ? U : o == operand::rt ? n : d; };
        auto bound = [&](operand o) { return o == operand::lt ? bt : o == operand::ld ? bd : o == operand::lu ? bu : o == operand::rt ? tnb : tdb; };
        auto product = [&](int8_t q) {   // into a new handle of the product's room
            const merge_product &mp = prog.prod[q];
            const series_handle r = B.make(X, bound(mp.a) + bound(mp.b) + 1);
            B.mul(X, r, op(mp.a), op(mp.b), bound(mp.a), bound(mp.b));
            if (mp.scaled) B.scale(X, r, int64_t(F.term.stride) * int64_t(hi - mid));
            return r;
        };
        // the products that read the tail's D, then D: its truncated new value (the old one dead). N's first term is
        // kept to its top w + 3 limbs at once (the window of the sum below keeps no more of it: its cut lies at most
        // w + 2 words below the larger top), so its full product is gone before D's runs
        const series_handle p0 = product(oN.prod[0]);
        B.compact(X, p0, w + 3);
        {
            const series_handle df = product(oD.prod[0]);
            B.assign(X, d, df, wd);
            B.release(X, df);
        }
        // the products that read the tail's N, then N: the sum of the terms cut to the window of w + 2 words below the
        // larger one's top (the tail's N dead once its product is taken)
        const bool two = oN.prod[1] >= 0;
        const series_handle second = two ? product(oN.prod[1]) : n;
        const series_meta a0 = B.meta(X, p0), a1 = B.meta(X, second);
        if (a0.n || a1.n) {
            const int64_t top = sbn4::algo::max(a0.n ? a0.top : INT64_MIN, a1.n ? a1.top : INT64_MIN);
            const int64_t cutbit = top - int64_t(64 * (w + 2));
            B.window(X, p0, cutbit), B.window(X, second, cutbit);
        }
        if (two) {
            B.add(X, n, p0, second);
            B.release(X, second);
        } else {   // N plus a product (hyper): the sum apart, then into N
            const series_handle s = B.make(X, w + 6);
            B.add(X, s, p0, n);
            B.assign(X, n, s, w + 6);
            B.release(X, s);
        }
        B.truncate(X, n, w);
        B.release(X, p0);
        B.release(X, U), B.release(X, D), B.release(X, T);
    }
}

}  // namespace sbn4::series
