// SPDX-License-Identifier: LGPL-3.0-or-later
// The block-tail chain on a backend (series/ops.hpp; docs/design/bsplit.md 3.4, 3.5, 3.9): generic code, handles and
// bounds only.
#include "common/check.hpp"
#include "series/engine.hpp"
#include "series/ops.hpp"
#include <algorithm>

namespace sbn4::series {
namespace {

// the kept words at block i: the rule, at most the exact tail's length (truncation past it does nothing)
uint64_t words(const series_facts &F, const uint64_t *cut, unsigned m, double bits, unsigned i) noexcept {
    return std::min(series_kept_words(F, bits, cut[i], m), series_exact_room(F, part::t, cut[i], cut[m]));
}
// the tail's N and D at block i (the chain from cut[i]) at most these limbs
uint64_t tail_n(const series_facts &F, const uint64_t *cut, unsigned m, double bits, unsigned i) noexcept {
    return std::min(words(F, cut, m, bits, i), series_exact_room(F, part::t, cut[i], cut[m]));
}
uint64_t tail_d(const series_facts &F, const uint64_t *cut, unsigned m, double bits, unsigned i) noexcept {
    return std::min(words(F, cut, m, bits, i), series_exact_room(F, part::d, cut[i], cut[m]));
}
void rooms(const series_facts &F, const uint64_t *cut, unsigned m, double bits, uint64_t &nroom, uint64_t &droom) noexcept {
    nroom = series_exact_room(F, part::t, cut[m - 1], cut[m]), droom = series_exact_room(F, part::d, cut[m - 1], cut[m]);
    for (unsigned i = 0; i + 1 < m; ++i) {
        nroom = std::max(nroom, words(F, cut, m, bits, i) + 6);
        droom = std::max(droom, series_exact_room(F, part::d, cut[i], cut[i + 1]) + tail_d(F, cut, m, bits, i + 1) + 1);
    }
}

}  // namespace

uint64_t series_chain_room(const series_facts &F, const uint64_t *cut, unsigned m, double bits) noexcept {
    uint64_t nroom, droom;
    rooms(F, cut, m, bits, nroom, droom);
    return std::max(nroom, droom);
}

void series_chain(const series_facts &F, const series_backend &B, const uint64_t *cut, unsigned m, double bits,
                  series_handle n, series_handle d) noexcept {
    SBN4_REQUIRE(m >= 1, "series_chain: at least one block");
    const merge_program prog = merge_program_of(F.kind);
    void *const X = B.ctx;
    uint64_t nroom, droom;
    rooms(F, cut, m, bits, nroom, droom);
    // two sets of N and D, the caller's and one more; the last block starts in the one the m - 1 merges end in the
    // caller's
    const series_handle on = B.make(X, nroom), od = B.make(X, droom);
    const series_handle set_n[2] = {n, on}, set_d[2] = {d, od};
    unsigned cur = (m - 1) % 2;
    B.node(X, cut[m - 1], cut[m], need_t | need_d, set_n[cur], set_d[cur], set_n[cur]);
    {
        const uint64_t w = words(F, cut, m, bits, m - 1);
        B.truncate(X, set_n[cur], w), B.truncate(X, set_d[cur], w);
    }
    const unsigned nb = F.kind == recipe::common ? (need_t | need_d | need_u) : (need_t | need_d);
    for (unsigned i = m - 1; i-- > 0;) {
        const uint64_t lo = cut[i], mid = cut[i + 1], hi = cut[m], w = words(F, cut, m, bits, i);
        // the block (exact, a resident subtree) and its bounds; the tail's
        const uint64_t bt = series_exact_room(F, part::t, lo, mid), bd = series_exact_room(F, part::d, lo, mid);
        const uint64_t bu = nb & need_u ? series_exact_room(F, part::u, lo, mid) : 1;
        const series_handle T = B.make(X, bt), D = B.make(X, bd), U = B.make(X, bu);
        B.node(X, lo, mid, nb, T, D, U);
        const series_handle tn = set_n[cur], td = set_d[cur];
        const uint64_t tnb = tail_n(F, cut, m, bits, i + 1), tdb = tail_d(F, cut, m, bits, i + 1);
        auto op = [&](operand o) { return o == operand::lt ? T : o == operand::ld ? D : o == operand::lu ? U : o == operand::rt ? tn : td; };
        auto bound = [&](operand o) { return o == operand::lt ? bt : o == operand::ld ? bd : o == operand::lu ? bu : o == operand::rt ? tnb : tdb; };
        const series_handle outs[2] = {set_n[cur ^ 1], set_d[cur ^ 1]};
        for (unsigned x = 0; x < 2; ++x) {
            const merge_output &mo = prog.out[x];
            auto product = [&](int8_t q, series_handle r) {
                const merge_product &mp = prog.prod[q];
                B.mul(X, r, op(mp.a), op(mp.b), bound(mp.a), bound(mp.b));
                if (mp.scaled) B.scale(X, r, int64_t(F.term.stride) * int64_t(hi - mid));
            };
            if (mo.prod[1] < 0 && mo.plus == operand::none) {   // one product (D): exact, truncated
                product(mo.prod[0], outs[x]);
                B.truncate(X, outs[x], w);
                continue;
            }
            // a sum: the two terms cut to the window of w + 2 words below the larger one's top, added, truncated
            const merge_product &m0 = prog.prod[mo.prod[0]];
            const series_handle p0 = B.make(X, bound(m0.a) + bound(m0.b) + 1);
            product(mo.prod[0], p0);
            series_handle p1{UINT32_MAX}, second;
            if (mo.prod[1] >= 0) {
                const merge_product &m1 = prog.prod[mo.prod[1]];
                p1 = B.make(X, bound(m1.a) + bound(m1.b) + 1);
                product(mo.prod[1], p1);
                second = p1;
            } else
                second = op(mo.plus);   // the tail's N: dead after this merge, its window may change
            const series_meta a0 = B.meta(X, p0), a1 = B.meta(X, second);
            if (a0.n || a1.n) {
                const int64_t top = std::max(a0.n ? a0.top : INT64_MIN, a1.n ? a1.top : INT64_MIN);
                const int64_t cutbit = top - int64_t(64 * (w + 2));
                B.window(X, p0, cutbit), B.window(X, second, cutbit);
            }
            B.add(X, outs[x], p0, second);
            B.truncate(X, outs[x], w);
            if (p1.id != UINT32_MAX) B.release(X, p1);
            B.release(X, p0);
        }
        B.release(X, U), B.release(X, D), B.release(X, T);
        cur ^= 1;
    }
    SBN4_INVARIANT(cur == 0, "series_chain: the result in the caller's handles");
    B.release(X, od), B.release(X, on);
}

}  // namespace sbn4::series
