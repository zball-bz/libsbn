// SPDX-License-Identifier: LGPL-3.0-or-later
#include "plan/fold.hpp"
#include "common/check.hpp"
#include "core/u52.hpp"
#include "plan/mul.hpp"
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

void fold_bnp1(limb *r, const limb *R, limb top, size_t c, const limb *lo, size_t k) noexcept {
    // P = R + top 2^(64c) + Q (2^(64c) + 1) with Q = (lo - R) mod 2^(64k).
    limb *q = r + c;
    core::sub_n(q, lo, R, k);
    limb carry = core::add_n(r, R, q, k);
    if (r != R) std::memcpy(r + k, R + k, (c - k) * sizeof(limb));
    carry = core::add_1(r + k, c - k, carry);
    core::add_1(q, k, carry + top);
}

status mul_folded(frame &stack, limb *r, const limb *a, size_t an, const limb *b, size_t bn, core::pq16_shape shape,
                  const tuning &tu, team_use tm) noexcept {
    const bool square = a == b && an == bn;
    const size_t c = core::pq16_ring_limbs(shape), t = an + bn, k = t > c ? t - c : 0;
    SBN4_REQUIRE(an >= bn && k < c && k < an, "fold geometry");
    frame_scope scope(stack);
    if (k) {   // first, into the high limbs the ring product leaves free; its temporaries are gone before the ring product's
        const status s = mullo(stack, r + c, a, an, b, bn, k, tu, tm);
        if (!s.ok()) return s;
    }
    const limb *x = a;
    size_t xn = an;
    if (an > c) {   // a mod 2^(64c) - 1 (an - c < c: the product is at most 5/4 of the ring)
        limb *w = stack.take<limb>(c);
        limb carry = core::add_n(w, a, a + c, an - c);
        std::memcpy(w + (an - c), a + (an - c), (c - (an - c)) * sizeof(limb));
        carry = core::add_1(w + (an - c), c - (an - c), carry);
        while (carry) carry = core::add_1(w, c, carry);
        x = w;
        xn = c;
    }
    const size_t tb = core::pq16_table_bytes(shape);
    frame tables(stack.take(tb, 128), tb);
    const auto *pt = core::pq16_prepare(tables, shape);
    limb *R = t >= c ? r : stack.take<limb>(c);
    size_t sb = core::pq16_cyclic_scratch_bytes(shape);
    if (tm.width > 1) {   // the team's quote where the frame has it (with less a split still runs, emitting serially)
        const size_t want = core::pq16_cyclic_team_scratch_bytes(shape, tm.width);
        if (want > sb && stack.room(64) >= want) sb = want;
    }
    void *w = stack.take(sb, 64);
    if (tm.width <= 1 || !core::mul_pq16_cyclic_team(R, x, xn, square ? x : b, square ? xn : bn, *pt, w, sb, tm.t, tm.width))
        core::mul_pq16_cyclic(R, x, xn, square ? x : b, square ? xn : bn, *pt, w, sb);
    if (!k) {
        if (R != r) std::memcpy(r, R, t * sizeof(limb));   // the high ring limbs are zero
        return ok_status();
    }
    fold_bnm1(r, r, c, r + c, k);
    return ok_status();
}

status mullo_by(frame &stack, limb *r, const limb *a, const limb *b, size_t k, mullo_entry e, const tuning &tu,
                team_use tm) noexcept {
    const bool square = a == b;
    switch (mullo_method(e.method)) {
    case mullo_method::u52:
        if (k > core::u52_max_limbs) break;
        core::mullo_u52(r, a, b, k);
        return ok_status();
    case mullo_method::mulders: {
        if (k < 2) break;
        // low(a b) = low(a0 b0) + low(a1 b0 + a0 b1, q) B^p, a0 b0 a p x p product (2p >= k limbs).
        const size_t p = std::min(k - 1, (k * e.beta + 99) / 100), q = k - p;
        frame_scope scope(stack);
        limb *t = stack.take<limb>(2 * p);
        status s = mul(stack, t, a, p, b, p, tu, tm);
        if (!s.ok()) return s;
        std::memcpy(r, t, k * sizeof(limb));
        limb *u = stack.take<limb>(q);
        if (!(s = mullo_by(stack, u, a + p, b, q, tune_mullo(tu, false, q), tu, tm)).ok()) return s;
        core::add_n(r + p, r + p, u, q);
        if (square) core::add_n(r + p, r + p, u, q);   // the cross term twice
        else {
            if (!(s = mullo_by(stack, u, a, b + p, q, tune_mullo(tu, false, q), tu, tm)).ok()) return s;
            core::add_n(r + p, r + p, u, q);
        }
        return ok_status();
    }
    default: break;
    }
    frame_scope scope(stack);   // full: the routed product, its low half kept
    limb *t = stack.take<limb>(2 * k);
    const status s = mul(stack, t, a, k, b, k, tu, tm);
    if (!s.ok()) return s;
    std::memcpy(r, t, k * sizeof(limb));
    return ok_status();
}

status mullo(frame &stack, limb *r, const limb *a, size_t an, const limb *b, size_t bn, size_t k, const tuning &tu,
             team_use tm) noexcept {
    if (an >= k && bn >= k) return mullo_by(stack, r, a, b, k, tune_mullo(tu, a == b, k), tu, tm);
    an = std::min(an, k);
    bn = std::min(bn, k);
    while (an && !a[an - 1]) --an;
    while (bn && !b[bn - 1]) --bn;
    if (!an || !bn) {
        std::memset(r, 0, k * sizeof(limb));
        return ok_status();
    }
    frame_scope scope(stack);
    limb *t = stack.take<limb>(an + bn);
    const status s = mul(stack, t, a, an, b, bn, tu, tm);
    if (!s.ok()) return s;
    const size_t n = std::min(k, an + bn);
    std::memcpy(r, t, n * sizeof(limb));
    if (n < k) std::memset(r + n, 0, (k - n) * sizeof(limb));
    return ok_status();
}

}  // namespace sbn4::plan
