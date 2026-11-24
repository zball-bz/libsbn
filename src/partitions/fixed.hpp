// SPDX-License-Identifier: LGPL-3.0-or-later
// The p(n) job's arithmetic in fixed point on planned shapes (docs/design/partitions.md 4.8; docs/proofs/partitions.md 4b).
//
// Every value has a planned length and scale: a product of an a-limb and a b-limb value is one integer product of
// that shape (plan::mul_query / mul_execute), so the frames are known before the run. The run and its quote are one
// code path: ctx<false> runs on the exec's frame, ctx<true> meters it (the same takes in the same order, each as
// take_bytes: n + 63 for the alignment, and each sub-call's planned frame on top: contract 05's exact quote by a dry
// run). In a metering pass values do not exist: the data operations are skipped, the shapes are the plan's.
#pragma once
#include "api/fp.hpp"
#include "common/check.hpp"
#include "common/frame.hpp"
#include "core/div_short.hpp"
#include "core/word.hpp"
#include "plan/mul.hpp"
#include "plan/slot.hpp"
#include "team/exec.hpp"
#include "common/algo.hpp"
#include <cstring>

namespace sbn4::partitions::detail {

using limb = uint64_t;
using fp::fx;
using fp::fxr;

// Each value is taken with 64 bytes after it: the product kernels' tail loads read whole vectors (masked; the
// sanitizer checks the vector), and a frame poisons what it rewinds
inline constexpr size_t take_slack = 8;

template <bool Meter> struct ctx;

// The mid terms (docs/proofs/partitions.md 6c): on a rank of their own, every product through one slot (S: the largest
// mid term's operands) on that rank alone, so a product's frame is the slot's need or a padded copy of the slot's
// shape; sub_max (the meter's): the largest frame of the plans a mid term's exp, root or trig call takes at its class
// limbs (class_up)
struct mid_mode {
    plan::slot S;
    uint64_t sub_max = 0;
};
inline plan::mul_rule mid_rule() noexcept { return plan::mul_rule{&plan::default_tuning(), 1, false}; }
// a mid product's frame at most: the slot's need and its padded copies (slot_bytes) and the padded product's room
inline uint64_t mid_mul_bytes(const mid_mode &m) noexcept {
    return plan::slot_bytes(m.S) + plan::take_bytes(uint64_t(m.S.an + m.S.bn) * 8);
}

// The run: takes from the exec's frame; products by their plans on the exec's team (threads ranks).
template <> struct ctx<false> {
    static constexpr bool meter = false;
    const exec &e;
    unsigned threads;
    const mid_mode *mid = nullptr;   // a mid term's run on a rank
    limb *take(size_t n) noexcept { return e.stack.take<limb>(n + take_slack); }
    frame::mark save() const noexcept { return e.stack.save(); }
    void rewind(frame::mark m) noexcept { e.stack.rewind(m); }
    // r[0 .. an + bn) = a b (square: b is a, bn = an)
    void mul(limb *r, const limb *a, size_t an, const limb *b, size_t bn, bool square = false) noexcept {
        if (mid) {   // as it is where its need is within the slot's (or the frame's room), else on padded copies
            const plan::mul_rule rule = mid_rule();
            const plan::slot &S = mid->S;
            SBN4_REQUIRE(an <= S.an && bn <= S.bn, "pn: a mid term's product within its slot");
            const plan::mul_need need = plan::mul_need_of(an, bn, square, rule);
            if (need.stack <= S.need.stack && (need.frame <= S.need.frame || need.frame <= e.stack.room(1)))
                return plan::mul_by_rule(e, r, a, an, square ? a : b, bn, square, rule);
            frame_scope scope(e.stack);
            limb *A = e.stack.take<limb>(S.an), *B = e.stack.take<limb>(S.bn), *R = e.stack.take<limb>(S.an + S.bn);
            std::memcpy(A, a, an * 8), std::memset(A + an, 0, (S.an - an) * 8);
            std::memcpy(B, square ? a : b, bn * 8), std::memset(B + bn, 0, (S.bn - bn) * 8);
            plan::mul_by_rule(e, R, A, S.an, B, S.bn, false, rule);
            std::memcpy(r, R, (an + bn) * 8);
            return;
        }
        plan::mul_limits ml;
        ml.threads = threads;
        plan::mul_plan p;
        const status s = plan::mul_query(an, bn, square, ml, p);
        SBN4_REQUIRE(s.ok(), "pn: a planned product");
        (void)s;
        plan::mul_execute(p, e, r, a, square ? a : b);
    }
    // a sub-call of the fp layer runs on the frame by itself (its plan within the room the quote left)
    void sub(uint64_t) noexcept {}
};

// The meter: the frame's high-water mark of the same sequence, for any alignment of the frame's base.
template <> struct ctx<true> {
    static constexpr bool meter = true;
    unsigned threads;
    uint64_t used = 0, peak = 0;
    const mid_mode *mid = nullptr;   // the mid terms' bound: a product's frame mid_mul_bytes
    uint64_t budget = 0;             // the query's memory limit (0: none): a sub-plan's on what the takes leave
    uint64_t left() const noexcept { return budget ? (budget > used ? budget - used : 1) : 0; }
    struct mark_t {
        uint64_t used;
    };
    limb *take(size_t n) noexcept {
        used += uint64_t(n + take_slack) * 8 + 63;
        peak = sbn4::algo::max(peak, used);
        return nullptr;
    }
    mark_t save() const noexcept { return {used}; }
    void rewind(mark_t m) noexcept { used = m.used; }
    void mul(limb *, const limb *, size_t an, const limb *, size_t bn, bool square = false) noexcept {
        if (mid) {
            if (an > mid->S.an || bn > mid->S.bn) failed = true;
            return sub(mid_mul_bytes(*mid));
        }
        plan::mul_limits ml;
        ml.threads = threads;
        plan::mul_plan p;
        if (plan::mul_query(an, bn, square, ml, p).ok()) sub(p.frame_bytes);
        else failed = true;
    }
    void sub(uint64_t frame_bytes) noexcept { peak = sbn4::algo::max(peak, used + frame_bytes); }
    bool failed = false;   // a sub-plan refused (beyond its limits): the query reports it
};

// Fixed-point values: magnitude limbs d[0 .. n), value (-1)^neg sum d[i] B^(i - f) for the caller's f.
struct fv {
    limb *d;
    size_t n;
    bool neg;
};

// d[0 .. n) = the limbs of x at absolute positions [top - n, top) (B^j units; zeros outside x): a truncation (or zero
// padding) of |x| to that window; the caller knows |x| < B^top.
inline void align_copy(limb *d, size_t n, int64_t top, const fx &x) noexcept {
    const int64_t xn = fp::len(x.ns), xlo = x.e - xn, lo = top - int64_t(n);
    for (size_t i = 0; i < n; ++i) {
        const int64_t j = lo + int64_t(i) - xlo;
        d[i] = j >= 0 && j < xn ? x.d[j] : 0;
    }
}

// The fx view of n limbs at scale B^(top - n) (normalized: the top zero limbs dropped; zero gives n = 0)
inline fx view(const limb *d, size_t n, int64_t top, bool neg = false) noexcept {
    while (n && !d[n - 1]) --n, --top;
    return fx{d, n ? top : 0, uint64_t(n) | (neg && n ? fp::sign_bit : 0)};
}

// r = a + b on signed magnitudes of n limbs each (|a + b| < B^n); returns r's sign
inline bool sm_add(limb *r, const limb *a, bool sa, const limb *b, bool sb, size_t n) noexcept {
    if (sa == sb) {
        const limb c = core::add_n(r, a, b, n);
        SBN4_REQUIRE(!c, "pn: a fixed-point sum within its limbs");
        (void)c;
        return sa;
    }
    size_t i = n;
    while (i && a[i - 1] == b[i - 1]) --i;
    if (!i) {
        std::memset(r, 0, n * 8);
        return false;
    }
    if (a[i - 1] > b[i - 1]) {
        core::sub_n(r, a, b, n);
        return sa;
    }
    core::sub_n(r, b, a, n);
    return sb;
}

// r[0 .. n) = floor(a / w) for a word w (a: n limbs)
inline void div_word(limb *r, const limb *a, size_t n, limb w) noexcept {
    limb rem = 0;
    core::div_short(r, &rem, a, n, 0, &w, 1);
}

}  // namespace sbn4::partitions::detail
