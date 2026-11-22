// SPDX-License-Identifier: LGPL-3.0-or-later
// Hensel division on the products (plan/bdiv.hpp). Own code.
#include "plan/bdiv.hpp"
#include "core/bdiv.hpp"
#include "plan/fold.hpp"
#include "plan/mulmid.hpp"
#include "common/algo.hpp"
#include <cstring>

namespace sbn4::plan {

namespace {

using core::limb;

constexpr uint64_t limbs_bytes(uint64_t n) noexcept { return n ? take_bytes(n * sizeof(limb)) : 0; }

// The precisions from m down: m_0 = m, m_{i+1} = ceil(m_i / 2) while m_i > school_max (none for a short divisor);
// returns the count (the last one the schoolbook's base).
size_t ladder(size_t m, size_t bn, size_t school_max, size_t *ms) noexcept {
    size_t n = 0;
    ms[n++] = m;
    while (ms[n - 1] > school_max && bn > bdiv_school_bn) {
        ms[n] = (ms[n - 1] + 1) / 2;
        ++n;
    }
    return n;
}

// The window floor(u v / B^(vn - 1)) + c, |c| <= 1, of un x vn (un >= vn) by its plan (plan/mulmid.hpp): no memory limit,
// the rule's width.
mulmid_plan window_plan(size_t un, size_t vn, const mul_rule &rule) noexcept {
    mulmid_plan p{};
    const status st = mulmid_query(un, vn, mul_limits{0, rule.threads}, p, *rule.tu);
    SBN4_INVARIANT(st.ok(), "bdiv: the middle product's plan");
    (void)st;
    return p;
}

// E[0 .. m) = the limbs above position j of a product P of which the limb at j is known (t) and the window W[0 .. m + 1)
// is floor(P / B^j) + c mod B^(m + 1), |c| <= 1: W - t has c at its low limb, the rest is E (borrowed once for c < 0).
// W is overwritten; E may be W + 1.
void window_limbs(limb *E, limb *W, size_t m, limb t) noexcept {
    (void)core::sub_1(W, m + 1, t);
    if (W[0] >> 63) (void)core::add_1(W + 1, m, 1);
    if (E != W + 1) std::memmove(E, W + 1, m * sizeof(limb));
}

// The step's product P = u v mod B^n with P mod B^k known (u of at least n limbs: the window of u[0 .. n) x v[0 .. k)
// from limb k - 1; a shorter u: the low product, the longer operand first): P's limbs k .. n into E. known(j) gives P's
// limb j < k.
uint64_t upper_bytes(size_t un, size_t k, size_t n, const mul_rule &rule) noexcept {
    if (un >= n && k >= 2) return limbs_bytes(n - k + 1) + window_plan(n, k, rule).frame_bytes;
    const size_t ul = sbn4::algo::min(un, n);
    return limbs_bytes(n) + mullo_need(sbn4::algo::max(ul, k), sbn4::algo::min(ul, k), n, false, rule).frame;
}
template <class Known>
void upper(const exec &ex, limb *E, const limb *u, size_t un, const limb *v, size_t k, size_t n, Known known,
           const mul_rule &rule) noexcept {
    frame_scope scope(ex.stack);
    if (un >= n && k >= 2) {
        limb *W = ex.stack.take<limb>(n - k + 1);
        const mulmid_plan mp = window_plan(n, k, rule);
        mulmid_execute(mp, ex, W, u, v, *rule.tu);
        window_limbs(E, W, n - k, known(k - 1));
        return;
    }
    limb *P = ex.stack.take<limb>(n);
    const size_t ul = sbn4::algo::min(un, n);
    if (ul >= k) mullo(ex, P, u, ul, v, k, n, false, rule);
    else mullo(ex, P, v, k, u, ul, n, false, rule);
    std::memcpy(E, P + k, (n - k) * sizeof(limb));
}

}  // namespace

uint64_t binvert_bytes(size_t m, size_t bn, const mul_rule &rule, size_t school_max) noexcept {
    size_t ms[64];
    const size_t L = ladder(m, bn, school_max, ms);
    uint64_t bytes = limbs_bytes(ms[L - 1]);
    for (size_t i = L - 1; i-- > 0;) {
        const size_t n = ms[i], k = ms[i + 1];
        bytes = sbn4::algo::max(bytes, 2 * limbs_bytes(n - k) +
                                    sbn4::algo::max(upper_bytes(bn, k, n, rule), mullo_need(k, n - k, n - k, false, rule).frame));
    }
    return bytes;
}

void binvert(const exec &ex, limb *x, const limb *b, size_t bn, size_t m, const mul_rule &rule, size_t school_max) noexcept {
    SBN4_REQUIRE(bn >= 1 && (b[0] & 1) && m >= 1, "binvert: an odd divisor");
    size_t ms[64];
    const size_t L = ladder(m, bn, school_max, ms);
    {   // the base: 1 / b by the schoolbook
        frame_scope scope(ex.stack);
        const size_t n = ms[L - 1];
        limb *r = ex.stack.take<limb>(n);
        std::memset(r, 0, n * sizeof(limb));
        r[0] = 1;
        core::bdiv_q_school(x, r, b, sbn4::algo::min(bn, n), n, core::binvert_limb(b[0]));
    }
    for (size_t i = L - 1; i-- > 0;) {   // k -> n limbs: b x = 1 + E B^k (mod B^n), x[k .. n) = -(x E) mod B^(n - k)
        const size_t n = ms[i], k = ms[i + 1];
        frame_scope scope(ex.stack);
        limb *E = ex.stack.take<limb>(n - k), *T = ex.stack.take<limb>(n - k);
        upper(ex, E, b, bn, x, k, n, [](size_t j) { return limb(j == 0); }, rule);
        mullo(ex, T, x, k, E, n - k, n - k, false, rule);
        for (size_t j = 0; j < n - k; ++j) x[k + j] = ~T[j];
        (void)core::add_1(x + k, n - k, 1);
    }
}

uint64_t bdiv_q_bytes(size_t h, size_t bn, const mul_rule &rule, size_t school_max) noexcept {
    if (h <= school_max || bn <= bdiv_school_bn) return limbs_bytes(h);
    const size_t h1 = (h + 1) / 2, h2 = h - h1, bh = sbn4::algo::min(bn, h);
    const uint64_t second = limbs_bytes(h2) + sbn4::algo::max(upper_bytes(bh, h1, h, rule), mullo_need(h2, h1, h2, false, rule).frame);
    return limbs_bytes(h1) + sbn4::algo::max({binvert_bytes(h1, bn, rule, school_max), mullo_need(h1, h1, h1, false, rule).frame, second});
}

void bdiv_q(const exec &ex, limb *q, const limb *a, const limb *b, size_t bn, size_t h, const mul_rule &rule,
            size_t school_max) noexcept {
    SBN4_REQUIRE(bn >= 1 && (b[0] & 1) && h >= 1, "bdiv_q: an odd divisor");
    frame_scope scope(ex.stack);
    if (h <= school_max || bn <= bdiv_school_bn) {
        limb *r = ex.stack.take<limb>(h);
        std::memcpy(r, a, h * sizeof(limb));
        core::bdiv_q_school(q, r, b, sbn4::algo::min(bn, h), h, core::binvert_limb(b[0]));
        return;
    }
    // Karp-Markstein: x = b^-1 mod B^h1, q0 = a x mod B^h1; a - q0 b = 0 (mod B^h1), so the next limbs are
    // ((a - q0 b) / B^h1) x mod B^h2
    const size_t h1 = (h + 1) / 2, h2 = h - h1, bh = sbn4::algo::min(bn, h);
    limb *x = ex.stack.take<limb>(h1);
    binvert(ex, x, b, bn, h1, rule, school_max);
    mullo(ex, q, a, h1, x, h1, h1, false, rule);
    limb *E = ex.stack.take<limb>(h2);
    upper(ex, E, b, bh, q, h1, h, [a](size_t j) { return a[j]; }, rule);   // q0 b = a (mod B^h1)
    (void)core::sub_n(E, a + h1, E, h2);
    mullo(ex, q + h1, E, h2, x, h1, h2, false, rule);
}

}  // namespace sbn4::plan
