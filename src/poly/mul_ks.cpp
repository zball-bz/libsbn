// SPDX-License-Identifier: LGPL-3.0-or-later
// Kronecker Substitution (Harvey KS2 for full mul, exact guarded KS1 + plan::mulmid for mulmid)
// lifting (Z / N Z)[x] -> Z[x] -> plan::mul / plan::mulmid (u52 / PQ16 / NTT48 + team).
// Used as the O(d * k * log(d * k)) large-modulus tier when N exceeds CRT-NTT prime capacity.
#include "common/algo.hpp"
#include "common/check.hpp"
#include "core/word.hpp"
#include "plan/div.hpp"
#include "plan/mul.hpp"
#include "plan/mulmid.hpp"
#include "poly/poly.hpp"
#include <cstring>

namespace sbn4::poly {

namespace {

inline unsigned ceil_log2(size_t n) noexcept {
    if (n <= 1) return 0;
    return 64u - unsigned(__builtin_clzll(n - 1));
}

// Compute signed A(B) = A_even + A_odd and A(-B) = A_even - A_odd where B = 2^(64 * w2).
// Each coefficient occupies w2 limbs (w2 >= nm + 1), so even and odd sums have ZERO carry overlap!
// Output `ap` and `am` each have length `n * w2` limbs; `am_neg` is true iff A(-B) < 0.
void ks2_eval_pm(core::limb *ap, core::limb *am, bool &am_neg, const core::limb *a, size_t na, size_t nm,
                 size_t w2) noexcept {
    const size_t total = na * w2;
    std::memset(ap, 0, total * sizeof(core::limb));
    std::memset(am, 0, total * sizeof(core::limb));

    // ap = A_even + A_odd = direct packing of a[i] at limb i * w2 (since each a[i] < 2^(64*nm) <= 2^(64*w2)).
    for (size_t i = 0; i < na; ++i) std::memcpy(ap + i * w2, a + i * nm, nm * sizeof(core::limb));

    // Compute A_even and A_odd into temporary layout:
    // Actually am = |A_even - A_odd|: compare highest non-zero coefficient!
    // Because each slot has width w2 > nm limbs, A_even has non-zeros ONLY at even indices 2k,
    // and A_odd has non-zeros ONLY at odd indices 2k + 1!
    // Find highest non-zero coefficient index `top` of a:
    size_t top = na;
    while (top && is_zero_n(a + (top - 1) * nm, nm)) --top;
    if (top == 0) {
        am_neg = false;
        return;
    }
    // If highest non-zero coeff index `top - 1` is ODD, then A_odd > A_even, so A(-B) < 0!
    // Otherwise (top - 1 is EVEN), A_even >= A_odd, so A(-B) >= 0!
    am_neg = (((top - 1) & 1u) != 0);

    // Fill am with positive part and subtract negative part:
    // Positive indices have parity == (am_neg ? 1 : 0); negative indices have opposite parity.
    const size_t pos_par = am_neg ? 1u : 0u;
    for (size_t i = pos_par; i < top; i += 2) std::memcpy(am + i * w2, a + i * nm, nm * sizeof(core::limb));
    // Subtract each negative-parity coefficient at offset i * w2 (guaranteed no overall borrow!).
    for (size_t i = 1u - pos_par; i < top; i += 2) {
        if (is_zero_n(a + i * nm, nm)) continue;
        core::limb br = core::sub_n(am + i * w2, am + i * w2, a + i * nm, nm);
        if (br) (void)core::sub_1(am + i * w2 + nm, total - (i * w2 + nm), br);
    }
}

// Reduce an array of `count` integers (each `w_limbs` limbs, contiguous stride `stride_limbs`) mod N into `out[i * nm]`.
status batch_reduce_mod_n(const poly_mod_ctx &ctx, const exec &e, core::limb *out, const core::limb *in, size_t count,
                          size_t w_limbs, size_t stride_limbs, const plan::tuning &tu) noexcept {
    const mod_ring &ring = ctx.ring;
    const size_t nm = ring.nm;
    const size_t avail = e.stack.room(64);
    plan::div_plan dp{};
    status st = plan::div_query(w_limbs, nm, plan::residue_want::remainder, {avail, 1}, dp, tu);
    if (!st.ok()) return st;

    frame_scope sc(e.stack);
    auto *qtmp = e.stack.take<core::limb>(w_limbs - nm + 2);
    auto *rem = e.stack.take<core::limb>(nm);
    plan::mul_plan mp{};
    core::limb *prod = nullptr;
    if (ring.mont_domain) {
        st = plan::mul_query(nm, nm, false, {e.stack.room(64), 1}, mp, tu);
        if (!st.ok()) return st;
        prod = e.stack.take<core::limb>(2 * nm);
    }

    for (size_t i = 0; i < count; ++i) {
        const core::limb *src = in + i * stride_limbs;
        const size_t sn = strip_limbs(src, w_limbs);
        if (sn < nm || (sn == nm && cmp_n(src, ring.m, nm) < 0)) {
            std::memset(rem, 0, nm * sizeof(core::limb));
            if (sn) std::memcpy(rem, src, sn * sizeof(core::limb));
        } else if (sn == w_limbs) {
            frame_scope dsc(e.stack);
            plan::div_execute(dp, e, qtmp, rem, src, ring.m, tu);
        } else {
            plan::div_plan dp_sn{};
            status dst = plan::div_query(sn, nm, plan::residue_want::remainder, {e.stack.room(64), 1}, dp_sn, tu);
            if (!dst.ok()) return dst;
            frame_scope dsc(e.stack);
            plan::div_execute(dp_sn, e, qtmp, rem, src, ring.m, tu);
        }
        if (ring.mont_domain) {
            if (nm == 1) {
                out[i] = ring.m64.from(rem[0]);
            } else if (nm <= core::mont::max_limbs) {
                core::mont::from(ring.mfix, out + i * nm, rem);
            } else {
                // Multiply rem by R^-1 mod N and reduce mod N.
                std::memset(prod, 0, 2 * nm * sizeof(core::limb));
                {
                    frame_scope msc(e.stack);
                    plan::mul_execute(mp, e, prod, rem, ctx.crt.r_inv_mod_n, tu);
                }
                const size_t pn = strip_limbs(prod, 2 * nm);
                if (pn < nm || (pn == nm && cmp_n(prod, ring.m, nm) < 0)) {
                    std::memset(out + i * nm, 0, nm * sizeof(core::limb));
                    if (pn) std::memcpy(out + i * nm, prod, pn * sizeof(core::limb));
                } else {
                    plan::div_plan dp_pn{};
                    status dst = plan::div_query(pn, nm, plan::residue_want::remainder, {e.stack.room(64), 1}, dp_pn, tu);
                    if (!dst.ok()) return dst;
                    frame_scope dsc(e.stack);
                    plan::div_execute(dp_pn, e, qtmp, out + i * nm, prod, ring.m, tu);
                }
            }
        } else {
            std::memcpy(out + i * nm, rem, nm * sizeof(core::limb));
        }
    }
    return ok_status();
}

}  // namespace

size_t mul_ks_bytes(const poly_mod_ctx &ctx, size_t na, size_t nb, const plan::tuning &tu) noexcept {
    const size_t nm = ctx.ring.nm;
    const size_t min_ab = na < nb ? na : nb;
    const size_t out_len = na + nb - 1;
    const unsigned l2 = ceil_log2(min_ab);
    // Harvey KS2 half-stride w2 limbs: (2*w2)*64 > 2*bits + l2 + 1 => w2 = ceil((bits + (l2+2)/2)/64).
    const size_t w2 = (ctx.ring.bits + (l2 + 2) / 2 + 64) / 64;
    const size_t an = na * w2, bn = nb * w2;
    const unsigned threads = 1;
    plan::mul_plan mp{};
    plan::div_plan dp{};
    (void)plan::mul_query(an, bn, false, {0, threads}, mp, tu);
    (void)plan::div_query(2 * w2, nm, plan::residue_want::remainder, {0, 1}, dp, tu);
    const size_t bufs = take_bytes(an * sizeof(core::limb)) * 2 + take_bytes(bn * sizeof(core::limb)) * 2 +
                        take_bytes((an + bn + 2) * sizeof(core::limb)) * 2 +
                        take_bytes(out_len * nm * sizeof(core::limb));
    return bufs + sbn4::algo::max(mp.frame_bytes, dp.frame_bytes + take_bytes((4 * w2 + 4 * nm) * sizeof(core::limb))) +
           8192;
}

status mul_ks_exec(const poly_mod_ctx &ctx, const exec &e, core::limb *r, const core::limb *a, size_t na,
                   const core::limb *b, size_t nb, const plan::tuning &tu) noexcept {
    const size_t nm = ctx.ring.nm;
    const size_t min_ab = na < nb ? na : nb;
    const size_t out_len = na + nb - 1;
    const unsigned l2 = ceil_log2(min_ab);
    // Choose w2 so 2 * 64 * w2 >= 2 * bits + l2 + 2 (strictly > max coeff value min_ab * (N-1)^2).
    const size_t w2 = (ctx.ring.bits + (l2 + 3) / 2 + 63) / 64;
    const size_t an = na * w2, bn = nb * w2;
    const size_t pn = an + bn;
    const bool sqr = (a == b && na == nb);

    frame_scope sc(e.stack);
    auto *ap = e.stack.take<core::limb>(an);
    auto *am = e.stack.take<core::limb>(an);
    bool am_neg = false;
    ks2_eval_pm(ap, am, am_neg, a, na, nm, w2);

    const core::limb *bp = ap, *bm = am;
    bool bm_neg = am_neg;
    if (!sqr) {
        auto *bp_w = e.stack.take<core::limb>(bn);
        auto *bm_w = e.stack.take<core::limb>(bn);
        ks2_eval_pm(bp_w, bm_w, bm_neg, b, nb, nm, w2);
        bp = bp_w;
        bm = bm_w;
    }

    auto *pp = e.stack.take<core::limb>(pn + 1);
    auto *pm = e.stack.take<core::limb>(pn + 1);
    pp[pn] = 0;
    pm[pn] = 0;

    status st = plan::mul_fresh(e, pp, ap, an, bp, bn, sqr, tu);
    if (!st.ok()) return st;
    st = plan::mul_fresh(e, pm, am, an, bm, bn, sqr, tu);
    if (!st.ok()) return st;

    const bool pm_neg = (am_neg != bm_neg);
    // E = (pp + signed(pm)) / 2 >= 0;  O_shifted = (pp - signed(pm)) / 2 >= 0 (divisible by B = 2^(64*w2)).
    // Note: pp + pm can carry 1 bit into limb `pn`.
    auto *ev = e.stack.take<core::limb>(pn + 1);
    auto *od = e.stack.take<core::limb>(pn + 1);
    if (!pm_neg) {
        ev[pn] = core::add_n(ev, pp, pm, pn);
        const core::limb br = core::sub_n(od, pp, pm, pn);
        SBN4_INVARIANT(br == 0, "ks2: P(+) >= P(-)");
        od[pn] = 0;
    } else {
        // signed(pm) = -pm => ev = (pp - pm)/2, od = (pp + pm)/2
        const core::limb br = core::sub_n(ev, pp, pm, pn);
        SBN4_INVARIANT(br == 0, "ks2: P(+) >= |P(-)|");
        ev[pn] = 0;
        od[pn] = core::add_n(od, pp, pm, pn);
    }

    // Divide both ev and od by 2 (exact: parity always matches!).
    auto rshift1 = [](core::limb *x, size_t n) noexcept {
        for (size_t i = 0; i + 1 < n; ++i) x[i] = (x[i] >> 1) | (x[i + 1] << 63);
        x[n - 1] >>= 1;
    };
    rshift1(ev, pn + 1);
    rshift1(od, pn + 1);

    // Now:
    //   c_{2j}     sits at ev[2 * j * w2 .. (2 * j + 2) * w2)  (stride 2*w2 limbs)
    //   c_{2j + 1} sits at od[(2 * j + 1) * w2 .. (2 * j + 3) * w2) (stride 2*w2 limbs)
    // Unpack into a flat contiguous array (or reduce directly into r!).
    const size_t n_even = (out_len + 1) / 2;
    const size_t n_odd = out_len / 2;
    const size_t w_full = 2 * w2;

    // Reduce even coeffs into temporary buffer, then interleave (handles r aliasing a or b cleanly!).
    auto *tmp_out = e.stack.take<core::limb>(out_len * nm);
    auto *even_r = e.stack.take<core::limb>(n_even * nm);
    st = batch_reduce_mod_n(ctx, e, even_r, ev, n_even, w_full, w_full, tu);
    if (!st.ok()) return st;
    for (size_t j = 0; j < n_even; ++j) std::memcpy(tmp_out + (2 * j) * nm, even_r + j * nm, nm * sizeof(core::limb));

    if (n_odd > 0) {
        auto *odd_r = e.stack.take<core::limb>(n_odd * nm);
        st = batch_reduce_mod_n(ctx, e, odd_r, od + w2, n_odd, w_full, w_full, tu);
        if (!st.ok()) return st;
        for (size_t j = 0; j < n_odd; ++j)
            std::memcpy(tmp_out + (2 * j + 1) * nm, odd_r + j * nm, nm * sizeof(core::limb));
    }

    std::memcpy(r, tmp_out, out_len * nm * sizeof(core::limb));
    return ok_status();
}

size_t mulmid_ks_bytes(const poly_mod_ctx &ctx, size_t na, size_t nb, const plan::tuning &tu) noexcept {
    const size_t nm = ctx.ring.nm;
    const size_t out_len = na - nb + 1;
    const unsigned l2 = ceil_log2(nb);
    // 1 extra guard limb so top limb of every slot is guaranteed 0 => exact mulmid error recovery!
    const size_t w = (2 * ctx.ring.bits + l2 + 64) / 64 + 1;
    const size_t an = (na + 1) * w;
    const size_t bn = nb * w;
    plan::mulmid_plan mmp{};
    plan::div_plan dp{};
    (void)plan::mulmid_query(an, bn, {0, 1}, mmp, tu);
    (void)plan::div_query(w, nm, plan::residue_want::remainder, {0, 1}, dp, tu);
    return take_bytes((an + bn + out_len * w + 16) * sizeof(core::limb)) +
           sbn4::algo::max(mmp.frame_bytes, dp.frame_bytes + take_bytes((4 * w + 4 * nm) * sizeof(core::limb))) + 8192;
}

status mulmid_ks_exec(const poly_mod_ctx &ctx, const exec &e, core::limb *r, const core::limb *a, size_t na,
                      const core::limb *b, size_t nb, const plan::tuning &tu) noexcept {
    SBN4_REQUIRE(na >= nb && nb >= 1, "mulmid_ks_exec: na >= nb >= 1");
    const size_t nm = ctx.ring.nm;
    const size_t out_len = na - nb + 1;
    const unsigned l2 = ceil_log2(nb);
    // w has >= 1 full guard limb above max coeff (nb * N^2), so top limb of slot (nb - 2) is guaranteed 0.
    const size_t w = (2 * ctx.ring.bits + l2 + 64) / 64 + 1;
    // Shift A left by w limbs so mulmid starting at B^(bn - 1) starts at limb (nb - 1)*w - 1 (the guaranteed-zero
    // top limb of slot nb - 2!). Then c in {-1, 0, +1} at limb 0 is unambiguously detected and fixed!
    const size_t an = (na + 1) * w;
    const size_t bn = nb * w;
    const size_t rn = an - bn + 1;   // == out_len * w + 1

    frame_scope sc(e.stack);
    auto *a_int = e.stack.take<core::limb>(an);
    auto *b_int = e.stack.take<core::limb>(bn);
    auto *mid_int = e.stack.take<core::limb>(rn);
    std::memset(a_int, 0, an * sizeof(core::limb));
    std::memset(b_int, 0, bn * sizeof(core::limb));
    for (size_t i = 0; i < na; ++i) std::memcpy(a_int + (i + 1) * w, a + i * nm, nm * sizeof(core::limb));
    for (size_t i = 0; i < nb; ++i) std::memcpy(b_int + i * w, b + i * nm, nm * sizeof(core::limb));

    plan::mulmid_plan mmp{};
    const unsigned threads = e.team.t ? e.team.width : 1u;
    status st = plan::mulmid_query(an, bn, {e.stack.room(64), threads}, mmp, tu);
    if (!st.ok()) return st;
    {
        frame_scope msc(e.stack);
        plan::mulmid_execute(mmp, e, mid_int, a_int, b_int, tu);
    }

    // Exact recovery of window error c in {-1, 0, +1} on guaranteed-zero guard limb mid_int[0]:
    //   c == 0  => mid_int[0] == 0        (mid_int[1..] exact)
    //   c == +1 => mid_int[0] == 1        (mid_int[1..] exact)
    //   c == -1 => mid_int[0] == ~limb(0) (mid_int[1..] is exact - 1 => add 1 to mid_int[1..])
    if (mid_int[0] == ~core::limb(0)) (void)core::add_1(mid_int + 1, rn - 1, 1);
    else SBN4_INVARIANT(mid_int[0] <= 1, "mulmid_ks: guard limb error in [-1, 1]");

    auto *tmp_out = e.stack.take<core::limb>(out_len * nm);
    st = batch_reduce_mod_n(ctx, e, tmp_out, mid_int + 1, out_len, w, w, tu);
    if (!st.ok()) return st;
    std::memcpy(r, tmp_out, out_len * nm * sizeof(core::limb));
    return ok_status();
}

}  // namespace sbn4::poly
