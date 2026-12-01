// SPDX-License-Identifier: LGPL-3.0-or-later
// Small-degree polynomial multiplication & middle product over (Z / N Z)[x]:
//   - Delayed-REDC Schoolbook (scalar word64, fixed mont n=2..16, general N)
//   - Digit-Major u52 planar AVX-512 IFMA delayed-REDC Schoolbook (when port->u52_hooks available)
//   - Karatsuba recursion over (Z / N Z)[x] bridging tiny basecase to CRT-NTT / KS2.
#include "common/algo.hpp"
#include "common/check.hpp"
#include "core/div_word.hpp"
#include "core/word.hpp"
#include "plan/div.hpp"
#include "plan/mul.hpp"
#include "poly/poly.hpp"
#include <cstring>

namespace sbn4::poly {

namespace {

inline constexpr size_t k_kara_min = 12;

// ---- Scalar word64 (nm == 1) delayed-REDC schoolbook & mulmid ----
// Accumulates into 192-bit (s0, s1, s2), reduces ONCE per output coefficient!
void mul_word64_schoolbook(const mod_ring &ring, core::limb *r, const core::limb *a, size_t na, const core::limb *b,
                           size_t nb, size_t c_lo, size_t out_len, frame &scratch) noexcept {
    const unsigned lz = ring.lz;
    const core::limb dn = ring.m_top_norm;
    const core::limb inv21 = ring.m_inv21;

    // For odd N with mont_domain: pre-multiply by 1 (inputs already have R; 1 redc removes 1 R).
    // For odd N with !mont_domain: convert shorter side to mont so 1 redc gives standard residue directly!
    const bool use_mont = ring.odd;
    frame_scope sc(scratch);
    const core::limb *ap = a;
    if (use_mont && !ring.mont_domain) {
        auto *am = scratch.take<core::limb>(na);
        for (size_t i = 0; i < na; ++i) am[i] = ring.m64.to(a[i]);
        ap = am;
    }

    for (size_t idx = 0; idx < out_len; ++idx) {
        const size_t k = c_lo + idx;
        const size_t i_lo = k >= nb ? (k - nb + 1) : 0;
        const size_t i_hi = sbn4::algo::min(na, k + 1);
        uint64_t s0 = 0, s1 = 0, s2 = 0;
        for (size_t i = i_lo; i < i_hi; ++i) {
            const u128 p = u128(ap[i]) * b[k - i];
            const uint64_t pl = uint64_t(p), ph = uint64_t(p >> 64);
            const uint64_t n0 = s0 + pl;
            const uint64_t c0 = n0 < s0 ? 1u : 0u;
            const uint64_t n1 = s1 + ph + c0;
            const uint64_t c1 = (n1 < s1 || (c0 && n1 == s1)) ? 1u : 0u;
            s0 = n0;
            s1 = n1;
            s2 += c1;
        }
        // Reduce (s2 * 2^64 + s1) mod m into rem1 < m (s2 < min(na, nb) < 2^50, so s2*2^64 + s1 < 2^50 * 2^64).
        // First normalize (s2, s1) by lz:
        uint64_t rem1 = s1;
        if (s2 || s1 >= ring.m[0]) {
            core::limb tmp2[2] = {s1, s2};
            core::limb r1 = 0;
            ring.reduce_n_plus_1(&r1, tmp2);
            rem1 = r1;
        }
        if (use_mont) {
            // (rem1 * 2^64 + s0) < m * 2^64 => exact single mont64::redc!
            r[idx] = ring.m64.redc((u128(rem1) << 64) | s0);
        } else {
            // Exact div_2by1 for even m:
            const uint64_t nh = (rem1 << lz) | (lz ? (s0 >> (64 - lz)) : 0);
            const uint64_t nl = s0 << lz;
            uint64_t rn = 0;
            (void)core::divword::div_2by1(rn, nh, nl, dn, inv21);
            r[idx] = rn >> lz;
        }
    }
}

// ---- Scalar fixed-width odd (2 <= nm <= 16) delayed-REDC schoolbook & mulmid ----
void mul_fixed_scalar_schoolbook(const mod_ring &ring, core::limb *r, const core::limb *a, size_t na,
                                 const core::limb *b, size_t nb, size_t c_lo, size_t out_len, frame &scratch) noexcept {
    const size_t nm = ring.nm;
    frame_scope sc(scratch);
    const core::limb *ap = a;
    if (!ring.mont_domain) {
        auto *am = scratch.take<core::limb>(na * nm);
        for (size_t i = 0; i < na; ++i) core::mont::to(ring.mfix, am + i * nm, a + i * nm);
        ap = am;
    }
    core::limb acc[2 * core::mont::max_limbs + 1];
    core::limb prod[2 * core::mont::max_limbs];
    for (size_t idx = 0; idx < out_len; ++idx) {
        const size_t k = c_lo + idx;
        const size_t i_lo = k >= nb ? (k - nb + 1) : 0;
        const size_t i_hi = sbn4::algo::min(na, k + 1);
        std::memset(acc, 0, (2 * nm + 1) * sizeof(core::limb));
        for (size_t i = i_lo; i < i_hi; ++i) {
            core::mul_basecase(prod, ap + i * nm, nm, b + (k - i) * nm, nm);
            acc[2 * nm] += core::add_n(acc, acc, prod, 2 * nm);
        }
        // Reduce top (nm + 1) limbs acc[nm .. 2*nm] mod N => acc[0 .. 2*nm) < N * R => single ADX mont::redc!
        ring.reduce_n_plus_1(acc + nm, acc + nm);
        core::mont::redc(ring.mfix, r + idx * nm, acc);
    }
}

void reduce_wide_mod_n(core::limb *dst, const core::limb *src, size_t max_n, const mod_ring &ring, core::limb *qtmp,
                       const exec &e) noexcept {
    const size_t nm = ring.nm;
    const size_t sn = strip_limbs(src, max_n);
    if (sn < nm || (sn == nm && cmp_n(src, ring.m, nm) < 0)) {
        std::memset(dst, 0, nm * sizeof(core::limb));
        if (sn) std::memcpy(dst, src, sn * sizeof(core::limb));
        return;
    }
    plan::div_plan dp{};
    (void)plan::div_query(sn, nm, plan::residue_want::remainder, {e.stack.room(64), 1}, dp);
    frame_scope dsc(e.stack);
    plan::div_execute(dp, e, qtmp, dst, src, ring.m);
}

// ---- General scalar schoolbook (even N >= 2 limbs, or nm > 16) ----
void mul_general_schoolbook(const poly_mod_ctx &ctx, const exec &e, core::limb *r, const core::limb *a, size_t na,
                            const core::limb *b, size_t nb, size_t c_lo, size_t out_len) noexcept {
    const mod_ring &ring = ctx.ring;
    const size_t nm = ring.nm;
    frame_scope sc(e.stack);
    auto *acc = e.stack.take<core::limb>(2 * nm + 1);
    auto *prod = e.stack.take<core::limb>(2 * nm);
    auto *qtmp = e.stack.take<core::limb>(nm + 2);
    plan::mul_plan mp{};
    (void)plan::mul_query(nm, nm, false, {e.stack.room(64), 1}, mp);

    for (size_t idx = 0; idx < out_len; ++idx) {
        const size_t k = c_lo + idx;
        const size_t i_lo = k >= nb ? (k - nb + 1) : 0;
        const size_t i_hi = sbn4::algo::min(na, k + 1);
        std::memset(acc, 0, (2 * nm + 1) * sizeof(core::limb));
        for (size_t i = i_lo; i < i_hi; ++i) {
            {
                frame_scope msc(e.stack);
                plan::mul_execute(mp, e, prod, a + i * nm, b + (k - i) * nm);
            }
            acc[2 * nm] += core::add_n(acc, acc, prod, 2 * nm);
        }
        reduce_wide_mod_n(r + idx * nm, acc, 2 * nm + 1, ring, qtmp, e);
        if (ring.mont_domain) {
            // Multiply by R^-1 mod N (only reached if nm > 16 && mont_domain; rare).
            std::memset(acc, 0, 2 * nm * sizeof(core::limb));
            {
                frame_scope msc(e.stack);
                plan::mul_execute(mp, e, acc, r + idx * nm, ctx.crt.r_inv_mod_n);
            }
            reduce_wide_mod_n(r + idx * nm, acc, 2 * nm, ring, qtmp, e);
        }
    }
}

void mul_basecase_window(const poly_mod_ctx &ctx, const exec &e, core::limb *r, const core::limb *a, size_t na,
                         const core::limb *b, size_t nb, size_t c_lo, size_t out_len, bool) noexcept {
    const mod_ring &ring = ctx.ring;
    const size_t nm = ring.nm;
    if (nm == 1) {
        mul_word64_schoolbook(ring, r, a, na, b, nb, c_lo, out_len, e.stack);
        return;
    }
    // Fast ADX delayed-REDC schoolbook for fixed-width odd moduli (2 <= nm <= 16);
    // CRT-NTT takes over cleanly at deg >= 8..12, avoiding u52 AoS<->planar conversion overhead.
    if (ring.odd && nm <= core::mont::max_limbs) {
        mul_fixed_scalar_schoolbook(ring, r, a, na, b, nb, c_lo, out_len, e.stack);
        return;
    }
    mul_general_schoolbook(ctx, e, r, a, na, b, nb, c_lo, out_len);
}

// Karatsuba over (Z / N Z)[x], safe for non-aliasing r (caller handles aliasing).
void mul_karatsuba_rec(const poly_mod_ctx &ctx, const exec &e, core::limb *r, const core::limb *a, size_t na,
                       const core::limb *b, size_t nb) noexcept {
    if (na < nb) {
        mul_karatsuba_rec(ctx, e, r, b, nb, a, na);
        return;
    }
    const mod_ring &ring = ctx.ring;
    const size_t nm = ring.nm;
    const size_t out_len = na + nb - 1;
    if (nb < k_kara_min) {
        mul_basecase_window(ctx, e, r, a, na, b, nb, 0, out_len, true);
        return;
    }
    // Unbalanced: split longer side into chunks of size nb.
    if (na >= 2 * nb) {
        frame_scope sc(e.stack);
        auto *tmp = e.stack.take<core::limb>((2 * nb - 1) * nm);
        std::memset(r, 0, out_len * nm * sizeof(core::limb));
        for (size_t off = 0; off < na; off += nb) {
            const size_t chunk = sbn4::algo::min(nb, na - off);
            const size_t tlen = chunk + nb - 1;
            mul_karatsuba_rec(ctx, e, tmp, a + off * nm, chunk, b, nb);
            for (size_t i = 0; i < tlen; ++i)
                ring.add(r + (off + i) * nm, r + (off + i) * nm, tmp + i * nm);
        }
        return;
    }

    const size_t m = na >> 1;   // m <= nb - 1 since na < 2*nb
    const size_t na1 = na - m;
    const size_t nb1 = nb - m;
    const size_t sa_len = na1;  // >= m
    const size_t sb_len = nb1 >= m ? nb1 : m;

    frame_scope sc(e.stack);
    auto *sa = e.stack.take<core::limb>(sa_len * nm);
    auto *sb = e.stack.take<core::limb>(sb_len * nm);
    const size_t z0_len = 2 * m - 1;
    const size_t z2_len = na1 + nb1 - 1;
    const size_t z1_len = sa_len + sb_len - 1;
    auto *z0 = e.stack.take<core::limb>(z0_len * nm);
    auto *z2 = e.stack.take<core::limb>(z2_len * nm);
    auto *z1 = e.stack.take<core::limb>(z1_len * nm);

    // sa = a0 + a1, sb = b0 + b1 (mod N)
    for (size_t i = 0; i < m; ++i) ring.add(sa + i * nm, a + i * nm, a + (m + i) * nm);
    if (na1 > m) std::memcpy(sa + m * nm, a + 2 * m * nm, (na1 - m) * nm * sizeof(core::limb));

    const size_t b_min = m < nb1 ? m : nb1;
    for (size_t i = 0; i < b_min; ++i) ring.add(sb + i * nm, b + i * nm, b + (m + i) * nm);
    if (m > nb1) std::memcpy(sb + nb1 * nm, b + nb1 * nm, (m - nb1) * nm * sizeof(core::limb));
    else if (nb1 > m) std::memcpy(sb + m * nm, b + 2 * m * nm, (nb1 - m) * nm * sizeof(core::limb));

    mul_karatsuba_rec(ctx, e, z0, a, m, b, m);
    mul_karatsuba_rec(ctx, e, z2, a + m * nm, na1, b + m * nm, nb1);
    mul_karatsuba_rec(ctx, e, z1, sa, sa_len, sb, sb_len);

    // z1 = z1 - z0 - z2 (mod N)
    for (size_t i = 0; i < z0_len; ++i) ring.sub(z1 + i * nm, z1 + i * nm, z0 + i * nm);
    for (size_t i = 0; i < z2_len; ++i) ring.sub(z1 + i * nm, z1 + i * nm, z2 + i * nm);

    // Assemble r = z0 + z1 * x^m + z2 * x^(2m)
    std::memset(r, 0, out_len * nm * sizeof(core::limb));
    std::memcpy(r, z0, z0_len * nm * sizeof(core::limb));
    for (size_t i = 0; i < z1_len && m + i < out_len; ++i)
        ring.add(r + (m + i) * nm, r + (m + i) * nm, z1 + i * nm);
    for (size_t i = 0; i < z2_len && 2 * m + i < out_len; ++i)
        ring.add(r + (2 * m + i) * nm, r + (2 * m + i) * nm, z2 + i * nm);
}

inline bool can_use_u52_window(const poly_mod_ctx &ctx, size_t na, size_t nb, size_t out_len) noexcept {
    if (ctx.u52.bucket == 0 || !ctx.port || !ctx.port->u52_hooks || !ctx.port->u52_hooks->mul_window_aos) return false;
    const size_t s = na < nb ? na : nb;
    return s >= 2 && out_len >= 5 && (2 * s < 15u * size_t(ctx.u52.headroom));
}

}  // namespace

size_t mul_small_bytes(const poly_mod_ctx &ctx, size_t na, size_t nb) noexcept {
    const size_t nm = ctx.ring.nm;
    const size_t hi = na > nb ? na : nb;
    const size_t out_len = na + nb - 1;
    const size_t u52_b = u52_window_scratch_bytes(ctx.u52, na, nb, out_len);
    if (can_use_u52_window(ctx, na, nb, out_len)) return u52_b + 512;
    // Generous upper bound covering Karatsuba stack (~6 * hi * nm limbs) + div/mul scratch.
    const size_t kara_b = take_bytes((8 * hi + out_len + 64) * nm * sizeof(core::limb));
    size_t gen_b = 0;
    if (!ctx.ring.odd || nm > core::mont::max_limbs) {
        plan::mul_plan mp{};
        plan::div_plan dp{};
        (void)plan::mul_query(nm, nm, false, {0, 1}, mp);
        (void)plan::div_query(2 * nm + 1, nm, plan::residue_want::remainder, {0, 1}, dp);
        gen_b = take_bytes((5 * nm + 8) * sizeof(core::limb)) + sbn4::algo::max(mp.frame_bytes, dp.frame_bytes);
    }
    return kara_b + u52_b + gen_b + 4096;
}

void mul_small_dispatch(const poly_mod_ctx &ctx, const exec &e, core::limb *r, const core::limb *a, size_t na,
                        const core::limb *b, size_t nb) noexcept {
    const size_t nm = ctx.ring.nm;
    const size_t out_len = na + nb - 1;
    if (can_use_u52_window(ctx, na, nb, out_len)) {
        // Natively alias-safe (reads all of a, b into planar buffers before writing r).
        ctx.port->u52_hooks->mul_window_aos(r, a, na, b, nb, 0, out_len, nm, ctx.u52, e.stack);
        return;
    }
    const bool alias = (r == a || r == b);
    if (alias) {
        frame_scope sc(e.stack);
        auto *tmp = e.stack.take<core::limb>(out_len * nm);
        mul_karatsuba_rec(ctx, e, tmp, a, na, b, nb);
        std::memcpy(r, tmp, out_len * nm * sizeof(core::limb));
    } else {
        mul_karatsuba_rec(ctx, e, r, a, na, b, nb);
    }
}

void mulmid_small_dispatch(const poly_mod_ctx &ctx, const exec &e, core::limb *r, const core::limb *a, size_t na,
                           const core::limb *b, size_t nb) noexcept {
    SBN4_REQUIRE(na >= nb && nb >= 1, "mulmid_small_dispatch: na >= nb >= 1");
    const size_t nm = ctx.ring.nm;
    const size_t out_len = na - nb + 1;
    if (can_use_u52_window(ctx, na, nb, out_len)) {
        ctx.port->u52_hooks->mul_window_aos(r, a, na, b, nb, nb - 1, out_len, nm, ctx.u52, e.stack);
        return;
    }
    const bool alias = (r == a || r == b);
    if (alias) {
        frame_scope sc(e.stack);
        auto *tmp = e.stack.take<core::limb>(out_len * nm);
        mul_basecase_window(ctx, e, tmp, a, na, b, nb, nb - 1, out_len, false);
        std::memcpy(r, tmp, out_len * nm * sizeof(core::limb));
    } else {
        mul_basecase_window(ctx, e, r, a, na, b, nb, nb - 1, out_len, false);
    }
}

}  // namespace sbn4::poly
