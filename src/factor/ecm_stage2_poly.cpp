// SPDX-License-Identifier: LGPL-3.0-or-later
// Montgomery x-only Stage 2B driver backed by src/poly/ Bostan-Lecerf-Schost multipoint evaluation
// (plus scalar affine BSGS fallback when !ws.use_poly for > 1038b moduli).
// Zero heap allocation, zero TLS; works directly in ctx's R_64-Montgomery domain (nm <= 16) or standard domain.
#include "factor/ecm_internal.hpp"
#include "common/algo.hpp"
#include "common/check.hpp"
#include "core/mont/mont.hpp"
#include "plan/mod.hpp"
#include <cstring>

namespace sbn4::factor::detail {

namespace {

inline size_t strip_limbs(const core::limb *a, size_t n) noexcept {
    while (n && a[n - 1] == 0) --n;
    return n;
}

// Ring arithmetic helpers on poly::poly_mod_ctx (fast CIOS for nm <= 16, poly_mul(1,1) for nm > 16).
struct poly_ring_ops {
    const poly::poly_mod_ctx *ctx;
    const exec *e;
    const plan::tuning *tu;
    bool fast_small;
    size_t nm;

    void init(const poly::poly_mod_ctx &c, const exec &ex, const plan::tuning &t) noexcept {
        ctx = &c;
        e = &ex;
        tu = &t;
        nm = c.ring.nm;
        fast_small = (nm == 1 || (c.ring.odd && nm <= core::mont::max_limbs));
    }

    void to_domain(core::limb *dst, const core::limb *std_in) const noexcept {
        if (!ctx->ring.mont_domain) {
            if (dst != std_in) std::memcpy(dst, std_in, nm * sizeof(core::limb));
        } else if (nm == 1) {
            dst[0] = ctx->ring.m64.to(std_in[0]);
        } else {
            core::mont::to(ctx->ring.mfix, dst, std_in);
        }
    }

    void from_domain(core::limb *std_out, const core::limb *in) const noexcept {
        if (!ctx->ring.mont_domain) {
            if (std_out != in) std::memcpy(std_out, in, nm * sizeof(core::limb));
        } else if (nm == 1) {
            std_out[0] = ctx->ring.m64.from(in[0]);
        } else {
            core::mont::from(ctx->ring.mfix, std_out, in);
        }
    }

    status mul(core::limb *r, const core::limb *a, const core::limb *b) const noexcept {
        if (fast_small) {
            ctx->ring.mul_small(r, a, b);
            return ok_status();
        }
        return poly::poly_mul(*ctx, *e, r, a, 1, b, 1, *tu);
    }

    status sqr(core::limb *r, const core::limb *a) const noexcept {
        if (ctx->ring.mont_domain && nm >= 2 && nm <= core::mont::max_limbs) {
            core::mont::sqr(ctx->ring.mfix, r, a);
            return ok_status();
        }
        return mul(r, a, a);
    }

    // Batch-invert count elements `in[0 .. count * nm)` in ctx's domain into `out[0 .. count * nm)` using 1 invmod!
    // If any element shares a non-trivial factor with N, sets found = true and writes factor_out[0..factor_limbs).
    // Sets deg_zero = true if gcd == N (all-N zero element).
    status batch_inv(core::limb *out, const core::limb *in, size_t count, core::limb *factor_out, size_t &factor_limbs,
                     bool &found, bool &deg_zero) const noexcept {
        found = false;
        deg_zero = false;
        factor_limbs = 0;
        if (count == 0) return ok_status();

        frame_scope sc(e->stack);
        auto *pref = e->stack.take<core::limb>(count * nm);
        std::memcpy(pref, in, nm * sizeof(core::limb));
        for (size_t i = 1; i < count; ++i) {
            status st = mul(pref + i * nm, pref + (i - 1) * nm, in + i * nm);
            if (!st.ok()) return st;
        }

        auto *tot_std = e->stack.take<core::limb>(nm);
        auto *inv_std = e->stack.take<core::limb>(nm);
        from_domain(tot_std, pref + (count - 1) * nm);
        const size_t sn = strip_limbs(tot_std, nm);
        bool inv_ok = false;
        size_t rn = 0;
        if (sn > 0) {
            status st = plan::invmod_one(*e, inv_std, rn, inv_ok, tot_std, sn, ctx->ring.m, nm, *tu);
            if (!st.ok()) return st;
        }

        if (!inv_ok) {
            // Check total product first; if gcd == N, isolate the first failing element along prefix products!
            bool all_n = false;
            status st = check_gcd_factor(*e, tot_std, sn, ctx->ring.m, nm, factor_out, factor_limbs, found, all_n, *tu);
            if (!st.ok() || found) return st;
            for (size_t i = 0; i < count; ++i) {
                from_domain(tot_std, in + i * nm);
                st = check_gcd_factor(*e, tot_std, nm, ctx->ring.m, nm, factor_out, factor_limbs, found, all_n, *tu);
                if (!st.ok() || found) return st;
            }
            deg_zero = true;
            return ok_status();
        }

        if (rn < nm) std::memset(inv_std + rn, 0, (nm - rn) * sizeof(core::limb));
        auto *cur_inv = e->stack.take<core::limb>(nm);
        auto *nxt_inv = e->stack.take<core::limb>(nm);
        to_domain(cur_inv, inv_std);

        for (size_t i = count; i-- > 1;) {
            status st = mul(out + i * nm, cur_inv, pref + (i - 1) * nm);
            if (!st.ok()) return st;
            st = mul(nxt_inv, cur_inv, in + i * nm);
            if (!st.ok()) return st;
            std::memcpy(cur_inv, nxt_inv, nm * sizeof(core::limb));
        }
        std::memcpy(out, cur_inv, nm * sizeof(core::limb));
        return ok_status();
    }

    // Montgomery xdbl with affine a24: 3M + 2S.
    status xdbl(core::limb *X2, core::limb *Z2, const core::limb *X, const core::limb *Z,
                const core::limb *a24) const noexcept {
        frame_scope sc(e->stack);
        auto *u = e->stack.take<core::limb>(nm);
        auto *v = e->stack.take<core::limb>(nm);
        auto *w = e->stack.take<core::limb>(nm);
        auto *t = e->stack.take<core::limb>(nm);
        ctx->ring.add(u, X, Z);
        ctx->ring.sub(v, X, Z);
        status st = sqr(u, u); if (!st.ok()) return st;
        st = sqr(v, v); if (!st.ok()) return st;
        ctx->ring.sub(w, u, v);
        st = mul(X2, u, v); if (!st.ok()) return st;
        st = mul(t, a24, w); if (!st.ok()) return st;
        ctx->ring.add(t, t, v);
        return mul(Z2, w, t);
    }

    // Montgomery xadd with normalized affine difference (Xd : 1): 3M + 2S (for Montgomery ladder: R0 + R1 given R1 - R0 = B).
    status xadd_z1(core::limb *X3, core::limb *Z3, const core::limb *X1, const core::limb *Z1, const core::limb *X2,
                   const core::limb *Z2, const core::limb *Xd) const noexcept {
        frame_scope sc(e->stack);
        auto *a = e->stack.take<core::limb>(nm);
        auto *b = e->stack.take<core::limb>(nm);
        auto *u = e->stack.take<core::limb>(nm);
        auto *v = e->stack.take<core::limb>(nm);
        ctx->ring.sub(a, X1, Z1);
        ctx->ring.add(b, X2, Z2);
        status st = mul(u, a, b); if (!st.ok()) return st;
        ctx->ring.add(a, X1, Z1);
        ctx->ring.sub(b, X2, Z2);
        st = mul(v, a, b); if (!st.ok()) return st;
        ctx->ring.add(a, u, v);
        ctx->ring.sub(b, u, v);
        st = sqr(X3, a); if (!st.ok()) return st;
        st = sqr(b, b); if (!st.ok()) return st;
        return mul(Z3, Xd, b);
    }

    // Montgomery differential step: P3 = P1 + P2 where P2 = (xB : 1) is affine (precomputed Ap = xB + 1, Am = xB - 1)
    // and P1 - P2 = (Xd : Zd) is projective: 4M + 2S.
    status xadd_step(core::limb *X3, core::limb *Z3, const core::limb *X1, const core::limb *Z1,
                     const core::limb *Ap, const core::limb *Am, const core::limb *Xd,
                     const core::limb *Zd) const noexcept {
        frame_scope sc(e->stack);
        auto *a = e->stack.take<core::limb>(nm);
        auto *b = e->stack.take<core::limb>(nm);
        auto *u = e->stack.take<core::limb>(nm);
        auto *v = e->stack.take<core::limb>(nm);
        ctx->ring.sub(a, X1, Z1);
        status st = mul(u, a, Ap); if (!st.ok()) return st;
        ctx->ring.add(a, X1, Z1);
        st = mul(v, a, Am); if (!st.ok()) return st;
        ctx->ring.add(a, u, v);
        ctx->ring.sub(b, u, v);
        st = sqr(a, a); if (!st.ok()) return st;
        st = sqr(b, b); if (!st.ok()) return st;
        st = mul(X3, Zd, a); if (!st.ok()) return st;
        return mul(Z3, Xd, b);
    }

    // Montgomery ladder from affine base (xB : 1) computing ([k]B, [k+1]B) for k >= 1.
    status ladder_pair(core::limb *X0, core::limb *Z0, core::limb *X1, core::limb *Z1, const core::limb *xB,
                       const core::limb *a24, uint64_t k) const noexcept {
        SBN4_INVARIANT(k >= 1, "mont ladder_pair: k >= 1");
        frame_scope sc(e->stack);
        auto *tX = e->stack.take<core::limb>(nm);
        auto *tZ = e->stack.take<core::limb>(nm);
        // Initialize (R0, R1) = ([1]B, [2]B) for top bit 1!
        std::memcpy(X0, xB, nm * sizeof(core::limb));
        std::memcpy(Z0, ctx->one_domain, nm * sizeof(core::limb));
        status st = xdbl(X1, Z1, X0, Z0, a24);
        if (!st.ok()) return st;

        const unsigned top = 63u - unsigned(__builtin_clzll(k));
        for (unsigned bit = top; bit-- > 0;) {
            if ((k >> bit) & 1u) {
                st = xadd_z1(tX, tZ, X0, Z0, X1, Z1, xB); if (!st.ok()) return st;
                std::memcpy(X0, tX, nm * sizeof(core::limb));
                std::memcpy(Z0, tZ, nm * sizeof(core::limb));
                st = xdbl(tX, tZ, X1, Z1, a24); if (!st.ok()) return st;
                std::memcpy(X1, tX, nm * sizeof(core::limb));
                std::memcpy(Z1, tZ, nm * sizeof(core::limb));
            } else {
                st = xadd_z1(tX, tZ, X0, Z0, X1, Z1, xB); if (!st.ok()) return st;
                std::memcpy(X1, tX, nm * sizeof(core::limb));
                std::memcpy(Z1, tZ, nm * sizeof(core::limb));
                st = xdbl(tX, tZ, X0, Z0, a24); if (!st.ok()) return st;
                std::memcpy(X0, tX, nm * sizeof(core::limb));
                std::memcpy(Z0, tZ, nm * sizeof(core::limb));
            }
        }
        return ok_status();
    }
};

}  // namespace

status ecm_stage2_poly_one(const exec &e, const core::limb *n, size_t nm, const core::limb *u_std,
                           const core::limb *w_std, const core::limb *a24_std, const stage2_wheel_spec &ws,
                           const uint32_t *babies, core::limb *factor_out, size_t &factor_limbs, bool &found,
                           const plan::tuning &tu) noexcept {
    found = false;
    factor_limbs = 0;
    if (ws.d_F == 0 || ws.j_hi < ws.j_lo) return ok_status();

    frame_scope sc(e.stack);
    const size_t max_poly_len = ws.use_poly ? sbn4::algo::max(size_t(64), ws.d_F * 2 + 16) : size_t(64);
    size_t ctx_p = 0, ctx_s = 0;
    status st = poly::poly_ctx_bytes(nm, max_poly_len, ctx_p, ctx_s);
    if (!st.ok()) return st;
    if (e.stack.room(64) < ctx_p)
        return status{code::insufficient, subject::memory_bytes, 0, ctx_p, e.stack.room(64)};
    void *ctx_mem = e.stack.take(ctx_p, 64);
    frame ctx_fr(ctx_mem, ctx_p);
    poly::poly_mod_ctx ctx{};
    const bool use_mont = (nm <= core::mont::max_limbs);
    st = poly::poly_ctx_init(ctx, ctx_fr, e, n, nm, max_poly_len, use_mont);
    if (!st.ok()) return st;

    poly_ring_ops R{};
    R.init(ctx, e, tu);

    // Normalize Q = (u : w) -> affine xQ = u * w^-1; load affine a24.
    auto *u_d = e.stack.take<core::limb>(nm);
    auto *w_d = e.stack.take<core::limb>(nm);
    auto *w_inv = e.stack.take<core::limb>(nm);
    auto *xQ = e.stack.take<core::limb>(nm);
    auto *a24 = e.stack.take<core::limb>(nm);
    R.to_domain(u_d, u_std);
    R.to_domain(w_d, w_std);
    R.to_domain(a24, a24_std);
    bool deg_zero = false;
    st = R.batch_inv(w_inv, w_d, 1, factor_out, factor_limbs, found, deg_zero);
    if (!st.ok() || found || deg_zero) return st;
    st = R.mul(xQ, u_d, w_inv);
    if (!st.ok()) return st;

    // 1. Precompute [2]Q and giant stride [D]Q, normalizing both in ONE batch_inv -> affine x2Q, xD!
    auto *x2Q = e.stack.take<core::limb>(nm);
    auto *xD = e.stack.take<core::limb>(nm);
    auto *Ap2 = e.stack.take<core::limb>(nm);
    auto *Am2 = e.stack.take<core::limb>(nm);
    auto *ApD = e.stack.take<core::limb>(nm);
    auto *AmD = e.stack.take<core::limb>(nm);
    {
        auto *z2d = e.stack.take<core::limb>(2 * nm);
        auto *z2d_inv = e.stack.take<core::limb>(2 * nm);
        auto *x2_p = e.stack.take<core::limb>(nm);
        auto *dX = e.stack.take<core::limb>(nm);
        auto *d1X = e.stack.take<core::limb>(nm);
        auto *d1Z = e.stack.take<core::limb>(nm);
        st = R.xdbl(x2_p, z2d, xQ, ctx.one_domain, a24);   // [2]Q
        if (!st.ok()) return st;
        st = R.ladder_pair(dX, z2d + nm, d1X, d1Z, xQ, a24, ws.D);   // [D]Q
        if (!st.ok()) return st;
        st = R.batch_inv(z2d_inv, z2d, 2, factor_out, factor_limbs, found, deg_zero);
        if (!st.ok() || found || deg_zero) return st;
        st = R.mul(x2Q, x2_p, z2d_inv);
        if (!st.ok()) return st;
        st = R.mul(xD, dX, z2d_inv + nm);
        if (!st.ok()) return st;
        ctx.ring.add(Ap2, x2Q, ctx.one_domain);
        ctx.ring.sub(Am2, x2Q, ctx.one_domain);
        ctx.ring.add(ApD, xD, ctx.one_domain);
        ctx.ring.sub(AmD, xD, ctx.one_domain);
    }

    // 2. Baby steps [i]Q for odd i in S_D -> projective (Xb, Zb), stepping by +[2]Q (half the steps!), then 1 batch_inv!
    auto *Xb = e.stack.take<core::limb>(ws.d_F * nm);
    auto *Zb = e.stack.take<core::limb>(ws.d_F * nm);
    auto *Zb_inv = e.stack.take<core::limb>(ws.d_F * nm);
    auto *baby_roots = e.stack.take<core::limb>(ws.d_F * nm);

    auto *pX = e.stack.take<core::limb>(nm);
    auto *pZ = e.stack.take<core::limb>(nm);
    auto *cX = e.stack.take<core::limb>(nm);
    auto *cZ = e.stack.take<core::limb>(nm);
    auto *nX = e.stack.take<core::limb>(nm);
    auto *nZ = e.stack.take<core::limb>(nm);

    size_t b_idx = 0;
    if (b_idx < ws.d_F && babies[b_idx] == 1) {
        std::memcpy(Xb, xQ, nm * sizeof(core::limb));
        std::memcpy(Zb, ctx.one_domain, nm * sizeof(core::limb));
        ++b_idx;
    }
    const uint64_t half_d = ws.D / 2;
    if (b_idx < ws.d_F && half_d > 3) {
        std::memcpy(pX, xQ, nm * sizeof(core::limb));
        std::memcpy(pZ, ctx.one_domain, nm * sizeof(core::limb));
        // [3]Q = [2]Q + [1]Q with affine difference [1]Q = xQ
        st = R.xadd_z1(cX, cZ, x2Q, ctx.one_domain, xQ, ctx.one_domain, xQ);
        if (!st.ok()) return st;
        if (babies[b_idx] == 3) {
            std::memcpy(Xb + b_idx * nm, cX, nm * sizeof(core::limb));
            std::memcpy(Zb + b_idx * nm, cZ, nm * sizeof(core::limb));
            ++b_idx;
        }
        for (uint64_t m = 5; m < half_d && b_idx < ws.d_F; m += 2) {
            // [m]Q = [m-2]Q + [2]Q given [m-4]Q
            st = R.xadd_step(nX, nZ, cX, cZ, Ap2, Am2, pX, pZ);
            if (!st.ok()) return st;
            std::memcpy(pX, cX, nm * sizeof(core::limb));
            std::memcpy(pZ, cZ, nm * sizeof(core::limb));
            std::memcpy(cX, nX, nm * sizeof(core::limb));
            std::memcpy(cZ, nZ, nm * sizeof(core::limb));
            if (m == babies[b_idx]) {
                std::memcpy(Xb + b_idx * nm, cX, nm * sizeof(core::limb));
                std::memcpy(Zb + b_idx * nm, cZ, nm * sizeof(core::limb));
                ++b_idx;
            }
        }
    }
    st = R.batch_inv(Zb_inv, Zb, ws.d_F, factor_out, factor_limbs, found, deg_zero);
    if (!st.ok() || found || deg_zero) return st;
    for (size_t i = 0; i < ws.d_F; ++i) {
        st = R.mul(baby_roots + i * nm, Xb + i * nm, Zb_inv + i * nm);
        if (!st.ok()) return st;
    }

    // 3. Initialize giant walker at j = ws.j_lo:
    //    When j_lo == 1: curr = [D]Q = (xD : 1), next = [2D]Q = xdbl(xD, 1, a24);
    //    When j_lo >= 2: (prev, curr) = ([(j_lo - 1)D]Q, [j_lo * D]Q) from ladder_pair(xD, j_lo - 1).
    auto *gpX = e.stack.take<core::limb>(nm);
    auto *gpZ = e.stack.take<core::limb>(nm);
    auto *gcX = e.stack.take<core::limb>(nm);
    auto *gcZ = e.stack.take<core::limb>(nm);
    bool at_j1 = (ws.j_lo == 1);
    if (at_j1) {
        std::memcpy(gcX, xD, nm * sizeof(core::limb));
        std::memcpy(gcZ, ctx.one_domain, nm * sizeof(core::limb));
        std::memset(gpX, 0, nm * sizeof(core::limb));
        std::memset(gpZ, 0, nm * sizeof(core::limb));
    } else {
        st = R.ladder_pair(gpX, gpZ, gcX, gcZ, xD, a24, ws.j_lo - 1);
        if (!st.ok()) return st;
    }

    auto step_giant = [&]() noexcept -> status {
        if (at_j1) {
            // curr is [D]Q; next is [2D]Q = xdbl(curr); prev becomes [D]Q!
            std::memcpy(gpX, gcX, nm * sizeof(core::limb));
            std::memcpy(gpZ, gcZ, nm * sizeof(core::limb));
            status st2 = R.xdbl(gcX, gcZ, gpX, gpZ, a24);
            at_j1 = false;
            return st2;
        }
        // [(j+1)D]Q = [j*D]Q + [D]Q given [(j-1)D]Q
        status st2 = R.xadd_step(nX, nZ, gcX, gcZ, ApD, AmD, gpX, gpZ);
        if (!st2.ok()) return st2;
        std::memcpy(gpX, gcX, nm * sizeof(core::limb));
        std::memcpy(gpZ, gcZ, nm * sizeof(core::limb));
        std::memcpy(gcX, nX, nm * sizeof(core::limb));
        std::memcpy(gcZ, nZ, nm * sizeof(core::limb));
        return ok_status();
    };

    if (ws.use_poly) {
        auto *Xg = e.stack.take<core::limb>(ws.d_F * nm);
        auto *Zg = e.stack.take<core::limb>(ws.d_F * nm);
        auto *Zg_inv = e.stack.take<core::limb>(ws.d_F * nm);

        struct ecm_giant_ctx {
            poly_ring_ops *R;
            const core::limb *ApD;
            const core::limb *AmD;
            const core::limb *a24;
            core::limb *gpX, *gpZ, *gcX, *gcZ, *nX, *nZ;
            core::limb *Xg, *Zg, *Zg_inv;
            bool *at_j1;
            bool aborted_zero;
        } gctx{&R, ApD, AmD, a24, gpX, gpZ, gcX, gcZ, nX, nZ, Xg, Zg, Zg_inv, &at_j1, false};

        auto gen_giants = [](void *user, core::limb *g_roots, uint64_t, size_t blk, core::limb *fout, size_t &fl,
                             bool &fnd) noexcept -> status {
            auto &g = *static_cast<ecm_giant_ctx *>(user);
            const size_t nml = g.R->nm;
            for (size_t k = 0; k < blk; ++k) {
                std::memcpy(g.Xg + k * nml, g.gcX, nml * sizeof(core::limb));
                std::memcpy(g.Zg + k * nml, g.gcZ, nml * sizeof(core::limb));
                if (*g.at_j1) {
                    std::memcpy(g.gpX, g.gcX, nml * sizeof(core::limb));
                    std::memcpy(g.gpZ, g.gcZ, nml * sizeof(core::limb));
                    status st2 = g.R->xdbl(g.gcX, g.gcZ, g.gpX, g.gpZ, g.a24);
                    if (!st2.ok()) return st2;
                    *g.at_j1 = false;
                } else {
                    status st2 = g.R->xadd_step(g.nX, g.nZ, g.gcX, g.gcZ, g.ApD, g.AmD, g.gpX, g.gpZ);
                    if (!st2.ok()) return st2;
                    std::memcpy(g.gpX, g.gcX, nml * sizeof(core::limb));
                    std::memcpy(g.gpZ, g.gcZ, nml * sizeof(core::limb));
                    std::memcpy(g.gcX, g.nX, nml * sizeof(core::limb));
                    std::memcpy(g.gcZ, g.nZ, nml * sizeof(core::limb));
                }
            }
            bool dz = false;
            status st2 = g.R->batch_inv(g.Zg_inv, g.Zg, blk, fout, fl, fnd, dz);
            if (!st2.ok() || fnd) return st2;
            if (dz) {
                // Rare all-N zero giant Z: fill harmless non-zero 1s so remaining blocks can proceed.
                g.aborted_zero = true;
                for (size_t k = 0; k < blk; ++k) std::memcpy(g_roots + k * nml, g.R->ctx->one_domain, nml * sizeof(core::limb));
                return ok_status();
            }
            for (size_t k = 0; k < blk; ++k) {
                st2 = g.R->mul(g_roots + k * nml, g.Xg + k * nml, g.Zg_inv + k * nml);
                if (!st2.ok()) return st2;
            }
            return ok_status();
        };

        return stage2_poly_run(ctx, e, baby_roots, ws.d_F, ws.j_lo, ws.j_hi, gen_giants, &gctx, factor_out,
                               factor_limbs, found, tu);
    }

    // Scalar affine BSGS fallback (for > 1038b or forced non-SIMD BSGS): batch 64 giants per batch_inv.
    constexpr size_t g_batch = 64;
    auto *Xg = e.stack.take<core::limb>(g_batch * nm);
    auto *Zg = e.stack.take<core::limb>(g_batch * nm);
    auto *Zg_inv = e.stack.take<core::limb>(g_batch * nm);
    auto *xg = e.stack.take<core::limb>(nm);
    auto *diff_buf = e.stack.take<core::limb>(ws.d_F * nm);
    auto *acc = e.stack.take<core::limb>(nm);
    std::memcpy(acc, ctx.one_domain, nm * sizeof(core::limb));

    for (uint64_t j = ws.j_lo; j <= ws.j_hi;) {
        const size_t blk = size_t(sbn4::algo::min(uint64_t(g_batch), ws.j_hi - j + 1));
        for (size_t k = 0; k < blk; ++k) {
            std::memcpy(Xg + k * nm, gcX, nm * sizeof(core::limb));
            std::memcpy(Zg + k * nm, gcZ, nm * sizeof(core::limb));
            if (j + k < ws.j_hi) {
                st = step_giant();
                if (!st.ok()) return st;
            }
        }
        st = R.batch_inv(Zg_inv, Zg, blk, factor_out, factor_limbs, found, deg_zero);
        if (!st.ok() || found) return st;
        if (!deg_zero) {
            for (size_t k = 0; k < blk; ++k) {
                st = R.mul(xg, Xg + k * nm, Zg_inv + k * nm);
                if (!st.ok()) return st;
                for (size_t i = 0; i < ws.d_F; ++i)
                    ctx.ring.sub(diff_buf + i * nm, xg, baby_roots + i * nm);
                st = accum_vals_with_backtrack(ctx, e, acc, diff_buf, ws.d_F, factor_out, factor_limbs, found, tu);
                if (!st.ok() || found) return st;
            }
        }
        j += blk;
    }

    bool all_n = false;
    return check_gcd_factor(e, acc, nm, n, nm, factor_out, factor_limbs, found, all_n, tu);
}

}  // namespace sbn4::factor::detail
