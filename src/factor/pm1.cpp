// SPDX-License-Identifier: LGPL-3.0-or-later
#include "factor/pm1.hpp"
#include "common/algo.hpp"
#include "core/mont/mont.hpp"
#include "nt/prime_sieve.hpp"
#include "plan/gcd.hpp"
#include "plan/mod.hpp"
#include "plan/mul.hpp"
#include <cstring>

namespace sbn4::factor {

namespace {

inline size_t take_bytes(size_t n) noexcept { return (n + 63u) & ~size_t(63u); }

inline size_t strip_limbs(const core::limb *a, size_t n) noexcept {
    while (n && a[n - 1] == 0) --n;
    return n;
}

inline uint64_t effective_pm1_b2(const pm1_params &p) noexcept {
    if (p.stage2 == stage2_policy::none) return p.B1;
    if (p.B2 > 0) return p.B2;
    return p.B1 <= (~uint64_t(0)) / 100 ? (p.B1 * 100) : p.B1;
}

// Compute Lucas V_k(P) and V_{k+1}(P) (where V_0 = 2, V_1 = P, V_{m+1} = P * V_m - V_{m-1}) in ctx's ring domain.
status lucas_v_pair(const poly::poly_mod_ctx &ctx, const exec &e, core::limb *vk, core::limb *vk1,
                    const core::limb *P, uint64_t k, const plan::tuning &tu) noexcept {
    const size_t nm = ctx.ring.nm;
    const bool fast_small = (nm == 1 || (ctx.ring.odd && nm <= core::mont::max_limbs));
    frame_scope sc(e.stack);
    auto *two = e.stack.take<core::limb>(nm);
    ctx.ring.add(two, ctx.one_domain, ctx.one_domain);

    if (k == 0) {
        std::memcpy(vk, two, nm * sizeof(core::limb));
        std::memcpy(vk1, P, nm * sizeof(core::limb));
        return ok_status();
    }

    auto mul_r = [&](core::limb *dst, const core::limb *a, const core::limb *b) noexcept -> status {
        if (fast_small) {
            ctx.ring.mul_small(dst, a, b);
            return ok_status();
        }
        return poly::poly_mul(ctx, e, dst, a, 1, b, 1, tu);
    };

    // Binary Lucas ladder: invariant (r0, r1) = (V_m, V_{m+1})
    std::memcpy(vk, two, nm * sizeof(core::limb));
    std::memcpy(vk1, P, nm * sizeof(core::limb));
    auto *t0 = e.stack.take<core::limb>(nm);
    auto *t1 = e.stack.take<core::limb>(nm);

    const unsigned top_bit = 63u - unsigned(__builtin_clzll(k));
    for (unsigned b = top_bit + 1; b-- > 0;) {
        if ((k >> b) & 1u) {
            // (V_m, V_{m+1}) -> (V_{2m+1}, V_{2m+2}) = (V_m * V_{m+1} - P, V_{m+1}^2 - 2)
            status st = mul_r(t0, vk, vk1);
            if (!st.ok()) return st;
            ctx.ring.sub(t0, t0, P);
            st = mul_r(t1, vk1, vk1);
            if (!st.ok()) return st;
            ctx.ring.sub(t1, t1, two);
        } else {
            // (V_m, V_{m+1}) -> (V_{2m}, V_{2m+1}) = (V_m^2 - 2, V_m * V_{m+1} - P)
            status st = mul_r(t0, vk, vk);
            if (!st.ok()) return st;
            ctx.ring.sub(t0, t0, two);
            st = mul_r(t1, vk, vk1);
            if (!st.ok()) return st;
            ctx.ring.sub(t1, t1, P);
        }
        std::memcpy(vk, t0, nm * sizeof(core::limb));
        std::memcpy(vk1, t1, nm * sizeof(core::limb));
    }
    return ok_status();
}

// Compute a^k mod n (standard residues, fixed-stride nm limbs, in-place safe via copy).
status powmod_step(const exec &e, core::limb *a, const core::limb *k, size_t kn, const core::limb *n, size_t nm,
                   const core::mont::ctx *mfix, const plan::tuning &tu) noexcept {
    if (mfix) {
        core::limb am[core::mont::max_limbs];
        core::mont::to(*mfix, am, a);
        core::mont::pow(*mfix, am, am, k, kn);
        core::mont::from(*mfix, a, am);
        return ok_status();
    }
    frame_scope sc(e.stack);
    auto *out = e.stack.take<core::limb>(nm);
    size_t outn = 0;
    const size_t an = strip_limbs(a, nm);
    status st = plan::powmod_one(e, out, outn, a, an, k, kn, n, nm, tu);
    if (!st.ok()) return st;
    std::memset(a, 0, nm * sizeof(core::limb));
    if (outn) std::memcpy(a, out, outn * sizeof(core::limb));
    return ok_status();
}

}  // namespace

status pm1_bytes(size_t nm, const pm1_params &p, size_t &scratch_bytes, const plan::tuning &tu) noexcept {
    if (nm == 0) return status{code::unsupported, subject::domain, 0, 0, 0};
    const uint64_t B2 = effective_pm1_b2(p);
    // Stage 1 chunked prime-power sieve + powmod scratch.
    size_t s1_bytes = (640u << 10) + take_bytes((nm + 4) * 16 * sizeof(core::limb));
    if (nm > core::mont::max_limbs) {
        // Large modulus powmod needs extra mul/div scratch (~16 * nm limbs + PQ16/NTT).
        plan::mul_plan mp{};
        plan::mul_limits ml{0, 1};
        (void)plan::mul_query(nm, nm, false, ml, mp, tu);
        s1_bytes += size_t(mp.frame_bytes) * 2 + take_bytes(nm * 32 * sizeof(core::limb)) + (256u << 10);
    }

    size_t s2_bytes = 0;
    if (B2 > p.B1 && p.stage2 != stage2_policy::none) {
        const auto ws = detail::choose_stage2_wheel(p.B1, B2, nm, p.stage2, false);
        if (ws.use_poly) {
            status st = detail::stage2_poly_bytes(nm, ws.d_F, s2_bytes, tu);
            if (!st.ok()) return st;
            s2_bytes += take_bytes((ws.d_F + 16) * nm * sizeof(core::limb)) + take_bytes((ws.d_F + 16) * sizeof(uint32_t));
        } else {
            size_t ctx_p = 0, ctx_s = 0;
            status st = poly::poly_ctx_bytes(nm, 64, ctx_p, ctx_s);
            if (!st.ok()) return st;
            s2_bytes = ctx_p + ctx_s + take_bytes((ws.d_F + 32) * nm * sizeof(core::limb)) +
                       take_bytes((ws.d_F + 16) * sizeof(uint32_t)) + (256u << 10);
        }
    }
    scratch_bytes = sbn4::algo::max(s1_bytes, s2_bytes) + 65536;
    return ok_status();
}

status pm1_run(const exec &e, const core::limb *n_in, size_t nm, const pm1_params &p, core::limb *factor_out,
               factor_result &res, const plan::tuning &tu) noexcept {
    res = factor_result{};
    nm = strip_limbs(n_in, nm);
    if (nm == 0 || (nm == 1 && n_in[0] < 2)) return status{code::unsupported, subject::domain, 0, 0, 0};
    res.curves_run = 1;

    // Even n > 2 -> immediate factor 2!
    if ((n_in[0] & 1u) == 0) {
        if (nm == 1 && n_in[0] == 2) return ok_status();
        factor_out[0] = 2;
        res.found = true;
        res.factor_limbs = 1;
        res.stage = 1;
        return ok_status();
    }

    size_t need = 0;
    status st = pm1_bytes(nm, p, need, tu);
    if (!st.ok()) return st;
    if (e.stack.room(64) < need) return status{code::insufficient, subject::memory_bytes, 0, need, e.stack.room(64)};

    frame_scope sc(e.stack);
    auto *n = e.stack.take<core::limb>(nm);
    std::memcpy(n, n_in, nm * sizeof(core::limb));

    // Optional fast scalar Montgomery context for odd moduli <= 1024 bits.
    core::mont::ctx mfix_store{};
    const core::mont::ctx *mfix = nullptr;
    if (nm <= core::mont::max_limbs) {
        core::mont::init(mfix_store, n, nm, true);
        mfix = &mfix_store;
    }

    auto *a = e.stack.take<core::limb>(nm);
    auto *a_prev = e.stack.take<core::limb>(nm);
    auto *am1 = e.stack.take<core::limb>(nm);
    std::memset(a, 0, nm * sizeof(core::limb));
    const uint64_t b0 = (p.base >= 2) ? p.base : 2;
    a[0] = (nm == 1) ? (b0 % n[0]) : b0;

    // Check gcd(base, n) first if base > 2.
    if (b0 > 2) {
        bool found = false, all_n = false;
        size_t fl = 0;
        st = detail::check_gcd_factor(e, a, nm, n, nm, factor_out, fl, found, all_n, tu);
        if (!st.ok()) return st;
        if (found) {
            res.found = true;
            res.factor_limbs = fl;
            res.stage = 1;
            return ok_status();
        }
    }

    // ---- Stage 1: a <- a^{lcm(1..B1)} mod n ----
    uint32_t e2 = 0;
    for (uint64_t pw = 2; pw <= p.B1; pw <<= 1) {
        ++e2;
        if (pw > p.B1 / 2) break;
    }
    if (e2 > 0) {
        std::memcpy(a_prev, a, nm * sizeof(core::limb));
        if (mfix) {
            core::limb am[core::mont::max_limbs];
            core::mont::to(*mfix, am, a);
            for (uint32_t i = 0; i < e2; ++i) core::mont::sqr(*mfix, am, am);
            core::mont::from(*mfix, a, am);
        } else {
            // Raise to 2^e2 via squaring.
            for (uint32_t i = 0; i < e2; ++i) {
                core::limb two = 2;
                st = powmod_step(e, a, &two, 1, n, nm, nullptr, tu);
                if (!st.ok()) return st;
            }
        }
    }

    bool s1_collided = false;
    struct s1_ctx {
        const exec *e;
        core::limb *a;
        core::limb *a_prev;
        const core::limb *n;
        size_t nm;
        const core::mont::ctx *mfix;
        const plan::tuning *tu;
        bool collided;
    } s1c{&e, a, a_prev, n, nm, mfix, &tu, false};

    auto on_chunk = [](void *user, const core::limb *k, size_t kn) noexcept -> status {
        auto &c = *static_cast<s1_ctx *>(user);
        if (c.collided) return ok_status();
        std::memcpy(c.a_prev, c.a, c.nm * sizeof(core::limb));
        status st2 = powmod_step(*c.e, c.a, k, kn, c.n, c.nm, c.mfix, *c.tu);
        if (!st2.ok()) return st2;
        // Detect exact 1 mod n collapse immediately (so we can backtrack cleanly!).
        bool is_one = (c.a[0] == 1);
        for (size_t i = 1; i < c.nm && is_one; ++i)
            if (c.a[i] != 0) is_one = false;
        if (is_one) c.collided = true;
        return ok_status();
    };

    st = detail::for_each_prime_power_chunk(e, p.B1, 16384, on_chunk, &s1c, tu);
    if (!st.ok()) return st;
    s1_collided = s1c.collided;

    // Check gcd(a - 1, n).
    std::memcpy(am1, a, nm * sizeof(core::limb));
    if (am1[0] >= 1) am1[0] -= 1;
    else {
        // a == 0 mod n -> factor via gcd(a, n) = n (rare); fall back to replay.
        std::memcpy(am1, n, nm * sizeof(core::limb));
    }
    bool found = false, all_n = false;
    size_t fl = 0;
    st = detail::check_gcd_factor(e, am1, nm, n, nm, factor_out, fl, found, all_n, tu);
    if (!st.ok()) return st;
    if (found) {
        res.found = true;
        res.factor_limbs = fl;
        res.stage = 1;
        return ok_status();
    }

    if (all_n || s1_collided) {
        // Stage 1 collision (all prime factors of N were B1-smooth): replay primes <= B1 one by one from base!
        std::memset(a, 0, nm * sizeof(core::limb));
        a[0] = (nm == 1) ? (b0 % n[0]) : b0;
        // First 2-powers one squaring at a time:
        for (uint32_t i = 0; i < e2; ++i) {
            core::limb two = 2;
            st = powmod_step(e, a, &two, 1, n, nm, mfix, tu);
            if (!st.ok()) return st;
            if (a[0] >= 1) {
                std::memcpy(am1, a, nm * sizeof(core::limb));
                am1[0] -= 1;
                st = detail::check_gcd_factor(e, am1, nm, n, nm, factor_out, fl, found, all_n, tu);
                if (!st.ok()) return st;
                if (found) {
                    res.found = true;
                    res.factor_limbs = fl;
                    res.stage = 1;
                    return ok_status();
                }
            }
        }
        // Then odd prime powers one prime at a time (up to B1):
        constexpr uint64_t seg = 65536;
        const size_t cap = size_t(nt::prime_count_upper(seg) + 64);
        auto *pbuf = e.stack.take<uint64_t>(cap);
        for (uint64_t lo = 3; lo <= p.B1; lo += seg) {
            const uint64_t hi = (p.B1 + 1 - lo < seg) ? (p.B1 + 1) : (lo + seg);
            nt::prime_sieve_plan sp{};
            st = nt::prime_sieve_query(lo, hi, nt::prime_limits{0, 1}, sp);
            if (!st.ok()) return st;
            const uint64_t cnt = nt::prime_sieve_generate(sp, exec{e.stack, {}}, pbuf, cap);
            for (uint64_t i = 0; i < cnt; ++i) {
                const uint64_t pr = pbuf[i];
                for (uint64_t pw = pr; pw <= p.B1;) {
                    core::limb plimb = pr;
                    st = powmod_step(e, a, &plimb, 1, n, nm, mfix, tu);
                    if (!st.ok()) return st;
                    if (a[0] >= 1) {
                        std::memcpy(am1, a, nm * sizeof(core::limb));
                        am1[0] -= 1;
                        st = detail::check_gcd_factor(e, am1, nm, n, nm, factor_out, fl, found, all_n, tu);
                        if (!st.ok()) return st;
                        if (found) {
                            res.found = true;
                            res.factor_limbs = fl;
                            res.stage = 1;
                            return ok_status();
                        }
                    }
                    if (pw > p.B1 / pr) break;
                    pw *= pr;
                }
            }
        }
        return ok_status();   // Could not split (e.g., prime power p^k or identical orders).
    }

    // ---- Stage 2: symmetric trace u(m) = g^m + g^(-m) mod n ----
    const uint64_t B2 = effective_pm1_b2(p);
    if (B2 <= p.B1 || p.stage2 == stage2_policy::none) return ok_status();

    // Compute g_inv = a^(-1) mod n; failure yields a factor directly!
    auto *a_inv = e.stack.take<core::limb>(nm);
    size_t a_inv_n = 0;
    bool inv_ok = false;
    st = plan::invmod_one(e, a_inv, a_inv_n, inv_ok, a, strip_limbs(a, nm), n, nm, tu);
    if (!st.ok()) return st;
    if (!inv_ok) {
        st = detail::check_gcd_factor(e, a, nm, n, nm, factor_out, fl, found, all_n, tu);
        if (!st.ok()) return st;
        if (found) {
            res.found = true;
            res.factor_limbs = fl;
            res.stage = 2;
        }
        return ok_status();
    }
    if (a_inv_n < nm) std::memset(a_inv + a_inv_n, 0, (nm - a_inv_n) * sizeof(core::limb));

    const auto ws = detail::choose_stage2_wheel(p.B1, B2, nm, p.stage2, false);
    if (ws.j_hi < ws.j_lo) return ok_status();

    // Initialize reusable poly_mod_ctx (Montgomery domain when nm <= 16 for zero conversion overhead!).
    const size_t max_poly_len = ws.use_poly ? sbn4::algo::max(size_t(64), ws.d_F * 2 + 16) : size_t(64);
    size_t ctx_p = 0, ctx_s = 0;
    st = poly::poly_ctx_bytes(nm, max_poly_len, ctx_p, ctx_s);
    if (!st.ok()) return st;
    void *ctx_mem = e.stack.take(ctx_p, 64);
    frame ctx_fr(ctx_mem, ctx_p);
    poly::poly_mod_ctx ctx{};
    const bool use_mont = (nm <= core::mont::max_limbs);
    st = poly::poly_ctx_init(ctx, ctx_fr, e, n, nm, max_poly_len, use_mont);
    if (!st.ok()) return st;

    // V_1 = (a + a_inv) mod n in ctx's domain.
    auto *V1 = e.stack.take<core::limb>(nm);
    if (use_mont && nm == 1) {
        const core::limb am = ctx.ring.m64.to(a[0]);
        const core::limb im = ctx.ring.m64.to(a_inv[0]);
        ctx.ring.add(V1, &am, &im);
    } else if (use_mont) {
        core::limb am[core::mont::max_limbs], im[core::mont::max_limbs];
        core::mont::to(ctx.ring.mfix, am, a);
        core::mont::to(ctx.ring.mfix, im, a_inv);
        ctx.ring.add(V1, am, im);
    } else {
        ctx.ring.add(V1, a, a_inv);
    }

    // Build baby-step table baby_roots[0..d_F) = { V_i(V1) : i in S_D } in one linear sweep (1 mul/step!).
    auto *babies = e.stack.take<uint32_t>(ws.d_F);
    const size_t n_babies = detail::fill_wheel_babies(ws.D, babies, ws.d_F);
    SBN4_INVARIANT(n_babies == ws.d_F, "pm1: wheel baby count");
    auto *baby_roots = e.stack.take<core::limb>(ws.d_F * nm);

    const bool fast_small = (nm == 1 || (ctx.ring.odd && nm <= core::mont::max_limbs));
    auto mul_r = [&](core::limb *dst, const core::limb *x, const core::limb *y) noexcept -> status {
        if (fast_small) {
            ctx.ring.mul_small(dst, x, y);
            return ok_status();
        }
        return poly::poly_mul(ctx, e, dst, x, 1, y, 1, tu);
    };

    auto *v_prev = e.stack.take<core::limb>(nm);
    auto *v_curr = e.stack.take<core::limb>(nm);
    auto *v_next = e.stack.take<core::limb>(nm);
    ctx.ring.add(v_prev, ctx.one_domain, ctx.one_domain);   // V_0 = 2
    std::memcpy(v_curr, V1, nm * sizeof(core::limb));       // V_1
    size_t b_idx = 0;
    if (b_idx < ws.d_F && babies[b_idx] == 1) {
        std::memcpy(baby_roots, v_curr, nm * sizeof(core::limb));
        ++b_idx;
    }
    const uint64_t half_d = ws.D / 2;
    for (uint64_t m = 2; m < half_d && b_idx < ws.d_F; ++m) {
        st = mul_r(v_next, V1, v_curr);
        if (!st.ok()) return st;
        ctx.ring.sub(v_next, v_next, v_prev);
        std::memcpy(v_prev, v_curr, nm * sizeof(core::limb));
        std::memcpy(v_curr, v_next, nm * sizeof(core::limb));
        if (m == babies[b_idx]) {
            std::memcpy(baby_roots + b_idx * nm, v_curr, nm * sizeof(core::limb));
            ++b_idx;
        }
    }

    // Compute V_D and initial giant pair (V_{(j_lo - 1) * D}, V_{j_lo * D}) via binary Lucas ladder!
    auto *VD = e.stack.take<core::limb>(nm);
    auto *VD1 = e.stack.take<core::limb>(nm);
    st = lucas_v_pair(ctx, e, VD, VD1, V1, ws.D, tu);
    if (!st.ok()) return st;

    auto *g_prev = e.stack.take<core::limb>(nm);
    auto *g_curr = e.stack.take<core::limb>(nm);
    st = lucas_v_pair(ctx, e, g_prev, g_curr, VD, ws.j_lo - 1, tu);
    if (!st.ok()) return st;

    if (ws.use_poly) {
        struct pm1_giant_state {
            const poly::poly_mod_ctx *ctx;
            const exec *e;
            const plan::tuning *tu;
            const core::limb *VD;
            core::limb *g_prev;
            core::limb *g_curr;
            core::limb *g_tmp;
            uint64_t cur_j;
            bool fast_small;
        };
        auto *g_tmp = e.stack.take<core::limb>(nm);
        pm1_giant_state gs{&ctx, &e, &tu, VD, g_prev, g_curr, g_tmp, ws.j_lo, fast_small};

        auto gen_giants = [](void *user, core::limb *g_roots, uint64_t j_start, size_t blk, core::limb *, size_t &,
                             bool &fnd) noexcept -> status {
            fnd = false;
            auto &s = *static_cast<pm1_giant_state *>(user);
            const size_t nml = s.ctx->ring.nm;
            SBN4_INVARIANT(j_start == s.cur_j, "pm1_giant: monotonic j");
            for (size_t k = 0; k < blk; ++k) {
                std::memcpy(g_roots + k * nml, s.g_curr, nml * sizeof(core::limb));
                if (s.fast_small) s.ctx->ring.mul_small(s.g_tmp, s.VD, s.g_curr);
                else {
                    status st2 = poly::poly_mul(*s.ctx, *s.e, s.g_tmp, s.VD, 1, s.g_curr, 1, *s.tu);
                    if (!st2.ok()) return st2;
                }
                s.ctx->ring.sub(s.g_tmp, s.g_tmp, s.g_prev);
                std::memcpy(s.g_prev, s.g_curr, nml * sizeof(core::limb));
                std::memcpy(s.g_curr, s.g_tmp, nml * sizeof(core::limb));
                ++s.cur_j;
            }
            return ok_status();
        };

        st = detail::stage2_poly_run(ctx, e, baby_roots, ws.d_F, ws.j_lo, ws.j_hi, gen_giants, &gs, factor_out, fl,
                                     found, tu);
        if (!st.ok()) return st;
        if (found) {
            res.found = true;
            res.factor_limbs = fl;
            res.stage = 2;
        }
        return ok_status();
    }

    // Tier 2A: Affine BSGS for small/medium B2 — accumulate prod (V_{jD} - V_i) with exact zero-collision backtrack!
    auto *acc = e.stack.take<core::limb>(nm);
    auto *diff_buf = e.stack.take<core::limb>(ws.d_F * nm);
    std::memcpy(acc, ctx.one_domain, nm * sizeof(core::limb));

    for (uint64_t j = ws.j_lo; j <= ws.j_hi; ++j) {
        for (size_t i = 0; i < ws.d_F; ++i)
            ctx.ring.sub(diff_buf + i * nm, g_curr, baby_roots + i * nm);
        st = detail::accum_vals_with_backtrack(ctx, e, acc, diff_buf, ws.d_F, factor_out, fl, found, tu);
        if (!st.ok()) return st;
        if (found) {
            res.found = true;
            res.factor_limbs = fl;
            res.stage = 2;
            return ok_status();
        }
        if (j < ws.j_hi) {
            st = mul_r(v_next, VD, g_curr);
            if (!st.ok()) return st;
            ctx.ring.sub(v_next, v_next, g_prev);
            std::memcpy(g_prev, g_curr, nm * sizeof(core::limb));
            std::memcpy(g_curr, v_next, nm * sizeof(core::limb));
        }
    }

    st = detail::check_gcd_factor(e, acc, nm, n, nm, factor_out, fl, found, all_n, tu);
    if (!st.ok()) return st;
    if (found) {
        res.found = true;
        res.factor_limbs = fl;
        res.stage = 2;
    }
    return ok_status();
}

}  // namespace sbn4::factor
