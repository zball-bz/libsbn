// SPDX-License-Identifier: LGPL-3.0-or-later
// BBLP Theorem 5.3 (Z/2Z x Z/8Z torsion on a = +1 Edwards x^2 + y^2 = 1 + d*x^2*y^2) curve generation
// directly modulo N (via auxiliary rank-1 curve t^2 = s^3 - 8s - 32, generator P0 = (12, 40)), plus
// arbitrary-precision scalar Edwards Stage 1 + birational Montgomery Stage 2 fallback (> 1038 bits).
#include "factor/ecm_internal.hpp"
#include "common/algo.hpp"
#include "common/check.hpp"
#include "core/mont/mont.hpp"
#include "plan/div.hpp"
#include "plan/mod.hpp"
#include "plan/mul.hpp"
#include <cstring>

namespace sbn4::factor::detail {

namespace {

inline size_t strip_limbs(const core::limb *a, size_t n) noexcept {
    while (n && a[n - 1] == 0) --n;
    return n;
}

inline int cmp_nm(const core::limb *a, const core::limb *b, size_t nm) noexcept {
    for (size_t i = nm; i-- > 0;)
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}

inline bool is_zero_nm(const core::limb *a, size_t nm) noexcept {
    core::limb o = 0;
    for (size_t i = 0; i < nm; ++i) o |= a[i];
    return o == 0;
}

// Generic odd-modulus scalar ring adapter: uses fast core::mont CIOS for nm <= 16, plan::mul + fdiv_residue above.
struct scalar_mod {
    const core::limb *n = nullptr;
    size_t nm = 0;
    bool use_mont = false;
    core::mont::ctx mfix{};

    void init(const core::limb *mod, size_t n_limbs) noexcept {
        n = mod;
        nm = n_limbs;
        use_mont = (nm <= core::mont::max_limbs);
        if (use_mont) core::mont::init(mfix, mod, nm, true);
    }

    void set_zero(core::limb *r) const noexcept { std::memset(r, 0, nm * sizeof(core::limb)); }

    void set_u64(core::limb *r, uint64_t v) const noexcept {
        std::memset(r, 0, nm * sizeof(core::limb));
        r[0] = (nm == 1) ? (v % n[0]) : v;
        if (use_mont) core::mont::to(mfix, r, r);
    }

    void set_i64(core::limb *r, int64_t v) const noexcept {
        if (v >= 0) {
            set_u64(r, uint64_t(v));
        } else {
            set_u64(r, uint64_t(-v));
            neg(r, r);
        }
    }

    void to_ring(core::limb *r, const core::limb *std_in) const noexcept {
        if (use_mont) core::mont::to(mfix, r, std_in);
        else if (r != std_in) std::memcpy(r, std_in, nm * sizeof(core::limb));
    }

    void from_ring(core::limb *std_out, const core::limb *r) const noexcept {
        if (use_mont) core::mont::from(mfix, std_out, r);
        else if (std_out != r) std::memcpy(std_out, r, nm * sizeof(core::limb));
    }

    void add(core::limb *r, const core::limb *a, const core::limb *b) const noexcept {
        if (use_mont) {
            core::mont::add(mfix, r, a, b);
            return;
        }
        const core::limb cy = core::add_n(r, a, b, nm);
        if (cy || cmp_nm(r, n, nm) >= 0) (void)core::sub_n(r, r, n, nm);
    }

    void sub(core::limb *r, const core::limb *a, const core::limb *b) const noexcept {
        if (use_mont) {
            core::mont::sub(mfix, r, a, b);
            return;
        }
        if (core::sub_n(r, a, b, nm)) (void)core::add_n(r, r, n, nm);
    }

    void neg(core::limb *r, const core::limb *a) const noexcept {
        if (use_mont) {
            core::mont::neg(mfix, r, a);
            return;
        }
        if (is_zero_nm(a, nm)) set_zero(r);
        else (void)core::sub_n(r, n, a, nm);
    }

    status mul(const exec &e, core::limb *r, const core::limb *a, const core::limb *b,
               const plan::tuning &tu) const noexcept {
        if (use_mont) {
            core::mont::mul(mfix, r, a, b);
            return ok_status();
        }
        const size_t sa = strip_limbs(a, nm);
        const size_t sb = strip_limbs(b, nm);
        if (sa == 0 || sb == 0) {
            set_zero(r);
            return ok_status();
        }
        frame_scope sc(e.stack);
        auto *prod = e.stack.take<core::limb>(sa + sb);
        status st = plan::mul_fresh(e, prod, a, sa, b, sb, (a == b && sa == sb), tu);
        if (!st.ok()) return st;
        const size_t pn = strip_limbs(prod, sa + sb);
        if (pn < nm || (pn == nm && cmp_nm(prod, n, nm) < 0)) {
            set_zero(r);
            if (pn) std::memcpy(r, prod, pn * sizeof(core::limb));
            return ok_status();
        }
        auto *q = e.stack.take<core::limb>(pn - nm + 2);
        auto *rem = e.stack.take<core::limb>(nm);
        st = plan::fdiv_residue(e, q, rem, prod, pn, n, nm, plan::residue_want::remainder, tu);
        if (!st.ok()) return st;
        std::memcpy(r, rem, nm * sizeof(core::limb));
        return ok_status();
    }

    status sqr(const exec &e, core::limb *r, const core::limb *a, const plan::tuning &tu) const noexcept {
        if (use_mont) {
            core::mont::sqr(mfix, r, a);
            return ok_status();
        }
        return mul(e, r, a, a, tu);
    }

    // Invert a (in ring domain) -> inv (in ring domain).
    // Returns ok with inv_ok=true on success; if non-invertible, checks gcd: sets found=true if 1 < g < n,
    // or all_n=true if g == n (caller skips degenerate parameter).
    status invert(const exec &e, core::limb *inv_out, const core::limb *a, bool &inv_ok, bool &found, bool &all_n,
                  core::limb *factor_out, size_t &factor_limbs, const plan::tuning &tu) const noexcept {
        inv_ok = false;
        found = false;
        all_n = false;
        frame_scope sc(e.stack);
        auto *a_std = e.stack.take<core::limb>(nm);
        auto *res_std = e.stack.take<core::limb>(nm);
        from_ring(a_std, a);
        const size_t sa = strip_limbs(a_std, nm);
        if (sa == 0) {
            all_n = true;
            return ok_status();
        }
        size_t rn = 0;
        status st = plan::invmod_one(e, res_std, rn, inv_ok, a_std, sa, n, nm, tu);
        if (!st.ok()) return st;
        if (inv_ok) {
            if (rn < nm) std::memset(res_std + rn, 0, (nm - rn) * sizeof(core::limb));
            to_ring(inv_out, res_std);
            return ok_status();
        }
        return check_gcd_factor(e, a_std, sa, n, nm, factor_out, factor_limbs, found, all_n, tu);
    }
};

// Point addition on auxiliary Weierstrass curve E_aux: t^2 = s^3 - 8s - 32 mod N.
// Returns deg_hit = true if a denominator is 0 mod N (either point at infinity or degenerate);
// sets found = true if a non-trivial factor of N was discovered!
status aux_ec_add(const scalar_mod &R, const exec &e, core::limb *sx3, core::limb *ty3, bool &inf3,
                  const core::limb *sx1, const core::limb *ty1, bool inf1, const core::limb *sx2,
                  const core::limb *ty2, bool inf2, core::limb *factor_out, size_t &factor_limbs, bool &found,
                  const plan::tuning &tu) noexcept {
    found = false;
    const size_t nm = R.nm;
    if (inf1) {
        inf3 = inf2;
        if (!inf2) {
            std::memcpy(sx3, sx2, nm * sizeof(core::limb));
            std::memcpy(ty3, ty2, nm * sizeof(core::limb));
        }
        return ok_status();
    }
    if (inf2) {
        inf3 = false;
        std::memcpy(sx3, sx1, nm * sizeof(core::limb));
        std::memcpy(ty3, ty1, nm * sizeof(core::limb));
        return ok_status();
    }

    frame_scope sc(e.stack);
    auto *num = e.stack.take<core::limb>(nm);
    auto *den = e.stack.take<core::limb>(nm);
    auto *inv = e.stack.take<core::limb>(nm);
    auto *lam = e.stack.take<core::limb>(nm);
    auto *t0 = e.stack.take<core::limb>(nm);
    auto *nx = e.stack.take<core::limb>(nm);
    auto *ny = e.stack.take<core::limb>(nm);

    R.sub(den, sx2, sx1);
    bool same_x = is_zero_nm(den, nm);
    if (same_x) {
        R.add(den, ty1, ty2);
        if (is_zero_nm(den, nm)) {
            inf3 = true;
            return ok_status();
        }
        // Doubling: lam = (3 * sx1^2 - 8) / (2 * ty1)
        status st = R.sqr(e, t0, sx1, tu);
        if (!st.ok()) return st;
        R.add(num, t0, t0);
        R.add(num, num, t0);   // 3 * sx1^2
        R.set_u64(t0, 8);
        R.sub(num, num, t0);
        // den is already 2 * ty1
    } else {
        R.sub(num, ty2, ty1);
    }

    bool inv_ok = false, all_n = false;
    status st = R.invert(e, inv, den, inv_ok, found, all_n, factor_out, factor_limbs, tu);
    if (!st.ok() || found) return st;
    if (!inv_ok) {
        inf3 = true;
        return ok_status();
    }
    st = R.mul(e, lam, num, inv, tu);
    if (!st.ok()) return st;
    st = R.sqr(e, nx, lam, tu);
    if (!st.ok()) return st;
    R.sub(nx, nx, sx1);
    R.sub(nx, nx, sx2);
    R.sub(t0, sx1, nx);
    st = R.mul(e, ny, lam, t0, tu);
    if (!st.ok()) return st;
    R.sub(ny, ny, ty1);
    inf3 = false;
    std::memcpy(sx3, nx, nm * sizeof(core::limb));
    std::memcpy(ty3, ny, nm * sizeof(core::limb));
    return ok_status();
}

// Compute [k](12, 40) on t^2 = s^3 - 8s - 32 mod N.
status aux_ec_mul_p0(const scalar_mod &R, const exec &e, core::limb *sx, core::limb *ty, bool &is_inf, uint64_t k,
                     core::limb *factor_out, size_t &factor_limbs, bool &found, const plan::tuning &tu) noexcept {
    found = false;
    is_inf = true;
    if (k == 0) return ok_status();
    const size_t nm = R.nm;
    frame_scope sc(e.stack);
    auto *qx = e.stack.take<core::limb>(nm);
    auto *qy = e.stack.take<core::limb>(nm);
    R.set_u64(qx, 12);
    R.set_u64(qy, 40);
    bool q_inf = false;

    while (k > 0) {
        if (k & 1u) {
            status st = aux_ec_add(R, e, sx, ty, is_inf, sx, ty, is_inf, qx, qy, q_inf, factor_out, factor_limbs,
                                   found, tu);
            if (!st.ok() || found) return st;
        }
        k >>= 1;
        if (k > 0) {
            status st = aux_ec_add(R, e, qx, qy, q_inf, qx, qy, q_inf, qx, qy, q_inf, factor_out, factor_limbs,
                                   found, tu);
            if (!st.ok() || found) return st;
        }
    }
    return ok_status();
}

// Evaluate BBLP Theorem 5.3 formulas at (s, t) -> (d, x1, y1) in standard [0, N) domain.
// Sets degenerate = true if any denominator is 0 mod N (or d in {0, 1}), or found = true on non-trivial factor!
status eval_bblp_thm53(const scalar_mod &R, const exec &e, const core::limb *s, const core::limb *t,
                       core::limb *d_std, core::limb *x1_std, core::limb *y1_std, bool &degenerate,
                       core::limb *factor_out, size_t &factor_limbs, bool &found, const plan::tuning &tu) noexcept {
    degenerate = false;
    found = false;
    const size_t nm = R.nm;
    frame_scope sc(e.stack);
    auto *c = e.stack.take<core::limb>(nm);
    auto *u0 = e.stack.take<core::limb>(nm);
    auto *u1 = e.stack.take<core::limb>(nm);
    auto *u2 = e.stack.take<core::limb>(nm);
    auto *u3 = e.stack.take<core::limb>(nm);
    auto *al = e.stack.take<core::limb>(nm);
    auto *be = e.stack.take<core::limb>(nm);
    auto *rv = e.stack.take<core::limb>(nm);
    auto *d = e.stack.take<core::limb>(nm);
    auto *x1 = e.stack.take<core::limb>(nm);
    auto *y1 = e.stack.take<core::limb>(nm);

    auto do_inv = [&](core::limb *dst, const core::limb *den) noexcept -> status {
        bool ok = false, all_n = false;
        status st = R.invert(e, dst, den, ok, found, all_n, factor_out, factor_limbs, tu);
        if (!st.ok() || found) return st;
        if (!ok) degenerate = true;
        return ok_status();
    };

    // alpha = (s - 9) / (s + t + 16)
    R.set_u64(c, 16);
    R.add(u0, s, t);
    R.add(u0, u0, c);          // u0 = s + t + 16
    status st = do_inv(u1, u0);
    if (!st.ok() || found || degenerate) return st;
    R.set_u64(c, 9);
    R.sub(u2, s, c);           // s - 9
    st = R.mul(e, al, u2, u1, tu);
    if (!st.ok()) return st;

    // beta = 2 * alpha * (4 * alpha + 1) / (8 * alpha^2 - 1)
    st = R.sqr(e, u2, al, tu);
    if (!st.ok()) return st;
    R.add(u2, u2, u2);
    R.add(u2, u2, u2);
    R.add(u2, u2, u2);         // 8 * alpha^2
    R.set_u64(c, 1);
    R.sub(u2, u2, c);          // 8 * alpha^2 - 1
    st = do_inv(u3, u2);
    if (!st.ok() || found || degenerate) return st;
    R.add(u2, al, al);         // 2 * alpha
    R.add(be, u2, u2);
    R.add(be, be, c);          // 4 * alpha + 1
    st = R.mul(e, be, be, u2, tu);
    if (!st.ok()) return st;
    st = R.mul(e, be, be, u3, tu);
    if (!st.ok()) return st;

    // r = 2 * beta - 1; d = (2 * r^2 - 1) / r^4
    R.add(rv, be, be);
    R.sub(rv, rv, c);          // r
    st = R.sqr(e, u2, rv, tu); // r^2
    if (!st.ok()) return st;
    st = R.sqr(e, u3, u2, tu); // r^4
    if (!st.ok()) return st;
    st = do_inv(d, u3);
    if (!st.ok() || found || degenerate) return st;
    R.add(u3, u2, u2);
    R.sub(u3, u3, c);          // 2 * r^2 - 1
    st = R.mul(e, d, u3, d, tu);
    if (!st.ok()) return st;

    // Reject degenerate d == 0 or d == 1 (or 1 - d non-invertible -> bonus factor!).
    R.sub(u3, c, d);           // 1 - d
    if (is_zero_nm(d, nm) || is_zero_nm(u3, nm)) {
        degenerate = true;
        return ok_status();
    }

    // x1 = r * (4 * beta - 3) / (6 * beta - 5)
    R.add(u2, be, be);         // 2 * beta
    R.add(u3, u2, u2);         // 4 * beta
    R.add(u2, u3, u2);         // 6 * beta
    R.set_u64(c, 5);
    R.sub(u2, u2, c);          // 6 * beta - 5
    st = do_inv(x1, u2);
    if (!st.ok() || found || degenerate) return st;
    R.set_u64(c, 3);
    R.sub(u3, u3, c);          // 4 * beta - 3
    st = R.mul(e, u3, u3, rv, tu);
    if (!st.ok()) return st;
    st = R.mul(e, x1, u3, x1, tu);
    if (!st.ok()) return st;

    // y1 = r * (t^2 + 50*t - 2*s^3 + 27*s^2 - 104) / ((t + 3*s - 2) * (t + s + 16))
    // Note: u1 already holds (s + t + 16)^-1!
    R.add(u2, s, s);
    R.add(u2, u2, s);          // 3 * s
    R.add(u2, u2, t);
    R.set_u64(c, 2);
    R.sub(u2, u2, c);          // t + 3*s - 2
    st = do_inv(u3, u2);
    if (!st.ok() || found || degenerate) return st;
    st = R.mul(e, u3, u3, u1, tu);   // 1 / ((t + 3s - 2)(t + s + 16))
    if (!st.ok()) return st;

    // Numerator: t^2 + 50*t - 2*s^3 + 27*s^2 - 104
    // Using t^2 = s^3 - 8*s - 32 => t^2 - 2*s^3 = -s^3 - 8*s - 32, or compute directly (exact!).
    st = R.sqr(e, y1, t, tu);        // t^2
    if (!st.ok()) return st;
    R.set_u64(c, 50);
    st = R.mul(e, u2, t, c, tu);
    if (!st.ok()) return st;
    R.add(y1, y1, u2);               // t^2 + 50*t
    st = R.sqr(e, u0, s, tu);        // s^2
    if (!st.ok()) return st;
    R.set_u64(c, 27);
    st = R.mul(e, u2, u0, c, tu);
    if (!st.ok()) return st;
    R.add(y1, y1, u2);               // + 27*s^2
    st = R.mul(e, u2, u0, s, tu);    // s^3
    if (!st.ok()) return st;
    R.add(u2, u2, u2);               // 2*s^3
    R.sub(y1, y1, u2);               // - 2*s^3
    R.set_u64(c, 104);
    R.sub(y1, y1, c);                // - 104
    st = R.mul(e, y1, y1, rv, tu);
    if (!st.ok()) return st;
    st = R.mul(e, y1, y1, u3, tu);
    if (!st.ok()) return st;

    R.from_ring(d_std, d);
    R.from_ring(x1_std, x1);
    R.from_ring(y1_std, y1);
    return ok_status();
}

// Scalar HWCD a = +1 Edwards doubling: (X, Y, Z) -> (X3, Y3, Z3, optional T3).
status ed_dbl_scalar(const scalar_mod &R, const exec &e, core::limb *X, core::limb *Y, core::limb *Z, core::limb *T,
                     bool need_T, const plan::tuning &tu) noexcept {
    const size_t nm = R.nm;
    frame_scope sc(e.stack);
    auto *A = e.stack.take<core::limb>(nm);
    auto *B = e.stack.take<core::limb>(nm);
    auto *C = e.stack.take<core::limb>(nm);
    auto *E = e.stack.take<core::limb>(nm);
    auto *F = e.stack.take<core::limb>(nm);
    auto *G = e.stack.take<core::limb>(nm);
    auto *H = e.stack.take<core::limb>(nm);

    status st = R.sqr(e, A, X, tu); if (!st.ok()) return st;
    st = R.sqr(e, B, Y, tu); if (!st.ok()) return st;
    st = R.sqr(e, C, Z, tu); if (!st.ok()) return st;
    R.add(C, C, C);
    R.add(E, X, Y);
    st = R.sqr(e, E, E, tu); if (!st.ok()) return st;
    R.sub(E, E, A);
    R.sub(E, E, B);
    R.add(G, A, B);
    R.sub(F, G, C);
    R.sub(H, A, B);
    st = R.mul(e, X, E, F, tu); if (!st.ok()) return st;
    st = R.mul(e, Y, G, H, tu); if (!st.ok()) return st;
    st = R.mul(e, Z, F, G, tu); if (!st.ok()) return st;
    if (need_T) {
        st = R.mul(e, T, E, H, tu); if (!st.ok()) return st;
    }
    return ok_status();
}

// Scalar HWCD a = +1 Edwards signed mixed addition: (X1,Y1,Z1,T1) + (+/-)(x2,y2,s2,dt2).
status ed_madd_scalar(const scalar_mod &R, const exec &e, core::limb *X, core::limb *Y, core::limb *Z, core::limb *T,
                      const core::limb *x2, const core::limb *y2, const core::limb *s2, const core::limb *dt2,
                      bool neg, bool need_T, const plan::tuning &tu) noexcept {
    const size_t nm = R.nm;
    frame_scope sc(e.stack);
    auto *A = e.stack.take<core::limb>(nm);
    auto *B = e.stack.take<core::limb>(nm);
    auto *C = e.stack.take<core::limb>(nm);
    auto *E = e.stack.take<core::limb>(nm);
    auto *F = e.stack.take<core::limb>(nm);
    auto *G = e.stack.take<core::limb>(nm);
    auto *H = e.stack.take<core::limb>(nm);

    status st = R.mul(e, A, X, x2, tu); if (!st.ok()) return st;
    st = R.mul(e, B, Y, y2, tu); if (!st.ok()) return st;
    st = R.mul(e, C, T, dt2, tu); if (!st.ok()) return st;
    if (!neg) {
        R.add(E, X, Y);
        st = R.mul(e, E, E, s2, tu); if (!st.ok()) return st;
        R.sub(E, E, A);
        R.sub(E, E, B);
        R.sub(F, Z, C);
        R.add(G, Z, C);
        R.sub(H, B, A);
    } else {
        R.sub(E, X, Y);
        st = R.mul(e, E, E, s2, tu); if (!st.ok()) return st;
        R.sub(E, E, A);
        R.add(E, E, B);
        R.add(F, Z, C);
        R.sub(G, Z, C);
        R.add(H, B, A);
    }
    st = R.mul(e, X, E, F, tu); if (!st.ok()) return st;
    st = R.mul(e, Y, G, H, tu); if (!st.ok()) return st;
    st = R.mul(e, Z, F, G, tu); if (!st.ok()) return st;
    if (need_T) {
        st = R.mul(e, T, E, H, tu); if (!st.ok()) return st;
    }
    return ok_status();
}

}  // namespace

status ecm_gen_curves_t2x8(const exec &e, const core::limb *n, size_t nm, uint64_t seed_start, size_t count,
                           core::limb *d_arr, core::limb *x1_arr, core::limb *y1_arr, core::limb *factor_out,
                           size_t &factor_limbs, bool &found, const plan::tuning &tu) noexcept {
    found = false;
    factor_limbs = 0;
    if (count == 0) return ok_status();

    scalar_mod R{};
    R.init(n, nm);
    frame_scope sc(e.stack);
    auto *sx = e.stack.take<core::limb>(nm);
    auto *ty = e.stack.take<core::limb>(nm);
    auto *p0x = e.stack.take<core::limb>(nm);
    auto *p0y = e.stack.take<core::limb>(nm);
    R.set_u64(p0x, 12);
    R.set_u64(p0y, 40);

    uint64_t cur_k = (seed_start >= 1) ? seed_start : 1;
    bool is_inf = true;
    status st = aux_ec_mul_p0(R, e, sx, ty, is_inf, cur_k, factor_out, factor_limbs, found, tu);
    if (!st.ok() || found) return st;

    size_t produced = 0;
    uint32_t retries = 0;
    while (produced < count) {
        bool deg = is_inf;
        if (!deg) {
            st = eval_bblp_thm53(R, e, sx, ty, d_arr + produced * nm, x1_arr + produced * nm,
                                 y1_arr + produced * nm, deg, factor_out, factor_limbs, found, tu);
            if (!st.ok() || found) return st;
        }
        if (!deg) {
            ++produced;
        } else {
            ++retries;
            if (retries > 64) {
                // Only happens for tiny degenerate moduli where E_aux has small order; fill remaining with safe clone.
                if (produced == 0) return status{code::unsupported, subject::domain, 0, nm, 0};
                std::memcpy(d_arr + produced * nm, d_arr, nm * sizeof(core::limb));
                std::memcpy(x1_arr + produced * nm, x1_arr, nm * sizeof(core::limb));
                std::memcpy(y1_arr + produced * nm, y1_arr, nm * sizeof(core::limb));
                ++produced;
                continue;
            }
        }
        if (produced < count || deg) {
            ++cur_k;
            if (is_inf) {
                st = aux_ec_mul_p0(R, e, sx, ty, is_inf, cur_k, factor_out, factor_limbs, found, tu);
            } else {
                st = aux_ec_add(R, e, sx, ty, is_inf, sx, ty, false, p0x, p0y, false, factor_out, factor_limbs,
                                found, tu);
            }
            if (!st.ok() || found) return st;
        }
    }
    return ok_status();
}

status ecm_scalar_one(const exec &e, const core::limb *n, size_t nm, const core::limb *d_std,
                      const core::limb *x1_std, const core::limb *y1_std, const stage1_wnaf_schedule &sched,
                      const stage2_wheel_spec &ws, const uint32_t *babies, uint64_t, uint64_t,
                      const std::atomic<bool> *stop_flag, core::limb *factor_out, size_t &factor_limbs, bool &found,
                      uint8_t &stage, const plan::tuning &tu) noexcept {
    found = false;
    stage = 0;
    factor_limbs = 0;
    scalar_mod R{};
    R.init(n, nm);

    frame_scope sc(e.stack);
    auto *d = e.stack.take<core::limb>(nm);
    auto *X = e.stack.take<core::limb>(nm);
    auto *Y = e.stack.take<core::limb>(nm);
    auto *Z = e.stack.take<core::limb>(nm);
    auto *T = e.stack.take<core::limb>(nm);
    R.to_ring(d, d_std);
    R.to_ring(X, x1_std);
    R.to_ring(Y, y1_std);
    R.set_u64(Z, 1);

    const size_t nodd = size_t(1) << (sched.w - 2);
    auto *tbl_x = e.stack.take<core::limb>(nodd * nm);
    auto *tbl_y = e.stack.take<core::limb>(nodd * nm);
    auto *tbl_s = e.stack.take<core::limb>(nodd * nm);
    auto *tbl_dt = e.stack.take<core::limb>(nodd * nm);
    auto *proj_x = e.stack.take<core::limb>(nodd * nm);
    auto *proj_y = e.stack.take<core::limb>(nodd * nm);
    auto *proj_z = e.stack.take<core::limb>(nodd * nm);
    auto *z_std = e.stack.take<core::limb>(nodd * nm);
    auto *z_inv_std = e.stack.take<core::limb>(nodd * nm);

    auto *x2a = e.stack.take<core::limb>(nm);
    auto *y2a = e.stack.take<core::limb>(nm);
    auto *s2a = e.stack.take<core::limb>(nm);
    auto *dt2a = e.stack.take<core::limb>(nm);
    auto *cur_x = e.stack.take<core::limb>(nm);
    auto *cur_y = e.stack.take<core::limb>(nm);
    auto *cur_z = e.stack.take<core::limb>(nm);
    auto *cur_t = e.stack.take<core::limb>(nm);
    auto *zi = e.stack.take<core::limb>(nm);

    // Stage 1: pure 2-powers first (3M + 4S per doubling).
    for (uint32_t i = 0; i < sched.e2; ++i) {
        status st = ed_dbl_scalar(R, e, X, Y, Z, T, false, tu);
        if (!st.ok()) return st;
    }

    // Stage 1 odd prime-power w-NAF chunks.
    for (size_t ci = 0; ci < sched.nchunks; ++ci) {
        if (stop_flag && stop_flag->load(std::memory_order_relaxed)) return ok_status();
        const auto &ch = sched.chunks[ci];
        if (!ch.top_digit) continue;

        // Normalize current point P = (X : Y : Z) -> affine (x, y).
        bool inv_ok = false, all_n = false;
        status st = R.invert(e, zi, Z, inv_ok, found, all_n, factor_out, factor_limbs, tu);
        if (!st.ok()) return st;
        if (found) {
            stage = 1;
            return ok_status();
        }
        if (!inv_ok) return ok_status();   // Point hit infinity mod all of N.
        st = R.mul(e, tbl_x, X, zi, tu); if (!st.ok()) return st;
        st = R.mul(e, tbl_y, Y, zi, tu); if (!st.ok()) return st;
        R.add(tbl_s, tbl_x, tbl_y);
        st = R.mul(e, tbl_dt, tbl_x, tbl_y, tu); if (!st.ok()) return st;
        st = R.mul(e, tbl_dt, tbl_dt, d, tu); if (!st.ok()) return st;

        // Compute [2]P and normalize to affine (x2a, y2a, s2a, dt2a).
        if (nodd > 1) {
            std::memcpy(cur_x, tbl_x, nm * sizeof(core::limb));
            std::memcpy(cur_y, tbl_y, nm * sizeof(core::limb));
            R.set_u64(cur_z, 1);
            st = ed_dbl_scalar(R, e, cur_x, cur_y, cur_z, cur_t, false, tu); if (!st.ok()) return st;
            st = R.invert(e, zi, cur_z, inv_ok, found, all_n, factor_out, factor_limbs, tu);
            if (!st.ok()) return st;
            if (found) { stage = 1; return ok_status(); }
            if (!inv_ok) return ok_status();
            st = R.mul(e, x2a, cur_x, zi, tu); if (!st.ok()) return st;
            st = R.mul(e, y2a, cur_y, zi, tu); if (!st.ok()) return st;
            R.add(s2a, x2a, y2a);
            st = R.mul(e, dt2a, x2a, y2a, tu); if (!st.ok()) return st;
            st = R.mul(e, dt2a, dt2a, d, tu); if (!st.ok()) return st;

            // Compute projective [3]P, [5]P, ..., [2*nodd - 1]P via mixed addition with affine [2]P.
            std::memcpy(cur_x, tbl_x, nm * sizeof(core::limb));
            std::memcpy(cur_y, tbl_y, nm * sizeof(core::limb));
            R.set_u64(cur_z, 1);
            st = R.mul(e, cur_t, cur_x, cur_y, tu); if (!st.ok()) return st;
            for (size_t j = 1; j < nodd; ++j) {
                st = ed_madd_scalar(R, e, cur_x, cur_y, cur_z, cur_t, x2a, y2a, s2a, dt2a, false, (j + 1 < nodd), tu);
                if (!st.ok()) return st;
                std::memcpy(proj_x + j * nm, cur_x, nm * sizeof(core::limb));
                std::memcpy(proj_y + j * nm, cur_y, nm * sizeof(core::limb));
                std::memcpy(proj_z + j * nm, cur_z, nm * sizeof(core::limb));
                R.from_ring(z_std + (j - 1) * nm, cur_z);
            }
            bool all_inv = false;
            size_t bad = 0;
            st = plan::batch_inv_one(e, z_inv_std, z_std, nodd - 1, n, nm, all_inv, bad, factor_out, &factor_limbs, tu);
            if (!st.ok()) return st;
            if (!all_inv) {
                st = check_gcd_factor(e, factor_out, factor_limbs, n, nm, factor_out, factor_limbs, found, all_n, tu);
                if (!st.ok()) return st;
                if (found) stage = 1;
                return ok_status();
            }
            for (size_t j = 1; j < nodd; ++j) {
                R.to_ring(zi, z_inv_std + (j - 1) * nm);
                st = R.mul(e, tbl_x + j * nm, proj_x + j * nm, zi, tu); if (!st.ok()) return st;
                st = R.mul(e, tbl_y + j * nm, proj_y + j * nm, zi, tu); if (!st.ok()) return st;
                R.add(tbl_s + j * nm, tbl_x + j * nm, tbl_y + j * nm);
                st = R.mul(e, tbl_dt + j * nm, tbl_x + j * nm, tbl_y + j * nm, tu); if (!st.ok()) return st;
                st = R.mul(e, tbl_dt + j * nm, tbl_dt + j * nm, d, tu); if (!st.ok()) return st;
            }
        }

        // Execute chunk w-NAF!
        const size_t top_i = size_t(ch.top_digit >> 1);
        std::memcpy(X, tbl_x + top_i * nm, nm * sizeof(core::limb));
        std::memcpy(Y, tbl_y + top_i * nm, nm * sizeof(core::limb));
        R.set_u64(Z, 1);

        for (size_t si = 0; si < ch.nsteps; ++si) {
            const uint16_t sk = ch.steps[si].skip;
            for (uint16_t d_i = 0; d_i + 1 < sk; ++d_i) {
                st = ed_dbl_scalar(R, e, X, Y, Z, T, false, tu); if (!st.ok()) return st;
            }
            st = ed_dbl_scalar(R, e, X, Y, Z, T, true, tu); if (!st.ok()) return st;
            const int16_t dig = ch.steps[si].digit;
            const bool neg = dig < 0;
            const size_t idx = size_t((neg ? -dig : dig) >> 1);
            st = ed_madd_scalar(R, e, X, Y, Z, T, tbl_x + idx * nm, tbl_y + idx * nm, tbl_s + idx * nm,
                                tbl_dt + idx * nm, neg, false, tu);
            if (!st.ok()) return st;
        }
        for (uint32_t d_i = 0; d_i < ch.trailing_dbls; ++d_i) {
            st = ed_dbl_scalar(R, e, X, Y, Z, T, false, tu); if (!st.ok()) return st;
        }
    }

    // Check Stage 1 factor: identity on Edwards is (0 : 1 : 1), so check gcd(X, N) and gcd(Z, N)!
    auto *x_chk = e.stack.take<core::limb>(nm);
    R.from_ring(x_chk, X);
    bool all_n = false;
    status st = check_gcd_factor(e, x_chk, nm, n, nm, factor_out, factor_limbs, found, all_n, tu);
    if (!st.ok()) return st;
    if (found) {
        stage = 1;
        return ok_status();
    }
    R.from_ring(x_chk, Z);
    st = check_gcd_factor(e, x_chk, nm, n, nm, factor_out, factor_limbs, found, all_n, tu);
    if (!st.ok()) return st;
    if (found) {
        stage = 1;
        return ok_status();
    }

    // Stage 2 (if enabled): birational map Q = (X : Y : Z) -> Montgomery (U : W) = (Z + Y : Z - Y), a24 = (1 - d)^-1!
    if (ws.j_hi < ws.j_lo) return ok_status();
    auto *u_m = e.stack.take<core::limb>(nm);
    auto *w_m = e.stack.take<core::limb>(nm);
    auto *one_m_d = e.stack.take<core::limb>(nm);
    auto *a24 = e.stack.take<core::limb>(nm);
    R.add(u_m, Z, Y);
    R.sub(w_m, Z, Y);
    R.set_u64(one_m_d, 1);
    R.sub(one_m_d, one_m_d, d);
    bool inv_ok = false;
    st = R.invert(e, a24, one_m_d, inv_ok, found, all_n, factor_out, factor_limbs, tu);
    if (!st.ok()) return st;
    if (found) { stage = 1; return ok_status(); }
    if (!inv_ok) return ok_status();

    auto *u_std = e.stack.take<core::limb>(nm);
    auto *w_std = e.stack.take<core::limb>(nm);
    auto *a24_std = e.stack.take<core::limb>(nm);
    R.from_ring(u_std, u_m);
    R.from_ring(w_std, w_m);
    R.from_ring(a24_std, a24);

    st = ecm_stage2_poly_one(e, n, nm, u_std, w_std, a24_std, ws, babies, factor_out, factor_limbs, found, tu);
    if (!st.ok()) return st;
    if (found) stage = 2;
    return ok_status();
}

}  // namespace sbn4::factor::detail
