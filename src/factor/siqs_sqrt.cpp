// SPDX-License-Identifier: LGPL-3.0-or-later
// SIQS square root extraction from GF(2) dependencies using fixed-width Montgomery arithmetic (core::mont)
// and plan::gcd factor extraction. Zero heap allocation, zero TLS (contract 01).
#include "factor/siqs_internal.hpp"
#include "common/algo.hpp"
#include "common/check.hpp"
#include "core/mont/mont.hpp"
#include "factor/factor_common.hpp"
#include "plan/div.hpp"
#include <cstring>

namespace sbn4::factor::siqs_detail {

namespace {

// Reduce unsigned `a[0..na)` modulo `m[0..nm)` into `out[0..nm)` (zero-padded to nm).
status reduce_mod_n(const exec &e, core::limb *out, const core::limb *a, size_t na, const core::limb *m, size_t nm,
                    const plan::tuning &tu) noexcept {
    while (na > 0 && a[na - 1] == 0) --na;
    std::memset(out, 0, nm * sizeof(core::limb));
    if (na == 0) return ok_status();
    if (ucmp(a, na, m, nm) < 0) {
        std::memcpy(out, a, na * sizeof(core::limb));
        return ok_status();
    }
    frame_scope sc(e.stack);
    const size_t qcap = na >= nm ? (na - nm + 1u) : 1u;
    core::limb *q = e.stack.take<core::limb>(qcap);
    core::limb *r = e.stack.take<core::limb>(nm);
    status st = plan::fdiv_residue(e, q, r, a, na, m, nm, plan::residue_want::remainder, tu);
    if (!st.ok()) return st;
    std::memcpy(out, r, nm * sizeof(core::limb));
    return ok_status();
}

// Multiply `acc_m` (in Montgomery form mod N) by `val^exp` (plain u64 `val` < 2^64, `exp` >= 1).
void mul_mont_u64_pow(const core::mont::ctx &C, core::limb *acc_m, uint64_t val, uint64_t exp) noexcept {
    if (exp == 0) return;
    core::limb base_p[core::mont::max_limbs];
    core::limb base_m[core::mont::max_limbs];
    core::limb pw_m[core::mont::max_limbs];
    std::memset(base_p, 0, C.n * sizeof(core::limb));
    base_p[0] = val;
    if (C.n == 1 && base_p[0] >= C.m[0]) base_p[0] %= C.m[0];
    core::mont::to(C, base_m, base_p);

    if (exp == 1) {
        core::mont::mul(C, acc_m, acc_m, base_m);
        return;
    }
    if (exp <= 4) {
        for (uint64_t i = 0; i < exp; ++i) core::mont::mul(C, acc_m, acc_m, base_m);
        return;
    }
    core::limb e_limb = exp;
    core::mont::pow(C, pw_m, base_m, &e_limb, 1u);
    core::mont::mul(C, acc_m, acc_m, pw_m);
}

}  // namespace

status extract_factor_from_deps(const siqs_shared &sh, const uint64_t *orig_rel_parity, uint32_t num_deps,
                                const exec &e, core::limb *factor_out, factor_result &out, uint32_t &deps_tried,
                                const plan::tuning &tu) noexcept {
    out.found = false;
    out.factor_limbs = 0;
    deps_tried = 0;
    if (num_deps == 0 || sh.nm == 0 || sh.nm > core::mont::max_limbs) return ok_status();
    if (num_deps > 64u) num_deps = 64u;

    const size_t nm = sh.nm;
    const size_t R = sh.pool.size();
    const uint32_t fb_n = sh.fb.size;

    core::mont::ctx C{};
    core::mont::init(C, sh.n, nm, true);

    frame_scope sc(e.stack);
    uint32_t *fb_exp = e.stack.take<uint32_t>(fb_n);
    // Conservative LP scratch: count max LP entries across all relations in pool
    size_t max_lps = 0;
    for (size_t r = 0; r < R; ++r) max_lps += sh.pool.rels[r].num_lp;
    uint64_t *lp_list = e.stack.take<uint64_t>(max_lps ? max_lps : 1u);

    core::limb acc_X[core::mont::max_limbs];
    core::limb acc_Y[core::mont::max_limbs];
    core::limb u_mod[core::mont::max_limbs];
    core::limb u_m[core::mont::max_limbs];
    core::limb X_plain[core::mont::max_limbs];
    core::limb Y_plain[core::mont::max_limbs];
    core::limb X2[core::mont::max_limbs];
    core::limb Y2[core::mont::max_limbs];
    core::limb diff[core::mont::max_limbs];

    for (uint32_t d = 0; d < num_deps; ++d) {
        const uint64_t dbit = 1ull << d;

        std::memset(fb_exp, 0, size_t(fb_n) * sizeof(uint32_t));
        std::memcpy(acc_X, C.one, nm * sizeof(core::limb));
        std::memcpy(acc_Y, C.one, nm * sizeof(core::limb));
        size_t lp_cnt = 0;
        size_t rels_in_dep = 0;
        uint32_t neg_cnt = 0;

        for (size_t r = 0; r < R; ++r) {
            if ((orig_rel_parity[r] & dbit) == 0) continue;
            ++rels_in_dep;
            const relation_rec &rel = sh.pool.rels[r];
            const a_poly_rec &ap = sh.a_polys[rel.a_poly_id];
            neg_cnt += rel.neg;

            // Reconstruct u = (is_q2 ? 2*a*x + b : a*x + b)
            sint b_val, u_val;
            reconstruct_b(ap, rel.b_idx, b_val);
            smul_i64(u_val, ap.a, ap.is_q2 ? (int64_t(rel.x) * 2) : int64_t(rel.x));
            sadd(u_val, u_val, b_val);

            // Accumulate X *= |u| mod N (sign doesn't affect u^2 mod N)
            status st = reduce_mod_n(e, u_mod, u_val.d, u_val.n, sh.n, nm, tu);
            if (!st.ok()) return st;
            core::mont::to(C, u_m, u_mod);
            core::mont::mul(C, acc_X, acc_X, u_m);

            // Accumulate FB exponents from Q(x)
            const uint32_t *fsrc = sh.pool.fb_ids + rel.fb_offset;
            for (uint16_t k = 0; k < rel.fb_count; ++k) ++fb_exp[fsrc[k]];
            // Accumulate FB exponents from A = prod q_v
            for (uint8_t v = 0; v < ap.s; ++v) ++fb_exp[ap.fb_idx[v]];
            // For Q2(x): (2ax + b)^2 = 4 * a * Q2(x) => extra factor 2^2
            if (rel.flags & 1u) fb_exp[0] += 2u;

            // Collect Large Primes
            for (uint8_t k = 0; k < rel.num_lp; ++k) lp_list[lp_cnt++] = rel.lp[k];
        }

        if (rels_in_dep == 0) continue;
        ++deps_tried;

        // Verify exact parity invariants (every exponent and sign count must be even!)
        bool parity_ok = ((neg_cnt & 1u) == 0u) && ((lp_cnt & 1u) == 0u);
        for (uint32_t i = 0; i < fb_n && parity_ok; ++i) {
            if (fb_exp[i] & 1u) parity_ok = false;
        }
        if (!parity_ok) continue;

        if (lp_cnt > 0) {
            algo::sort(lp_list, lp_list + lp_cnt);
            for (size_t i = 0; i < lp_cnt; i += 2u) {
                if (lp_list[i] != lp_list[i + 1u]) {
                    parity_ok = false;
                    break;
                }
            }
            if (!parity_ok) continue;
        }

        // Compute Y = prod p^(fb_exp[i]/2) * prod lp_pair mod N in Montgomery form
        for (uint32_t i = 0; i < fb_n; ++i) {
            if (fb_exp[i] > 0u) mul_mont_u64_pow(C, acc_Y, sh.fb.prime[i], fb_exp[i] >> 1);
        }
        for (size_t i = 0; i < lp_cnt; i += 2u) {
            mul_mont_u64_pow(C, acc_Y, lp_list[i], 1u);
        }

        // Verify X^2 == Y^2 (mod N)
        core::mont::sqr(C, X2, acc_X);
        core::mont::sqr(C, Y2, acc_Y);
        SBN4_INVARIANT(std::memcmp(X2, Y2, nm * sizeof(core::limb)) == 0, "siqs_sqrt: X^2 != Y^2 mod N");

        core::mont::from(C, X_plain, acc_X);
        core::mont::from(C, Y_plain, acc_Y);

        // Compute diff = |X - Y| mod N and test gcd(X - Y, N)
        core::mont::sub(C, diff, X_plain, Y_plain);
        size_t dn = nm;
        while (dn > 0 && diff[dn - 1] == 0) --dn;
        if (dn == 0) continue;

        bool all_n = false;
        status st = detail::check_gcd_factor(e, diff, dn, sh.n, nm, factor_out, out.factor_limbs, out.found, all_n, tu);
        if (!st.ok()) return st;
        if (out.found) {
            out.stage = 2;
            return ok_status();
        }
    }

    return ok_status();
}

}  // namespace sbn4::factor::siqs_detail
