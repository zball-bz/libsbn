// SPDX-License-Identifier: LGPL-3.0-or-later
// The fp operations above the inline S range (plan/fp.hpp, docs/design/fp-large.md, docs/proofs/fp-large.md): the
// route (fp_route_method and its rule without a table), the entries a route may run (fp_entry_runs) and the plans'
// description (fp_describe). The operations: plan/fp_mul.cpp, plan/fp_inv.cpp, plan/fp_rsqrt.cpp, plan/fp_km.cpp
// (div, sqrt), plan/fp_root.cpp (km_root, short_root), plan/fp_cbrt.cpp; what they share: plan/fp_parts.hpp.
#include "plan/fp_parts.hpp"

namespace sbn4::plan {

namespace {

// The rule without a table (fp_route_method): the S kernel up to these k (2026-10-26, k = 512: fmul 5.2 us against
// sbn4::mul 4.3 us, the crossover near 400; fsqr 3.0 against sbn4::sqr 3.1 us), the full product above.
constexpr int64_t rule_s_mul = 400, rule_s_sqr = 512;
// inv (2026-10-26, k = 512: the S kernel 4.8 us against about 4 us for a Newton level from 258 limbs on its seed).
constexpr int64_t rule_s_inv = 400;
// rsqrt (2026-10-26, k = 512: the S kernel 6.8 us, about what a ladder level from 258 limbs on its seed takes).
constexpr int64_t rule_s_rsqrt = 512;
// div, sqrt (2026-10-26): the S kernels to their end (Karp-Markstein on the ladders above).
constexpr int64_t rule_s_div = 512, rule_s_sqrt = 512;

}  // namespace

bool fp_entry_runs(fp_route_op op, const fp_entry &e, uint32_t last) noexcept {
    if (e.param[0] || e.param[1] || e.param[2]) return false;
    switch (op) {
    case fp_route_op::mul:
    case fp_route_op::sqr:
        switch (fp_method(e.method)) {
        case fp_method::s_kernel: return last <= uint32_t(core::fp::mul_max_limbs);
        case fp_method::full: return true;
        case fp_method::middle: return op == fp_route_op::mul;
        default: return false;
        }
    case fp_route_op::inv:
        switch (fp_method(e.method)) {
        case fp_method::s_kernel: return last <= uint32_t(core::fp::div_max_limbs);
        case fp_method::newton:
        case fp_method::newton_spec: return true;
        default: return false;
        }
    case fp_route_op::rsqrt:
        switch (fp_method(e.method)) {
        case fp_method::s_kernel: return last <= uint32_t(core::fp::root_max_limbs);
        case fp_method::newton:
        case fp_method::halley: return true;
        default: return false;
        }
    case fp_route_op::div:
    case fp_route_op::sqrt:
        switch (fp_method(e.method)) {
        case fp_method::s_kernel: return last <= uint32_t(op == fp_route_op::div ? core::fp::div_max_limbs : core::fp::root_max_limbs);
        case fp_method::km:
        case fp_method::km_spec: return true;
        case fp_method::km_root: return op == fp_route_op::sqrt && last <= uint32_t(fp_sqrt_root_max);
        default: return false;
        }
    }
    return false;
}

fp_method fp_route_method(fp_route_op op, int64_t k, const tuning &tu) noexcept {
    const fp_route &r = tu.fp[unsigned(op)];
    if (r.key.count) return k < int64_t(r.first_k) ? fp_method::s_kernel : fp_method(query(r.key, uint64_t(k)).method);
    switch (op) {
    case fp_route_op::mul: return k <= rule_s_mul ? fp_method::s_kernel : fp_method::full;
    case fp_route_op::sqr: return k <= rule_s_sqr ? fp_method::s_kernel : fp_method::full;
    case fp_route_op::inv: return k <= rule_s_inv ? fp_method::s_kernel : fp_method::newton;
    case fp_route_op::rsqrt: return k <= rule_s_rsqrt ? fp_method::s_kernel : fp_method::newton;
    case fp_route_op::div: return k <= rule_s_div ? fp_method::s_kernel : fp_method::km;
    case fp_route_op::sqrt: return k <= rule_s_sqrt ? fp_method::s_kernel : fp_method::km;
    }
}

fp_info fp_describe(const fp_plan &p, const tuning &tu) noexcept {
    fp_info d{};
    d.method = fp_method(p.method);
    const uint64_t own = own_bytes(fp::mulshape{p.k, p.ka, p.kb, p.full != 0}, d.method);
    const mul_limits rest{p.frame_bytes > own ? p.frame_bytes - own : 1, p.threads};
    if (d.method == fp_method::full) {
        mul_plan mp;
        const uint64_t hi = uint64_t(p.ka > p.kb ? p.ka : p.kb), lo = uint64_t(p.ka > p.kb ? p.kb : p.ka);
        if (mul_query(hi, lo, p.op == uint8_t(fp_route_op::sqr), rest, mp, tu).ok()) d.product = mul_describe(mp);
    } else if (d.method == fp_method::middle) {
        mulmid_plan mp;
        if (mulmid_query(uint64_t(2 * p.k), uint64_t(p.k), rest, mp, tu).ok()) {
            const mulmid_info mi = mulmid_describe(mp);
            d.product = mi.product;
            d.c_min = mi.c_min, d.c_max = mi.c_max;
        }
    } else if (d.method == fp_method::km || d.method == fp_method::km_root || d.method == fp_method::km_spec) {
        // the residual's product; km_spec: whether y's spectrum runs (its hold left out of the residual's limits)
        if (p.op == uint8_t(fp_route_op::div)) {
            spectrum_plan sp;
            const bool spec = div_spec(fp_method(d.method), p.k, p.kb, p.threads, sp, tu);
            const div_bufs sz = div_sizes(p.k, p.kb, spec);
            d.spectra = spec ? sp.kind : 0;
            const uint64_t own2 = div_own_bytes(sz) + (spec ? spec_hold_bytes(sp) : 0);
            const mul_limits rest2{p.frame_bytes > own2 ? p.frame_bytes - own2 : 1, p.threads};
            if (p.kb <= sz.h) {
                mul_plan mp;
                if (mul_query(uint64_t(sz.h), uint64_t(p.kb), false, rest2, mp, tu).ok()) d.product = mul_describe(mp);
            } else {
                mulmid_plan mp;
                if (mulmid_query(uint64_t(p.k + 3), uint64_t(sz.h), rest2, mp, tu).ok()) {
                    const mulmid_info mi = mulmid_describe(mp);
                    d.product = mi.product;
                    d.c_min = mi.c_min, d.c_max = mi.c_max;
                }
            }
        } else if (d.method == fp_method::km_root) {
            const uint64_t own2 = sqrt_ext_own_bytes(sqrt_ext_sizes(p.k));
            const mul_limits rest2{p.frame_bytes > own2 ? p.frame_bytes - own2 : 1, p.threads};
            mulmid_plan mp;
            if (mulmid_query(uint64_t(p.k + 5), uint64_t(fp_sqrt_root_seed), rest2, mp, tu).ok()) {
                const mulmid_info mi = mulmid_describe(mp);
                d.product = mi.product;
                d.c_min = mi.c_min, d.c_max = mi.c_max;
            }
        } else {
            spectrum_plan sp;
            const bool spec = sqrt_spec(fp_method(d.method), p.k, p.threads, sp, tu);
            const sqrt_bufs sz = sqrt_sizes(p.k, spec);
            d.spectra = spec ? sp.kind : 0;
            const uint64_t own2 = sqrt_own_bytes(sz) + (spec ? spec_hold_bytes(sp) : 0);
            const mul_limits rest2{p.frame_bytes > own2 ? p.frame_bytes - own2 : 1, p.threads};
            mul_plan mp;
            if (mul_query(uint64_t(sz.h), uint64_t(sz.h), true, rest2, mp, tu).ok()) d.product = mul_describe(mp);
        }
    } else if ((d.method == fp_method::newton || d.method == fp_method::halley) && p.op == uint8_t(fp_route_op::rsqrt)) {
        // the top level's residual
        int64_t ns[inv_levels_max + 1];
        fp_method ty[inv_levels_max + 1];
        const int L = rsqrt_ladder(p.k, d.method, tu, ns, ty);
        const uint64_t own2 = rsqrt_own_bytes(rsqrt_sizes(ns, ty, L, p.kb));
        const mul_limits rest2{p.frame_bytes > own2 ? p.frame_bytes - own2 : 1, p.threads};
        const int64_t n = ns[L - 1];
        const bool hl = d.method == fp_method::halley;
        if (p.kb <= n) {
            mul_plan mp;
            if (mul_query(uint64_t(2 * n), uint64_t(p.kb), false, rest2, mp, tu).ok()) d.product = mul_describe(mp);
        } else {
            mulmid_plan mp;
            if (mulmid_query(uint64_t(hl ? p.k + 3 + n + 2 : n + p.k + 4), uint64_t(hl ? 2 * n : p.k + 3), rest2, mp, tu).ok()) {
                const mulmid_info mi = mulmid_describe(mp);
                d.product = mi.product;
                d.c_min = mi.c_min, d.c_max = mi.c_max;
            }
        }
    } else if (d.method == fp_method::newton || d.method == fp_method::newton_spec) {   // inv: the top level's residual
        int64_t ns[inv_levels_max + 1];
        fp_method ty[inv_levels_max + 1];
        const int L = inv_ladder(p.k, d.method, tu, ns, ty);
        const uint64_t own2 = inv_own_bytes(inv_sizes(ns, L, p.kb));
        const mul_limits rest2{p.frame_bytes > own2 ? p.frame_bytes - own2 : 1, p.threads};
        const int64_t n = ns[L - 1];
        spectrum_plan sp;
        if (d.method == fp_method::newton_spec && inv_spec(n, p.k, p.kb, p.threads, sp, tu)) {
            d.product = spectrum_describe(sp);
            d.c_min = 0, d.c_max = 1;
            d.spectra = sp.kind;
        } else if (p.kb <= n) {
            mul_plan mp;
            if (mul_query(uint64_t(n), uint64_t(p.kb), false, rest2, mp, tu).ok()) d.product = mul_describe(mp);
        } else {
            mulmid_plan mp;
            if (mulmid_query(uint64_t(p.k + 3), uint64_t(n), rest2, mp, tu).ok()) {
                const mulmid_info mi = mulmid_describe(mp);
                d.product = mi.product;
                d.c_min = mi.c_min, d.c_max = mi.c_max;
            }
        }
    } else if (d.method == fp_method::short_div) {   // no product: the linear division
        d.product.algorithm = mul_algorithm::basecase;
        d.product.width = 1;
    } else if (d.method == fp_method::short_root) {   // the rsqrt's plan at k + 2
        const uint64_t own2 = sqrt_short_own_bytes(p.k, p.kb);
        fp_plan rp;
        if (fp_rsqrt_query(p.k + 2, p.kb, mul_limits{p.frame_bytes > own2 ? p.frame_bytes - own2 : 1, p.threads}, rp, tu).ok())
            d.product = fp_describe(rp, tu).product;
    } else {
        d.product.algorithm = mul_algorithm::u52;
        d.product.width = 1;
    }
    return d;
}

}  // namespace sbn4::plan
