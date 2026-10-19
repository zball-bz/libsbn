// SPDX-License-Identifier: LGPL-3.0-or-later
#include "plan/mul.hpp"
#include "core/pq16.hpp"
#include "core/u52.hpp"
#include "gen/route_mul.hpp"
#include "plan/ntt48.hpp"
#include "plan/pq16_rule.hpp"
#include <cstring>

namespace sbn4::plan {

mul_tier route_mul(size_t an, size_t bn, bool square) noexcept {
    if (an < bn) { const size_t t = an; an = bn; bn = t; }
    // Balanced thresholds apply by the longer side; a short side up to 32 limbs stays on the
    // linear schoolbook rows whatever the long side (unbalanced shapes are not yet measured).
    mul_tier t;
    if (route_mul_s(an, bn, square, t)) return t;
    if (bn <= 32 && an > core::u52_max_limbs) return mul_tier::basecase;
    if (an + bn <= gen::route_pq16_total_max && an + bn >= 256) return mul_tier::pq16;
    if (an <= core::u52_max_limbs) return mul_tier::u52;   // PQ16 opens at an+bn = 256
    return mul_tier::ntt48;
}

namespace {

status run_ntt48(frame &stack, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn, bool square) {
    frame_scope scope(stack);
    ntt48_limits limits;
    // The frame's room less the worst alignment padding of the two takes (2 MiB + 64). Never 0,
    // which would mean "no limit": a frame without that much room gets a 1-byte limit.
    const size_t room = stack.room(64), slack = (size_t(2) << 20) + 64;
    limits.memory_bytes = room > slack ? room - slack : 1;
    ntt48_plan p;
    const status s = ntt48_query(an, bn, square, limits, p);
    if (!s.ok()) return s;
    frame tables(stack.take(p.table_bytes, 64), p.table_bytes);
    const void *h = ntt48_prepare(p, tables);
    void *work = stack.take(p.work_bytes, p.work_alignment < 64 ? 64 : p.work_alignment);
    core::limb *out = r;
    if (uintptr_t(r) & 63) out = stack.take<core::limb>(an + bn);   // the L tier writes 64-byte aligned
    ntt48_execute(p, h, out, a, square ? nullptr : b, work);
    if (out != r) std::memcpy(r, out, (an + bn) * sizeof(core::limb));
    return ok_status();
}

}  // namespace

static_assert(gen::route_mul_basecase_max >= 8 && gen::route_sqr_basecase_max >= 8,
              "plan::mul's inline path sends shapes up to 8 x 8 to the basecase");
static_assert(gen::route_sqr_basecase_max <= 12, "the fixed square kernels end at 12 limbs (core::sqr_basecase)");

void mul_s(core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn) noexcept {
    const bool square = a == b && an == bn;
    if (an < bn) {
        std::swap(a, b);
        std::swap(an, bn);
    }
    mul_tier t = mul_tier::u52;
    route_mul_s(an, bn, square, t);   // always true here (both sides within the u52 threshold)
    if (t == mul_tier::u52) return core::mul_u52(r, a, an, b, bn);
    if (square) return core::sqr_basecase(r, a, an);
    return core::mul_basecase(r, a, an, b, bn);
}

status mul_routed(frame &stack, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn) noexcept {
    const bool square = a == b && an == bn;
    switch (route_mul(an, bn, square)) {
    case mul_tier::basecase:
        if (square) core::sqr_basecase(r, a, an);
        else core::mul_basecase(r, a, an, b, bn);
        return ok_status();
    case mul_tier::u52:
        core::mul_u52(r, a, an, b, bn);
        return ok_status();
    case mul_tier::pq16: {
        const core::pq16_shape s = pq16_rule_shape(an, bn);
        if (!core::pq16_supported(s, an, bn)) return run_ntt48(stack, r, a, an, b, bn, square);
        frame_scope scope(stack);
        const size_t tb = core::pq16_table_bytes(s);
        frame tables(stack.take(tb, 128), tb);
        const auto *t = core::pq16_prepare(tables, s);
        const size_t sb = core::pq16_scratch_bytes(s, an, bn);
        core::mul_pq16(r, a, an, b, bn, *t, stack.take(sb, 64), sb);
        return ok_status();
    }
    case mul_tier::ntt48:
        return run_ntt48(stack, r, a, an, b, bn, square);
    }
    return ok_status();
}

}  // namespace sbn4::plan
