// SPDX-License-Identifier: LGPL-3.0-or-later
// The C++ side of the fp mul / sqr kernels (src/core/fp/x86_64/gen/mul.S, tools/generate_fp_mul.py): sbn4_fp_full, the full
// product of two windows of at most 512 limbs, by the integer layer's S-tier choice (plan/mul.hpp route_mul_s: the
// basecase to 8 limbs, squares to 12, or a side of at most 2 limbs; u52 beyond, its scratch on the machine stack;
// windows above route_mul_u52_max stay u52 here: the fp kernels are S tier). The u52 high product is called from the
// assembly directly (sbn4_mulhigh_u52). Ported from libsbn v3-u52 src/fp/x86_64/mul_glue.cpp without its M entries.
#include "core/u52/u52.hpp"
#include "core/word.hpp"
#include "core/fp/kernel.hpp"
#include "gen/znver5/route_mul.hpp"

extern "C" void sbn4_fp_full(sbn4::fp::limb *z, const sbn4::fp::limb *a, int64_t an, const sbn4::fp::limb *b, int64_t bn) noexcept {
    const bool square = a == b && an == bn;
    const int64_t lo = an < bn ? an : bn, hi = an < bn ? bn : an;
    const int64_t basecase_max = int64_t(square ? sbn4::gen::route_sqr_basecase_max : sbn4::gen::route_mul_basecase_max);
    if (hi <= basecase_max || lo <= 2) {
        if (square) return sbn4::core::sqr_basecase(z, a, size_t(an));
        return sbn4::core::mul_basecase(z, a, size_t(an), b, size_t(bn));
    }
    sbn4::core::mul_u52(z, a, size_t(an), b, size_t(bn));
}
