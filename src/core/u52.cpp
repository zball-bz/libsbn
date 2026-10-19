// SPDX-License-Identifier: LGPL-3.0-or-later
// The u52 product entry. The conversion wrapper (multiply_buffers) is ported from libsbn v3 src/instances/x86v4ifma/u52.cpp, without
// forced roots and without the long-side streaming mode (outside the S-tier range). The
// algorithm choice is mul_u52_dispatch / sqr_u52_dispatch in core/u52/mul.hpp.
#include "core/u52.hpp"
#include "common/frame.hpp"
#include <cstring>
#include <immintrin.h>

namespace sbn4::core::u52 {
using scratch = ::sbn4::frame;
}
#define SBN4_U52_CAT0(a, b) a##b
#define SBN4_U52_CAT(a, b) SBN4_U52_CAT0(a, b)
#define SCRATCH(s) ::sbn4::frame_scope SBN4_U52_CAT(mark_, __LINE__)(*(s))
#define SALLOC(s, T, n) (s)->template take<T>(n)
#include "core/u52/lane.hpp"
#include "core/u52/mparam.hpp"
#include "core/u52/canon.hpp"
#include "core/u52/interp.hpp"
#include "core/u52/mul.hpp"
#include "core/u52/cvt.hpp"
#undef SCRATCH
#undef SALLOC

namespace sbn4::core {

namespace {

using namespace u52;

void multiply_buffers(uint64_t *out, const uint64_t *a, size_t an, const uint64_t *b, size_t bn, sb_vec *ax,
                      sb_vec *bx, sb_vec *px, size_t va, size_t vb, frame &space) noexcept {
    // The same operand twice is a square: one conversion, the square kernels.
    const bool square = a == b && an == bn;
    const size_t na = u52_from_u64(ax, a, an), nb = square ? na : u52_from_u64(bx, b, bn);
    if (square) bx = ax;
    ax[va - 1] = bx[vb - 1] = sb_zero();
    if (!na || !nb) {
        std::memset(out, 0, (an + bn) * 8);
        return;
    }
    size_t x = na, y = nb;
    if (x < y) {
        std::swap(ax, bx);
        std::swap(x, y);
    }
    const int cls = square ? sqr_u52_dispatch(px, ax, x, &space) : mul_u52_dispatch(px, ax, bx, x, y, &space);
    const size_t need = 8 * ((8 * (an + bn) + 51) / 52);
    auto *digits = reinterpret_cast<uint64_t *>(px);
    for (size_t j = na + nb; j < need; ++j) digits[j] = 0;
    if (cls) u64_from_u52_canonneg(out, px, an + bn);
    else u64_from_u52_canon(out, px, an + bn);
}

}  // namespace

void mul_u52(limb *r, const limb *a, size_t an, const limb *b, size_t bn) noexcept {
    SBN4_REQUIRE(an >= 1 && bn >= 1 && an <= u52_max_limbs && bn <= u52_max_limbs, "mul_u52 range");
    const size_t bytes = u52_scratch_bytes(an, bn);
    frame space(__builtin_alloca_with_align(bytes, 512), bytes);   // 64-byte aligned, on the stack
    const size_t va = u52_vec_count((an * 16 + 12) / 13) + 1, vb = u52_vec_count((bn * 16 + 12) / 13) + 1;
    auto *ax = space.take<sb_vec>(va), *bx = space.take<sb_vec>(vb), *px = space.take<sb_vec>(va + vb);
    multiply_buffers(r, a, an, b, bn, ax, bx, px, va, vb, space);
}

}  // namespace sbn4::core
