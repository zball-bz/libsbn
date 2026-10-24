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
#include "core/u52/mulmid.hpp"
#include "core/u52/mulmid_kara.hpp"
#undef SCRATCH
#undef SALLOC
static_assert(MULMID_KARA_THRESHOLD == sbn4::core::mulmid_u52_kara_threshold, "the middle product's scratch formula");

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

void mullo_u52(limb *r, const limb *a, const limb *b, size_t n) noexcept {
    SBN4_REQUIRE(n >= 1 && n <= u52_max_limbs, "mullo_u52 range");
    const size_t bytes = u52_scratch_bytes(n, n);
    frame space(__builtin_alloca_with_align(bytes, 512), bytes);
    const size_t v = u52_vec_count((n * 16 + 12) / 13) + 1;
    auto *ax = space.take<sb_vec>(v), *bx = space.take<sb_vec>(v), *px = space.take<sb_vec>(2 * v);
    const bool square = a == b;
    const size_t na = u52_from_u64(ax, a, n), nb = square ? na : u52_from_u64(bx, b, n);
    if (square) bx = ax;
    ax[v - 1] = bx[v - 1] = sb_zero();
    if (!na || !nb) {
        std::memset(r, 0, n * 8);
        return;
    }
    size_t x = na, y = nb;
    if (x < y) {
        std::swap(ax, bx);
        std::swap(x, y);
    }
    const size_t want = (8 * n + 51) / 52;   // the vectors the n-limb encode reads
    size_t written;
    int cls = 0;
    if (y > 8 && !fixed::rows_shape(x, y) && x + y > 8 * want) {
        if (y >= 56) mul_u52_blocks<true>(px, ax, bx, x, y, want);
        else mul_u52_blocks<false>(px, ax, bx, x, y, want);
        written = 8 * want;
    } else {
        cls = mul_u52_dispatch(px, ax, bx, x, y, &space);
        written = x + y;
    }
    auto *digits = reinterpret_cast<uint64_t *>(px);
    for (size_t j = written; j < 8 * want; ++j) digits[j] = 0;
    if (cls) u64_from_u52_canonneg(r, px, n);
    else u64_from_u52_canon(r, px, n);
}

void mul_u52(limb *r, const limb *a, size_t an, const limb *b, size_t bn) noexcept {
    SBN4_REQUIRE(an >= 1 && bn >= 1 && an <= u52_max_limbs && bn <= u52_max_limbs, "mul_u52 range");
    const size_t bytes = u52_scratch_bytes(an, bn);
    frame space(__builtin_alloca_with_align(bytes, 512), bytes);   // 64-byte aligned, on the stack
    const size_t va = u52_vec_count((an * 16 + 12) / 13) + 1, vb = u52_vec_count((bn * 16 + 12) / 13) + 1;
    auto *ax = space.take<sb_vec>(va), *bx = space.take<sb_vec>(vb), *px = space.take<sb_vec>(va + vb);
    multiply_buffers(r, a, an, b, bn, ax, bx, px, va, vb, space);
}

// v3 src/instances/x86v4ifma/u52.cpp middle_impl<4> with its operands named for v4 (a the long side), then the window.
void mulmid_u52(limb *r, const limb *a, size_t an, const limb *b, size_t bn) noexcept {
    SBN4_REQUIRE(mulmid_u52_supported(an, bn), "mulmid_u52 range");
    constexpr size_t G = mulmid_u52_guards;
    const size_t bytes = mulmid_u52_scratch_bytes(an, bn);
    frame f(__builtin_alloca_with_align(bytes, 512), bytes);   // 64-byte aligned, on the stack
    const size_t na = u52_digits(bn), nb = u52_digits(an), rn = nb - na + 1;
    auto *A = f.take<uint64_t>(na + 24), *B = f.take<uint64_t>(nb + 64), *R = f.take<uint64_t>(rn + G + 24);
    // Fixed planned counts, leading zero digits included; front pads make the masked bases valid. B's front pad is
    // 16 digits: the row stream reads from 8 below the guard-shifted long side.
    std::memset(A, 0, 64);
    std::memset(B, 0, 128);
    A += 8;
    B += 16;
    const size_t ca = (u52_from_u64(reinterpret_cast<sb_pvec>(A), b, bn) + 7) & ~size_t(7);
    const size_t cb = (u52_from_u64(reinterpret_cast<sb_pvec>(B), a, an) + 7) & ~size_t(7);
    std::memset(A + ca, 0, (na + 16 - ca) * 8);
    std::memset(B + cb, 0, (nb + 48 - cb) * 8);
    // The guard diagonals na-1-G .. are the band of the long side shifted up by G digits through its zero front pad.
    std::memset(R + G + rn + 1, 0, 23 * 8);
    if (na > 1024 && rn + G <= 64) {
        // Restrict rows, not the band: a block A[j .. j+m) pairs with B'[na-j-m .. nb+G-j) (B' = B - G); 512 rows
        // bound each raw signed coefficient below 2^63; canonical accumulation between blocks.
        const size_t count = rn + G;
        auto *part = f.take<uint64_t>(count + 16);
        std::memset(R, 0, (count + 2) * 8);
        for (size_t at = 0; at < na;) {
            const size_t m = std::min(size_t(512), na - at);
            std::memset(part, 0, (count + 16) * 8);
            mulmid_basecase(part, A + at, B - G + na - at - m, int64_t(m), int64_t(m + count - 1));
            __int128 carry = 0;
            for (size_t j = 0; j < count + 2; ++j) {
                carry += __int128(int64_t(part[j])) + R[j];
                R[j] = uint64_t(carry) & ((uint64_t(1) << 52) - 1);
                carry >>= 52;
            }
            SBN4_INVARIANT(!carry, "a thin middle strip carries nothing out");
            at += m;
        }
    } else {
        mulmid_dc(R, A, B - G, int64_t(na), int64_t(nb + G), &f);
    }
    // The band V (its digit 0 at bit 52 (na-1-G) of the product) as words, then the window: bits [64 (bn-1), 64 an)
    // of the product are bits [s, s + 64 len) of V, s = 64 (bn-1) - 52 (na-1-G) >= 145 (52 na < 64 bn + 52).
    const size_t W = (52 * (rn + G + 2) + 63) / 64, len = an - bn + 1;
    auto *V = f.take<uint64_t>(W);
    u64_from_u52_canonneg(V, reinterpret_cast<sb_cpvec>(R), W);
    const size_t s = 64 * (bn - 1) - 52 * (na - 1 - G), w0 = s / 64;
    const unsigned sh = unsigned(s % 64);
    if (!sh) std::memcpy(r, V + w0, len * 8);
    else
        for (size_t j = 0; j < len; ++j) r[j] = (V[w0 + j] >> sh) | (V[w0 + j + 1] << (64 - sh));
}

}  // namespace sbn4::core
