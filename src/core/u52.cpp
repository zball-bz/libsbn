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
#include "core/u52/mulmid_win.hpp"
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

namespace {

// Zero words [from, to) of 64-byte aligned p, from a multiple of 8, by whole vectors (the buffer extends to the next
// vector). A few stores: the empty asm keeps the loop from becoming a memset call.
inline void zero_words(uint64_t *p, size_t from, size_t to) noexcept {
    for (size_t i = from; i < to; i += 8) {
        asm("" : "+r"(i));
        _mm512_store_si512(p + i, _mm512_setzero_si512());
    }
}

// A window below digit 40 of the band (at most 5 vectors; 6, with one row set, lost to the band kernel), na <= 1024:
// the long side decoded into registers, the band in accumulators over every row and the window's limbs taken from it
// there (mulmid_win_dec; bh sessions mulmid-basecase, mulmid-s1119); the short side's na digits in the frame. Its own
// function: a small frame.
__attribute__((noinline)) void mulmid_u52_window(limb *r, const limb *a, size_t an, const limb *b, size_t bn, size_t na,
                                                 size_t nb) noexcept {
    constexpr size_t G = mulmid_u52_guards;
    const size_t rn = nb - na + 1, va = (na + 7) / 8;
    uint64_t *Ad = static_cast<uint64_t *>(__builtin_alloca_with_align(64 * va, 512));
    zero_words(Ad, (u52_from_u64(reinterpret_cast<sb_pvec>(Ad), b, bn) + 7) & ~size_t(7), na);
    const uint64_t s = 64 * (bn - 1) - 52 * (na - 1 - G), len = an - bn + 1;
    const int64_t band = int64_t(rn + G);   // the kernel's rn: band digits 0 .. rn + G
    // The band's vectors up to the window's top digit (those above only carry upward; mulmid_win_dec: the long side
    // and the band in registers).
    switch ((s + 64 * len - 1) / 52 / 8 + 1) {
    case 1: return mulmid_win_dec<1>(r, Ad, int64_t(na), a, an, band, len, s);
    case 2: return mulmid_win_dec<2>(r, Ad, int64_t(na), a, an, band, len, s);
    case 3: return mulmid_win_dec<3>(r, Ad, int64_t(na), a, an, band, len, s);
    case 4: return mulmid_win_dec<4>(r, Ad, int64_t(na), a, an, band, len, s);
    default: return mulmid_win_dec<5>(r, Ad, int64_t(na), a, an, band, len, s);
    }
}

}  // namespace

// v3 src/instances/x86v4ifma/u52.cpp middle_impl<G> with its operands named for v4 (a the long side), then the window.
// The pads are whole zero vectors, the band is encoded once (the positive chain unless the Karatsuba levels left
// signed lanes) and the window is shifted out of it eight limbs at a time.
void mulmid_u52(limb *r, const limb *a, size_t an, const limb *b, size_t bn) noexcept {
    SBN4_REQUIRE(mulmid_u52_supported(an, bn), "mulmid_u52 range");
    constexpr size_t G = mulmid_u52_guards;
    const size_t na = u52_digits(bn), nb = u52_digits(an), rn = nb - na + 1;
    if ((64 * (bn - 1) - 52 * (na - 1 - G) + 64 * (an - bn + 1) - 1) / 52 < 40 && na <= 1024)
        return mulmid_u52_window(r, a, an, b, bn, na, nb);
    const bool signed_lanes = na >= MULMID_KARA_THRESHOLD && rn + G >= na;   // mulmid_dc's Karatsuba blocks
    const size_t bytes = signed_lanes || na > 1024 ? mulmid_u52_scratch_bytes(an, bn) : mulmid_u52_band_bytes(an, bn);
    frame f(__builtin_alloca_with_align(bytes, 512), bytes);   // 64-byte aligned, on the stack
    auto *A = f.take<uint64_t>(na + 24), *B = f.take<uint64_t>(nb + 64), *R = f.take<uint64_t>(rn + G + 24);
    const size_t len = an - bn + 1, s = 64 * (bn - 1) - 52 * (na - 1 - G);   // the window's bit in the band (below)
    // Fixed planned counts, leading zero digits included; front pads make the masked bases valid. B's front pad is
    // 16 digits: the row stream reads from 8 below the guard-shifted long side.
    zero_words(A, 0, 8);
    zero_words(B, 0, 16);
    A += 8;
    B += 16;
    // The long side first: the kernel's unaligned loads of it cannot forward from the decode's stores, so give them
    // the short side's decode to commit.
    const size_t cb = (u52_from_u64(reinterpret_cast<sb_pvec>(B), a, an) + 7) & ~size_t(7);
    zero_words(B, cb, nb + 48);
    const size_t ca = (u52_from_u64(reinterpret_cast<sb_pvec>(A), b, bn) + 7) & ~size_t(7);
    zero_words(A, ca, na + 16);
    // The guard diagonals na-1-G .. are the band of the long side shifted up by G digits through its zero front pad.
    zero_words(R, (G + rn + 1) & ~size_t(7), G + rn + 24);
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
    // The window: bits [64 (bn-1), 64 an) of the product are bits [s, s + 64 len) of the band V (its digit 0 at bit
    // 52 (na-1-G) of the product), s = 64 (bn-1) - 52 (na-1-G) >= 96 (52 na < 64 bn + 52, s a multiple of 4).
    const size_t W = (52 * (rn + G + 2) + 63) / 64;
    auto *V = f.take<uint64_t>(W + 8);
    if (signed_lanes) u64_from_u52_canonneg(V, reinterpret_cast<sb_cpvec>(R), W);
    else u64_from_u52_canon(V, reinterpret_cast<sb_cpvec>(R), W);
    const size_t w0 = s / 64;
    const __m512i sh = _mm512_set1_epi64(int64_t(s % 64));
    size_t j = 0;
    for (; j + 8 <= len; j += 8)
        _mm512_storeu_si512(r + j, _mm512_shrdv_epi64(_mm512_loadu_si512(V + w0 + j), _mm512_loadu_si512(V + w0 + j + 1), sh));
    if (j < len) {
        const __mmask8 m = __mmask8((1u << (len - j)) - 1);
        _mm512_mask_storeu_epi64(r + j, m, _mm512_shrdv_epi64(_mm512_loadu_si512(V + w0 + j),
                                                               _mm512_loadu_si512(V + w0 + j + 1), sh));
    }
}

}  // namespace sbn4::core
