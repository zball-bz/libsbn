// SPDX-License-Identifier: LGPL-3.0-or-later
// Ported from libsbn v3-u52 (src/fp/x86_64/div_qv.cpp, 1a431a5; docs/design/fp-port.md): the v4 symbol names, the u52
// block primitives from sqrt_block_digits.hpp (v3-u52's division core, the functions this file calls) instead of the v3 u52
// backend, and this file's name (sqrt_qv.cpp at the port, sqrt_block.cpp since 2026-11-03: the block square root is all that is left of v3-u52's div_qv.cpp).
// fp kernel IFMA block square root, sbn4_fp_sqrt_qv (k 63..512, called from src/core/fp/avx512/gen/sqrt_entry.S; its derivation is
// at the root below), on the machinery of the IFMA short division of the research prototype
// (experiments/results/fp_roots_2026-10-09/src/divqs.hpp, div_qv, 2026-10-09 .. 11). The division itself (sbn4_fp_div_qv,
// k 35..230) was removed 2026-10-18: the quotient k >= 22 is Karp-Markstein (div_km.cpp), and the reciprocal entry it
// still served (na = 0 above k = 34) was unreachable from sbn4_fp_inv. The division's notes stay: they derive the grid,
// the estimates and the lazy remainder that the root reuses.
//
// The division's notes. Its operands came unshifted, the windows' top limbs (an = min(na, n + 1), bn = min(nb, n + 1)),
// the shift by ld = lzcnt(bw[bn-1]) in the u64 -> u52 conversions; z[0..n) approximated X B^(n-1) / Y from below by
// less than 1 + 2^-6.9 (below).
//
// Changes from the prototype (grid, steps, estimates, lazy remainder and their bound unchanged):
//   - X has n + 1 limbs' worth with X < B Y (the prototype: n limbs with X < 2Y and a half flag for X >= Y), read as
//     a's unshifted window with the shift in the conversion; D likewise from b's window (one more block below D takes
//     the bits under its lowest digit), V from Y's top 16 limbs shifted on their own (y_top16). It is stored 64 bits lower: N = X 2^(sd-65) B8^qb, so N's top dn blocks X 2^(sd-65) < Y 2^(sd-1) = D / 2 < D (no top quotient
//     bit, no prefix step, as before) and Q* = N / D = X 2^(416 qb - 65) / Y < 2^(416 qb - 1).
//   - z = floor(Q / 2^sh), sh = 416 qb - 64 n - 1 (the prototype's sh with half = 0) >= 8: z approximates
//     Q* / 2^sh = X B^(n-1) / Y < B^n within (-(1 + 2^-6.9), 2^-400]: n limbs, no clamp, no half shift.
//   - The remainder region is zeroed whole (X's top limbs may be zero: the conversion writes only X's digits).
//   - div_qa (the reference), the counters and the Frame are gone.
//
// The prototype's notes on its grid and bound, unchanged:
//
// The first form of this division kept the remainder in canonical digits (removed 2026-10-11 with the other
// historical variants; see RESULT_div.md); the grid, steps, truncation, estimates and the bound below are its, and both
// entries keep them, with the lazy remainder (further below) changing only the representation and the low-bias test.
// Grid (beta = 2^52 digits, blocks of 8 digits, B8 = 2^416; p = 64n):
//   dn = max(3, ceil(p / 416)) divisor blocks, sd = 416 dn - p >= 0; D = Y 2^sd (top bit at 416 dn - 1).
//   qb = ceil((p + 1 + 8) / 416) quotient blocks; N = X 2^(sd+415) B8^(qb-1) = X 2^(sd-1) B8^qb (stored from block
//   qb - 1, so sd = 0 needs no extra divisor block), and N's top dn blocks X 2^(sd-1) < D (X < 2Y): no top quotient
//   bit and no prefix step. Q* = N / D = X 2^(416 qb - 1) / Y in [2^(416 qb - 2), 2^(416 qb)).
//   Steps: 2-block steps j = qb - 2, qb - 4, .. down to qb mod 2 (quotient blocks j, j + 1); for odd qb a final
//   1-block step at j = 0. Only 2-block steps update the remainder, and the last step of all forms no update.
// Remainder R (canonical u52 digits): the steps never write below block c = dn - 3 and nothing below c is stored (the
//   numerator's low zero half is never materialized). At step j the update q D B8^j is formed only for output blocks
//   >= o = max(j, c) (the kernel from D block s = o - j, length dn - s), so it omits a non-negative amount
//   E_j < B8^(o+2) <= B8^(dn-1) (the dropped b1 D_{s-1} term and lower products); the carried borrow below o is
//   dropped too (again a smaller subtraction). R stays the exact value of N + sum E - (quotient so far) D, read
//   modulo 2^(416 (j + dn) + 52): the borrow out of the top block (which clears the 19th window digit, see below) is
//   not stored, and no later window or update reaches that digit.
// Estimates: q^ = floor(U V18 / 2^F) with a 19-digit window U: 2-block U = digits 8(j+dn) - 2 .. 8(j+dn) + 16, F =
//   1039 (div2b_est3's exponent), band from digit 16; 1-block U = digits 8dn - 10 .. 8dn + 8, F = 1455 (div2b_est1b),
//   band from digit 24. R < 2 D B8^(j+w) reaches bit 0 of the 19th digit, so q^ may have one more digit (overflow).
//   The upper band misses < 19 beta^17 = 2^888.3 (2-block) resp. 19 beta^25 = 2^1304.3 (1-block) of U V18; the
//   dropped window digits and V18's truncation make the real estimate low by < 2^-102 quotient units; V18 from the
//   floor of D's top 1024 bits is high by a relative < 2^-1020 (< 2^-187 units). Low bias: if bits [F - 140, F) of
//   the computed band are all zero and q^ != 0, q^ -= 1. Then q^ <= q = floor(R / (D B8^j)) (an over-estimate needs
//   a computed fraction < 2^-187 + 2^-150), and q^ >= q - 1 (a decrement with floor = q - 1 would need the true
//   quotient < q - 1 + 2^-140 + 2^-102 < q).
// So every update leaves 0 <= R < 2 D B8^j (1 + 2^-400): never a negative remainder, no check or add-back, no
//   comparison with D; R in [D, 2D) only shows up as the next estimate's extra digit (cold path: D B8^(j+2)
//   subtracted, a 1 carried into quotient digit 8(j+2); the quotient digits stay canonical).
// Result: Q = (N + E - R_last) / D with 0 <= R_last < 2D (1 + 2^-400), E = sum E_j < (qb/2 + 1) B8^(dn-1), so
//   Q - Q* in (-2.01, 2^-400]. z = floor(Q / 2^sh), sh = 416 qb - p - 1 + [X >= Y] >= 8: |z - v| < 1 + 2^-6.9 < 2,
//   clamped into [2^(p-1), 2^p - 1] (error after clamping <= max(error, 1)): err 2.
#include "core/fp/kernel.hpp"
#include "core/fp/avx512/sqrt_block_digits.hpp"
#include "common/algo.hpp"
#include <cstring>
#include <utility>

// The reciprocal of the divisor's top 1024 bits (src/core/fp/x86_64/recip_u1024.s).
extern "C" __attribute__((visibility("hidden"))) void sbn4_fp_recip_u1024(const uint64_t *, uint64_t *);

// QV_COUNT builds (the forced gate's coverage of the rare paths): calls, low-bias decrements, extra digits (cold rebuild,
// last 2-block step, last 1-block step), the D top 0 / >= 2 clamps
#ifdef QV_COUNT
extern "C" { long sbn4_fp_sqrt_qv_cnt[8]; }
#define QV_CNT(i) (++sbn4_fp_sqrt_qv_cnt[i])
#else
#define QV_CNT(i) ((void)0)
#endif

namespace sbn4::fp::qv {
namespace u = ::sbn4::fp::qv::blk;
using u::sb_limb; using u::sb_vec; using u::sb_pvec; using u::sb_cpvec; using u::sb_add; using u::sb_sub;
inline constexpr unsigned guard = 8;
inline constexpr uint64_t M52 = (uint64_t(1) << 52) - 1, m51 = (uint64_t(1) << 51) - 1;
struct Geo { unsigned dn, qb, sd, c, rb, ob; };
inline Geo geo(unsigned n) {
    const unsigned p = 64 * n;
    Geo g;
    g.dn = sbn4::algo::max(3u, (p + 415) / 416);
    g.qb = (p + 1 + guard + 415) / 416;
    g.sd = 416 * g.dn - p;
    g.c = g.dn - 3;
    g.rb = g.qb + g.dn + 3 - g.c;                                       // remainder blocks [c, qb + dn + 3)
    g.ob = (64 * (n + 1) + 415) / 416 + 1;                              // output blocks after the shift
    return g;
}
namespace detail {
// 2-block estimate, 19-digit window: qd[0..16) and the extra digit qd[16]; returns the low-bias test (computed
// fraction < 2^-T, T = 140 or 88)
template<int T = 140> inline bool est2(const sb_limb *V18, const sb_limb *uw, sb_limb *qd) {
    alignas(64) sb_limb S[48];
    const sb_vec M = SB_MASK52();
    u::dc_estimate_upper<16, 19>(S, V18, uw);
    u::u52_canon_pos((sb_pvec)(S + 16), (sb_cpvec)(S + 16), 24);
    const sb_vec a0 = sb_load((sb_cpvec)(S + 19)), b0 = sb_load((sb_cpvec)(S + 20));
    const sb_vec a1 = sb_load((sb_cpvec)(S + 27)), b1 = sb_load((sb_cpvec)(S + 28));
    sb_store((sb_pvec)qd, sb_and(sb_or(sb_srli(a0, 51), sb_slli(b0, 1)), M));
    sb_store((sb_pvec)(qd + 8), sb_and(sb_or(sb_srli(a1, 51), sb_slli(b1, 1)), M));
    qd[16] = ((S[35] >> 51) | (S[36] << 1)) & M52;
    if constexpr (T == 140) return ((S[17] >> 15) | S[18] | (S[19] & m51)) == 0;
    else { static_assert(T == 88); return ((S[18] >> 15) | (S[19] & m51)) == 0; }
}
// 1-block estimate, 19-digit window: qd[0..8) and the extra digit qd[8]
inline bool est1(const sb_limb *V18, const sb_limb *uw, sb_limb *qd) {
    alignas(64) sb_limb S[48];
    const sb_vec M = SB_MASK52();
    u::dc_estimate_upper<24, 19>(S, V18, uw);
    u::u52_canon_pos((sb_pvec)(S + 24), (sb_cpvec)(S + 24), 16);
    const sb_vec a = sb_load((sb_cpvec)(S + 27)), b = sb_load((sb_cpvec)(S + 28));
    sb_store((sb_pvec)qd, sb_and(sb_or(sb_srli(a, 51), sb_slli(b, 1)), M));
    qd[8] = ((S[35] >> 51) | (S[36] << 1)) & M52;
    return ((S[25] >> 15) | S[26] | (S[27] & m51)) == 0;
}
// The same upper band as u52::dc_estimate_upper<Start, 19>, with the rows split into two accumulator sets (even and
// odd window digits) that are added at the end: identical lane sums (every lane stays far below 2^64), half the
// dependent multiply-add chain.
template<unsigned Start, size_t J>
[[gnu::always_inline]] inline void split_row(const sb_vec (&a)[3], const sb_limb *b, sb_vec (&lo0)[(44 - Start) / 8], sb_vec (&hi0)[(44 - Start) / 8],
                                             sb_vec (&lo1)[(44 - Start) / 8], sb_vec (&hi1)[(44 - Start) / 8]) {
    if constexpr (J % 2 == 0) u::dc_estimate_row<Start, J>(a, b, lo0, hi0);
    else u::dc_estimate_row<Start, J>(a, b, lo1, hi1);
}
template<unsigned Start, size_t... J>
[[gnu::always_inline]] inline void split_rows(const sb_vec (&a)[3], const sb_limb *b, sb_vec (&lo0)[(44 - Start) / 8], sb_vec (&hi0)[(44 - Start) / 8],
                                              sb_vec (&lo1)[(44 - Start) / 8], sb_vec (&hi1)[(44 - Start) / 8], std::index_sequence<J...>) {
    (split_row<Start, J>(a, b, lo0, hi0, lo1, hi1), ...);
}
// One speculative carry pass over NV vectors of non-negative column sums (lanes < 2^63): t_k = (v_k mod 2^52) +
// floor(v_{k-1} / 2^52) (the carry out of the top lane dropped, as canonize's chain drops it). It keeps the value modulo
// 2^(416 NV), so when every t lane is <= M it is THE canonical form, i.e. exactly what the canonize chain returns;
// otherwise (a lane exceeds M: a carry would ripple further) returns false and the caller runs the chain on v. The
// check is a mask test on a predicted branch, so the chain's serial mask arithmetic leaves the data path.
template<unsigned NV> [[gnu::always_inline]] inline bool pass1(const sb_vec (&v)[NV], sb_vec (&t)[NV]) {
    const sb_vec M = SB_MASK52();
    __mmask8 bad = 0;
    sb_vec hp = sb_zero();
    for (unsigned k = 0; k < NV; ++k) {
        const sb_vec h = sb_srli(v[k], 52);
        t[k] = sb_add(sb_and(v[k], M), sb_alignr64(h, hp, 7));
        hp = h;
        bad |= sb_gtu(t[k], M);
    }
    return bad == 0;
}
template<unsigned NV> [[gnu::always_inline]] inline void canon_chain(const sb_vec (&v)[NV], sb_vec (&t)[NV]) {
    sb_vec carry = sb_zero();
    int sig = 0;
    for (unsigned k = 0; k < NV; ++k) { sb_vec x = v[k]; qv_canonize(x, carry, sig); t[k] = x; }
}
[[gnu::always_inline]] inline uint64_t lane_u64(sb_vec v, int lane) {
    return uint64_t(_mm_cvtsi128_si64(_mm512_castsi512_si128(_mm512_permutexvar_epi64(_mm512_set1_epi64(lane), v))));
}
} // namespace detail

// The lazy remainder of the division (div_qa, the reference, and div_qv: removed 2026-10-18), used by the root's steps.
//
// Lazy remainder (div_qa, div_qv): the same grid, steps, truncation and estimates; only the remainder representation
//   differs from the canonical form.
//   K = 2^52 - 1, m = 2^10, C = 2^11, mc = m + C. At step j the region is blocks [j+dn-1, j+dn+2] (r = 8(j+dn-1),
//   it holds the 19-digit window), stored as canonical digits of V; every stored lane below r is lazy:
//   s_i = (digit) + m K - (raw product lanes subtracted so far). Identity: R = V - C 2^(52r) + sum_{i<r} (s_i - m K) w_i.
//   Bounds: one 2-block update subtracts raw harvested lanes < 32 2^52 = 2^57 (16 lo + 16 hi product halves); a lane
//   is updated at most qb/2 + 1 <= 19 times, so s_i in [m K - 19 2^57, m K + 2^52] within [2^61.9, 2^62.01]: positive
//   int64 lanes, and the lazy part L = sum_{i<r} s_i w_i satisfies 0 <= L < 2^62.02 2^(52 (r-1)) (< 2^10.02 units of
//   lane r). With sum_{c8<=i<r} m K w_i = m (2^(52r) - 2^(52 c8)) (c8 = 8c): V = R / 2^(52r) + C + m - (L + m 2^(52 c8))
//   / 2^(52r), so V - R / 2^(52r) lies in (C + m - 2^10.02 - 2^-400, C + m] = (2^11 - 16, 3 2^10]: V > 0, and the
//   window (digits r + 6 .. r + 24) reads R's window within +-1 unit of its bottom digit (the offset is < 2^(52 * 6)
//   units of lane r).
//   Estimates: the 2-block window error +-1 unit = 2^-103 quotient units, so the low-bias test uses bits [F - 88, F)
//   (an over-estimate needs a fraction < 2^-103 + 2^-150 + 2^-187; a decrement with floor = q - 1 needs the true
//   quotient < q - 1 + 2^-88 + 2^-101 < q). The final 1-block window has 10 guard digits (error 2^-508): bits
//   [F - 140, F) as in the canonical form.
//   Update at step j (blocks [o, j+dn+1] as in the canonical form): blocks [o, j+dn-3) lazy (s -= raw harvest, no carries);
//   blocks j+dn-3, j+dn-2 enter the region: A = their s lanes + mc at lane 0 of j+dn-3, canonized (carry cA into
//   lane r); the product's harvest from block j+dn-3 on is canonized from a zero carry (its lower carries stay inside
//   the lazy lanes), with mc - cA added at lane r (the old bottom's -mc and the entering carry); the borrow chain
//   writes canonical digits of the new region over blocks j+dn-3 .. j+dn (the product's first spill lands in j+dn).
//   The new region value is < 2^(416 * 3 + 1) of its bottom lane and >= 0, so these four blocks hold it exactly; the
//   borrow out of block j+dn and the second spill only touch digits no later step reads. Setup: lazy lanes [8c, r)
//   get + m K, lane r gets + C, the region's four blocks are canonized. Cold path (the estimate's extra digit): the
//   remainder is rebuilt in canonical digits (scalar signed carries over [8c, 8(j+dn+2)]), D B8^(j+2) is subtracted
//   as in the canonical form, and the representation is set up again.
namespace detail {
inline constexpr uint64_t lazyK = (uint64_t(1) << 52) - 1, lazyM = uint64_t(1) << 10, lazyC = uint64_t(1) << 11;
inline sb_vec lane0(uint64_t v) { return _mm512_maskz_set1_epi64(1, (long long)v); }
// representation setup for the region bottom r (absolute digit, block-aligned): lazy lanes [lo, r) + m K, lane r + C,
// region blocks [r, r + 32) canonized
inline void lazy_setup(sb_limb *Rlo, size_t lanes_below, sb_limb *Rr) {
    const sb_vec mk = sb_set1_64(lazyM * lazyK);
    for (size_t i = 0; i < lanes_below; i += 8) sb_store((sb_pvec)(Rlo + i), sb_add(sb_load((sb_cpvec)(Rlo + i)), mk));
    Rr[0] += lazyC;
    u::u52_canon_pos((sb_pvec)Rr, (sb_cpvec)Rr, 32);
}
// back to canonical digits over [lo, top] (top = the region's last live digit); cold
inline void lazy_unset(sb_limb *Rlo, size_t lanes_below, sb_limb *Rr, size_t region_lanes) {
    int64_t carry = 0;
    for (size_t i = 0; i < lanes_below; ++i) {
        const int64_t v = int64_t(Rlo[i] - lazyM * lazyK) + carry;
        Rlo[i] = uint64_t(v) & M52; carry = v >> 52;
    }
    for (size_t i = 0; i < region_lanes; ++i) {
        const int64_t v = int64_t(Rr[i]) - (i == 0 ? int64_t(lazyC) : 0) + carry;
        Rr[i] = uint64_t(v) & M52; carry = v >> 52;
    }
}
} // namespace detail


// The order of div_qv (the division's production instance, removed 2026-10-18), kept by the root's lazy steps.
//
// Order (div_qa's arithmetic, values and proof unchanged; only the order of independent work differs): step j's
//   update is split at block a = max(o, j+dn-5) (relative a - o): "top" = a warm-up (block a-1's products, only their
//   carried halves are kept, nothing stored) then lazy blocks [a, j+dn-3) and the canonical blocks j+dn-3 .. j+dn;
//   "rest" = lazy blocks [o, a) from a zero diagonal state (its last carried halves are dropped: the warm-up formed
//   the same ones for block a). Order: top(j), estimate(j-2), rest(j), then step j-2. The estimate needs only top's
//   region; top(j-2) needs top(j)'s two lazy blocks (they enter the region) and rest(j)'s blocks below; the cold path
//   (an extra digit) runs after rest(j). Every lane receives exactly the same subtractions as in div_qa.
namespace detail {
// lazy blocks [lo, hi) (relative to rp/dp, block lo's diagonal state from a warm-up when lo > 0 and warm)
inline void lazy_blocks(sb_limb *rp, const sb_limb *dp, size_t lo, size_t hi, sb_vec b0, sb_vec b1, sb_vec (&t)[17]) {
    for (size_t i = lo; i < hi; ++i) {
        D2B_ACC(t, b0, dp + 8 * i);
        if (i) D2B_ACCB(t, b1, dp + 8 * (i - 1));
        sb_vec k;
        D2B_HARV(t, k);
        sb_store((sb_pvec)(rp + 8 * i), sb_sub(sb_load((sb_cpvec)(rp + 8 * i)), k));
    }
}
// top part: warm-up at a - 1 (a > 0), lazy [a, len - 3), canonical [len - 3, len] (len = j + dn - o >= 3, a <= len - 3)
inline void upd_top(sb_limb *rp, const sb_limb *dp, size_t len, size_t a, sb_vec b0, sb_vec b1) {
    constexpr uint64_t mc = lazyM + lazyC;
    sb_vec t[17];
    for (int i = 0; i < 17; ++i) t[i] = sb_zero();
    if (a) {
        D2B_ACC(t, b0, dp + 8 * (a - 1));
        if (a > 1) D2B_ACCB(t, b1, dp + 8 * (a - 2));
        sb_vec k;
        D2B_HARV(t, k);
        (void)k;
    }
    const size_t L = len - 3;
    lazy_blocks(rp, dp, a, L, b0, b1, t);
    sb_vec cA = sb_zero(); int sA = 0;
    sb_vec a0 = sb_add(sb_load((sb_cpvec)(rp + 8 * L)), lane0(mc));
    qv_canonize(a0, cA, sA);
    sb_vec a1 = sb_load((sb_cpvec)(rp + 8 * (L + 1)));
    qv_canonize(a1, cA, sA);
    alignas(64) uint64_t hv[8];
    sb_store((sb_pvec)hv, cA);
    const uint64_t carryA = hv[7] + uint64_t(sA);
    sb_vec cv = sb_zero(); int sig = 0; unsigned bw = 0;
    sb_pvec out = (sb_pvec)(rp + 8 * L);
    for (size_t i = L; i < len; ++i) {
        D2B_ACC(t, b0, dp + 8 * i);
        if (i) D2B_ACCB(t, b1, dp + 8 * (i - 1));
        sb_vec k;
        D2B_HARV(t, k);
        if (i == L + 2) k = sb_add(k, lane0(mc - carryA));
        qv_canonize(k, cv, sig);
        const sb_vec av = i == L ? a0 : i == L + 1 ? a1 : sb_load((sb_cpvec)(rp + 8 * i));
        borrow_prop(out, av, k, bw);
    }
    D2B_ACC(t, b1, dp + 8 * (len - 1));
    sb_vec k;
    D2B_HARV(t, k);
    qv_canonize(k, cv, sig);
    borrow_prop(out, sb_load((sb_cpvec)(rp + 8 * len)), k, bw);
}
inline void upd_rest(sb_limb *rp, const sb_limb *dp, size_t a, sb_vec b0, sb_vec b1) {
    sb_vec t[17];
    for (int i = 0; i < 17; ++i) t[i] = sb_zero();
    lazy_blocks(rp, dp, 0, a, b0, b1, t);
}
// V18 for Y normalized with n >= 17 limbs (2026-10-10): div2b_recip's 24 digits word for word (digit t = bits
// [88 + 52 t, 140 + 52 t) of R = recip_u1024(the top 1024 bits of Y), t = 0..17, then 6 zero digits; R = 2^1024 - 1 when
// the top is exactly 2^1023), with a fixed-length decode instead of the library's general converter:
//   - Y normalized: the top window is Y's own top 16 limbs (no funnel shift; recip_u1024 copies its input itself);
//   - R's 16 limbs (16 scalar stores in recip_u1024) are read by 8-byte loads, which forward (div2b_recip reloads them
//     with 64-byte permutes, which do not), joined in two registers, cut into digits by byte permutes over both
//     registers (digit t starts at byte (88 + 52 t) / 8, bit 0 or 4) and stored once, aligned (div2b_recip scans R
//     for its top limb, decodes into a 40-digit buffer and copies V18 out of it at a 16-byte offset).
struct V18Cut { alignas(64) uint8_t b[3][64]; alignas(64) uint64_t s[8]; };
inline constexpr V18Cut v18_cut = [] {
    V18Cut c{};
    for (unsigned t = 0; t < 24; ++t)                                    // lanes t >= 18 are zeroed after the cut
        for (unsigned j = 0; j < 8; ++j) c.b[t / 8][8 * (t % 8) + j] = uint8_t(((88 + 52 * t) / 8 + j) & 127);
    for (unsigned l = 0; l < 8; ++l) c.s[l] = (88 + 52 * l) % 8;         // the same in the three vectors (416 % 8 = 0)
    return c;
}();
inline void v18_top(sb_limb *V, const uint64_t *yd, unsigned n) {
    const uint64_t *top = yd + n - 16;
    alignas(64) uint64_t R[16];
    bool pow2 = top[15] == uint64_t(1) << 63;
    if (__builtin_expect(pow2, 0)) {
        const __m512i a = _mm512_loadu_si512(top), b = _mm512_maskz_loadu_epi64(0x7f, top + 8);
        pow2 = !_mm512_test_epi64_mask(_mm512_or_si512(a, b), _mm512_or_si512(a, b));
    }
    if (__builtin_expect(pow2, 0)) for (int i = 0; i < 16; ++i) R[i] = ~uint64_t(0);
    else sbn4_fp_recip_u1024(top, R);
    __m128i p[8];                                                         // limbs 2i, 2i + 1 (8-byte loads, opaque to load merging)
    for (int i = 0; i < 8; ++i) asm("vmovq %1, %0\n\tvpinsrq $1, %2, %0, %0" : "=&v"(p[i]) : "m"(R[2 * i]), "m"(R[2 * i + 1]));
    const __m512i r0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_inserti128_si256(_mm256_castsi128_si256(p[0]), p[1], 1)),
                                          _mm256_inserti128_si256(_mm256_castsi128_si256(p[2]), p[3], 1), 1);
    const __m512i r1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_inserti128_si256(_mm256_castsi128_si256(p[4]), p[5], 1)),
                                          _mm256_inserti128_si256(_mm256_castsi128_si256(p[6]), p[7], 1), 1);
    const __m512i M = _mm512_set1_epi64((long long)M52), S = _mm512_load_si512(v18_cut.s);
    for (unsigned k = 0; k < 3; ++k) {
        const __m512i w = _mm512_permutex2var_epi8(r0, _mm512_load_si512(v18_cut.b[k]), r1);
        _mm512_store_si512(V + 8 * k, _mm512_maskz_and_epi64(k < 2 ? 0xff : 0x03, _mm512_srlv_epi64(w, S), M));
    }
}
// The trimmed division's out-of-line pieces (the conversion is kept for the root) (2026-10-11, PROD bits below): one copy of the u64 -> u52 conversion for
// D and X (inline it was two, about 1.2 KB each with the page-edge tail), and the rare paths as cold functions with a
// runtime length (inline they were unrolled per call site: the low-bias decrement and zero test for 17 and 9 digits, the
// quotient carry, the extra-digit subtraction). The same operations, so the same words.
[[gnu::noinline]] inline void from_u64_lsh(sb_pvec r, const uint64_t *ap, uint64_t an, uint64_t s) { u::u52_from_u64_lsh(r, ap, an, s); }
// the low-bias decrement in registers (K = 17 or 9 digits of a 64-byte aligned 24-digit qd): unless the digits are all
// zero, the lowest nonzero digit is decremented and the zero digits below it become M52 (a scalar decrement's borrow); the zero test and
// the decrement in one compare per vector, no unrolled scalar loop and no call. The changed vectors are written back whole (aligned),
// so the step's q0 / q1 loads forward from them (a scalar or masked store under them would not).
template<unsigned K> [[gnu::always_inline]] inline void low_dec_v(sb_limb *qd) {
    static_assert(K == 17 || K == 9);
    QV_CNT(1);
    const __m512i Z = _mm512_setzero_si512(), v0 = _mm512_load_si512(qd);
    __m512i v1 = Z;
    uint32_t m = _mm512_cmpneq_epi64_mask(v0, Z);
    if constexpr (K == 17) { v1 = _mm512_load_si512(qd + 8); m |= uint32_t(_mm512_cmpneq_epi64_mask(v1, Z)) << 8; }
    m |= uint32_t(qd[K - 1] != 0) << (K - 1);
    if (!m) return;
    const unsigned i = unsigned(__builtin_ctz(m));
    if (i == K - 1) { --qd[K - 1]; }                                     // the top digit (all digits below it zero)
    const uint32_t below = (uint32_t(1) << i) - 1, at = i == K - 1 ? 0 : uint32_t(1) << i;
    const __m512i F = _mm512_set1_epi64((long long)M52), ONE = _mm512_set1_epi64(1);
    _mm512_store_si512(qd, _mm512_mask_sub_epi64(_mm512_mask_mov_epi64(v0, __mmask8(below), F), __mmask8(at), v0, ONE));
    if constexpr (K == 17)
        _mm512_store_si512(qd + 8, _mm512_mask_sub_epi64(_mm512_mask_mov_epi64(v1, __mmask8(below >> 8), F), __mmask8(at >> 8), v1, ONE));
}
} // namespace detail
// ---- the square root (2026-10-12): the same machinery as a block digit recurrence. The derivation and its bounds:
// experiments/docs/fp-kernel-2026-10-12/sqrt-ifma-codex.md (Codex, from the draft sqrt-ifma.md), the review of this
// code: sqrt-ifma-review.md; the research prototype (canonical and lazy remainder, the GMP check, the forced-low-estimate
// mutation): experiments/results/fpk_2026-10-12/sqrt_qv.cpp.
//   Grid: L = ceil((p + 8) / 416) root blocks (p = 64k), cut c = L - 3; Nbar = the radicand t B8^(2L) from block c (t = X
//   2^c / B^n in [1/4, 1)), converted by whole limbs: 0 <= t B8^(2L) - Nbar < 2^63 B8^c. State after m root blocks:
//   R = Nbar + E - (S_m B8^(L-m))^2 >= 0 and 0 <= sqrt(Nbar + E) / B8^(L-m) - S_m < 1 + 2^-87 (E >= 0 the omitted
//   products, < B8^(L-1) per updating step, at most (L - 3) / 2 + 1 <= 39 of them, and the prefix's cut: E < 40 B8^(L-1)
//   for L <= 79, k <= 512); so S_m >= B8^m / 2 - 1. D = 2S in the S frame: its top block (S block L) holds 1, or 0
//   exactly while S_m = B8^m / 2 - 1 (the root within the deficit of 1/2). Step w (2, or 1 for 2 -> 3 and a last odd
//   one), j = L - m - w, h = L + j: q = floor(U V / 2^F') from R's 19-digit window U at digit 8h - 2 (w = 2) / 8h - 10
//   (w = 1), F' = 1040 / 1456: the quotient digits are the product's digits 20..35 / 28..35, the extra digit 36; the
//   fraction below 2^-88 / 2^-140 takes one off. Then q_true - 1 <= q <= q_true (the square term's curvature < 2
//   B8^(w-m) <= 2^-415 quotient units for m >= 3 / 2), so R stays >= 0 (no add-back); an extra digit (q = B8^w + q')
//   means S_m was one low: R -= (D_m + 1) B8^(2(L-m)), D_m + 2, q' kept (cold). The update R -= q D' B8^(2j), D' = [q,
//   D_m] (S blocks from j), from N block o = max(2j, c), then q -> 2q in D. V18 from the seed: |u - sqrt(Nbar) / B8^L| <
//   6 2^-r + 2^-2114 (r >= 993) with u = min(1, (a + 3) 2^-r); |V - 2^935 / u| < 2 (recip_u1024's contract).
//   Seed: the schoolbook root (sqrt_entry.S, k = 16 <= KSB) of x's own top 34 limbs, a ~ sigma 2^r, r = 1024 - c/2, within 3 by
//   that root's internal bound (not just the fp contract's 4); S_2 = floor((a - 3) / 2^(r - 832)): deficit in [0, 1 +
//   2^-158) without an exact fix (S_2 may be one low), R = Nbar - S_2^2 B8^(2L-4) by one 2-block update with D' = [S_2]
//   (no borrow out: S_2^2 B8^(2L-4) <= Nbar). The step 2 -> 3 on the canonical remainder, then the division's lazy
//   remainder (region [h - 1, h + 2]): upd_top with len = h - o and D's top digit times q folded into its spill (b0 at
//   block h; R < 4 B8^h after the step), the next estimate, upd_rest; the last step updates nothing. Lazy lanes (the
//   division notes' bound holds for fewer than 32 updates of a lane): a lane in block b is lazy and updated at step j iff
//   max(2j, c) <= b < h - 3 = L + j - 3, j stepping by 2, so at most (L - 3) / 4 + 1 <= 20 times for L <= 79 (2026-10-26;
//   the k <= 230 bound counted every step, 18): s_i >= m K - 20 2^57 > 2^60.5.
// QV_FORCE builds (the forced gate) take the low-bias decrement whenever the estimate's fraction is below 1/4 (its top
// two bits zero) instead of 2^-88 / 2^-140: the estimate lemma's tau = 1/4 (mu + eps < tau, eps + tau < 1), so still
// q* - 1 <= q <= q* and 0 <= R < (1 + 1/4 + eps) D B8^j, but q is one low in about a quarter of the steps and the cold
// extra digit runs often. QV_COUNT builds count the rare paths; normal builds compile both away.
//   Output: z = floor(D / 2^(sh + 1)), sh = 416L - p + s >= 32 + s: |z - sqrt(t) 2^(p-s)| < 1 + 2^-8; clamped into
//   [2^(63-s) B^(k-1), B^k - 1 >> s] (D's top digit 0: the interval's lower end, toward the target; >= 2 only through
//   a cold carry: defensive).
namespace sq {
inline void add_at(sb_limb *r, size_t at, uint64_t v) { for (size_t i = at; v; ++i) { v += r[i]; r[i] = v & M52; v >>= 52; } }
inline int64_t sub_digits(sb_limb *r, const sb_limb *a, size_t n) {
    int64_t b = 0;
    for (size_t i = 0; i < n; ++i) { const int64_t v = int64_t(r[i]) - int64_t(a[i]) - b; b = v < 0; r[i] = uint64_t(v) & M52; }
    return b;
}
inline void sub_borrow(sb_limb *r, size_t at, int64_t b, size_t end) {
    for (size_t i = at; b && i < end; ++i) { const int64_t v = int64_t(r[i]) - b; b = v < 0; r[i] = uint64_t(v) & M52; }
}
struct Geo { unsigned L, cb, RB, DB; };
inline Geo geo(uint64_t k) { const unsigned L = unsigned((64 * k + 8 + 415) / 416); return {L, L - 3, L + 7, L + 4}; }
inline constexpr unsigned max_blocks = 86;                              // R L + 7, D L + 4, T <= L + 2; L <= 79 at k <= 512
// the estimates (F' = 1040 / 1456): qd[0..16) + the extra digit qd[16] / qd[0..8) + qd[8]; returns the low test
inline bool est2s(const sb_limb *V18, const sb_limb *uw, sb_limb *qd) {
    using namespace detail;
    constexpr unsigned Start = 16, NV = 3;
    const sb_vec common[3] = {sb_load((sb_cpvec)V18), sb_load((sb_cpvec)(V18 + 8)), sb_load((sb_cpvec)(V18 + 16), 3)};
    sb_vec lo0[NV]{}, hi0[NV]{}, lo1[NV]{}, hi1[NV]{};
    split_rows<Start>(common, uw, lo0, hi0, lo1, hi1, std::make_index_sequence<19>{});
    sb_vec v[NV], c[NV], previous = sb_zero();
    for (unsigned k = 0; k < NV; ++k) {
        const sb_vec lo = sb_add(lo0[k], lo1[k]), hi = sb_add(hi0[k], hi1[k]);
        v[k] = sb_add(lo, sb_alignr64(hi, previous, 7));
        previous = hi;
    }
    if (__builtin_expect(!pass1(v, c), 0)) canon_chain(v, c);
    sb_store((sb_pvec)qd, sb_alignr64(c[1], c[0], 4));                  // digits 20..27
    sb_store((sb_pvec)(qd + 8), sb_alignr64(c[2], c[1], 4));            // digits 28..35
    qd[16] = lane_u64(c[2], 4);                                         // digit 36
#ifdef QV_FORCE
    const sb_vec K = _mm512_set_epi64(0, 0, 0, 0, 3ll << 50, 0, 0, 0);                    // P19's top two bits
#else
    const sb_vec K = _mm512_set_epi64(0, 0, 0, 0, -1ll, (long long)(~0ull << 16), 0, 0);   // (P18 >> 16) | P19
#endif
    return _mm512_test_epi64_mask(c[0], K) == 0;
}
inline bool est1s(const sb_limb *V18, const sb_limb *uw, sb_limb *qd) {
    using namespace detail;
    constexpr unsigned Start = 24, NV = 2;
    const sb_vec common[3] = {sb_load((sb_cpvec)V18), sb_load((sb_cpvec)(V18 + 8)), sb_load((sb_cpvec)(V18 + 16), 3)};
    sb_vec lo0[NV]{}, hi0[NV]{}, lo1[NV]{}, hi1[NV]{};
    split_rows<Start>(common, uw, lo0, hi0, lo1, hi1, std::make_index_sequence<19>{});
    sb_vec v[NV], c[NV], previous = sb_zero();
    for (unsigned k = 0; k < NV; ++k) {
        const sb_vec lo = sb_add(lo0[k], lo1[k]), hi = sb_add(hi0[k], hi1[k]);
        v[k] = sb_add(lo, sb_alignr64(hi, previous, 7));
        previous = hi;
    }
    if (__builtin_expect(!pass1(v, c), 0)) canon_chain(v, c);
    sb_store((sb_pvec)qd, sb_alignr64(c[1], c[0], 4));                  // digits 28..35
    qd[8] = lane_u64(c[1], 4);                                          // digit 36
#ifdef QV_FORCE
    const sb_vec K = _mm512_set_epi64(0, 0, 0, 0, 3ll << 50, 0, 0, 0);                    // P27's top two bits
#else
    const sb_vec K = _mm512_set_epi64(0, 0, 0, 0, -1ll, -1ll, (long long)(~0ull << 16), 0);  // (P25 >> 16) | P26 | P27
#endif
    return _mm512_test_epi64_mask(c[0], K) == 0;
}
// the cold extra digit on a canonical R: R -= (D_m + 1) B8^(2(L-m)) (blocks >= c), D_m + 2
[[gnu::noinline, gnu::cold]] inline void extra(sb_limb *R, sb_limb *D, const Geo &g, unsigned m) {
    QV_CNT(2);
    const unsigned off = g.L - m, lo = sbn4::algo::max(g.L - m, g.cb > off ? g.cb - off : 0u);
    const int64_t b = sub_digits(R + 8 * size_t(lo + off - g.cb), D + 8 * size_t(lo), 8 * size_t(g.L + 1 - lo));
    sub_borrow(R, 8 * size_t(g.L + 1 + off - g.cb), b, 8 * size_t(g.RB));
    if (2 * off >= g.cb) sub_borrow(R, 8 * size_t(2 * off - g.cb), 1, 8 * size_t(g.RB));
    add_at(D, 8 * size_t(g.L - m), 2);
}
// the lazy step's top part: detail::upd_top with q B8^h's low block b0 added at the spill (block len)
inline void upd_top_s(sb_limb *rp, const sb_limb *dp, size_t len, size_t a, sb_vec b0, sb_vec b1, sb_vec lead) {
    using namespace detail;
    constexpr uint64_t mc = lazyM + lazyC;
    sb_vec t[17];
    for (int i = 0; i < 17; ++i) t[i] = sb_zero();
    if (a) {
        D2B_ACC(t, b0, dp + 8 * (a - 1));
        if (a > 1) D2B_ACCB(t, b1, dp + 8 * (a - 2));
        sb_vec k;
        D2B_HARV(t, k);
        (void)k;
    }
    const size_t L = len - 3;
    lazy_blocks(rp, dp, a, L, b0, b1, t);
    sb_vec cA = sb_zero(); int sA = 0;
    sb_vec a0 = sb_add(sb_load((sb_cpvec)(rp + 8 * L)), lane0(mc));
    qv_canonize(a0, cA, sA);
    sb_vec a1 = sb_load((sb_cpvec)(rp + 8 * (L + 1)));
    qv_canonize(a1, cA, sA);
    alignas(64) uint64_t hv[8];
    sb_store((sb_pvec)hv, cA);
    const uint64_t carryA = hv[7] + uint64_t(sA);
    sb_vec cv = sb_zero(); int sig = 0; unsigned bw = 0;
    sb_pvec out = (sb_pvec)(rp + 8 * L);
    for (size_t i = L; i < len; ++i) {
        D2B_ACC(t, b0, dp + 8 * i);
        if (i) D2B_ACCB(t, b1, dp + 8 * (i - 1));
        sb_vec k;
        D2B_HARV(t, k);
        if (i == L + 2) k = sb_add(k, lane0(mc - carryA));
        qv_canonize(k, cv, sig);
        const sb_vec av = i == L ? a0 : i == L + 1 ? a1 : sb_load((sb_cpvec)(rp + 8 * i));
        borrow_prop(out, av, k, bw);
    }
    D2B_ACC(t, b1, dp + 8 * (len - 1));
    sb_vec k;
    D2B_HARV(t, k);
    k = sb_add(k, lead);                                                // D's top block (0 or 1) times q's low block
    qv_canonize(k, cv, sig);
    borrow_prop(out, sb_load((sb_cpvec)(rp + 8 * len)), k, bw);
}
// q -> 2q in D's S blocks [j, j + 2) (the carry into D_m's low digit at S block j + 2)
inline void double_q(sb_limb *D, unsigned j, sb_vec b0, sb_vec b1) {
    sb_vec c2 = sb_zero(); int sg = 0;
    sb_vec t0 = sb_add(b0, b0), t1 = sb_add(b1, b1);
    qv_canonize(t0, c2, sg);
    qv_canonize(t1, c2, sg);
    sb_store((sb_pvec)(D + 8 * size_t(j)), t0);
    sb_store((sb_pvec)(D + 8 * size_t(j) + 8), t1);
    alignas(64) uint64_t hv[8];
    sb_store((sb_pvec)hv, c2);
    add_at(D, 8 * size_t(j + 2), hv[7] + uint64_t(sg));
}
} // namespace sq
// z (k limbs) ~ floor(sqrt(t) B^k / 2^s), t = X 2^c / B^n in [1/4, 1) (c = lzcnt(X's top) & ~1), 63 <= k <= 512 (the
// bounds above hold for L = ceil((64k + 8) / 416) in [9, 79])
inline void sqrt_qv(uint64_t *z, const uint64_t *X, uint64_t n, uint64_t k, unsigned c, unsigned s) {
    using namespace sq;
    QV_CNT(0);
    const sq::Geo g = sq::geo(k);
    alignas(64) sb_limb R[8 * max_blocks], D[8 * max_blocks], V[24], T[8 * max_blocks];
    memset(R, 0, 64 * size_t(g.RB)); memset(D, 0, 64 * size_t(g.DB));
    {                                                                   // N = floor(X 2^(c + 832L - 64n)) from block c
        int64_t sh = int64_t(832) * g.L - 64 * int64_t(n) - 416 * int64_t(g.cb) + c;
        uint64_t d = 0;
        if (sh < 0) { d = uint64_t((-sh + 63) / 64); sh += 64 * int64_t(d); }
        if (d < n) detail::from_u64_lsh((sb_pvec)R, X + d, n - d, uint64_t(sh));
    }
    uint64_t a[16];                                                     // the seed: floor(sqrt(t) B^16 / 2^(c/2))
    {
        const uint64_t nn = sbn4::algo::min<uint64_t>(n, 34);
        const fx x{X + (n - nn), 0, nn};
        sbn4_fp_sqrt(a, &x, 64 * (0 - 16) + 2);
    }
    const unsigned hc = c / 2;
    {                                                                   // V18 from (a + 3) 2^(c/2); u = 1: V = 2^935
        uint64_t J[17];
        unsigned char cy = _addcarry_u64(0, a[0], 3, (unsigned long long *)&J[0]);
        for (int i = 1; i < 16; ++i) cy = _addcarry_u64(cy, a[i], 0, (unsigned long long *)&J[i]);
        J[16] = cy;
        if (hc) { for (int i = 16; i > 0; --i) J[i] = (J[i] << hc) | (J[i - 1] >> (64 - hc)); J[0] <<= hc; }
        if (J[16]) { memset(V, 0, sizeof V); V[17] = uint64_t(1) << 51; }
        else detail::v18_top(V, J, 16);
    }
    alignas(64) sb_limb S2[24] = {0};                                   // S2 = (a - 3) >> (192 - c/2): 16 digits
    {
        uint64_t A3[17], T13[14] = {0};
        unsigned char b = _subborrow_u64(0, a[0], 3, (unsigned long long *)&A3[0]);
        for (int i = 1; i < 16; ++i) b = _subborrow_u64(b, a[i], 0, (unsigned long long *)&A3[i]);
        A3[16] = 0;
        const unsigned sh = 192 - hc, q = sh / 64, r = sh % 64;
        for (unsigned i = 0; i < 13; ++i) T13[i] = r ? (A3[i + q] >> r) | (A3[i + q + 1] << (64 - r)) : A3[i + q];
        u::u52_from_u64_lsh((sb_pvec)S2, T13, 13, 0);
    }
    {                                                                   // R -= S2^2 B8^(2L-4); D = 2 S2 at S blocks L-2 ..
        sb_limb *np = R + 8 * size_t(2 * g.L - 4 - g.cb);
        const sb_vec s0 = sb_load((sb_cpvec)S2), s1 = sb_load((sb_cpvec)(S2 + 8));
        const u::_u832 cy = u::blk_submul16(np, S2, 2, s0, s1);
        unsigned bw = 0;
        sb_pvec t0 = (sb_pvec)(np + 16);
        sb_store(t0, u::block_subb(sb_load(t0), cy.lo, &bw));
        sb_store(t0 + 1, u::block_subb(sb_load(t0 + 1), cy.hi, &bw));
        double_q(D, g.L - 2, s0, s1);
    }
    unsigned m = 2;
    {                                                                   // the step 2 -> 3, canonical
        const unsigned j = g.L - 3, h = g.L + j;
        alignas(64) sb_limb q[24] = {0};
        if (est1s(V, R + 8 * size_t(h - g.cb) - 10, q)) detail::low_dec_v<9>(q);
        if (__builtin_expect(q[8] != 0, 0)) { extra(R, D, g, m); q[8] = 0; }
        const sb_vec b0 = sb_load((sb_cpvec)q);
        sb_store((sb_pvec)(D + 8 * size_t(j)), b0);
        const unsigned o = sbn4::algo::max(2 * j, g.cb), len = h - o + 1;
        sb_limb *np = R + 8 * size_t(o - g.cb);
        const sb_vec cy = u::block_submul_vec(np, D + 8 * size_t(o - j), len, b0);
        unsigned bw = 0;
        sb_pvec t0 = (sb_pvec)(np + 8 * size_t(len));
        sb_store(t0, u::block_subb(sb_load(t0), cy, &bw));
        uint64_t cyd = 0;                                               // q -> 2q
        for (unsigned i = 0; i < 8; ++i) { const uint64_t v = (q[i] << 1) + cyd; D[8 * size_t(j) + i] = v & M52; cyd = v >> 52; }
        add_at(D, 8 * size_t(j + 1), cyd);
        m = 3;
    }
    unsigned br = 2 * g.L - m - 3;                                      // the region's bottom block
    detail::lazy_setup(R, 8 * size_t(br - g.cb), R + 8 * size_t(br - g.cb));
    alignas(64) sb_limb qa_[24] = {0}, qb_[24] = {0};
    sb_limb *cur = qa_, *nxt = qb_;
    if (m + 2 <= g.L && est2s(V, R + 8 * size_t(2 * g.L - m - 2 - g.cb) - 2, cur)) detail::low_dec_v<17>(cur);
    while (m + 2 <= g.L) {                                              // 2-block steps: top, next estimate, rest
        const unsigned j = g.L - m - 2, h = g.L + j;
        const bool last = m + 2 == g.L;
        if (__builtin_expect(cur[16] != 0, 0)) {
            if (last) QV_CNT(3), add_at(D, 8 * size_t(g.L - m), 2);
            else {
                detail::lazy_unset(R, 8 * size_t(br - g.cb), R + 8 * size_t(br - g.cb), 8 * 3 + 1);
                extra(R, D, g, m);
                detail::lazy_setup(R, 8 * size_t(br - g.cb), R + 8 * size_t(br - g.cb));
            }
            cur[16] = 0;
        }
        const sb_vec b0 = sb_load((sb_cpvec)cur), b1 = sb_load((sb_cpvec)(cur + 8));
        sb_store((sb_pvec)(D + 8 * size_t(j)), b0);
        sb_store((sb_pvec)(D + 8 * size_t(j) + 8), b1);
        if (!last) {
            const unsigned o = sbn4::algo::max(2 * j, g.cb), len = h - o, ar = sbn4::algo::max(o, h - 5) - o;
            upd_top_s(R + 8 * size_t(o - g.cb), D + 8 * size_t(o - j), len, ar, b0, b1, D[8 * size_t(g.L)] ? b0 : sb_zero());
            if (m + 4 <= g.L && est2s(V, R + 8 * size_t(h - 2 - g.cb) - 2, nxt)) detail::low_dec_v<17>(nxt);
            if (ar) detail::upd_rest(R + 8 * size_t(o - g.cb), D + 8 * size_t(o - j), ar, b0, b1);
        }
        double_q(D, j, b0, b1);
        std::swap(cur, nxt);
        m += 2;
        br -= 2;
    }
    if (m < g.L) {                                                      // the last 1-block step: no update
        alignas(64) sb_limb q[24] = {0};
        if (est1s(V, R + 8 * size_t(g.L - g.cb) - 10, q)) detail::low_dec_v<9>(q);
        if (q[8]) QV_CNT(4), add_at(D, 8 * size_t(g.L - m), 2);
        uint64_t cyd = 0;
        for (unsigned i = 0; i < 8; ++i) { const uint64_t v = (q[i] << 1) + cyd; D[i] = v & M52; cyd = v >> 52; }
        add_at(D, 8, cyd);
    }
    if (D[8 * size_t(g.L)] >= 2) { QV_CNT(5); for (uint64_t i = 0; i < k; ++i) z[i] = ~uint64_t(0); z[k - 1] >>= s; return; }
    if (D[8 * size_t(g.L)] == 0) {                                      // S < B8^L / 2 (sigma = 1/2 within the deficit):
        QV_CNT(6);
        for (uint64_t i = 0; i + 1 < k; ++i) z[i] = 0;                 // the target's lower bound, toward the exact value
        z[k - 1] = uint64_t(1) << (63 - s);
        return;
    }
    const unsigned shift = 416 * g.L - unsigned(64 * k) + s + 1, ob = (unsigned(64 * k) + 415) / 416 + 1;
    memset(T, 0, 64 * size_t(ob + 1));
    u::u52_rshift(T, D, ob, shift);
    u::u52_emit_window(z, (sb_cpvec)T, 0, 8 * size_t(ob), k, 0, true);
}
} // namespace sbn4::fp::qv

extern "C" void sbn4_fp_sqrt_qv(uint64_t *z, const uint64_t *X, uint64_t n, uint64_t k, unsigned c, unsigned s) noexcept {
    sbn4::fp::qv::sqrt_qv(z, X, n, k, c, s);
}
