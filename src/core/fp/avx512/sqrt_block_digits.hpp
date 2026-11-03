// SPDX-License-Identifier: LGPL-3.0-or-later
// The u52 block primitives of the IFMA block square root (sqrt_block.cpp; included only there): canonical 8-digit blocks
// (beta = 2^416) added and subtracted with a borrow, the fused streaming submul by one block (block_submul_vec) and by two
// (blk_submul16), the u64 -> u52 decode with a left shift and the u52 right shift, and the upper band of the 18 x 18
// digit estimate product (dc_estimate_*). Ported from libsbn v3-u52 (1a431a5; docs/design/fp-port.md): the functions the
// block root calls, verbatim, from src/backend/u52/division_core.hpp (imported there from libsbn v2 detail/div/div2b.h,
// core and attribution retained) and src/backend/u52/division_estimate.hpp; the namespace is this file's and the
// positive streaming canonicalize, division_core.hpp's own copy, is qv_canonize (v4's core/u52/canon.hpp defines
// canonize); sqrt_block.cpp uses qv_canonize and the D2B_ macros too.
#pragma once
#include <immintrin.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
// the u52 headers are not self-contained: lane first, in core/u52.cpp's order
#include "core/u52/avx512/lane.hpp"
#include "core/u52/mparam.hpp"
#include "core/u52/avx512/canon.hpp"
#include "core/u52/avx512/interp.hpp"
#include "core/u52/avx512/cvt.hpp"

namespace sbn4::fp::qv::blk {
using namespace ::sbn4::core::u52;

#define QV_INLINE static inline __attribute__((always_inline))

// division_core.hpp: "canon.h defines `canonize`, but mul_vec.h (pulled in via div.h) #undef's it; redefine the positive
// streaming canonicalize here (one SWAR carry pass)."
#define qv_canonize(vec, carry, sigcarry) do {                                    \
    const sb_vec M = SB_MASK52();                                               \
    sb_vec hi  = sb_srli(vec, 52);                                              \
    sb_vec his = sb_alignr64(hi, carry, 7);                                     \
    sb_vec _ct = sb_add(sb_and(vec, M), his);                                   \
    carry    = hi;                                                              \
    unsigned g = (unsigned)sb_gtu(_ct, M);                                      \
    unsigned p = (unsigned)sb_eq (_ct, M);                                      \
    unsigned chain = p + ((g << 1) | sigcarry);                                \
    sigcarry = chain >> 8;                                                      \
    __mmask8 cin = (__mmask8)(p ^ chain);                                      \
    vec = sb_and(sb_sub(_ct, M, cin, _ct), M);                                 \
} while(0)

// ===================== block primitives (base beta = 2^416) =====================

typedef struct _u832{ sb_vec lo, hi; } _u832;

// canonical block a + b + (*c) -> canonical block; *c = carry-out bit
QV_INLINE sb_vec block_addc(sb_vec a, sb_vec b, unsigned* c){
    const sb_vec M = SB_MASK52(); const sb_vec ONE = sb_set1_64(1);
    sb_vec res = sb_add(a, b);                       // lanes < 2^53
    unsigned p = (unsigned)sb_eq(res, M);
    unsigned g = (unsigned)sb_gtu(res, M);
    unsigned cf = (g << 1) | (*c);
    if(!p){                                          // no propagate lane (common)
        *c = cf >> 8;
        return sb_and(sb_add(res, ONE, (__mmask8)cf, res), M);
    }
    unsigned ch = p + cf; *c = ch >> 8;
    __mmask8 ci = (__mmask8)(p ^ ch);
    return sb_and(sb_add(res, ONE, ci, res), M);     // +1 (mod 2^52) on carry lanes
}
// canonical block a - b - (*bw) mod beta -> canonical block; *bw = borrow-out bit
QV_INLINE sb_vec block_subb(sb_vec a, sb_vec b, unsigned* bw){
    const sb_vec M = SB_MASK52();
    sb_vec res = sb_sub(a, b);                        // a-b lanewise (mod 2^64)
    unsigned p = (unsigned)sb_eq(res, sb_zero());     // ==0 propagates borrow
    unsigned g = (unsigned)sb_gtu(res, M);            // underflow -> borrow generate
    unsigned bf = (g << 1) | (*bw);
    if(!p){                                          // no zero lane -> no cascade (common)
        *bw = bf >> 8;
        return sb_and(sb_add(res, M, (__mmask8)bf, res), M);
    }
    unsigned ch = p + bf; *bw = ch >> 8;
    __mmask8 bi = (__mmask8)(p ^ ch);
    return sb_and(sb_add(res, M, bi, res), M);        // -1 (mod 2^52) on borrow lanes
}

// np[0..len) -= qhat * dp[0..len)  (len blocks, len >= 1); returns the high
// carry block cy such that (np_old - qhat*dp) = np_new - cy*beta^len.
//
// Fused streaming submul, modelled on mul_u52_vec: it accumulates the product
// with deferred carry (the t[] diagonal), and per output block does exactly one
// canonize (resolve the product block) + one borrow_prop (np[i] -= block),
// threading a single borrow.  That is 2 canon-class passes per block instead of
// the 5 of a per-block mul_zmm + canon2 + 3 carry ops.
QV_INLINE sb_vec block_submul_vec(sb_limb* np, const sb_limb* dp, uint64_t len, sb_vec b){
    sb_vec t[17];
#define mulacc_s(ind) {                                                 \
        t[(ind)+8] = sb_madd52lo(t[(ind)+8], b, sb_splat_load(dp, ind)); \
        t[(ind)+9] = sb_zero();                                         \
        t[(ind)+9] = sb_madd52hi(t[(ind)+9], b, sb_splat_load(dp, ind)); \
    }
    t[8]=sb_zero(); t[1]=sb_zero(); t[2]=sb_zero(); t[3]=sb_zero();
    t[4]=sb_zero(); t[5]=sb_zero(); t[6]=sb_zero(); t[7]=sb_zero();
    t[0]=sb_zero();                       // t[0] = canonize carry (product overflow)
    int sig = 0;                          // SWAR carry for the product canonize
    unsigned bw = 0;                      // borrow chain for the subtract
    sb_pvec rp = (sb_pvec)np;
    for(uint64_t n = len; n; --n, dp += 8){
        mulacc_s(0); mulacc_s(1); mulacc_s(2); mulacc_s(3);
        mulacc_s(4); mulacc_s(5); mulacc_s(6); mulacc_s(7);
        sb_vec k1,k2,k3,k4,k12,k34;
        k1 = sb_add(t[8],                        sb_alignr64(t[9],  t[1], 7)); t[1]=t[9];  t[8]=t[16];
        k2 = sb_add(sb_alignr64(t[10], t[2], 6), sb_alignr64(t[11], t[3], 5)); t[2]=t[10]; t[3]=t[11];
        k3 = sb_add(sb_alignr64(t[12], t[4], 4), sb_alignr64(t[13], t[5], 3)); t[4]=t[12]; t[5]=t[13];
        k4 = sb_add(sb_alignr64(t[14], t[6], 2), sb_alignr64(t[15], t[7], 1)); t[6]=t[14]; t[7]=t[15];
        k12 = sb_add(k1, k2); k34 = sb_add(k3, k4); k12 = sb_add(k12, k34);
        qv_canonize(k12, t[0], sig);                  // canonical product block
        sb_vec npv = sb_load((sb_cpvec)rp);
        borrow_prop(rp, npv, k12, bw);             // *rp = npv - k12 ; rp++ ; thread bw
    }
    // the multiply's high spill-over block (= product block `len`)
    t[9]=sb_zero(); t[10]=sb_zero(); t[11]=sb_zero(); t[12]=sb_zero();
    t[13]=sb_zero(); t[14]=sb_zero(); t[15]=sb_zero();
    sb_vec k1 = sb_add(t[8],                        sb_alignr64(t[9],  t[1], 7));
    sb_vec k2 = sb_add(sb_alignr64(t[10], t[2], 6), sb_alignr64(t[11], t[3], 5));
    sb_vec k3 = sb_add(sb_alignr64(t[12], t[4], 4), sb_alignr64(t[13], t[5], 3));
    sb_vec k4 = sb_add(sb_alignr64(t[14], t[6], 2), sb_alignr64(t[15], t[7], 1));
    sb_vec top = sb_add(sb_add(k1,k2), sb_add(k3,k4));
    qv_canonize(top, t[0], sig);
    unsigned c = bw;                               // cy = top + final borrow (top <= beta-2)
    return block_addc(top, sb_zero(), &c);
#undef mulacc_s
}

// Fused decode + left-shift: r = (value of ap[0..an)) << s, as u52 digits.
// One pass over ap -- no intermediate shifted-u64 buffer.  The whole-digit part
// of the shift (kd = s/52) is the output digit offset; the sub-digit part
// (kb = s%52) is a u52 funnel across digits during the decode.  r must be
// pre-zeroed for out_blocks blocks (caller does this; the low kd digits and any
// padding stay zero).
static inline void u52_from_u64_lsh(sb_pvec r, const uint64_t* ap, uint64_t an, uint64_t s){
    const uint64_t kd = s / 52; const unsigned kb = (unsigned)(s % 52);
    const uint64_t bits = u64_bit_length(ap, an);
    const uint64_t n52 = (bits + 51) / 52;
    const uint8_t* p = (const uint8_t*)ap;
    int64_t rem = (int64_t)(an * 8);
    const bool edge = u52_page_edge(ap + an);         // tail footprints may reach the next page
    const sb_vec perm = sb_load((sb_cpvec)u52_dec_perm);
    const sb_vec sh = sb_setr_64(0, 4, 0, 4, 0, 4, 0, 4);
    const sb_vec kbv = sb_set1_64(kb), k52 = sb_set1_64(52 - kb), M = SB_MASK52();
    sb_limb* out = (sb_limb*)r + kd;
    uint64_t blocks = (n52 + 7) >> 3, bi = 0;
    sb_vec prev = sb_zero();
    for(; blocks; --blocks, p += 52, rem -= 52, ++bi){
        const sb_vec w = !edge ? sb__fn(maskz_loadu_epi8)(rem >= 64 ? ~0ull : (rem > 0 ? (~0ull >> (64 - rem)) : 0), p)
                         : rem >= 64 ? sb_load((sb_cpvec)p) : rem > 0 ? u52_tail_loadu8(p, rem) : sb_zero();
        sb_vec dec = sb_and(sb_srlv(sb_permb(perm, w), sh), M);          // 8 u52 digits
        sb_vec o = kb ? sb_and(sb_or(sb_sllv(dec, kbv), sb_srlv(sb_alignr64(dec, prev, 7), k52)), M)
                    : dec;                                      // funnel by kb
        sb_store((sb_pvec)(out + 8*bi), o);
        prev = dec;
    }
    if(kb)  // top digit's spill-out -> one more digit
        sb_store((sb_pvec)(out + 8*bi), sb_and(sb_srlv(sb_alignr64(sb_zero(), prev, 7), k52), M));
}

// out[0..blocks) = (src as u52 number) >> s, in u52 digits.  Mirror of the
// fused decode-shift: digit offset kd = s/52, sub-digit funnel kb = s%52.
// Reads src[kd .. kd+8*blocks] (one digit past the last block -> caller
// zero-pads that block).  In-place safe (out == src).
static inline void u52_rshift(sb_limb* out, const sb_limb* src, uint64_t blocks, uint64_t s){
    const uint64_t kd = s / 52; const unsigned kb = (unsigned)(s % 52);
    const sb_vec kbv = sb_set1_64(kb), k52 = sb_set1_64(52 - kb), M = SB_MASK52();
    const sb_limb* sp = src + kd;
    for(uint64_t bk = 0; bk < blocks; ++bk){
        sb_vec cur = sb_load((sb_cpvec)(sp + 8*bk));
        sb_vec o = kb ? sb_and(sb_or(sb_srlv(cur, kbv),
                                 sb_sllv(sb_load((sb_cpvec)(sp + 8*bk + 1)), k52)), M)
                    : cur;                            // (cur>>kb)|(next<<(52-kb))
        sb_store((sb_pvec)(out + 8*bk), o);
    }
}

// ===================== fused bn=16 streaming submul =====================

// np[0..len blocks) -= <b1,b0> * dp[0..len blocks); returns the 2-block high
// carry cy so that np_old - q*dp = np_new - cy*beta^len.  Two phase-shifted
// diagonal pipelines (b1's products land one block higher), one shared
// canonize+borrow stream: 32 madds per block for one canonize + one subtract.
#define D2B_ACC(t, b, dp) do{                                                  \
    t[8]  = sb_madd52lo(t[8],  b, sb_splat_load(dp, 0));                       \
    t[9]  = sb_zero();  t[9]  = sb_madd52hi(t[9],  b, sb_splat_load(dp, 0));   \
    t[9]  = sb_madd52lo(t[9],  b, sb_splat_load(dp, 1));                       \
    t[10] = sb_zero();  t[10] = sb_madd52hi(t[10], b, sb_splat_load(dp, 1));   \
    t[10] = sb_madd52lo(t[10], b, sb_splat_load(dp, 2));                       \
    t[11] = sb_zero();  t[11] = sb_madd52hi(t[11], b, sb_splat_load(dp, 2));   \
    t[11] = sb_madd52lo(t[11], b, sb_splat_load(dp, 3));                       \
    t[12] = sb_zero();  t[12] = sb_madd52hi(t[12], b, sb_splat_load(dp, 3));   \
    t[12] = sb_madd52lo(t[12], b, sb_splat_load(dp, 4));                       \
    t[13] = sb_zero();  t[13] = sb_madd52hi(t[13], b, sb_splat_load(dp, 4));   \
    t[13] = sb_madd52lo(t[13], b, sb_splat_load(dp, 5));                       \
    t[14] = sb_zero();  t[14] = sb_madd52hi(t[14], b, sb_splat_load(dp, 5));   \
    t[14] = sb_madd52lo(t[14], b, sb_splat_load(dp, 6));                       \
    t[15] = sb_zero();  t[15] = sb_madd52hi(t[15], b, sb_splat_load(dp, 6));   \
    t[15] = sb_madd52lo(t[15], b, sb_splat_load(dp, 7));                       \
    t[16] = sb_zero();  t[16] = sb_madd52hi(t[16], b, sb_splat_load(dp, 7));   \
}while(0)

#define D2B_HARV(t, out) do{                                                   \
    sb_vec k1_ = sb_add(t[8],                        sb_alignr64(t[9],  t[1], 7)); \
    t[1] = t[9];  t[8] = t[16];                                                \
    sb_vec k2_ = sb_add(sb_alignr64(t[10], t[2], 6), sb_alignr64(t[11], t[3], 5)); \
    t[2] = t[10]; t[3] = t[11];                                                \
    sb_vec k3_ = sb_add(sb_alignr64(t[12], t[4], 4), sb_alignr64(t[13], t[5], 3)); \
    t[4] = t[12]; t[5] = t[13];                                                \
    sb_vec k4_ = sb_add(sb_alignr64(t[14], t[6], 2), sb_alignr64(t[15], t[7], 1)); \
    t[6] = t[14]; t[7] = t[15];                                                \
    out = sb_add(sb_add(k1_, k2_), sb_add(k3_, k4_));                          \
}while(0)

#define D2B_ZERO_HI(t) do{ t[9]=sb_zero(); t[10]=sb_zero(); t[11]=sb_zero();   \
    t[12]=sb_zero(); t[13]=sb_zero(); t[14]=sb_zero(); t[15]=sb_zero(); t[16]=sb_zero(); }while(0)


// accumulate-only variant (no zero-reset): used to fold b1*dp_{i-1} into the
// SAME diagonal array as b0*dp_i (their products land at identical digits).
#define D2B_ACCB(t, b, dp) do{                                                 \
    t[8]  = sb_madd52lo(t[8],  b, sb_splat_load(dp, 0));                       \
    t[9]  = sb_madd52hi(t[9],  b, sb_splat_load(dp, 0));                       \
    t[9]  = sb_madd52lo(t[9],  b, sb_splat_load(dp, 1));                       \
    t[10] = sb_madd52hi(t[10], b, sb_splat_load(dp, 1));                       \
    t[10] = sb_madd52lo(t[10], b, sb_splat_load(dp, 2));                       \
    t[11] = sb_madd52hi(t[11], b, sb_splat_load(dp, 2));                       \
    t[11] = sb_madd52lo(t[11], b, sb_splat_load(dp, 3));                       \
    t[12] = sb_madd52hi(t[12], b, sb_splat_load(dp, 3));                       \
    t[12] = sb_madd52lo(t[12], b, sb_splat_load(dp, 4));                       \
    t[13] = sb_madd52hi(t[13], b, sb_splat_load(dp, 4));                       \
    t[13] = sb_madd52lo(t[13], b, sb_splat_load(dp, 5));                       \
    t[14] = sb_madd52hi(t[14], b, sb_splat_load(dp, 5));                       \
    t[14] = sb_madd52lo(t[14], b, sb_splat_load(dp, 6));                       \
    t[15] = sb_madd52hi(t[15], b, sb_splat_load(dp, 6));                       \
    t[15] = sb_madd52lo(t[15], b, sb_splat_load(dp, 7));                       \
    t[16] = sb_madd52hi(t[16], b, sb_splat_load(dp, 7));                       \
}while(0)

QV_INLINE _u832 blk_submul16(sb_limb* np, const sb_limb* dp, uint64_t len,
                          sb_vec b0, sb_vec b1){
    // Merged single-pipeline: per block i, accumulate b0*dp_i (with the
    // zero-reset ACC) and b1*dp_{i-1} (accumulate-only) into ONE diagonal
    // array -- their products land at identical output digits.  One harvest
    // (7 alignr) per block, ~24 live vectors (the two-pipeline version
    // spilled at 34+).  Lane bound: <= 4 madd terms per entry < 2^54, well
    // under the canonize limit.
    sb_vec t[17];
    for(int i = 0; i < 17; i++) t[i] = sb_zero();
    sb_vec cv = sb_zero(); int sig = 0; unsigned bw = 0;
    sb_pvec rp = (sb_pvec)np;
    for(uint64_t i = 0; i < len; i++, dp += 8){
        D2B_ACC(t, b0, dp);
        if(i) D2B_ACCB(t, b1, dp - 8);
        sb_vec k;
        D2B_HARV(t, k);
        qv_canonize(k, cv, sig);
        sb_vec npv = sb_load((sb_cpvec)rp);
        borrow_prop(rp, npv, k, bw);
    }
    sb_vec cy0, cy1;
    D2B_ACC(t, b1, dp - 8);           // block len: b1*dp_{len-1} low part
    D2B_HARV(t, cy0);                 //   (+ rotated highs already in t[1..7])
    qv_canonize(cy0, cv, sig);
    D2B_ZERO_HI(t);
    D2B_HARV(t, cy1);                 // block len+1: spill
    qv_canonize(cy1, cv, sig);
    unsigned c = bw;
    cy0 = block_addc(cy0, sb_zero(), &c);
    cy1 = block_addc(cy1, sb_zero(), &c);
    _u832 ret_; ret_.lo = cy0; ret_.hi = cy1; return ret_;
}

// division_estimate.hpp
// Quotient estimates need only the upper band of an 18x18 product.
// Keep terms i+j>=Start. With B=2^52 the omitted positive integer is
// <18*B^(Start+1); the quotient funnel starts at 52*(Start+3)+51 bits,
// so the additional under-estimate is <2^-150 quotient ulps. The exact
// remainder/correction loop remains authoritative at a rounding boundary.
template<unsigned Start,unsigned J,unsigned K=0>
[[gnu::always_inline]] inline void dc_estimate_segment(const sb_vec (&a)[3],sb_vec b,sb_vec (&lo)[(44-Start)/8],
                               sb_vec (&hi)[(44-Start)/8]) {
    constexpr unsigned first=Start-J,count=18-first,offset=8*K;
    if constexpr(offset<count){
        constexpr unsigned index=(first+offset)/8,shift=(first+offset)%8;
        // Keep the common reciprocal in registers. Re-loading every shifted
        // window costs more load/unaligned work than the removed products.
        const sb_vec x=shift?sb_alignr64(index+1<3?a[index+1]:sb_zero(),a[index],shift):a[index];
        lo[K]=sb_madd52lo(lo[K],x,b);hi[K]=sb_madd52hi(hi[K],x,b);
    }
    if constexpr(K+1<(44-Start)/8)dc_estimate_segment<Start,J,K+1>(a,b,lo,hi);
}
template<unsigned Start,unsigned J>
[[gnu::always_inline]] inline void dc_estimate_row(const sb_vec (&a)[3],const sb_limb *b,sb_vec (&lo)[(44-Start)/8],
                           sb_vec (&hi)[(44-Start)/8]) {
    if constexpr(J<=Start && Start-J<18){
        dc_estimate_segment<Start,J>(a,sb_set1_64(b[J]),lo,hi);
    }else if constexpr(J>Start){
        static_assert(Start==16 && (J==17 || J==18));
        constexpr unsigned shift=8-(J-Start);
        const sb_vec y=sb_set1_64(b[J]);sb_vec l[3],h[3];
        for(unsigned k=0;k<3;++k){
            l[k]=sb_madd52lo(sb_zero(),a[k],y);h[k]=sb_madd52hi(sb_zero(),a[k],y);
        }
        lo[0]=sb_add(lo[0],sb_alignr64(l[0],sb_zero(),shift));
        hi[0]=sb_add(hi[0],sb_alignr64(h[0],sb_zero(),shift));
        for(unsigned k=1;k<3;++k){
            lo[k]=sb_add(lo[k],sb_alignr64(l[k],l[k-1],shift));
            hi[k]=sb_add(hi[k],sb_alignr64(h[k],h[k-1],shift));
        }
    }
}
template<unsigned Start,size_t... J>
inline void dc_estimate_upper_impl(sb_limb *out,const sb_limb *a,const sb_limb *b,std::index_sequence<J...>) {
    static_assert(Start==16 || Start==24 || Start==28);
    const sb_vec common[3]={sb_load((sb_cpvec)a),sb_load((sb_cpvec)(a+8)),sb_load((sb_cpvec)(a+16),3)};
    sb_vec lo[(44-Start)/8]{},hi[(44-Start)/8]{};
    (dc_estimate_row<Start,J>(common,b,lo,hi),...);
    sb_vec previous=sb_zero();
    for(unsigned k=0;k<(44-Start)/8;++k){
        sb_store((sb_pvec)(out+Start+8*k),sb_add(lo[k],sb_alignr64(hi[k],previous,7)));
        previous=hi[k];
    }
}
template<unsigned Start,unsigned InputDigits=18>
inline void dc_estimate_upper(sb_limb *out,const sb_limb *a,const sb_limb *b) {
    static_assert(InputDigits==18 || InputDigits==19);
    dc_estimate_upper_impl<Start>(out,a,b,std::make_index_sequence<InputDigits>{});
}

#undef QV_INLINE

}  // namespace sbn4::fp::qv::blk
