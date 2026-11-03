// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// The digit emitter (eight words -> 64 bytes) and the 8x8 word transpose of the leaves (libsbn v3
// src/kernels/x86v4ifma/radix_leaf_group.hpp, without its fragment-group emitter).
#include "core/radix/leaf.hpp"
#include <immintrin.h>
#include "core/radix/avx512/leaf_decimal.hpp"
namespace sbn4::core::radix::leaf_detail {
[[gnu::always_inline]] inline void transpose(__m512i (&x)[8]) {
    const __m512i a0=_mm512_unpacklo_epi64(x[0],x[1]),a1=_mm512_unpackhi_epi64(x[0],x[1]);
    const __m512i a2=_mm512_unpacklo_epi64(x[2],x[3]),a3=_mm512_unpackhi_epi64(x[2],x[3]);
    const __m512i a4=_mm512_unpacklo_epi64(x[4],x[5]),a5=_mm512_unpackhi_epi64(x[4],x[5]);
    const __m512i a6=_mm512_unpacklo_epi64(x[6],x[7]),a7=_mm512_unpackhi_epi64(x[6],x[7]);
    const __m512i b0=_mm512_shuffle_i64x2(a0,a2,0x44),b1=_mm512_shuffle_i64x2(a1,a3,0x44);
    const __m512i b2=_mm512_shuffle_i64x2(a0,a2,0xee),b3=_mm512_shuffle_i64x2(a1,a3,0xee);
    const __m512i b4=_mm512_shuffle_i64x2(a4,a6,0x44),b5=_mm512_shuffle_i64x2(a5,a7,0x44);
    const __m512i b6=_mm512_shuffle_i64x2(a4,a6,0xee),b7=_mm512_shuffle_i64x2(a5,a7,0xee);
    x[0]=_mm512_shuffle_i64x2(b0,b4,0x88);x[1]=_mm512_shuffle_i64x2(b1,b5,0x88);
    x[2]=_mm512_shuffle_i64x2(b0,b4,0xdd);x[3]=_mm512_shuffle_i64x2(b1,b5,0xdd);
    x[4]=_mm512_shuffle_i64x2(b2,b6,0x88);x[5]=_mm512_shuffle_i64x2(b3,b7,0x88);
    x[6]=_mm512_shuffle_i64x2(b2,b6,0xdd);x[7]=_mm512_shuffle_i64x2(b3,b7,0xdd);
}
struct Emitter {
    __m512i m4,m2,b4,b2,m1,b1,table;
    __m128i s4,s2,s1;
    bool decimal,identity,ascii;
    explicit Emitter(const DigitPlan &p):m4(_mm512_set1_epi64(p.m4)),m2(_mm512_set1_epi64(p.m2)),
      b4(_mm512_set1_epi64(p.b4)),b2(_mm512_set1_epi64(p.b2)),m1(_mm512_set1_epi16(p.m1)),
      b1(_mm512_set1_epi16(p.base)),table(_mm512_loadu_si512(p.encode)),
      s4(_mm_cvtsi32_si128(p.s4)),s2(_mm_cvtsi32_si128(p.s2)),s1(_mm_cvtsi32_si128(p.s1)),
      decimal(p.base==10),identity(p.identity),ascii(p.decimal_ascii){}
    [[gnu::always_inline]] inline __m512i operator()(__m512i x)const {
        if(decimal){const auto d=decimal_detail::emit_words(x);
            return ascii?_mm512_add_epi8(d,_mm512_set1_epi8('0')):identity?d:_mm512_permutexvar_epi8(d,table);}
        const __m512i z=_mm512_setzero_si512();
        const auto a=_mm512_srl_epi64(_mm512_madd52hi_epu64(z,x,m4),s4);
        const auto b=_mm512_sub_epi64(x,_mm512_mullo_epi64(a,b4));
        const auto qa=_mm512_srl_epi64(_mm512_madd52hi_epu64(z,a,m2),s2);
        const auto ra=_mm512_sub_epi64(a,_mm512_mullo_epi64(qa,b2));
        const auto qb=_mm512_srl_epi64(_mm512_madd52hi_epu64(z,b,m2),s2);
        const auto rb=_mm512_sub_epi64(b,_mm512_mullo_epi64(qb,b2));
        const auto y=_mm512_or_si512(_mm512_or_si512(qa,_mm512_slli_epi64(ra,16)),
                                    _mm512_or_si512(_mm512_slli_epi64(qb,32),_mm512_slli_epi64(rb,48)));
        const auto q=_mm512_srl_epi16(_mm512_mulhi_epu16(y,m1),s1);
        const auto r=_mm512_sub_epi16(y,_mm512_mullo_epi16(q,b1));
        const auto digits=_mm512_or_si512(q,_mm512_slli_epi16(r,8));
        return identity?digits:_mm512_permutexvar_epi8(digits,table);
    }
};
}
