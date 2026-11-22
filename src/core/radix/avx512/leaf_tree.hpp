// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include "common/algo.hpp"
#include "common/frame.hpp"
#include "core/radix/geometry.hpp"
#include <array>
#include <utility>
namespace sbn4::core::radix::leaf_detail {
// A right split omits all columns below its two guard digits. Their carry
// into those digits is < 64*2^52, hence the requested integer window is at
// most one below its exact value. Each retained node has >=16 guard bits
// beyond its last overlap digit. The sum of all local errors is <1 there.
inline void block_product(__m512i *out,unsigned right,const __m512i *x,unsigned n,
                          const FractionBlockPlan &p,unsigned level){
    const auto zero=_mm512_setzero_si512(),mask=_mm512_set1_epi64((uint64_t(1)<<52)-1);
    const unsigned lo=n-right,first=lo>1?lo-2:0;
    auto carry=zero;
    for(unsigned col=first;col<n;++col){
        __m512i low4[4]{carry,zero,zero,zero},high4[4]{zero,zero,zero,zero};
        unsigned j=p.begin[level];const unsigned end=sbn4::algo::min(col+1,p.end[level]);
        // Four independent accumulators hide IFMA latency on both issue
        // pipes. Each column's total remains below 64*2^52.
        for(;j+4<=end;j+=4){
            #pragma clang loop unroll(full)
            for(unsigned k=0;k<4;++k){
                const auto c=_mm512_set1_epi64(p.power[level][j+k]),v=_mm512_load_si512(x+col-j-k);
                low4[k]=_mm512_madd52lo_epu64(low4[k],v,c);high4[k]=_mm512_madd52hi_epu64(high4[k],v,c);
            }
        }
        auto low=_mm512_add_epi64(_mm512_add_epi64(low4[0],low4[1]),_mm512_add_epi64(low4[2],low4[3]));
        auto high=_mm512_add_epi64(_mm512_add_epi64(high4[0],high4[1]),_mm512_add_epi64(high4[2],high4[3]));
        for(;j<end;++j){const auto c=_mm512_set1_epi64(p.power[level][j]),v=_mm512_load_si512(x+col-j);
            low=_mm512_madd52lo_epu64(low,v,c);high=_mm512_madd52hi_epu64(high,v,c);}
        carry=_mm512_add_epi64(high,_mm512_srli_epi64(low,52));
        if(col>=lo)_mm512_store_si512(out+col-lo,_mm512_and_si512(low,mask));
    }
}
template<unsigned N>[[gnu::noinline]]
void block_terminal(uint64_t *out,const __m512i *input,uint64_t radix){
    __m512i x[N];const auto zero=_mm512_setzero_si512(),b=_mm512_set1_epi64(radix),mask=_mm512_set1_epi64((uint64_t(1)<<52)-1);
    #pragma clang loop unroll(full)
    for(unsigned j=0;j<N;++j)x[j]=_mm512_load_si512(input+j);
    #pragma clang loop unroll(full)
    for(unsigned r=0;r<9;++r){auto high=zero,carry=zero;
        #pragma clang loop unroll(full)
        for(unsigned j=0;j<N;++j){auto low=_mm512_madd52lo_epu64(high,x[j],b);
            high=_mm512_madd52hi_epu64(zero,x[j],b);low=_mm512_add_epi64(low,carry);
            carry=_mm512_srli_epi64(low,52);x[j]=_mm512_and_si512(low,mask);}
        _mm512_store_si512(out+8*r,_mm512_add_epi64(high,carry));
    }
}
// r[u] = lane u's qwords 0..7 -> r[k] = qword k of lanes 0..7.
inline void transpose8x8(__m512i r[8]) noexcept {
    __m512i a[8],b[8];
    for(unsigned i=0;i<4;++i){a[2*i]=_mm512_unpacklo_epi64(r[2*i],r[2*i+1]);      // lanes 2i, 2i+1: qwords 0 2 4 6
        a[2*i+1]=_mm512_unpackhi_epi64(r[2*i],r[2*i+1]);}                         // qwords 1 3 5 7
    const auto lo=_mm512_setr_epi64(0,1,8,9,4,5,12,13),hi=_mm512_setr_epi64(2,3,10,11,6,7,14,15);
    for(unsigned h=0;h<2;++h){const unsigned s=4*h;   // lanes 4h..4h+3
        b[s]=_mm512_permutex2var_epi64(a[s],lo,a[s+2]);b[s+1]=_mm512_permutex2var_epi64(a[s],hi,a[s+2]);       // qwords {0,4} {2,6}
        b[s+2]=_mm512_permutex2var_epi64(a[s+1],lo,a[s+3]);b[s+3]=_mm512_permutex2var_epi64(a[s+1],hi,a[s+3]);}  // {1,5} {3,7}
    const auto first=_mm512_setr_epi64(0,1,2,3,8,9,10,11),second=_mm512_setr_epi64(4,5,6,7,12,13,14,15);
    r[0]=_mm512_permutex2var_epi64(b[0],first,b[4]);r[4]=_mm512_permutex2var_epi64(b[0],second,b[4]);
    r[2]=_mm512_permutex2var_epi64(b[1],first,b[5]);r[6]=_mm512_permutex2var_epi64(b[1],second,b[5]);
    r[1]=_mm512_permutex2var_epi64(b[2],first,b[6]);r[5]=_mm512_permutex2var_epi64(b[2],second,b[6]);
    r[3]=_mm512_permutex2var_epi64(b[3],first,b[7]);r[7]=_mm512_permutex2var_epi64(b[3],second,b[7]);
}
inline void block_subtree(uint64_t *out,const __m512i *x,unsigned n,unsigned fragments,
                          const DigitPlan &dp,const FractionBlockPlan &p,frame &space){
    if(fragments==1){const unsigned keep=sbn4::algo::min(n,p.precision[1]);x+=n-keep;
        #define LEAF_CASE(N) case N:block_terminal<N>(out,x,dp.b8);break;
        switch(keep){LEAF_CASE(1) LEAF_CASE(2) LEAF_CASE(3) LEAF_CASE(4) LEAF_CASE(5)
            LEAF_CASE(6) LEAF_CASE(7) LEAF_CASE(8) LEAF_CASE(9) LEAF_CASE(10)
            default:SBN4_INVARIANT(false, "block tree terminal precision");}
        #undef LEAF_CASE
        return;
    }
    const unsigned left=fragments/2,right=fragments-left,level=left-1;
    {
        frame_scope mark(space);const unsigned rn=sbn4::algo::min(n,p.precision[right]);
        auto *value=space.take<__m512i>(rn);
        block_product(value,rn,x,n,p,level);
        block_subtree(out+72*left,value,rn,right,dp,p,space);
    }
    const unsigned ln=sbn4::algo::min(n,p.precision[left]);
    block_subtree(out,x+n-ln,ln,left,dp,p,space);
}
}
namespace sbn4::core::radix {
namespace leaf_detail {
template<unsigned Base>constexpr FractionBlockPlan make_fraction_block_plan(){
    FractionBlockPlan p{};
    if constexpr(Base>=3&&Base<64&&(Base&(Base-1))){
        for(unsigned f=1;f<=16;++f)p.precision[f]=unsigned((
            uint64_t((__uint128_t(log2_floor_q56[Base]+1)*(64*f+8))>>56)+2+guard_bits+51)/52);
        uint64_t value[64]{1};unsigned exponent=0;
        for(unsigned k=0;k<8;++k){
            for(;exponent<64u*(k+1);++exponent){uint64_t carry=0;
                for(unsigned j=0;j<64;++j){const uint64_t v=value[j]*Base+carry;
                    value[j]=v&((uint64_t(1)<<52)-1);carry=v>>52;}}
            for(unsigned j=0;j<64;++j)p.power[k][j]=value[j];
            while(p.begin[k]<64&&!p.power[k][p.begin[k]])++p.begin[k];
            p.end[k]=64;while(p.end[k]>p.begin[k]&&!p.power[k][p.end[k]-1])--p.end[k];
        }
    }
    return p;
}
template<unsigned Base>inline constexpr auto fraction_block_constant=make_fraction_block_plan<Base>();
template<size_t... Bases>constexpr auto block_constant_directory(std::index_sequence<Bases...>){
    return std::array<const FractionBlockPlan *,sizeof...(Bases)>{&fraction_block_constant<Bases>...};
}
inline constexpr auto block_constants=block_constant_directory(std::make_index_sequence<65>{});
inline constexpr size_t block_constant_bytes=sizeof(block_constants)+65*sizeof(FractionBlockPlan);
}
const FractionBlockPlan &fraction_block_plan(unsigned base) noexcept {
    SBN4_REQUIRE(base>=3&&base<64&&(base&(base-1)), "block tree base");
    return *leaf_detail::block_constants[base];
}
size_t fraction_block_tree_scratch_bytes(unsigned limbs,unsigned fragments) noexcept {
    // Root fraction plus at most four live right-child fractions. The
    // output-word matrix survives the recursion.
    const size_t n=(64*limbs+51)/52;
    return 64*(9*fragments+5*n+8)+64*(limbs+2);   // and the transposed limbs
}
void emit_fraction_block_tree(const FractionBlock *blocks,unsigned count,const DigitPlan &dp,
                              const FractionBlockPlan &p,frame &space) noexcept {
    SBN4_REQUIRE(count&&count<=8, "block tree lanes");
    const unsigned limbs=blocks[0].limbs,fragments=blocks[0].fragments,n=(64*limbs+51)/52;
    SBN4_REQUIRE(limbs&&limbs<=fraction_block_tree_limbs&&fragments&&fragments<=16, "block tree shape");
    for(unsigned u=1;u<count;++u)SBN4_REQUIRE(blocks[u].limbs==limbs&&blocks[u].fragments==fragments, "block tree homogeneous batch");
    frame_scope mark(space);auto *words=space.take<uint64_t>(72*fragments);auto *x=space.take<__m512i>(n);
    // The lanes' limbs transposed (t[w]: limb w of every lane, 8x8 qword blocks; absent lanes read zeros), then each
    // 52-bit word of every lane by two vector shifts: word j holds the bits from 64 limbs - 52 (n - j).
    auto *t=space.take<__m512i>(limbs+1);
    {
        static constexpr uint64_t zeros[fraction_block_tree_limbs]{};
        const uint64_t *src[8];
        for(unsigned u=0;u<8;++u)src[u]=u<count?blocks[u].value:zeros;
        for(unsigned w=0;w<limbs;w+=8){
            const unsigned m=sbn4::algo::min(8u,limbs-w);const __mmask8 live=__mmask8((1u<<m)-1);
            __m512i r[8];
            for(unsigned u=0;u<8;++u)r[u]=_mm512_maskz_loadu_epi64(live,src[u]+w);
            leaf_detail::transpose8x8(r);
            for(unsigned k=0;k<m;++k)_mm512_store_si512(t+w+k,r[k]);
        }
        t[limbs]=_mm512_setzero_si512();
    }
    const auto mask52=_mm512_set1_epi64((uint64_t(1)<<52)-1);
    for(unsigned j=0;j<n;++j){const int bit=int(64*limbs)-int(52*(n-j));
        const unsigned lo=bit<0?0:unsigned(bit),skip=lo-bit,word=lo/64,r=lo%64;
        auto v=_mm512_load_si512(t+word);
        if(r)v=_mm512_or_si512(_mm512_srli_epi64(v,r),_mm512_slli_epi64(_mm512_load_si512(t+word+1),64-r));
        _mm512_store_si512(x+j,_mm512_and_si512(_mm512_sll_epi64(v,_mm_cvtsi32_si128(int(skip))),mask52));
    }
    leaf_detail::block_subtree(words,x,n,fragments,dp,p,space);
    const auto radix=_mm512_set1_epi64(dp.b8),one=_mm512_set1_epi64(1),zero=_mm512_setzero_si512();
    const __mmask8 active=__mmask8((1u<<count)-1);
    for(unsigned f=fragments-1;f-->0;){const auto next=_mm512_load_si512(words+72*(f+1)),overlap=_mm512_load_si512(words+72*f+64);
        const auto plus=_mm512_add_epi64(overlap,one);
        const auto wrapped=_mm512_mask_sub_epi64(plus,_mm512_cmpeq_epi64_mask(plus,radix),plus,radix);
        // next is o, o + 1 (the left fragment one below) or o - 1 (the left exact, the right suffix one below with its
        // borrow through the true digits' zeros); all mod b^8 (docs/proofs/exact-integer.md, the block leaf)
        const auto top=_mm512_sub_epi64(radix,one);
        const __mmask8 at_zero=_mm512_cmpeq_epi64_mask(overlap,zero);
        const auto minus=_mm512_mask_mov_epi64(_mm512_sub_epi64(overlap,one),at_zero,top);
        SBN4_INVARIANT(!(active&~(_mm512_cmpeq_epi64_mask(overlap,next)|_mm512_cmpeq_epi64_mask(wrapped,next)|
                                  _mm512_cmpeq_epi64_mask(minus,next))), "block tree seam");
        // o = b^8 - 1, next = 0: the left fragment one up; o = 0, next = b^8 - 1: one down
        auto carry=__mmask8(active&_mm512_cmpeq_epi64_mask(plus,radix)&_mm512_cmpeq_epi64_mask(next,zero));
        for(unsigned r=8;carry&&r-->0;){auto value=_mm512_load_si512(words+72*f+8*r);
            value=_mm512_mask_add_epi64(value,carry,value,one);
            carry=__mmask8(carry&_mm512_cmpeq_epi64_mask(value,radix));
            value=_mm512_mask_sub_epi64(value,carry,value,radix);_mm512_store_si512(words+72*f+8*r,value);}
        auto borrow=__mmask8(active&at_zero&_mm512_cmpeq_epi64_mask(next,top));
        for(unsigned r=8;borrow&&r-->0;){auto value=_mm512_load_si512(words+72*f+8*r);
            const __mmask8 was_zero=_mm512_cmpeq_epi64_mask(value,zero);
            value=_mm512_mask_mov_epi64(_mm512_mask_sub_epi64(value,borrow,value,one),borrow&was_zero,top);
            borrow=__mmask8(borrow&was_zero);_mm512_store_si512(words+72*f+8*r,value);}
    }
    const leaf_detail::Emitter emit(dp);
    if(count<4){
        // For short batches put the eight words of one fragment in SIMD
        // lanes, so byte emission has no inactive lanes or transpose.
        const auto index=_mm512_setr_epi64(0,8,16,24,32,40,48,56);
        for(unsigned f=0;f<fragments;++f)for(unsigned u=0;u<count;++u)
            _mm512_storeu_si512(blocks[u].output+64*f,emit(_mm512_i64gather_epi64(index,words+72*f+u,8)));
    }else for(unsigned f=0;f<fragments;++f){__m512i digits[8];
        for(unsigned r=0;r<8;++r)digits[r]=emit(_mm512_load_si512(words+72*f+8*r));
        leaf_detail::transpose(digits);
        for(unsigned u=0;u<count;++u)_mm512_storeu_si512(blocks[u].output+64*f,digits[u]);
    }
    for(unsigned u=0;u<count;++u){*blocks[u].first=words[u];*blocks[u].overlap=words[72*(fragments-1)+64+u];}
}
}
