/* SPDX-License-Identifier: LGPL-3.0-or-later
 * Ported from libsbn v3 src/backend/ntt_p48/flat.hpp: namespace, include paths, checks and the frame adapter. */
#pragma once
#ifdef CR_FLAT_PROFILE
#include "common/algo.hpp"
#include <time.h>
#define FLAT_STAMP(n) do{if(c.phase){timespec t{};clock_gettime(CLOCK_MONOTONIC,&t);stamp[n]=uint64_t(t.tv_sec)*1000000000+t.tv_nsec;}}while(0)
#else
#define FLAT_STAMP(n) do{}while(0)
#endif
/* Flat in-cache recipe, over the same x^8 coefficient vectors as the
 * Bailey kernels. Only completed integer-coefficient vectors are packed. */
namespace sbn4::ntt48::SBN4_P48_NS {
// Decode once for all primes (flat_decode_all) when the operands no longer stay in the L3 between primes: one
// read of each operand, its packed residues written and read back per prime, instead of NP reads. A/B 2026-10-23
// (bench/runs/2026-10-23_ntt48port, ab_dec): balanced mul 0.90-0.94 and sqr 0.92-0.97 from 1.5M limbs (np6..10,
// packed A and fold rings too); 0.96-1.03 at 0.55M-1.3M and 1.017 / 1.011 with 5 primes at 1.7M.
inline constexpr size_t flat_decode_once_limbs=2800000;
inline bool flat_decode_once(const Plan &g){
    if constexpr(CR_FLAT_DECODE_ONCE==0)return false;
    if(g.T<=88)return false;
    if constexpr(CR_FLAT_DECODE_ONCE==1)return true;
    return NP>=6 && g.an+g.yn>=flat_decode_once_limbs;
}
// A's spectrum packed to 48-byte slots (one transform buffer instead of two): only with the decode-once sizes.
// A/B 2026-10-23 (ab_packa, ab_packa2) against the v3 rule (8 primes from M2 = 32768, 10 from 16384): 8 and 10
// primes 0.95-0.99 at 0.3M-1M with two buffers; 6, 7, 9 primes packed 0.97-0.98 at 2M-3M, 1.01-1.05 below 1M.
inline bool flat_packa_active(const Plan &g){
    if constexpr(CR_FLAT_PACKA==0)return false;
    if constexpr(CR_FLAT_PACKA==1)return true;
    return flat_decode_once(g);
}
inline bool flat_spread_active(const Plan &g,unsigned workers){
    return CR_FLAT_PRIME_SPREAD && workers==16 && (NP==8 || NP==10) && g.M2>=16384;
}
struct FlatConstants {Dec a{},b{};};
struct FlatCtx {
    const Plan *pl=nullptr;const Primes *primes=nullptr;const FlatConstants *constants=nullptr;
    const uint64_t *a[2]{},*b[2]{};size_t an[2]{},bn[2]{};
    size_t lead_b=0,total_b=0;      // v4, the middle product: b[0] decoded as b[0] * B^lead_b over total_b limbs
    const V *cached[2][NP]{};
    bool packed_cache[2]{},packed_output=false;
    uint8_t *output[NP]{};
    bool output_work=false; // each output plane has an unpacked M2+16 backing span
    bool decoded=false;             // flat_decode_all ran: output[q] holds a's residues at slot 0, b's at bslot
    bool packa=false;               // A's spectrum packed into its output plane (one transform buffer) at any size
    size_t bslot=0;
    const uint64_t *k[2]{},*rec[2]{};
    PassCounts *counts=nullptr;
#ifdef CR_FLAT_PROFILE
    uint64_t (*phase)[8]=nullptr;
#endif
};
inline size_t flat_input_vectors(size_t limbs,int T){return ((limbs*64+T-1)/T+7)/8;}
// The wide codec's decode (Dec::t8) of the vectors whose W 64-byte windows lie inside the operand, NPC pieces each,
// with every constant in a register: dec1q loops over d.npc and reloads its permutes, masks and multipliers per
// vector (112 instructions per vector at T = 128, IPC 4, 15 % of a 2^20-limb Flat product). Same arithmetic, so the
// residues are bit-identical. Returns the vectors decoded, a prefix.
// v4: vectors [lo, hi) of src * B^lead (hi 0: the prefix whose windows lie inside the operand), to dst[nv - 1 - v]
// lane-reversed when reversed (the middle product's long operand).
template<int NPC,int W>
inline size_t flat_decode_wide(V *dst,const uint64_t *src,size_t limbs,const Dec &d,size_t nv,unsigned q,size_t lead=0,
                               bool reversed=false,size_t lo=0,size_t hi=0){
    const size_t step=d.TB8/64,reads=8*W;
    const size_t main=hi?hi:limbs>=reads?sbn4::algo::min(nv,(limbs-reads)/step+1):0;
    const V reverse=_mm512_setr_epi64(7,6,5,4,3,2,1,0);
    V ia[NPC],ib[NPC],ic[NPC],cw[NPC];__mmask64 ma[NPC],mb[NPC],mc[NPC];
    for(int k=0;k<NPC;++k){ia[k]=d.pa_idx[k];ib[k]=d.pb_idx[k];ma[k]=d.pa_msk[k];mb[k]=d.pb_msk[k];cw[k]=d.vCw[k][q];
#if CR_NP>8
        ic[k]=d.fourth.index[k];mc[k]=d.fourth.mask[k];
#else
        ic[k]=_mm512_setzero_si512();mc[k]=0;
#endif
    }
    const V J=d.vJ[q],P=d.vP[q],M=vset(M52);const bool lazy=d.lazy;
    for(size_t v=lo;v<main;++v){
        const uint64_t *in=src+v*step-lead;
        const V L0=_mm512_loadu_si512(in),L1=_mm512_loadu_si512(in+8);
        const V L2=W>2?_mm512_loadu_si512(in+16):L0,L3=W>3?_mm512_loadu_si512(in+24):L0;
        V lo=_mm512_setzero_si512(),hi=lo;
        for(int k=0;k<NPC;++k){
            V pc=_mm512_maskz_permutex2var_epi8(ma[k],L0,ia[k],L1);
            if constexpr(W>2)pc=_mm512_or_si512(pc,_mm512_maskz_permutex2var_epi8(mb[k],L1,ib[k],L2));
            if constexpr(W>3)pc=_mm512_or_si512(pc,_mm512_maskz_permutex2var_epi8(mc[k],L2,ic[k],L3));
            lo=_mm512_madd52lo_epu64(lo,pc,cw[k]);hi=_mm512_madd52hi_epu64(hi,pc,cw[k]);
        }
        const V r=redc(lo,hi,J,P,M),x=lazy?r:shp(r,P);
        if(reversed)dst[nv-1-v]=_mm512_permutexvar_epi64(reverse,x);else dst[v]=x;
    }
    return main;
}
inline size_t flat_decode_wide(V *dst,const uint64_t *src,size_t limbs,const Dec &d,size_t nv,unsigned q,size_t lead=0,
                               bool reversed=false,size_t lo=0,size_t hi=0){
    const int w=d.TB8>8*192?4:d.TB8>8*128?3:2;
    switch(d.npc*8+w){
    case 2*8+2:return flat_decode_wide<2,2>(dst,src,limbs,d,nv,q,lead,reversed,lo,hi);
    case 3*8+2:return flat_decode_wide<3,2>(dst,src,limbs,d,nv,q,lead,reversed,lo,hi);
    case 3*8+3:return flat_decode_wide<3,3>(dst,src,limbs,d,nv,q,lead,reversed,lo,hi);
    case 4*8+3:return flat_decode_wide<4,3>(dst,src,limbs,d,nv,q,lead,reversed,lo,hi);
#if CR_NP>8
    case 5*8+4:return flat_decode_wide<5,4>(dst,src,limbs,d,nv,q,lead,reversed,lo,hi);
#endif
    default:return 0;
    }
}
// v4: lead zero limbs below src and total limbs in all (0: lead + limbs) for the middle product's long operand
// (instance.hpp query_middle): the operand src * B^lead, decoded over total limbs, those past lead + limbs zero.
inline void flat_decode(V *dst,const uint64_t *src,size_t limbs,const Dec &d,const Plan &g,unsigned q,bool reversed=false,
                        size_t lead=0,size_t total=0){
    if(!total)total=lead+limbs;
    const size_t reads=g.T>192?32:g.T>128?24:16,nv=flat_input_vectors(total,g.T);
    const V reverse=_mm512_setr_epi64(7,6,5,4,3,2,1,0);
    // The wide codec on the source vectors whose windows lie inside the operand: [wlo, whi) (a prefix without a lead)
    size_t wlo=0,whi=0;
    if(d.t8){
        const size_t step=d.TB8/64,wreads=8*size_t(d.TB8>8*192?4:d.TB8>8*128?3:2);
        wlo=(lead+step-1)/step;
        whi=limbs+lead>=wreads?sbn4::algo::min(nv,(limbs+lead-wreads)/step+1):0;
        if(whi<=wlo || !flat_decode_wide(dst,src,limbs,d,nv,q,lead,reversed,wlo,whi))wlo=whi=0;   // 0: no wide form
    }
    for(size_t v=0;v<nv;++v){const size_t sv=reversed?nv-1-v:v;if(sv>=wlo && sv<whi)continue;
        const size_t offset=(sv*g.T)/8;
        if(offset>=lead+limbs){dst[v]=_mm512_setzero_si512();continue;}
        alignas(64) uint64_t padded[40];const uint64_t *in;
        if(offset>=lead && offset-lead+reads<=limbs)in=src+(offset-lead);
        else {memset(padded,0,sizeof padded);
            for(size_t k=0;k<reads;++k)if(offset+k>=lead && offset+k-lead<limbs)padded[k]=src[offset+k-lead];in=padded;}
        const V value=dec1q(d,in,q,int((sv*g.T%8)/4));dst[v]=reversed?_mm512_permutexvar_epi64(reverse,value):value;
    }
    const size_t e=g.M2/8;
    // Mode 2 preserves the streaming write warmup for every block that the
    // top forward pass will overwrite, but never touches dead output blocks.
    const size_t used=CR_FLAT_TRIM_ZERO==2 && g.lbv>nv?g.lbv:nv;
    const size_t zero_end=CR_FLAT_TRIM_ZERO && !reversed && !g.full && g.M2>CR_BLK_MIN?((used+e-1)/e)*e:g.M2;
    for(size_t v=nv;v<zero_end;++v)dst[v]=_mm512_setzero_si512();
}
inline size_t flat_zero_end(const Plan &g,size_t nv){
    const size_t e=g.M2/8,used=CR_FLAT_TRIM_ZERO==2 && g.lbv>nv?g.lbv:nv;
    return CR_FLAT_TRIM_ZERO && !g.full && g.M2>CR_BLK_MIN?((used+e-1)/e)*e:g.M2;
}
/* Decode once for every prime (owner 2026-10-23): the wide codec's window loads and byte permutes are the same
 * for all primes, only the multipliers and the REDC differ. Vector v's NP residues go, canonical and packed to 48
 * bytes, to slot slot0 + v of plane[q]; four slots leave as three whole lines (streamed when `stream`). With
 * T ≈ 24·NP the planes take about twice the input: one read of the operand and two of writes, then each prime
 * reads its plane back (flat_unpack), instead of NP reads of the operand. slot0 % 4 == 0, planes 64-byte aligned.
 * Returns the end of the vectors done, a multiple of 4.
 * v4 (the middle product's long operand): src * B^lead, the vectors from lo (a multiple of 4, the first whose window
 * starts at or above lead) on. */
template<int NPC,int W>
inline size_t flat_decode_all_wide(uint8_t *const *plane,size_t slot0,const uint64_t *src,size_t limbs,const Dec &d,
                                   size_t nv,bool stream,size_t lead=0,size_t lo=0){
    const size_t step=d.TB8/64,reads=8*W;
    const size_t main=(limbs+lead>=reads?sbn4::algo::min(nv,(limbs+lead-reads)/step+1):0)&~size_t(3);
    V ia[NPC],ib[NPC],ic[NPC];__mmask64 ma[NPC],mb[NPC],mc[NPC];
    for(int k=0;k<NPC;++k){ia[k]=d.pa_idx[k];ib[k]=d.pb_idx[k];ma[k]=d.pa_msk[k];mb[k]=d.pb_msk[k];
#if CR_NP>8
        ic[k]=d.fourth.index[k];mc[k]=d.fourth.mask[k];
#else
        ic[k]=_mm512_setzero_si512();mc[k]=0;
#endif
    }
    const V M=vset(M52),i0=_mm512_setr_epi64(0,1,2,3,4,5,8,9),i1=_mm512_setr_epi64(2,3,4,5,8,9,10,11),
            i2=_mm512_setr_epi64(4,5,8,9,10,11,12,13);
    const Pk52 pack=pk52_mk();
    for(size_t v=lo;v<main;v+=4){
        V pc[4][NPC];
        for(int j=0;j<4;++j){
            const uint64_t *in=src+(v+j)*step-lead;
            const V L0=_mm512_loadu_si512(in),L1=_mm512_loadu_si512(in+8);
            const V L2=W>2?_mm512_loadu_si512(in+16):L0,L3=W>3?_mm512_loadu_si512(in+24):L0;
            for(int k=0;k<NPC;++k){
                V x=_mm512_maskz_permutex2var_epi8(ma[k],L0,ia[k],L1);
                if constexpr(W>2)x=_mm512_or_si512(x,_mm512_maskz_permutex2var_epi8(mb[k],L1,ib[k],L2));
                if constexpr(W>3)x=_mm512_or_si512(x,_mm512_maskz_permutex2var_epi8(mc[k],L2,ic[k],L3));
                pc[j][k]=x;
            }
        }
        for(int q=0;q<NP;++q){
            const V J=d.vJ[q],P=d.vP[q];V s[4];
            for(int j=0;j<4;++j){
                V lo=_mm512_setzero_si512(),hi=lo;
                for(int k=0;k<NPC;++k){lo=_mm512_madd52lo_epu64(lo,pc[j][k],d.vCw[k][q]);hi=_mm512_madd52hi_epu64(hi,pc[j][k],d.vCw[k][q]);}
                s[j]=_mm512_permutexvar_epi8(pack.s48,shp(redc(lo,hi,J,P,M),P));
            }
            auto *out=reinterpret_cast<__m512i *>(plane[q]+(slot0+v)*48);
            const V l0=_mm512_permutex2var_epi64(s[0],i0,s[1]),l1=_mm512_permutex2var_epi64(s[1],i1,s[2]),
                    l2=_mm512_permutex2var_epi64(s[2],i2,s[3]);
            if(stream){_mm512_stream_si512(out,l0);_mm512_stream_si512(out+1,l1);_mm512_stream_si512(out+2,l2);}
            else {_mm512_store_si512(out,l0);_mm512_store_si512(out+1,l1);_mm512_store_si512(out+2,l2);}
        }
    }
    if(stream)_mm_sfence();
    return main;
}
// v4: lead zero limbs below src and total limbs in all (0: lead + limbs), as flat_decode (the middle product's long
// operand, natural order: the prime's unpack reverses it).
inline void flat_decode_all(uint8_t *const *plane,size_t slot0,const uint64_t *src,size_t limbs,const Dec &d,const Plan &g,bool stream,
                            size_t lead=0,size_t total=0){
    if(!total)total=lead+limbs;
    const size_t nv=flat_input_vectors(total,g.T);
    const int w=d.TB8>8*192?4:d.TB8>8*128?3:2;
    const size_t step=d.TB8/64,lo=d.t8?((lead+step-1)/step+3)&~size_t(3):0;
    size_t first=lo,end=lo;
    switch(d.npc*8+w){
    case 2*8+2:end=flat_decode_all_wide<2,2>(plane,slot0,src,limbs,d,nv,stream,lead,lo);break;
    case 3*8+2:end=flat_decode_all_wide<3,2>(plane,slot0,src,limbs,d,nv,stream,lead,lo);break;
    case 3*8+3:end=flat_decode_all_wide<3,3>(plane,slot0,src,limbs,d,nv,stream,lead,lo);break;
    case 4*8+3:end=flat_decode_all_wide<4,3>(plane,slot0,src,limbs,d,nv,stream,lead,lo);break;
#if CR_NP>8
    case 5*8+4:end=flat_decode_all_wide<5,4>(plane,slot0,src,limbs,d,nv,stream,lead,lo);break;
#endif
    default:break;
    }
    if(end<=lo)first=end=0;   // no wide range: every vector below
    const size_t reads=g.T>192?32:g.T>128?24:16;const Pk52 pack=pk52_mk();
    for(size_t v=0;v<nv;++v){if(v>=first && v<end)continue;
        const size_t offset=(v*g.T)/8;
        if(offset>=lead+limbs){for(int q=0;q<NP;++q)memset(plane[q]+(slot0+v)*48,0,48);continue;}
        alignas(64) uint64_t padded[40];const uint64_t *in;
        if(offset>=lead && offset-lead+reads<=limbs)in=src+(offset-lead);
        else {memset(padded,0,sizeof padded);
            for(size_t k=0;k<reads;++k)if(offset+k>=lead && offset+k-lead<limbs)padded[k]=src[offset+k-lead];in=padded;}
        for(int q=0;q<NP;++q){
            const V c=shp(sh2(dec1q(d,in,q,int((v*g.T%8)/4)),_mm512_add_epi64(d.vP[q],d.vP[q])),d.vP[q]);
            _mm512_mask_storeu_epi8(plane[q]+(slot0+v)*48,pack.st48,_mm512_permutexvar_epi8(pack.s48,c));
        }
    }
}
// One prime's operand back from its packed decode: nv slots from slot0, zeros to zero_end; reversed (the middle
// product's long operand): vector v from slot slot0 + nv - 1 - v, its lanes reversed.
inline void flat_unpack(V *dst,const uint8_t *plane,size_t slot0,size_t nv,size_t zero_end,bool reversed=false){
    const Pk52 pack=pk52_mk();
    if(reversed){const V rt=_mm512_setr_epi64(7,6,5,4,3,2,1,0);
        for(size_t v=0;v<nv;++v)dst[v]=_mm512_permutexvar_epi64(rt,ld52(plane+(slot0+nv-1-v)*48,pack));}
    else for(size_t v=0;v<nv;++v)dst[v]=ld52(plane+(slot0+v)*48,pack);
    for(size_t v=nv;v<zero_end;++v)dst[v]=_mm512_setzero_si512();
}
inline void flat_forward(V *x,const Plan &g,size_t live,const Prime &p,const PrimeV &pv){
    forward_prefix(x,g.M2,0,g.lbv,live,p,pv);
}
inline void flat_inverse(V *x,const Plan &g,const Prime &p,const PrimeV &pv){
    if constexpr(!CR_FLAT_TRIM_ZERO)for(size_t v=g.lbv;v<g.M2;++v)x[v]=_mm512_setzero_si512();
    // The truncated inverse: the radix-2 vdH form above fill 5/8, the blocked one below (A/B 2026-10-23,
    // bench/runs/2026-10-23_ntt48pfa on branch ntt48-pfa: vdH 0.95-0.98 at fill 0.88-0.96, 1.02-1.05 at 0.52-0.62).
    if(g.full)full<true,true,1>((uint64_t *)x,g.M2,0,p,pv,nullptr);
    else if(CR_FLAT_INVERSE==1 || g.lbv*8>g.M2*5)itft<0,1,1,true>(x,g.M2,0,g.lbv,p,pv);
    else itft_blk<true>(x,g.M2,0,g.lbv,p,pv);
}
inline void flat_pad_frequency(V *x,const Plan &g){for(size_t v=g.lbv;v<g.lbw;++v)x[v]=_mm512_setzero_si512();}
// A product plane of n slots. When all primes' planes reach flat_stream_plane_bytes the emit reads them back from
// memory, and a cached slot store first read every line for ownership (30 % of flat_product_fn at 2^20 limbs,
// IPC < 1): four 48-byte slots then leave as three whole streamed lines. A/B (bench/runs/2026-10-22_ntt48): planes of
// 13-16 MB and up 0.95-0.97, 11 MB and below +0.5 %. In place (y aliasing the plane) four slots end before y[v + 4].
inline constexpr size_t flat_stream_plane_bytes=size_t(12)<<20;
// Smaller planes stay cached for the emit: the same three whole lines per four slots with ordinary stores (2026-10-24,
// bench/runs/2026-10-24_kernels: the per-slot masked 48-byte stores were 17 % of flat_product_fn's cycles).
template<bool Stream>
inline size_t flat_store_lines(uint8_t *out,const V *y,size_t n,const Pk52 &pack,const PrimeV &pv){
    const V i0=_mm512_setr_epi64(0,1,2,3,4,5,8,9),i1=_mm512_setr_epi64(2,3,4,5,8,9,10,11),
            i2=_mm512_setr_epi64(4,5,8,9,10,11,12,13);
    size_t v=0;
    for(;v+4<=n;v+=4){
        V s[4];for(unsigned j=0;j<4;++j)s[j]=_mm512_permutexvar_epi8(pack.s48,shp(sh2(y[v+j],pv.p2),pv.p));
        auto *d=reinterpret_cast<__m512i *>(out+v*48);
        const V l0=_mm512_permutex2var_epi64(s[0],i0,s[1]),l1=_mm512_permutex2var_epi64(s[1],i1,s[2]),
                l2=_mm512_permutex2var_epi64(s[2],i2,s[3]);
        if constexpr(Stream){_mm512_stream_si512(d,l0);_mm512_stream_si512(d+1,l1);_mm512_stream_si512(d+2,l2);}
        else {_mm512_store_si512(d,l0);_mm512_store_si512(d+1,l1);_mm512_store_si512(d+2,l2);}
    }
    if constexpr(Stream)_mm_sfence();
    return v;
}
inline void flat_store_plane(uint8_t *out,const V *y,size_t n,const Pk52 &pack,const PrimeV &pv){
    size_t v=0;
    if constexpr(SLOT==48)if(!(uintptr_t(out)&63))
        v=size_t(NP)*n*SLOT>=flat_stream_plane_bytes?flat_store_lines<true>(out,y,n,pack,pv):flat_store_lines<false>(out,y,n,pack,pv);
    for(;v<n;++v)st52(out+v*SLOT,y[v],pack,pv);
}
inline void flat_prepare_fn(void *arg,uint64_t lo,uint64_t hi,int w,frame *space){
    auto &c=*static_cast<FlatCtx *>(arg);const auto &g=*c.pl;auto *x=space->template take<V>(g.M2+16);
    for(unsigned q=lo;q<hi;++q){flat_decode(x,c.a[0],c.an[0],c.constants->a,g,q);flat_forward(x,g,flat_input_vectors(c.an[0],g.T),c.primes->P[q],c.primes->V[q]);flat_pad_frequency(x,g);
        if(c.packed_output){const auto pack=pk52_mk();for(size_t v=0;v<g.lbw;++v)stslot<48>(c.output[q]+48*v,x[v],pack,c.primes->V[q]);}
        else memcpy(c.output[q],x,g.lbw*64);if(c.counts)++c.counts[w].row_forward;}
}
// Private two-product cache. Public flat spectra remain lazy64.
inline void flat_program_prepare48(void *arg,uint64_t lo,uint64_t hi,int w,frame *space){
    auto &c=*static_cast<FlatCtx *>(arg);const auto &g=*c.pl;auto *x=space->template take<V>(g.M2+16);const auto pack=pk52_mk();
    for(unsigned q=lo;q<hi;++q){
        flat_decode(x,c.a[0],c.an[0],c.constants->a,g,q);
        flat_forward(x,g,flat_input_vectors(c.an[0],g.T),c.primes->P[q],c.primes->V[q]);flat_pad_frequency(x,g);
        for(size_t v=0;v<g.lbw;++v)stslot<48>(c.output[q]+v*48,x[v],pack,c.primes->V[q]);
        if(c.counts)++c.counts[w].row_forward;
    }
}
template<bool Scaled=false>inline void flat_program_apply48(void *arg,uint64_t lo,uint64_t hi,int w,frame *space){
    auto &c=*static_cast<FlatCtx *>(arg);const auto &g=*c.pl;auto *y=space->template take<V>(g.M2+16);const auto pack=pk52_mk();
    for(unsigned q=lo;q<hi;++q){
        const auto &p=c.primes->P[q];const auto &pv=c.primes->V[q];
        // cached[] is an erased-address carrier here, selected only by the
        // private program_cache argument; it is never dereferenced as V[].
        const auto *saved=reinterpret_cast<const uint8_t *>(c.cached[0][q]);
        flat_decode(y,c.b[0],c.bn[0],c.constants->b,g,q);
        flat_forward(y,g,flat_input_vectors(c.bn[0],g.T),p,pv);flat_pad_frequency(y,g);
        for(size_t v=0;v<g.lbw;v+=8){
            V a[8];for(unsigned j=0;j<8;++j)a[j]=ldslot<48>(saved+(v+j)*48,pack);
            if constexpr(Scaled)conv8x8<true,true>(y+v,a,tower8<false>(p,v),pv,vset(c.k[0][q]),vset(c.rec[0][q]));
            else conv8x8<false,true>(y+v,a,tower8<false>(p,v),pv);
        }
        flat_inverse(y,g,p,pv);flat_pad_frequency(y,g);
        for(size_t v=0;v<g.lbw;++v)st52(c.output[q]+v*SLOT,y[v],pack,pv);
        if(c.counts){++c.counts[w].row_forward;++c.counts[w].row_inverse;c.counts[w].leaf_products+=g.lbw/8;}
    }
}
// Kind agrees with the public recipe enum: mul, square, middle, two-term MAC.
// Decoded (flat_decode_all): the plane holds both operands' residues, so A's spectrum waits in a worker span.
template<bool Scaled>
void flat_product_packed_a(FlatCtx &c,uint64_t lo,uint64_t hi,int worker,frame *space){
    const auto &g=*c.pl;V *y=space->template take<V>(g.M2+16);const Pk52 pack=pk52_mk();
    uint8_t *span=c.decoded?static_cast<uint8_t *>(space->take(g.lbw*SLOT,64)):nullptr;
    for(unsigned q=lo;q<hi;++q){
        const auto &p=c.primes->P[q];const auto &pv=c.primes->V[q];auto *saved=span?span:c.output[q];
#ifdef CR_FLAT_PROFILE
        uint64_t stamp[9]{};
#endif
        const size_t na=flat_input_vectors(c.an[0],g.T),nb=flat_input_vectors(c.bn[0],g.T);
        FLAT_STAMP(0);
        if(c.decoded)flat_unpack(y,c.output[q],0,na,flat_zero_end(g,na));else flat_decode(y,c.a[0],c.an[0],c.constants->a,g,q);
        FLAT_STAMP(1);flat_forward(y,g,na,p,pv);flat_pad_frequency(y,g);FLAT_STAMP(2);
        if(span && SLOT==48){   // four slots as three whole cached lines (the span is 64-byte aligned)
            const V i0=_mm512_setr_epi64(0,1,2,3,4,5,8,9),i1=_mm512_setr_epi64(2,3,4,5,8,9,10,11),
                    i2=_mm512_setr_epi64(4,5,8,9,10,11,12,13);
            size_t v=0;
            for(;v+4<=g.lbw;v+=4){
                V s[4];for(unsigned j=0;j<4;++j)s[j]=_mm512_permutexvar_epi8(pack.s48,shp(sh2(y[v+j],pv.p2),pv.p));
                auto *d=reinterpret_cast<__m512i *>(span+v*48);
                _mm512_store_si512(d,_mm512_permutex2var_epi64(s[0],i0,s[1]));
                _mm512_store_si512(d+1,_mm512_permutex2var_epi64(s[1],i1,s[2]));
                _mm512_store_si512(d+2,_mm512_permutex2var_epi64(s[2],i2,s[3]));
            }
            for(;v<g.lbw;++v)st52(span+v*SLOT,y[v],pack,pv);
        }else for(size_t v=0;v<g.lbw;++v)st52(saved+v*SLOT,y[v],pack,pv);
        FLAT_STAMP(3);
        if(c.decoded)flat_unpack(y,c.output[q],c.bslot,nb,flat_zero_end(g,nb));else flat_decode(y,c.b[0],c.bn[0],c.constants->b,g,q);
        FLAT_STAMP(4);flat_forward(y,g,nb,p,pv);flat_pad_frequency(y,g);FLAT_STAMP(5);
        for(size_t v=0;v<g.lbw;v+=8){V a[8];for(unsigned j=0;j<8;++j)a[j]=ld52(saved+(v+j)*SLOT,pack);
            conv8x8<Scaled,true>(y+v,a,tower8<false>(p,v),pv,Scaled?vset(c.k[0][q]):V{},Scaled?vset(c.rec[0][q]):V{});}
        FLAT_STAMP(6);flat_inverse(y,g,p,pv);for(size_t v=g.lbv;v<g.lbw;++v)y[v]=_mm512_setzero_si512();FLAT_STAMP(7);
        flat_store_plane(c.output[q],y,g.lbw,pack,pv);
        FLAT_STAMP(8);
#ifdef CR_FLAT_PROFILE
        if(c.phase)for(unsigned k=0;k<8;++k)c.phase[q][k]=stamp[k+1]-stamp[k];
#endif
        if(c.counts){c.counts[worker].row_forward+=2;++c.counts[worker].row_inverse;c.counts[worker].leaf_products+=g.lbw/8;}
    }
}
// v4 2026-10-25: the middle product (Kind 2) on a team with A's spectrum packed too, one transform buffer per rank (as
// the product's team), where flat_middle_packed (instance.hpp): on 8 ranks two buffers per rank fill the CCD's L3 from
// ~185K limbs (Flat np 8 was 1.5x the product there); A/B on 8 ranks 0.84-0.93 (bench/runs/2026-10-25_mulmid-y).
// Serially, decoded once, it was 1.006-1.011 at 2M-3.4M limbs, on fewer ranks or smaller transforms 1.02-1.08.
template<bool Scaled>
void flat_middle_packed_a(FlatCtx &c,uint64_t lo,uint64_t hi,int worker,frame *space){
    const auto &g=*c.pl;V *y=space->template take<V>(g.M2+16);const Pk52 pack=pk52_mk();
    uint8_t *span=c.decoded?static_cast<uint8_t *>(space->take(g.lbw*SLOT,64)):nullptr;
    for(unsigned q=lo;q<hi;++q){
        const auto &p=c.primes->P[q];const auto &pv=c.primes->V[q];auto *saved=span?span:c.output[q];
        const size_t na=flat_input_vectors(c.an[0],g.T);
        if(c.decoded)flat_unpack(y,c.output[q],0,na,flat_zero_end(g,na));else flat_decode(y,c.a[0],c.an[0],c.constants->a,g,q);
        flat_forward(y,g,na,p,pv);flat_pad_frequency(y,g);
        if(SLOT==48 && !(uintptr_t(saved)&63)){   // four slots as three whole cached lines
            const size_t v=flat_store_lines<false>(saved,y,g.lbw,pack,pv);
            for(size_t u=v;u<g.lbw;++u)st52(saved+u*SLOT,y[u],pack,pv);
        }else for(size_t u=0;u<g.lbw;++u)st52(saved+u*SLOT,y[u],pack,pv);
        if(c.decoded)flat_unpack(y,c.output[q],c.bslot,flat_input_vectors(c.total_b,g.T),g.M2,true);
        else flat_decode(y,c.b[0],c.bn[0],c.constants->b,g,q,true,c.lead_b,c.total_b);
        if(g.mrow_unnorm)full<false,true,1>((uint64_t *)y,g.M2,0,p,pv,nullptr);else itft<1,1,1,true>(y,g.M2,0,g.lbv,p,pv,nullptr);
        flat_pad_frequency(y,g);
        const V kc=Scaled?vset(c.k[0][q]):V{},kr=Scaled?vset(c.rec[0][q]):V{};
        for(size_t v=0;v<g.lbw;v+=8){V a[8];for(unsigned j=0;j<8;++j)a[j]=ld52(saved+(v+j)*SLOT,pack);
            conv8x8T<Scaled,true>(y+v,a,tower8<false>(p,v),pv,kc,kr);}
        for(size_t v=g.lbv;v<g.M2;++v)y[v]=_mm512_setzero_si512();
        forward_prefixT(y,g.M2,0,g.lbv,g.Zw,p,pv);
        flat_store_plane(c.output[q],y,g.Zw,pack,pv);
        if(c.counts){++c.counts[worker].row_forward;++c.counts[worker].row_mid;++c.counts[worker].row_transpose_forward;c.counts[worker].leaf_products+=g.lbw/8;}
    }
}
template<unsigned Kind,bool Scaled>
void flat_product_fn(void *arg,uint64_t lo,uint64_t hi,int w,frame *space){
    auto &c=*static_cast<FlatCtx *>(arg);const auto &g=*c.pl;const bool cached0=c.cached[0][0]!=nullptr;
    if constexpr(CR_FLAT_PACKA && Kind==0)if(!cached0 && (c.packa || flat_packa_active(g))){flat_product_packed_a<Scaled>(c,lo,hi,w,space);return;}
    if constexpr(CR_FLAT_PACKA && Kind==2)if(!cached0 && c.packa){flat_middle_packed_a<Scaled>(c,lo,hi,w,space);return;}
    V *a=cached0?nullptr:space->template take<V>(g.M2+16);
    V *temporary_y=(Kind==1 && !cached0)?a:c.output_work?nullptr:space->template take<V>(g.M2+16);
    V *a1=nullptr,*y1=nullptr;
    if constexpr(Kind==3){a1=c.cached[1][0]?nullptr:space->template take<V>(g.M2+16);y1=space->template take<V>(g.M2+16);}
    const Pk52 pack=pk52_mk();
    for(unsigned q=lo;q<hi;++q){const auto &p=c.primes->P[q];const auto &pv=c.primes->V[q];
        V *y=c.output_work?reinterpret_cast<V *>(c.output[q]):temporary_y;
#ifdef CR_FLAT_PROFILE
        uint64_t stamp[9]{};
#endif
        FLAT_STAMP(0);
        if(a){if(c.decoded){const size_t nv=flat_input_vectors(c.an[0],g.T);flat_unpack(a,c.output[q],0,nv,flat_zero_end(g,nv));}
            else flat_decode(a,c.a[0],c.an[0],c.constants->a,g,q);FLAT_STAMP(1);flat_forward(a,g,flat_input_vectors(c.an[0],g.T),p,pv);flat_pad_frequency(a,g);if(c.counts)++c.counts[w].row_forward;}
        FLAT_STAMP(2);FLAT_STAMP(3);
        const V *ap=cached0?c.cached[0][q]:a;
        if constexpr(Kind==1){if(cached0){for(size_t v=g.lbw;v<g.M2;++v)y[v]=_mm512_setzero_si512();}}
        else {
            if(Kind==0 && c.decoded){const size_t nv=flat_input_vectors(c.bn[0],g.T);flat_unpack(y,c.output[q],c.bslot,nv,flat_zero_end(g,nv));}
            else if(Kind==2 && c.decoded)flat_unpack(y,c.output[q],c.bslot,flat_input_vectors(c.total_b,g.T),g.M2,true);
            else flat_decode(y,c.b[0],c.bn[0],c.constants->b,g,q,Kind==2,c.lead_b,c.total_b);
            FLAT_STAMP(4);
            // v4: the zero-tail transpose (y is zero from lbv on: decode's zero fill past its Zv vectors)
            if constexpr(Kind==2){if(g.mrow_unnorm)full<false,true,1>((uint64_t *)y,g.M2,0,p,pv,nullptr);else itft<1,1,1,true>(y,g.M2,0,g.lbv,p,pv,nullptr);if(c.counts)++c.counts[w].row_mid;}
            else {flat_forward(y,g,flat_input_vectors(c.bn[0],g.T),p,pv);if(c.counts)++c.counts[w].row_forward;}
            flat_pad_frequency(y,g);
        }
        const V *ap1=nullptr;
        if constexpr(Kind==3){
            if(a1){flat_decode(a1,c.a[1],c.an[1],c.constants->a,g,q);flat_forward(a1,g,flat_input_vectors(c.an[1],g.T),p,pv);flat_pad_frequency(a1,g);if(c.counts)++c.counts[w].row_forward;}
            ap1=c.cached[1][q]?c.cached[1][q]:a1;
            flat_decode(y1,c.b[1],c.bn[1],c.constants->b,g,q);flat_forward(y1,g,flat_input_vectors(c.bn[1],g.T),p,pv);flat_pad_frequency(y1,g);if(c.counts)++c.counts[w].row_forward;
        }
        const V kc=Scaled?vset(c.k[0][q]):V{},kr=Scaled?vset(c.rec[0][q]):V{};
        FLAT_STAMP(5);
        for(size_t v=0;v<g.lbw;v+=8){
            V decoded[8],decoded1[8];const V *block=c.packed_cache[0]?decoded:ap+v,
                *block1=c.packed_cache[1]?decoded1:ap1?ap1+v:nullptr;
            if(c.packed_cache[0]){const auto *bytes=reinterpret_cast<const uint8_t *>(ap);
                for(unsigned j=0;j<8;++j)decoded[j]=ldslot<48>(bytes+48*(v+j),pack);block=decoded;}
            if constexpr(Kind==3)if(c.packed_cache[1]){const auto *bytes=reinterpret_cast<const uint8_t *>(ap1);
                for(unsigned j=0;j<8;++j)decoded1[j]=ldslot<48>(bytes+48*(v+j),pack);block1=decoded1;}
            if constexpr(Kind==1)if(cached0)for(unsigned j=0;j<8;++j)y[v+j]=v+j<g.lbv?block[j]:_mm512_setzero_si512();
            const V roots=tower8<false>(p,v);
            if constexpr(Kind==2)conv8x8T<Scaled>(y+v,block,roots,pv,kc,kr);
            else if constexpr(Kind==1){if(block==y+v)sq8x8<Scaled>(y+v,roots,pv,kc,kr);else conv8x8<Scaled>(y+v,block,roots,pv,kc,kr);}
            else conv8x8<Scaled>(y+v,block,roots,pv,kc,kr);
            if constexpr(Kind==3){conv8x8<Scaled>(y1+v,block1,roots,pv,Scaled?vset(c.k[1][q]):V{},Scaled?vset(c.rec[1][q]):V{});
                for(unsigned j=0;j<8;++j)y[v+j]=_mm512_add_epi64(y[v+j],y1[v+j]);}
        }
        if(c.counts)c.counts[w].leaf_products+=(g.lbw/8)*(Kind==3?2:1);
        FLAT_STAMP(6);
        // v4: the middle product's emit reads the window's Zw vectors only (EmitCtx::vlim): the transposed forward's
        // other outputs are left out and not stored. The blocked transpose of the product's forward (tft_blkT; v3's
        // radix-2 tft<1> was 1.08-1.10x of it at 2^16 slots and fill 0.57-0.70, bench/runs/2026-10-25_mulmid-u).
        if constexpr(Kind==2){for(size_t v=g.lbv;v<g.M2;++v)y[v]=_mm512_setzero_si512();forward_prefixT(y,g.M2,0,g.lbv,g.Zw,p,pv);if(c.counts)++c.counts[w].row_transpose_forward;}
        else {flat_inverse(y,g,p,pv);if(c.counts)++c.counts[w].row_inverse;}
        if constexpr(Kind!=2)for(size_t v=g.lbv;v<g.lbw;++v)y[v]=_mm512_setzero_si512();
        FLAT_STAMP(7);
        // Forward compaction is safe when y aliases output: each 48-byte
        // store ends before the next unread 64-byte coefficient vector.
        flat_store_plane(c.output[q],y,Kind==2?g.Zw:g.lbw,pack,pv);
        FLAT_STAMP(8);
#ifdef CR_FLAT_PROFILE
        if(c.phase&&!cached0)for(unsigned k=0;k<8;++k)c.phase[q][k]=stamp[k+1]-stamp[k];
#endif
    }
}

// Fused two-output MAC2 row for one prime q: decodes and forwards a0, a1 once into y0, y1, then computes both
// out0 = inv(y0 * s00 + y1 * s10) and out1 = inv(y0 * s01 + y1 * s11) in a single pointwise pass. Needs
// 3 * (g.M2 + 16) * sizeof(V) bytes in `space`.
template<bool Scaled>
void flat_mac_row_prime(const FlatCtx &c0,const FlatCtx &c1,unsigned q,int w,frame *space){
    const auto &g=*c0.pl;const auto &p=c0.primes->P[q];const auto &pv=c0.primes->V[q];
    V *y0=space->template take<V>(g.M2+16);
    V *y1=space->template take<V>(g.M2+16);
    V *t0=space->template take<V>(g.M2+16);
    const Pk52 pack=pk52_mk();
    flat_decode(y0,c0.b[0],c0.bn[0],c0.constants->b,g,q);
    flat_forward(y0,g,flat_input_vectors(c0.bn[0],g.T),p,pv);
    flat_pad_frequency(y0,g);
    flat_decode(y1,c0.b[1],c0.bn[1],c0.constants->b,g,q);
    flat_forward(y1,g,flat_input_vectors(c0.bn[1],g.T),p,pv);
    flat_pad_frequency(y1,g);
    if(c0.counts)c0.counts[w].row_forward+=2;
    const auto *b00=reinterpret_cast<const uint8_t *>(c0.cached[0][q]);
    const auto *b10=reinterpret_cast<const uint8_t *>(c0.cached[1][q]);
    const auto *b01=reinterpret_cast<const uint8_t *>(c1.cached[0][q]);
    const auto *b11=reinterpret_cast<const uint8_t *>(c1.cached[1][q]);
    const V kc0=Scaled?vset(c0.k[0][q]):V{},kr0=Scaled?vset(c0.rec[0][q]):V{};
    const V kc1=Scaled?vset(c0.k[1][q]):V{},kr1=Scaled?vset(c0.rec[1][q]):V{};
    for(size_t v=0;v<g.lbw;v+=8){
        V d0[8],d1[8],u0[8],u1[8];
        for(unsigned j=0;j<8;++j){
            u0[j]=y0[v+j];u1[j]=y1[v+j];
            d0[j]=ldslot<48>(b00+48*(v+j),pack);
            d1[j]=ldslot<48>(b10+48*(v+j),pack);
        }
        const V roots=tower8<false>(p,v);
        conv8x8<Scaled>(u0,d0,roots,pv,kc0,kr0);
        conv8x8<Scaled>(u1,d1,roots,pv,kc1,kr1);
        for(unsigned j=0;j<8;++j)t0[v+j]=_mm512_add_epi64(u0[j],u1[j]);
        for(unsigned j=0;j<8;++j){
            d0[j]=ldslot<48>(b01+48*(v+j),pack);
            d1[j]=ldslot<48>(b11+48*(v+j),pack);
        }
        conv8x8<Scaled>(y0+v,d0,roots,pv,kc0,kr0);
        conv8x8<Scaled>(y1+v,d1,roots,pv,kc1,kr1);
        for(unsigned j=0;j<8;++j)y0[v+j]=_mm512_add_epi64(y0[v+j],y1[v+j]);
    }
    flat_inverse(t0,g,p,pv);
    for(size_t v=g.lbv;v<g.lbw;++v)t0[v]=_mm512_setzero_si512();
    flat_store_plane(c0.output[q],t0,g.lbw,pack,pv);
    flat_inverse(y0,g,p,pv);
    for(size_t v=g.lbv;v<g.lbw;++v)y0[v]=_mm512_setzero_si512();
    flat_store_plane(c1.output[q],y0,g.lbw,pack,pv);
    if(c0.counts){c0.counts[w].row_inverse+=2;c0.counts[w].leaf_products+=(g.lbw/8)*4;}
}

// ---- Dual-rank-per-prime Flat execution (2 same-CCD ranks per prime q) ------------------------------------
// Decodes vectors [v_lo, v_hi) of src into dst; when do_zero is set, clears [nv, zero_end). Bit-identical to flat_decode.
inline void flat_decode_range(V *dst,const uint64_t *src,size_t limbs,const Dec &d,const Plan &g,unsigned q,
                              size_t v_lo,size_t v_hi,bool do_zero){
    const size_t reads=g.T>192?32:g.T>128?24:16,nv=flat_input_vectors(limbs,g.T);
    if(v_hi>nv)v_hi=nv;
    size_t wlo=v_lo,whi=v_lo;
    if(d.t8 && v_lo<v_hi){
        const size_t step=d.TB8/64,wreads=8*size_t(d.TB8>8*192?4:d.TB8>8*128?3:2);
        const size_t max_w=limbs>=wreads?sbn4::algo::min(nv,(limbs-wreads)/step+1):0;
        whi=sbn4::algo::min(v_hi,max_w);
        if(whi<=wlo || !flat_decode_wide(dst,src,limbs,d,nv,q,0,false,wlo,whi))wlo=whi=v_lo;
    }
    for(size_t v=v_lo;v<v_hi;++v){
        if(v>=wlo && v<whi)continue;
        const size_t offset=(v*g.T)/8;alignas(64) uint64_t padded[40];const uint64_t *in;
        if(offset+reads<=limbs)in=src+offset;
        else {memset(padded,0,sizeof padded);
            for(size_t k=0;k<reads;++k)if(offset+k<limbs)padded[k]=src[offset+k];in=padded;}
        dst[v]=dec1q(d,in,q,int((v*g.T%8)/4));
    }
    if(do_zero){
        const size_t e=g.M2/8;
        const size_t used=CR_FLAT_TRIM_ZERO==2 && g.lbv>nv?g.lbv:nv;
        const size_t zero_end=CR_FLAT_TRIM_ZERO && !g.full && g.M2>CR_BLK_MIN?((used+e-1)/e)*e:g.M2;
        for(size_t v=nv;v<zero_end;++v)dst[v]=_mm512_setzero_si512();
    }
}

struct alignas(64) FlatPairSync {
    std::atomic<uint32_t> s[2]{};
};
inline void flat_pair_sync(FlatPairSync &ps,unsigned side,uint32_t &step){
    ++step;
    ps.s[side].store(step,std::memory_order_release);
    auto &other=ps.s[side^1];
    for(unsigned k=0;other.load(std::memory_order_acquire)<step;++k){
        if(k>=64)_mm_pause();
        if(k>=(1u<<20))team::yield();
    }
}
inline void flat_store_slice(uint8_t *out,const V *y,size_t lo,size_t hi,size_t total_n,const Pk52 &pack,const PrimeV &pv){
    if(lo>=hi)return;
    const bool stream=size_t(NP)*total_n*SLOT>=flat_stream_plane_bytes;
    size_t v=lo;
    if constexpr(SLOT==48){
        if(!(uintptr_t(out+lo*48)&63)){
            const size_t n=hi-lo;
            const size_t done=stream?flat_store_lines<true>(out+lo*48,y+lo,n,pack,pv)
                                    :flat_store_lines<false>(out+lo*48,y+lo,n,pack,pv);
            v=lo+done;
        }
    }
    for(;v<hi;++v)st52(out+v*SLOT,y[v],pack,pv);
}

// Dual-rank Flat product on one prime q (side 0 and side 1 cooperate on the pair's two spans A and Y).
// Requires M2 > CR_BLK_MIN (M2 >= 128, e = M2/8 >= 16), !c.decoded, !c.output_work, (g.full || g.lbv > g.M2/2).
template<unsigned Kind,bool Scaled>
void flat_dual_prime(FlatCtx &c,unsigned q,unsigned side,V *A,V *Y,FlatPairSync &ps,uint32_t &step){
    const auto &g=*c.pl;const auto &p=c.primes->P[q];const auto &pv=c.primes->V[q];
    const Pk52 pack=pk52_mk();
    const size_t M2=g.M2,e=M2>>3,lbv=g.lbv,lbw=g.lbw;
    const V kc=Scaled?vset(c.k[0][q]):V{},kr=Scaled?vset(c.rec[0][q]):V{};

    if constexpr(Kind==0){
        if(c.cached[0][q]){
            const size_t nb=flat_input_vectors(c.bn[0],g.T),mid_nb=nb/2;
            if(side==0)flat_decode_range(Y,c.b[0],c.bn[0],c.constants->b,g,q,0,mid_nb,false);
            else flat_decode_range(Y,c.b[0],c.bn[0],c.constants->b,g,q,mid_nb,nb,true);
            flat_pair_sync(ps,side,step);
            const auto *saved=reinterpret_cast<const uint8_t *>(c.cached[0][q]);
            const size_t i0=side==0?0:e/2,i1=side==0?e/2:e;
            auto conv_cached=[&](size_t v_lo,size_t v_hi){
                for(size_t v=v_lo;v<v_hi;v+=8){
                    V a8[8];for(unsigned j=0;j<8;++j)a8[j]=ldslot<48>(saved+(v+j)*48,pack);
                    conv8x8<Scaled,true>(Y+v,a8,tower8<false>(p,v),pv,kc,kr);
                }
            };
            if(g.full){
                if(nb>M2/2)moth8<false,false,1>((uint64_t *)Y,M2,0,i0,i1,p,pv,nullptr,1);
                else colpass_fwd_range(Y,e,i0,i1,0,8,nb?int((nb+e-1)/e):1,p,pv,nullptr);
                flat_pair_sync(ps,side,step);
                const size_t k0=side==0?0:4,k1=side==0?4:8;
                for(size_t k=k0;k<k1;++k){
                    const size_t base=k*e;
                    full<false,false,1>((uint64_t *)(Y+base),e,k,p,pv,nullptr);
                    conv_cached(base,base+e);
                    full<true,true,1>((uint64_t *)(Y+base),e,k,p,pv,nullptr);
                }
                flat_pair_sync(ps,side,step);
                moth8<true,true,1>((uint64_t *)Y,M2,0,i0,i1,p,pv);
                flat_pair_sync(ps,side,step);
                const size_t mid=(lbw/2)&~size_t(3);
                flat_store_slice(c.output[q],Y,side==0?0:mid,side==0?mid:lbw,lbw,pack,pv);
                return;
            }
            const int kf_fwd=int((lbv+e-1)/e),kin=nb?int((nb+e-1)/e):1;
            colpass_fwd_range(Y,e,i0,i1,0,kf_fwd,kin,p,pv,nullptr);
            flat_pair_sync(ps,side,step);
            const size_t kf=lbv/e,rem=lbv-kf*e,mid_k=(kf+1)/2;
            if(side==0){
                for(size_t k=0;k<mid_k;++k){
                    const size_t base=k*e;
                    full<false,false,1>((uint64_t *)(Y+base),e,k,p,pv,nullptr);
                    conv_cached(base,base+e);
                    cfinv<0,1,1>(Y+base,e,k,p,pv.p,pv.p2,pv.pn,nullptr);
                }
            }else{
                for(size_t k=mid_k;k<kf;++k){
                    const size_t base=k*e;
                    full<false,false,1>((uint64_t *)(Y+base),e,k,p,pv,nullptr);
                    conv_cached(base,base+e);
                    cfinv<0,1,1>(Y+base,e,k,p,pv.p,pv.p2,pv.pn,nullptr);
                }
                if(rem){
                    const size_t base=kf*e;
                    tft_blk(Y+base,e,kf,rem,e,p,pv,nullptr);
                    for(size_t v=lbv;v<lbw;++v)Y[v]=_mm512_setzero_si512();
                    conv_cached(base,lbw);
                }
            }
            flat_pair_sync(ps,side,step);
            {
                const size_t half=rem+(e-rem)/2;
                colpass_inv<true,true>(Y,e,side==0?rem:half,side==0?half:e,0,int(kf),p,pv,nullptr);
            }
            if(rem){
                flat_pair_sync(ps,side,step);
                if(side==1)itft_blk<false>(Y+kf*e,e,kf,rem,p,pv,nullptr);
                flat_pair_sync(ps,side,step);
                const size_t half=rem/2;
                colpass_inv<true,false>(Y,e,side==0?0:half,side==0?half:rem,0,int(kf+1),p,pv,nullptr);
            }
            flat_pair_sync(ps,side,step);
            if(side==1)for(size_t v=lbv;v<lbw;++v)Y[v]=_mm512_setzero_si512();
            const size_t mid=(lbw/2)&~size_t(3);
            flat_store_slice(c.output[q],Y,side==0?0:mid,side==0?mid:lbw,lbw,pack,pv);
            return;
        }
        if(side==0){
            const size_t na=flat_input_vectors(c.an[0],g.T);
            flat_decode(A,c.a[0],c.an[0],c.constants->a,g,q);
            flat_forward(A,g,na,p,pv);
            flat_pad_frequency(A,g);
        }else{
            const size_t nb=flat_input_vectors(c.bn[0],g.T);
            flat_decode(Y,c.b[0],c.bn[0],c.constants->b,g,q);
            flat_forward(Y,g,nb,p,pv);
            flat_pad_frequency(Y,g);
        }
        flat_pair_sync(ps,side,step);
        if(g.full){
            const size_t k0=side==0?0:4,k1=side==0?4:8;
            for(size_t k=k0;k<k1;++k){
                const size_t base=k*e;
                for(size_t v=base;v<base+e;v+=8)conv8x8<Scaled>(Y+v,A+v,tower8<false>(p,v),pv,kc,kr);
                full<true,true,1>((uint64_t *)(Y+base),e,k,p,pv,nullptr);
            }
            flat_pair_sync(ps,side,step);
            moth8<true,true,1>((uint64_t *)Y,M2,0,side==0?0:e/2,side==0?e/2:e,p,pv);
            flat_pair_sync(ps,side,step);
            const size_t mid=(lbw/2)&~size_t(3);
            flat_store_slice(c.output[q],Y,side==0?0:mid,side==0?mid:lbw,lbw,pack,pv);
            return;
        }
        const size_t kf=lbv/e,rem=lbv-kf*e,mid_k=(kf+1)/2;
        if(side==0){
            for(size_t k=0;k<mid_k;++k){
                const size_t base=k*e;
                for(size_t v=base;v<base+e;v+=8)conv8x8<Scaled>(Y+v,A+v,tower8<false>(p,v),pv,kc,kr);
                cfinv<0,1,1>(Y+base,e,k,p,pv.p,pv.p2,pv.pn,nullptr);
            }
        }else{
            for(size_t k=mid_k;k<kf;++k){
                const size_t base=k*e;
                for(size_t v=base;v<base+e;v+=8)conv8x8<Scaled>(Y+v,A+v,tower8<false>(p,v),pv,kc,kr);
                cfinv<0,1,1>(Y+base,e,k,p,pv.p,pv.p2,pv.pn,nullptr);
            }
            if(rem){
                const size_t base=kf*e;
                for(size_t v=base;v<lbw;v+=8)conv8x8<Scaled>(Y+v,A+v,tower8<false>(p,v),pv,kc,kr);
            }
        }
        flat_pair_sync(ps,side,step);
        {
            const size_t half=rem+(e-rem)/2;
            colpass_inv<true,true>(Y,e,side==0?rem:half,side==0?half:e,0,int(kf),p,pv,nullptr);
        }
        if(rem){
            flat_pair_sync(ps,side,step);
            if(side==1)itft_blk<false>(Y+kf*e,e,kf,rem,p,pv,nullptr);
            flat_pair_sync(ps,side,step);
            const size_t half=rem/2;
            colpass_inv<true,false>(Y,e,side==0?0:half,side==0?half:rem,0,int(kf+1),p,pv,nullptr);
        }
        flat_pair_sync(ps,side,step);
        if(side==1)for(size_t v=lbv;v<lbw;++v)Y[v]=_mm512_setzero_si512();
        const size_t mid=(lbw/2)&~size_t(3);
        flat_store_slice(c.output[q],Y,side==0?0:mid,side==0?mid:lbw,lbw,pack,pv);
        return;
    }

    if constexpr(Kind==1){
        const size_t na=flat_input_vectors(c.an[0],g.T),mid_na=na/2;
        if(side==0)flat_decode_range(Y,c.a[0],c.an[0],c.constants->a,g,q,0,mid_na,false);
        else flat_decode_range(Y,c.a[0],c.an[0],c.constants->a,g,q,mid_na,na,true);
        flat_pair_sync(ps,side,step);
        const size_t i0=side==0?0:e/2,i1=side==0?e/2:e;
        if(g.full){
            moth8<false,false,1>((uint64_t *)Y,M2,0,i0,i1,p,pv,nullptr,1);
            flat_pair_sync(ps,side,step);
            const size_t k0=side==0?0:4,k1=side==0?4:8;
            for(size_t k=k0;k<k1;++k){
                const size_t base=k*e;
                full<false,false,1>((uint64_t *)(Y+base),e,k,p,pv,nullptr);
                for(size_t v=base;v<base+e;v+=8)sq8x8<Scaled>(Y+v,tower8<false>(p,v),pv,kc,kr);
                full<true,true,1>((uint64_t *)(Y+base),e,k,p,pv,nullptr);
            }
            flat_pair_sync(ps,side,step);
            moth8<true,true,1>((uint64_t *)Y,M2,0,i0,i1,p,pv);
            flat_pair_sync(ps,side,step);
            const size_t mid=(lbw/2)&~size_t(3);
            flat_store_slice(c.output[q],Y,side==0?0:mid,side==0?mid:lbw,lbw,pack,pv);
            return;
        }
        const int kf_fwd=int((lbv+e-1)/e),kin=int((na+e-1)/e);
        colpass_fwd_range(Y,e,i0,i1,0,kf_fwd,kin,p,pv,nullptr);
        flat_pair_sync(ps,side,step);
        const size_t kf=lbv/e,rem=lbv-kf*e,mid_k=(kf+1)/2;
        if(side==0){
            for(size_t k=0;k<mid_k;++k){
                const size_t base=k*e;
                full<false,false,1>((uint64_t *)(Y+base),e,k,p,pv,nullptr);
                for(size_t v=base;v<base+e;v+=8)sq8x8<Scaled>(Y+v,tower8<false>(p,v),pv,kc,kr);
                cfinv<0,1,1>(Y+base,e,k,p,pv.p,pv.p2,pv.pn,nullptr);
            }
        }else{
            for(size_t k=mid_k;k<kf;++k){
                const size_t base=k*e;
                full<false,false,1>((uint64_t *)(Y+base),e,k,p,pv,nullptr);
                for(size_t v=base;v<base+e;v+=8)sq8x8<Scaled>(Y+v,tower8<false>(p,v),pv,kc,kr);
                cfinv<0,1,1>(Y+base,e,k,p,pv.p,pv.p2,pv.pn,nullptr);
            }
            if(rem){
                const size_t base=kf*e;
                tft_blk(Y+base,e,kf,rem,e,p,pv,nullptr);
                for(size_t v=lbv;v<lbw;++v)Y[v]=_mm512_setzero_si512();
                for(size_t v=base;v<lbw;v+=8)sq8x8<Scaled>(Y+v,tower8<false>(p,v),pv,kc,kr);
            }
        }
        flat_pair_sync(ps,side,step);
        {
            const size_t half=rem+(e-rem)/2;
            colpass_inv<true,true>(Y,e,side==0?rem:half,side==0?half:e,0,int(kf),p,pv,nullptr);
        }
        if(rem){
            flat_pair_sync(ps,side,step);
            if(side==1)itft_blk<false>(Y+kf*e,e,kf,rem,p,pv,nullptr);
            flat_pair_sync(ps,side,step);
            const size_t half=rem/2;
            colpass_inv<true,false>(Y,e,side==0?0:half,side==0?half:rem,0,int(kf+1),p,pv,nullptr);
        }
        flat_pair_sync(ps,side,step);
        if(side==1)for(size_t v=lbv;v<lbw;++v)Y[v]=_mm512_setzero_si512();
        const size_t mid=(lbw/2)&~size_t(3);
        flat_store_slice(c.output[q],Y,side==0?0:mid,side==0?mid:lbw,lbw,pack,pv);
        return;
    }

    if constexpr(Kind==2){
        const int kf=int((lbv+e-1)/e),kout=int((g.Zw+e-1)/e);
        const int mid_k=kf/2;
        if(c.cached[0][q]){
            const auto *saved=reinterpret_cast<const uint8_t *>(c.cached[0][q]);
            auto convT_cached=[&](size_t v_lo,size_t v_hi){
                for(size_t v=v_lo;v<v_hi;v+=8){
                    V a8[8];for(unsigned j=0;j<8;++j)a8[j]=ldslot<48>(saved+(v+j)*48,pack);
                    conv8x8T<Scaled,true>(Y+v,a8,tower8<false>(p,v),pv,kc,kr);
                }
            };
            if(g.mrow_unnorm){
                if(side==0)flat_decode(Y,c.b[0],c.bn[0],c.constants->b,g,q,true,c.lead_b,c.total_b);
                flat_pair_sync(ps,side,step);
                moth8<false,true,1>((uint64_t *)Y,M2,0,side==0?0:e/2,side==0?e/2:e,p,pv,nullptr,1);
                flat_pair_sync(ps,side,step);
                if(side==0){
                    for(int k=0;k<mid_k;++k){
                        const size_t base=size_t(k)*e;
                        full<false,true,1>((uint64_t *)(Y+base),e,size_t(k),p,pv,nullptr);
                        convT_cached(base,base+e);
                        full<true,false,1>((uint64_t *)(Y+base),e,size_t(k),p,pv,nullptr);
                    }
                }else{
                    for(int k=mid_k;k<kf-1;++k){
                        const size_t base=size_t(k)*e;
                        full<false,true,1>((uint64_t *)(Y+base),e,size_t(k),p,pv,nullptr);
                        convT_cached(base,base+e);
                        full<true,false,1>((uint64_t *)(Y+base),e,size_t(k),p,pv,nullptr);
                    }
                    const size_t k=size_t(kf-1),base=k*e;
                    const size_t vend=base+e<lbw?base+e:lbw;
                    full<false,true,1>((uint64_t *)(Y+base),e,k,p,pv,nullptr);
                    flat_pad_frequency(Y,g);
                    convT_cached(base,vend);
                    for(size_t v=lbv;v<M2;++v)Y[v]=_mm512_setzero_si512();
                    tft_blkT(Y+base,e,k,lbv-base,e,p,pv,nullptr);
                }
            }else{
                if(side==0){
                    flat_decode(Y,c.b[0],c.bn[0],c.constants->b,g,q,true,c.lead_b,c.total_b);
                    itft<1,1,1,true>(Y,M2,0,lbv,p,pv,nullptr);
                    flat_pad_frequency(Y,g);
                }
                flat_pair_sync(ps,side,step);
                if(side==0){
                    for(int k=0;k<mid_k;++k){
                        const size_t base=size_t(k)*e;
                        convT_cached(base,base+e);
                        full<true,false,1>((uint64_t *)(Y+base),e,size_t(k),p,pv,nullptr);
                    }
                }else{
                    for(int k=mid_k;k<kf-1;++k){
                        const size_t base=size_t(k)*e;
                        convT_cached(base,base+e);
                        full<true,false,1>((uint64_t *)(Y+base),e,size_t(k),p,pv,nullptr);
                    }
                    const size_t k=size_t(kf-1),base=k*e;
                    const size_t vend=base+e<lbw?base+e:lbw;
                    convT_cached(base,vend);
                    for(size_t v=lbv;v<M2;++v)Y[v]=_mm512_setzero_si512();
                    tft_blkT(Y+base,e,k,lbv-base,e,p,pv,nullptr);
                }
            }
            flat_pair_sync(ps,side,step);
            colpass_fwdT_range(Y,e,side==0?0:e/2,side==0?e/2:e,0,kf,kout,p,pv,nullptr);
            flat_pair_sync(ps,side,step);
            const size_t mid=(g.Zw/2)&~size_t(3);
            flat_store_slice(c.output[q],Y,side==0?0:mid,side==0?mid:g.Zw,g.Zw,pack,pv);
            return;
        }
        if(side==0){
            const size_t na=flat_input_vectors(c.an[0],g.T);
            flat_decode(A,c.a[0],c.an[0],c.constants->a,g,q);
            flat_forward(A,g,na,p,pv);
            flat_pad_frequency(A,g);
        }else{
            flat_decode(Y,c.b[0],c.bn[0],c.constants->b,g,q,true,c.lead_b,c.total_b);
            if(g.mrow_unnorm)full<false,true,1>((uint64_t *)Y,M2,0,p,pv,nullptr);
            else itft<1,1,1,true>(Y,M2,0,lbv,p,pv,nullptr);
            flat_pad_frequency(Y,g);
        }
        flat_pair_sync(ps,side,step);
        if(side==0){
            for(int k=0;k<mid_k;++k){
                const size_t base=size_t(k)*e;
                for(size_t v=base;v<base+e;v+=8)conv8x8T<Scaled>(Y+v,A+v,tower8<false>(p,v),pv,kc,kr);
                full<true,false,1>((uint64_t *)(Y+base),e,size_t(k),p,pv,nullptr);
            }
        }else{
            for(int k=mid_k;k<kf-1;++k){
                const size_t base=size_t(k)*e;
                for(size_t v=base;v<base+e;v+=8)conv8x8T<Scaled>(Y+v,A+v,tower8<false>(p,v),pv,kc,kr);
                full<true,false,1>((uint64_t *)(Y+base),e,size_t(k),p,pv,nullptr);
            }
            const size_t k=size_t(kf-1),base=k*e;
            const size_t vend=base+e<lbw?base+e:lbw;
            for(size_t v=base;v<vend;v+=8)conv8x8T<Scaled>(Y+v,A+v,tower8<false>(p,v),pv,kc,kr);
            for(size_t v=lbv;v<M2;++v)Y[v]=_mm512_setzero_si512();
            tft_blkT(Y+base,e,k,lbv-base,e,p,pv,nullptr);
        }
        flat_pair_sync(ps,side,step);
        colpass_fwdT_range(Y,e,side==0?0:e/2,side==0?e/2:e,0,kf,kout,p,pv,nullptr);
        flat_pair_sync(ps,side,step);
        const size_t mid=(g.Zw/2)&~size_t(3);
        flat_store_slice(c.output[q],Y,side==0?0:mid,side==0?mid:g.Zw,g.Zw,pack,pv);
    }
}
} // namespace
#undef FLAT_STAMP
