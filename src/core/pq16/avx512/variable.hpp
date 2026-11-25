/* SPDX-License-Identifier: LGPL-3.0-or-later
 * Ported from libsbn v3 src/backend/pq16/variable.hpp: namespace, include paths, checks and the
 * frame adapter only. */
#pragma once
// 17..20-bit codec. The transform is unchanged; 64 digits form B complete
// limbs. Two-digit carry slots have radix 2^(2B).
// S=false: unsigned digits d in [0,2^B).
// S=true (2026-09-08): locally balanced digits e_i = d_i - (t_i<<B) + t_{i-1},
// t_i = d_i>>(B-1), so |e_i| <= 2^(B-1); one carry digit t_{L-1} follows the
// operand. Coefficients are then signed; the emit adds K = m(2^B-1) to every
// coefficient of the fronts that reach the product (round constant), injects
// m into front 0 and expects the carry m at the end of the last such front
// (K sum over P slots = m(2^(BP)-1)). The slots beyond the stored product of
// that front are staged in a small tail so the fronts' carries can be
// resolved exactly and checked (vx_close_signed).
#ifdef SBN4_MT_PROFILE
extern "C" uint64_t sbn4_mt_stamp[64][16];  // profiling stamps (core/pq16/mt.hpp, bench/runs/2026-10-22_mt mtprof)
#endif
namespace sbn4::core::pq16 {
// Byte-origin decode (2026-10-21, after Codex's redesign survey, bench/runs/2026-10-21_iosize): a group of 16
// B-bit digits is 2B bytes, so every group starts on a byte. Its 64-byte window is loaded from that byte (bp), and
// the gather and shift depend on (B, odd/even digit) only, not on the group's place in its 64-digit block: one
// decode body serves the four groups (it was instantiated per group U = 0..3). The same bytes and shifts as the
// limb-origin form: old byte 8 floor(16UB/64) + floor(((16UB) % 64 + (2k+Odd)B)/8) = 2UB + floor((2k+Odd)B/8).
template<unsigned B,unsigned Odd>static inline __m256i vx_gather(sb_vec raw){ // 8 digits 2k+Odd of the group at byte 0, unaligned inside u32 lanes
    alignas(64) static constexpr auto index=[] {struct X {unsigned char v[64]{};} x{};
        for(unsigned k=0;k<8;++k)for(unsigned q=0;q<4;++q)x.v[4*k+q]=((2*k+Odd)*B)/8+q;return x;}();
    return _mm512_castsi512_si256(_mm512_permutexvar_epi8(_mm512_load_si512(&index),raw));
}
template<unsigned B,unsigned Odd>static inline sb_dvec vx_dec(sb_vec raw){
    alignas(32) static constexpr auto shift=[] {struct X {unsigned v[8]{};} x{};
        for(unsigned k=0;k<8;++k)x.v[k]=((2*k+Odd)*B)%8;return x;}();
    auto v=vx_gather<B,Odd>(raw);
    v=_mm256_and_si256(_mm256_srlv_epi32(v,_mm256_load_si256((const __m256i *)&shift)),_mm256_set1_epi32((1u<<B)-1));
    return _mm512_cvtepu32_pd(v);
}
// sign-extended digit d - (t<<B) as i32 lanes: shift the digit's top bit to bit 31, then arithmetic shift back
template<unsigned B,unsigned Odd>static inline __m256i vx_sext(sb_vec raw){
    alignas(32) static constexpr auto shift=[] {struct X {unsigned v[8]{};} x{};
        for(unsigned k=0;k<8;++k)x.v[k]=32-B-((2*k+Odd)*B)%8;return x;}();
    return _mm256_srai_epi32(_mm256_sllv_epi32(vx_gather<B,Odd>(raw),_mm256_load_si256((const __m256i *)&shift)),32-B);
}
// top bit of the digit preceding the group at byte bp (bit 8 bp - 1 of the operand), 0 before the operand start
static inline uint32_t vx_tprev(const uint64_t *a,size_t count,size_t bp,uint32_t wrapped=0){
    const int64_t bit=int64_t(8*bp)-1;if(bit<0)return wrapped;
    const size_t limb=size_t(bit)/64;return limb<count?uint32_t((a[limb]>>(bit%64))&1):0u;
}
// the 16 digits of the group at byte bp of the operand (count limbs); tail: q_tail_init's copy
template<unsigned B,bool S>static inline qcv vx_decode(const uint64_t *a,size_t count,size_t bp,const uint64_t *tail,uint32_t wrapped=0){
    const int64_t rem=int64_t(8*count)-int64_t(bp);
    // A short operand leaves whole decode groups empty. Avoid permuting and
    // converting those zeros; the signed codec can still append one carry.
    if(rem<=0){
        if constexpr(S)return {_mm512_maskz_mov_pd(__mmask8(vx_tprev(a,count,bp,wrapped)),_mm512_set1_pd(1.)),_mm512_setzero_pd()};
        else return {_mm512_setzero_pd(),_mm512_setzero_pd()};
    }
    // a window reaching past the operand reads the zero-padded copy of its last 64 bytes
    // (a predicted branch, not a select: the load address must not wait for the compare)
    sb_vec raw;
    if(__builtin_expect(rem>=64,1))raw=sb_load(reinterpret_cast<const unsigned char *>(a)+bp);
    else raw=sb_load(reinterpret_cast<const unsigned char *>(tail)+(64-rem));
    if constexpr(!S)return {vx_dec<B,0>(raw),vx_dec<B,1>(raw)};
    else{
        __m256i e,o;
        if constexpr(B==16){
            // K4 (2026-10-20): 16-bit digits are the halves of the group's 8 dwords, so the
            // sign extension needs no byte gather (same values as vx_sext<16,*>)
            const __m256i x=_mm512_castsi512_si256(raw);
            e=_mm256_srai_epi32(_mm256_slli_epi32(x,16),16);o=_mm256_srai_epi32(x,16);
        }else{e=vx_sext<B,0>(raw);o=vx_sext<B,1>(raw);}
        const auto te=_mm256_srli_epi32(e,31),to=_mm256_srli_epi32(o,31);
        const auto prev=_mm256_insert_epi32(_mm256_setzero_si256(),int(vx_tprev(a,count,bp,wrapped)),7);
        return {_mm512_cvtepi32_pd(_mm256_add_epi32(e,_mm256_alignr_epi32(to,prev,7))),_mm512_cvtepi32_pd(_mm256_add_epi32(o,te))};
    }
}
// Pair radix 2^(2B): split the odd coefficient at B first, so the
// pair's temporary sum fits one u64. Rounded coefficients below 2^51 give
// outgoing carry <2^(2B)+2^(2B), hence a one-bit generate/propagate chain is
// sufficient. rc = 0x4338000000000000 - K is the biased round constant.
template<unsigned B>static inline sb_vec vx_pair(qcv x,q_chain &c,sb_vec rc){
    static_assert(B>=16&&B<=21);   // 16 balanced for the large band (2026-09-09), 21 only for the envelope probes
    const sb_dvec magic=sb_as_dvec(sb_set1_64(0x4338000000000000LL));
    const auto even=sb_sub(sb_as_ivec(sb_add(x.re,magic)),rc),odd=sb_sub(sb_as_ivec(sb_add(x.im,magic)),rc),mask=sb_set1_64((1ull<<(2*B))-1);
    const auto raw=sb_add(even,sb_slli(sb_and(odd,sb_set1_64((1u<<B)-1)),B));
    const auto out=sb_add(sb_srli(odd,B),sb_srli(raw,2*B));
    auto sum=sb_add(sb_and(raw,mask),sb_alignr64(out,c.prev_hi,7));
    if constexpr(B==16){
        // 32-bit slots: biased coefficients up to 2^51 make the incoming carry up to 2^35, so a lane can overflow its slot
        // twice, including sum==2*radix-1 when a preceding lane supplies one.
        // The one-bit ripple then loses a carry; resolve these rare steps,
        // and steps entered with a multi-bit carry-in, exactly.
        const __mmask8 twice=sb_gtu(sum,sb_set1_64(2*((1ull<<32)-1)));
        if(__builtin_expect(twice||c.cin>1,0)){
            alignas(64) uint64_t t[8];sb_store(t,sum);uint64_t carry=c.cin;
            for(unsigned l=0;l<8;++l){const uint64_t v=t[l]+carry;t[l]=v&((1ull<<32)-1);carry=v>>32;}
            c.prev_hi=out;c.cin=unsigned(carry);return sb__fn(load_si512)((const void *)t);
        }
    }
    const unsigned g=unsigned(sb_ltu(mask,sum)),pr=unsigned(sb_eq(sum,mask)),cn=pr+((g<<1)|c.cin),cy=cn^pr;
    sum=sb_add(sum,sb_set1_64(1),sb_k8(cy),sum);c.prev_hi=out;c.cin=(cn>>8)&1;return sb_and(sum,mask);
}
template<unsigned B,unsigned W>static inline sb_vec vx_pair_words(sb_vec a,sb_vec b){
    if constexpr(B==16){
        // K4 (2026-10-20): 32-bit slots below 2^32, so limb k is the low dwords of lanes 2k
        // and 2k+1 of a:b -- one dword permute (the general form's x | y<<32 | z<<64)
        return _mm512_permutex2var_epi32(a,_mm512_setr_epi32(0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30),b);
    }
    constexpr unsigned S=2*B,base=64*W/S;
    alignas(64) static constexpr auto map=[] {struct X {uint64_t g[8],right[8],left1[8],left2[8];} x{};
        for(unsigned k=0;k<8;++k){const unsigned bit=64*(W+k),s=bit%S;x.g[k]=bit/S-base;x.right[k]=s;x.left1[k]=S-s;x.left2[k]=2*S-s;}return x;}();
    const auto g=_mm512_load_si512(map.g);
    const auto x=_mm512_permutex2var_epi64(a,g,b),y=_mm512_permutex2var_epi64(a,sb_add(g,sb_set1_64(1)),b),z=_mm512_permutex2var_epi64(a,sb_add(g,sb_set1_64(2)),b);
    return sb_or(sb_or(_mm512_srlv_epi64(x,_mm512_load_si512(map.right)),_mm512_sllv_epi64(y,_mm512_load_si512(map.left1))),_mm512_sllv_epi64(z,_mm512_load_si512(map.left2)));
}
// Emit target: the product r[0,size); signed codec adds the tail staging of
// the last reaching front, limbs [tail_base,tail_end) (tail_base<size<=tail_end).
struct vx_target {uint64_t *r;size_t size;uint64_t *tail;size_t tail_base,tail_end;};
static inline void vx_store(const vx_target &t,size_t off,unsigned len,sb_vec v){
    if(off<t.size)q_st_tail(t.r+off,v,int64_t(sbn4::algo::min<size_t>(t.size-off,len)));
    if(t.tail&&off+len>t.size&&off>=t.tail_base&&off<t.tail_end)sb_store(t.tail+(off-t.tail_base),v,q_st_mask(sbn4::algo::min<size_t>(t.tail_end-off,len)));
}
template<unsigned B>[[gnu::always_inline]] static inline void vx_emit64(const vx_target &t,size_t off,const qcv *v,q_chain &chain,sb_vec rc){
#ifdef VX_COEFFICIENT_OBSERVER
    for(unsigned q=0;q<4;++q){alignas(64) double tmp[16];q_st(tmp,v[q]);for(unsigned k=0;k<8;++k){VX_COEFFICIENT_OBSERVER((off/B)*64+16*q+2*k,tmp[k]);VX_COEFFICIENT_OBSERVER((off/B)*64+16*q+2*k+1,tmp[k+8]);}}
#endif
    const auto a=vx_pair<B>(v[0],chain,rc),b=vx_pair<B>(v[1],chain,rc),c=vx_pair<B>(v[2],chain,rc),d=vx_pair<B>(v[3],chain,rc);
    static_assert(B>=16,"the 8-limb stores take two 8-slot vectors: 16 slots must cover 512 bits");
    constexpr unsigned mid=512/(2*B)-8,last=1024/(2*B)-24;   // B = 16: mid = 8 means "the next vector" (valignq keeps only three immediate bits)
    vx_store(t,off,8,vx_pair_words<B,0>(a,b));
    if constexpr(mid==8)vx_store(t,off+8,8,vx_pair_words<B,8>(c,d));
    else vx_store(t,off+8,8,vx_pair_words<B,8>(sb_alignr64(c,b,mid),sb_alignr64(d,c,mid)));
    if constexpr(B>16)vx_store(t,off+16,B-16,vx_pair_words<B,16>(sb_alignr64(sb_zero(),d,last),sb_zero()));
}
// K4b (2026-10-20): the balanced 16-bit emit in the classic narrow layout. Every biased
// coefficient lies in [0, 2K]; while 2K (2^16 + 1) < 2^64 a digit pair e + o 2^16 is exact in a
// u64, so two pairs make a 64-bit limb plus a small high part (q_pack2<true>'s layout) and one
// chain step resolves 8 limbs (32 digits), where the pair slots resolve 8 slots per 16 digits.
// The bias rides in the rounding constant: bits(x + magic + K) = Off + round(x) + K with
// Off = 0x4338 << 48, which vanishes under << 16, so one Off comes off per pair. (round(x) + K
// and round(x + K) differ only at exact half-integers, which the envelope's < 0.25 excludes.)
static inline bool vx_narrow16(uint64_t K){return K<(1ull<<63)/((1ull<<16)+1);}
[[gnu::always_inline]] static inline void vx_emit64n(const vx_target &t,size_t off,const qcv *v,q_chain &chain,sb_dvec mk){
#ifdef VX_COEFFICIENT_OBSERVER
    for(unsigned q=0;q<4;++q){alignas(64) double tmp[16];q_st(tmp,v[q]);for(unsigned k=0;k<8;++k){VX_COEFFICIENT_OBSERVER((off/16)*64+16*q+2*k,tmp[k]);VX_COEFFICIENT_OBSERVER((off/16)*64+16*q+2*k+1,tmp[k+8]);}}
#endif
    const sb_vec Off=sb_set1_64(0x4338000000000000LL),IE=sb_setr_64(0,2,4,6,8,10,12,14),IO=sb_setr_64(1,3,5,7,9,11,13,15);
    for(unsigned h=0;h<2;++h){
        const qcv t0=v[2*h],t1=v[2*h+1];
        const sb_vec ul0=sb_sub(sb_add(sb_as_ivec(sb_add(t0.re,mk)),sb_slli(sb_as_ivec(sb_add(t0.im,mk)),16)),Off);
        const sb_vec ul1=sb_sub(sb_add(sb_as_ivec(sb_add(t1.re,mk)),sb_slli(sb_as_ivec(sb_add(t1.im,mk)),16)),Off);
        const sb_vec elo=sb__fn(permutex2var_epi64)(ul0,IE,ul1),olo=sb__fn(permutex2var_epi64)(ul0,IO,ul1);
        q_lohi q;q.lo=sb_add(elo,sb_slli(olo,32));q.hi=sb_add(sb_srli(olo,32),sb_maskz(sb_ltu(q.lo,elo),sb_set1_64(1)));
        vx_store(t,off+8*h,8,q_chain_step(&chain,q));
    }
}
// Larger biases (2K (2^16 + 1) >= 2^64, nfull from 2^17) take the classic wide layout
// (q_pack2i<false>): the pair keeps its bits above 2^64 as a small high part, o >> 48 plus the
// low add's carry (below 9 for 2K < 2^51, the magic constant's own limit), which joins the
// limb's high part.
static inline bool vx_wide16(uint64_t K){return K<(1ull<<50);}
[[gnu::always_inline]] static inline void vx_emit64w(const vx_target &t,size_t off,const qcv *v,q_chain &chain,sb_dvec mk){
#ifdef VX_COEFFICIENT_OBSERVER
    for(unsigned q=0;q<4;++q){alignas(64) double tmp[16];q_st(tmp,v[q]);for(unsigned k=0;k<8;++k){VX_COEFFICIENT_OBSERVER((off/16)*64+16*q+2*k,tmp[k]);VX_COEFFICIENT_OBSERVER((off/16)*64+16*q+2*k+1,tmp[k+8]);}}
#endif
    const sb_vec Off=sb_set1_64(0x4338000000000000LL),top=sb_set1_64(0x4338),one=sb_set1_64(1);
    const sb_vec IE=sb_setr_64(0,2,4,6,8,10,12,14),IO=sb_setr_64(1,3,5,7,9,11,13,15);
    for(unsigned h=0;h<2;++h){
        sb_vec ul[2],uh[2];
        for(unsigned k=0;k<2;++k){const qcv x=v[2*h+k];
            const sb_vec re=sb_as_ivec(sb_add(x.re,mk)),im=sb_as_ivec(sb_add(x.im,mk)),e=sb_sub(re,Off);   // e, Off + o
            ul[k]=sb_add(e,sb_slli(im,16));uh[k]=sb_add(sb_sub(sb_srli(im,48),top),sb_maskz(sb_ltu(ul[k],e),one));}
        const sb_vec elo=sb__fn(permutex2var_epi64)(ul[0],IE,ul[1]),olo=sb__fn(permutex2var_epi64)(ul[0],IO,ul[1]);
        const sb_vec ehi=sb__fn(permutex2var_epi64)(uh[0],IE,uh[1]),ohi=sb__fn(permutex2var_epi64)(uh[0],IO,uh[1]);
        q_lohi q;q.lo=sb_add(elo,sb_slli(olo,32));
        q.hi=sb_add(sb_add(ehi,sb_srli(olo,32)),sb_add(sb_slli(ohi,32),sb_maskz(sb_ltu(q.lo,elo),one)));
        vx_store(t,off+8*h,8,q_chain_step(&chain,q));
    }
}
// Signed codec: bias m for a shape (K = m(2^B-1) > max |coefficient| + 1/2 for |digit| <= 2^(B-1), min digits <= N)
static inline uint64_t vx_bias_m(unsigned bits,unsigned nfull){
    const unsigned __int128 c=((unsigned __int128)nfull<<(2*bits-2))+2;return uint64_t((c+((1ull<<bits)-2))/((1ull<<bits)-1));
}
// Close the fronts of a signed emit: fronts 0..F carry the bias, front F holds
// limb size-1, its slots past the product are staged in the tail together with
// the first limbs of front F+1 (the carry digits of exact-length operands put
// their product coefficients up to two digits above the value's top digit,
// which can be the next front). Carries ripple through r then the tail; with S
// the (tiny, unbiased) value front F+1 holds, front F's carry is exactly m-S,
// so after rippling it into front F+1's staged limbs those must read m; front
// F's own limbs past the product must be zero; later fronts silent. tail_zero: the
// caller already found front F's limbs past the product zero (the team's ranks, each
// its own segments; core/pq16/mt.hpp), so they are scanned again only if a carry
// below reaches them.
static inline bool vx_close_signed(const vx_target &t,q_chain *ch,unsigned fronts,size_t limbs_front,unsigned F,uint64_t m,bool tail_zero=false){
    const size_t end_F=size_t(F+1)*limbs_front;const bool next=F+1<fronts;bool touched=false;
    auto trailing=[&](unsigned f){uint64_t hi7;memcpy(&hi7,(const char *)&ch[f].prev_hi+56,8);return (unsigned __int128)hi7+ch[f].cin;};
    auto ripple=[&](unsigned __int128 c,size_t from){   // add c at limb `from`, through r then the staged tail; returns what survives
        uint64_t *q=t.r+from,*qe=t.r+t.size;if(from<t.size){while(c&&q<qe){c+=*q;*q++=uint64_t(c);c>>=64;}from=t.size;}
        if(from<t.tail_base)return c;
        uint64_t *p=t.tail+(from-t.tail_base),*pe=t.tail+(t.tail_end-t.tail_base);
        touched|=c!=0&&from<end_F;
        while(c&&p<pe){c+=*p;*p++=uint64_t(c);c>>=64;}return c;};
    unsigned __int128 acc=0;   // carries past the end of the last front (all-bias fronts end one short of m and pass 1 on)
    for(unsigned f=0;f<F;++f)acc+=ripple(trailing(f),size_t(f+1)*limbs_front);
    if(!tail_zero||touched)for(size_t i=t.size;i<end_F;++i)if(t.tail[i-t.tail_base])return false;   // front F past the product: zero
    if(next){
        if(acc||ripple(trailing(F),end_F))return false;   // nothing may pass the 16-limb spill window
        if(t.tail[end_F-t.tail_base]!=m)return false;
        for(size_t i=end_F+1;i<t.tail_end;++i)if(t.tail[i-t.tail_base])return false;
        if(trailing(F+1))return false;
    }else if(trailing(F)+acc!=m)return false;
    for(unsigned f=F+2;f<fronts;++f)if(trailing(f))return false;
    return true;
}
// One contiguous range [j0, j1) (multiples of 16) of the four quarters: decode + r22 butterfly.
// All three M == 1 callers (vx_forward, vx_mt_input, vx_mt_rows_input_stage0) share the same
// 32-double-per-16-point stride in dst[0..3], so one out-of-line loop serves all of them without
// per-tile call overhead or caller-side duplication.
template<unsigned B,bool S,bool Zero23=false>[[gnu::noinline]] static void vx_input_rng_to(
    double *const dst[4],const uint64_t *a,size_t count,const uint64_t *tail,
    unsigned n,unsigned j0,unsigned j1,const pq16_plan &pl,uint32_t wrapped=0){
    const unsigned l=n/4;const bool compact=pq16_twc(n);
    const size_t tw_step=pq16_tw_step(compact);
    const double *tw=pl.tw22[__builtin_ctz(n)]+(j0/16)*tw_step;
    double *p[4]={dst[0],dst[1],dst[2],dst[3]};
    constexpr unsigned active=Zero23?2:4;
    size_t bp[active];
    for(unsigned s=0;s<active;++s)bp[s]=(size_t(s)*l+j0)*B/4;
    for(unsigned j=j0;j<j1;j+=16){
        qcv x[4],y[4];
        for(unsigned s=0;s<active;++s){
            x[s]=vx_decode<B,S>(a,count,bp[s],tail,wrapped);
            y[s]=vx_decode<B,S>(a,count,bp[s]+2*B,tail,wrapped);
            bp[s]+=4*B;
        }
        qcv w1,w2,w3,w4;
        pq16_tw22_get(tw,compact,&w1,&w2,&w3,&w4);
        tw+=tw_step;
        if constexpr(Zero23){q_bf4_z23(x,x[0],x[1],w1,w2);q_bf4_z23(y,y[0],y[1],w3,w4);}
        else{q_bf4(x,w1,w2);q_bf4(y,w3,w4);}
        for(unsigned s=0;s<4;++s){q_st(p[s],x[s]);q_st(p[s]+16,y[s]);p[s]+=32;}
    }
}
template<unsigned B,bool S,bool Zero23=false>static inline void vx_input_rng(
    double *data,const uint64_t *a,size_t count,const uint64_t *tail,
    unsigned n,unsigned j0,unsigned j1,const pq16_plan &pl,uint32_t wrapped=0){
    if(j0>=j1)return;
    const unsigned l=n/4;
    double *const dst[4]={data+2*size_t(j0),data+2*(size_t(l)+j0),data+2*(2*size_t(l)+j0),data+2*(3*size_t(l)+j0)};
    vx_input_rng_to<B,S,Zero23>(dst,a,count,tail,n,j0,j1,pl,wrapped);
}
// One group of the radix-M input (M > 1): the 8 points at j of every active stripe, the PFA butterfly, the cross
// roots, the 8 points at j of every branch (vx_forward; the team split, core/pq16/mt.hpp, runs its own groups)
// (dst[b]: where the 8 points of branch b go)
template<unsigned M,unsigned B,bool S,bool Half>static inline void vx_input_m_to(double *const dst[M],const uint64_t *a,size_t count,const uint64_t *tail,uint32_t wrapped,unsigned j,const CtTables &t){
    const unsigned n=t.shape.branch;constexpr unsigned active=Half?(M+1)/2:M;qcv v[active],y[M];
    for(unsigned s=0;s<active;++s)v[s]=vx_decode<B,S>(a,count,(size_t(s)*n+j)*B/4,tail,wrapped);
    q_pfa_bfly<Half>(v,y,M,1);for(unsigned b=0;b<M;++b){if(b)y[b]=q_mul(y[b],ct_cross_root(t,b,j));q_st(dst[b],y[b]);}
}
template<unsigned M,unsigned B,bool S,bool Half>static inline void vx_input_m(double *data,const uint64_t *a,size_t count,const uint64_t *tail,uint32_t wrapped,unsigned j,const CtTables &t){
    const unsigned n=t.shape.branch;double *dst[M];for(unsigned b=0;b<M;++b)dst[b]=data+2*size_t(b)*n+2*j;
    vx_input_m_to<M,B,S,Half>(dst,a,count,tail,wrapped,j,t);
}
// Exact stripe-support test for M > 1 Half mode: stripes s >= (M + 1) / 2 are all-zero
// (strictly below stripe active's first limb when S = true so no balanced carry spills into it).
template<unsigned M,unsigned B,bool S>static inline bool vx_m_half(size_t count,unsigned n){
    const size_t cap=size_t((M+1)/2)*n*B/32;
    return S?count<cap:count<=cap;
}
// First 32-point block j in [0, n/4] from which quarters 2 and 3 are all-zero
// (each 32-point block spans exactly B limbs; S = true requires strict < so no carry spills into bp2).
template<unsigned B,bool S>static inline unsigned vx_m1_split(size_t count,unsigned n){
    const unsigned l=n/4;
    const size_t q2=size_t(l)*B/16, lim=count+(S?1u:0u);
    if(lim<=q2)return 0;
    const size_t blocks=(lim-q2+B-1)/B;
    return blocks>=l/32?l:unsigned(32*blocks);
}
template<unsigned M,unsigned B,bool S=false>[[gnu::noinline]] static void vx_forward(double *data,const uint64_t *a,size_t count,const CtTables &t){
    const unsigned n=t.shape.branch;const auto *pl=t.core;
    // At exactly one period, the appended balanced carry is congruent to
    // a low digit. This full operand cannot occur in a legal linear product.
    const uint32_t wrapped=S&&count==cyclic_period(t.shape)?uint32_t(a[count-1]>>63):0;
    alignas(64) uint64_t tail[16];q_tail_init(tail,a,int64_t(count));
    if constexpr(M==1){
        const unsigned js=vx_m1_split<B,S>(count,n);
        vx_input_rng<B,S,false>(data,a,count,tail,n,0,js,*pl,wrapped);
        vx_input_rng<B,S,true>(data,a,count,tail,n,js,n/4,*pl,wrapped);
    }else{
        // A half-period input leaves the highest floor(M/2) stripes zero.
        // The signed carry remains in the middle stripe, whose spare half
        // is at least 64 complex positions. Skip only additions to known zero;
        // preserve the original products and FMA association.
        // One group (8 points of every stripe) at a time: with the byte-origin decode the four groups
        // share one body (2026-10-21; K4's earlier one-group form, per-group templates, cost 265 KB).
        auto input=[&]<bool Half>(){for(unsigned j=0;j<n;j+=8)vx_input_m<M,B,S,Half>(data,a,count,tail,wrapped,j,t);};
        if(vx_m_half<M,B,S>(count,n))input.template operator()<true>();
        else input.template operator()<false>();
        for(unsigned s=0;s<M;++s)pq16_odd_fwd(data+2*size_t(s)*n,n,pl);
    }
    if constexpr(M==1)pq16_fwd_core(data,n,pl);
}
// Front bookkeeping shared by the CT/PQ and right-angle wide emits: per-front
// round constants, the injected bias and the tail window of front F.
template<unsigned B,bool S>struct vx_fronts {
    vx_target target;sb_vec rc_biased,rc_plain;unsigned F=0;uint64_t m=0;bool narrow=false,wide=false;sb_dvec mk{};
    vx_fronts(uint64_t *r,size_t size,uint64_t *tail,unsigned fronts,size_t limbs_front,unsigned coefficient_terms){
        target={r,size,nullptr,0,0};rc_plain=sb_set1_64(0x4338000000000000LL);rc_biased=rc_plain;
        if constexpr(S){
            m=vx_bias_m(B,coefficient_terms);rc_biased=sb_sub(rc_plain,sb_set1_64(uint64_t(m*((1ull<<B)-1))));
            if constexpr(B==16){const uint64_t K=m*((1ull<<16)-1);narrow=vx_narrow16(K);wide=!narrow&&vx_wide16(K);mk=sb_set1_d(0x1.8p52+double(K));}
            F=unsigned((size-1)/limbs_front);if(F>=fronts)F=fronts-1;
            const size_t front_start=size_t(F)*limbs_front,base=front_start+B*((size-1-front_start)/B);
            target.tail=tail;target.tail_base=base;target.tail_end=size_t(F+1)*limbs_front+(F+1<fronts?16:0);   // + the spill window of front F+1
        }
    }
    sb_vec rc(unsigned f)const{return S&&f<=F?rc_biased:rc_plain;}
    void init(q_chain &c0)const{if constexpr(S){c0.prev_hi=sb_set1_64(0);uint64_t v=m;memcpy((char *)&c0.prev_hi+56,&v,8);}}
    bool close(q_chain *ch,unsigned fronts,size_t limbs_front,bool tail_zero=false)const{
        if constexpr(S)return vx_close_signed(target,ch,fronts,limbs_front,F,m,tail_zero);
        else return q_chains_close(target.r,int64_t(target.size),ch,fronts,limbs_front)!=0;
    }
};
// cyclic: emit the ring (no front bias injection, cyclic close). A run-time flag: it changes only
// the set-up and the close, so the ring shares the linear product's code (v4 2026-10-20; as a
// template flag it duplicated every wide emit, ~300 KB).
// The output pass is split by concern (2026-10-21): the last transform stage (the inverse r22 for
// M = 1, fronts = quarters; the inverse radix-M with the conjugate cross roots, fronts = residues)
// writes an L1 stage, the codec (digit width B, sign S) packs each front's segment from it. The
// instances are (B,S) + M instead of (B,S) x M (-280 KB) at the same speed; the operations per
// value are unchanged. The stage functions stay out of line, or each (B,S) driver copies them.
// (The input pass stays fused: split the same way it costs ~12 instructions per tile in an
// instruction-bound pass, +4-8 % per product.)
constexpr unsigned vx_seg=64;    // points per front segment, 8 tiles (128: +1 %, 32: +1-2 % on the M = 3/5 shapes); the stage holds up to 7 fronts
// qp[s]: the tile of point j0 of quarter s (contiguous for the segment's points)
static inline void vx_r22_out_at(qcv *stage,const double *const qp[4],unsigned j0,unsigned points,unsigned n,const pq16_plan &pl){
    const bool compact=pq16_twc(n);const double *tw=pl.tw22[__builtin_ctz(n)]+(j0/16)*pq16_tw_step(compact);
    for(unsigned q=0;q<points;q+=16){qcv w1,w2,w3,w4;pq16_tw22_get(tw,compact,&w1,&w2,&w3,&w4);tw+=pq16_tw_step(compact);
        for(unsigned h=0;h<2;++h){qcv x[4];for(unsigned s=0;s<4;++s)x[s]=q_ld(qp[s]+2*q+16*h);
            q_ibf4(x,h?w3:w1,h?w4:w2);for(unsigned s=0;s<4;++s)stage[s*(vx_seg/8)+q/8+h]=x[s];}}
}
[[gnu::noinline]] static void vx_r22_out(qcv *stage,const double *data,unsigned j0,unsigned points,unsigned n,const pq16_plan &pl){
    const unsigned len=n/4;const double *const qp[4]={data+2*size_t(j0),data+2*(size_t(len)+j0),data+2*(2*size_t(len)+j0),data+2*(3*size_t(len)+j0)};
    vx_r22_out_at(stage,qp,j0,points,n,pl);
}
// bp[b]: branch b's tile of point j0 (contiguous for the segment's points)
template<unsigned M>static inline void vx_radix_out_at(qcv *stage,const double *const bp[M],unsigned j0,unsigned points,const CtTables &t){
    for(unsigned u=0;u<points/8;++u){qcv x[M],y[M];const unsigned j=j0+8*u;
        for(unsigned b=0;b<M;++b){x[b]=q_ld(bp[b]+16*u);if(b)x[b]=q_mulc(x[b],ct_cross_root(t,b,j));}
        q_pfa_bfly(x,y,M,0);for(unsigned s=0;s<M;++s)stage[s*(vx_seg/8)+u]=y[s];}
}
template<unsigned M>[[gnu::noinline]] static void vx_radix_out(qcv *stage,const double *data,unsigned j0,unsigned points,const CtTables &t){
    const unsigned n=t.shape.branch;const double *bp[M];for(unsigned b=0;b<M;++b)bp[b]=data+2*size_t(b)*n+2*size_t(j0);
    vx_radix_out_at<M>(stage,bp,j0,points,t);
}
// pack front s, points [pos, pos+points) of the front (pos: front start + j0), from its stage stripe
// (the chain and the target are copied to locals: the limb stores may alias them, __m512i being
// may_alias, which would reload them after every store)
template<unsigned B,bool S>static inline void vx_pack_seg(const vx_fronts<B,S> &fr,q_chain &chain,unsigned s,const qcv *in,size_t pos,unsigned points){
    q_chain c=chain;const vx_target tg=fr.target;
    if constexpr(B==16&&S){if(s<=fr.F&&(fr.narrow||fr.wide)){const sb_dvec mk=fr.mk;
        if(fr.narrow)for(unsigned g=0;g<points;g+=32)vx_emit64n(tg,(pos+g)*B/32,in+g/8,c,mk);
        else for(unsigned g=0;g<points;g+=32)vx_emit64w(tg,(pos+g)*B/32,in+g/8,c,mk);
        chain=c;return;}}
    const sb_vec rc=fr.rc(s);
    for(unsigned g=0;g<points;g+=32)vx_emit64<B>(tg,(pos+g)*B/32,in+g/8,c,rc);
    chain=c;
}
// cyclic: emit the ring (no front bias injection, cyclic close). A run-time flag: it changes only
// the set-up and the close, so the ring shares the linear product's code (v4 2026-10-20; as a
// template flag it duplicated every wide emit, ~300 KB).
template<unsigned B,bool S>static inline bool vx_emit(uint64_t *r,size_t size,double *data,const CtTables &t,uint64_t *tail,unsigned coefficient_terms,bool cyclic){
    const unsigned M=t.shape.radix,n=t.shape.branch,fronts=M==1?4:M,len=M==1?n/4:n;const auto *pl=t.core;q_chain chains[7]{};
    const size_t limbs_front=size_t(len)*B/32;
    // Cyclic support can exceed half the period. Bound the coefficient by
    // its actual shorter digit support, including the appended carry digit.
    vx_fronts<B,S> fr(r,size,tail,fronts,limbs_front,coefficient_terms?coefficient_terms:t.shape.nfull);if(!cyclic)fr.init(chains[0]);
    alignas(64) qcv stage[7*vx_seg/8];
    for(unsigned j0=0;j0<len;j0+=vx_seg){const unsigned pts=sbn4::algo::min(vx_seg,len-j0);
        switch(M){case 1:vx_r22_out(stage,data,j0,pts,n,*pl);break;case 3:vx_radix_out<3>(stage,data,j0,pts,t);break;
            case 5:vx_radix_out<5>(stage,data,j0,pts,t);break;default:vx_radix_out<7>(stage,data,j0,pts,t);break;}
        for(unsigned s=0;s<fronts;++s)vx_pack_seg<B,S>(fr,chains[s],s,stage+s*(vx_seg/8),size_t(s)*len+j0,pts);
    }
    // In a complete cyclic period the signed-digit bias sums to
    // m*(2^(64*size)-1), hence is already zero modulo the ring. Do not
    // inject the linear recipe's compensating m at front 0.
    if(cyclic)return q_chains_close_cyc(r,int64_t(size),chains,fronts,limbs_front)!=0;
    return fr.close(chains,fronts,limbs_front);
}
// tail staging limbs of the signed emit: one front, one 64-digit block, the next front's 16-limb spill window
static inline size_t vx_tail_limbs(Shape s){return (size_t(s.radix==1?s.branch/4:s.branch)*s.bits)/32+s.bits+24;}
// cached (docs/design/spectrum.md): b's stored spectrum (forward_spectrum), the preserved operand; b's limbs unread.
template<unsigned B,bool S>static inline bool vx_multiply(uint64_t *r,const uint64_t *a,size_t an,const uint64_t *b,size_t bn,const CtTables &t,frame &f,bool cyclic=false,const double *cached=nullptr){
    const bool square=!cached && a==b && an==bn, one=square||cached;
    const unsigned n=t.shape.branch,N=t.shape.nfull,M=t.shape.radix;frame_scope mark(f);double *A,*D;pq16_spectra(f.take((one?16:32)*size_t(N)+PQ16_SPECTRA_SLACK),N,one,&A,&D);
    if(cached)D=const_cast<double *>(cached);   // the pointwise reads D and overwrites A only
    uint64_t *tail=nullptr;if(S&&!cyclic)tail=f.template take<uint64_t>(vx_tail_limbs(t.shape));
    const auto forward=[&](double *X,const uint64_t *x,size_t xn){
        switch(M){case 1:vx_forward<1,B,S>(X,x,xn,t);break;case 3:vx_forward<3,B,S>(X,x,xn,t);break;
            case 5:vx_forward<5,B,S>(X,x,xn,t);break;default:vx_forward<7,B,S>(X,x,xn,t);break;}};
#ifdef SBN4_MT_PROFILE
#define VX_STAMP(k) (::sbn4_mt_stamp[63][k]=__rdtsc())   // the serial path's phases (bench/runs/2026-10-22_mt mtprof)
#else
#define VX_STAMP(k) ((void)0)
#endif
    VX_STAMP(0);if(!square&&!cached)forward(D,b,bn);
    forward(A,a,an);VX_STAMP(1);
    switch(M){case 1:ct_pointwise<1>(A,D,t);break;case 3:ct_pointwise<3>(A,D,t);break;case 5:ct_pointwise<5>(A,D,t);break;default:ct_pointwise<7>(A,D,t);break;}
    VX_STAMP(2);for(unsigned s=0;s<M;++s){double *p=A+2*size_t(s)*n;if(M!=1)pq16_odd_inv(p,n,t.core);else pq16_inv_r8_only(p,n,t.core);}
    VX_STAMP(3);const bool ok=vx_emit<B,S>(r,cyclic?size_t(N)*B/32:an+bn,A,t,tail,
        cyclic?unsigned(sbn4::algo::max<size_t>(N,64*sbn4::algo::min(an,bn)/B+1)):N,cyclic);
    VX_STAMP(4);return ok;
#undef VX_STAMP
}
}
