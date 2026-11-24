// SPDX-License-Identifier: LGPL-3.0-or-later
// The PQ16 linear product at one worker, ported from libsbn v3
// src/instances/x86v4ifma/pq16.cpp (query, select, table_bytes, scratch_bytes, prepare,
// multiply, supported) and src/backend/pq16/island.hpp. The team adapter runs serially:
// the M tier is single-threaded in the pilot, and every parallel path in the engine is
// guarded by a team pointer that this entry never passes.
#include "core/pq16/pq16.hpp"
#include "common/algo.hpp"
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <initializer_list>
#include <new>
#include "core/u52/avx512/lane.hpp"
#include "gen/znver5/pq16_envelope.hpp"
#include "gen/znver5/pq16_fold.hpp"
#include "gen/znver5/pq16_rest.hpp"

namespace sbn4::core::pq16 {
using namespace sbn4::core::u52;
using scratch = ::sbn4::frame;
struct sbn_team {};
constexpr int SBN_FOR_STATIC = 0;
using RangeFn = void (*)(void *, uint64_t, uint64_t, int, scratch *);
using TaskFn = void (*)(void *, int, int, scratch *);
[[maybe_unused]] static void sbn_parallel_for(sbn_team *, int, uint64_t lo, uint64_t hi, uint64_t, int, RangeFn fn, void *arg) {
    fn(arg, lo, hi, 0, nullptr);
}
[[maybe_unused]] static void sbn_run_tasks(sbn_team *, int, int n, TaskFn fn, void *arg) {
    for (int j = 0; j < n; ++j) fn(arg, j, 0, nullptr);
}
}  // namespace sbn4::core::pq16
#define SCRATCH(s) ::sbn4::frame_scope pq16_mark(*(s))
#define SALLOC(s, T, n) (s)->template take<T>(n)
#include "core/pq16/avx512/engine.hpp"
#include "core/pq16/avx512/ct.hpp"
#include "core/pq16/avx512/variable.hpp"
#include "core/pq16/avx512/mt.hpp"
#include "core/pq16/cost_model.hpp"
#include "core/pq16/numeric_domain.hpp"
#undef SCRATCH
#undef SALLOC

namespace sbn4::core::pq16 {
struct Tables {pq16_plan plan{};Shape shape{};const CtTables *ct=nullptr;};
Shape query(size_t an,size_t bn,unsigned minimum_pow2=128) noexcept {
    
    if(an>(1u<<20)||bn>(1u<<20)||(minimum_pow2!=128&&minimum_pow2!=256&&minimum_pow2!=512))return {};const auto s=pq16_lin_choose(an,bn,minimum_pow2);return {s.nfull,s.branch,s.M,false};
}
size_t table_bytes(Shape s) noexcept {
    if(!s.nfull)return 0;
    constexpr size_t base=((sizeof(Tables)+127)&~size_t(127))+127;
    constexpr size_t ct_base=sizeof(CtTables)+256;
    static_assert(PQ16_TWC_MIN_LG==root_bank::compact_min_log2&&root_bank::branch==(1u<<17)&&
                  root_bank::pq_branch>=root_bank::branch);
    // Every stage for branch in [128, root_bank::branch] and every CT twiddle (direct or factored)
    // lives in root_bank, so only the fixed Tables (+ CtTables) headers come from the caller frame.
    if(s.branch>=128&&s.branch<=root_bank::branch&&!(s.branch&(s.branch-1))&&
       (s.radix==1||s.radix==3||s.radix==5||s.radix==7))
        return base+(s.recipe==Recipe::CooleyTukeyPQ?ct_base:0);
    const auto shape=pq16_shape_of(s.branch);size_t bytes=base;
    // tw22[lg n] + the classic r8 stages + whatever the odd-radix branch plan adds (each (kind, length) once)
    auto stage_bytes=[](uint32_t n,bool radix8){return root_bank::has_stage(unsigned(__builtin_ctz(n)),pq16_twc(n),radix8)?size_t(0):size_t(n)*(pq16_twc(n)?4:8)+PQ16_TABLE_SLACK;};
    uint64_t seen22=1ull<<__builtin_ctz(s.branch),seen8=0;
    if(s.branch>root_bank::pq_branch)bytes+=4*s.branch+PQ16_TABLE_SLACK;
    bytes+=stage_bytes(s.branch,false);
    for(unsigned i=0;i<shape.cnt;++i){seen8|=1ull<<__builtin_ctz(shape.len[i]);bytes+=stage_bytes(shape.len[i],true);}
    const auto odd=pq16_odd_plan_of(s.branch);
    if(s.radix!=1)for(unsigned i=0;i<odd.cnt;++i){const unsigned lg=__builtin_ctz(odd.len[i]);uint64_t &seen=odd.radix[i]==8?seen8:seen22;
        if(!(seen>>lg&1)){seen|=1ull<<lg;bytes+=stage_bytes(odd.len[i],odd.radix[i]==8);}}
    return bytes+(s.recipe==Recipe::CooleyTukeyPQ?ct_table_bytes(s):0);
}
size_t scratch_bytes(Shape s,size_t an,size_t bn,unsigned workers,bool square) noexcept {
    if(!s.nfull)return 0;
    (void)an;(void)bn;(void)workers;
    return (square?16ul:32ul)*s.nfull+1024+PQ16_SPECTRA_SLACK+(s.balanced?8*vx_tail_limbs(s)+128:0);
}
Shape select(size_t an,size_t bn,unsigned workers,unsigned bits,size_t budget,bool square,double preparation) noexcept {
    auto price=[&](Shape s){const double run=native_cost(s,an,bn);
        return preparation ? run+preparation*double(table_bytes(s)) : run;};
    Shape old=execution_shape(query(an,bn),workers);
    if(!old.nfull|| (bits&&(bits<16||bits>20)))return {};
    if(workers!=1||an+bn<256||an+bn>262144){if(bits&&bits!=16)return {};return old;}
    if(an+bn>16384){ // large band (2026-09-09): the classic 16-bit plan against 16-bit balanced CT/PQ and right-angle shapes,
        // which only pay off where the classic codec would be centered (N > 2^17: -12..-29 % measured at M5 163840, M3 196608,
        // M7 229376); below that the balanced kernels are 5-11 % slower than PFA/PQ at equal shapes.
        if(bits&&bits!=16)return {};
        Shape best=old;double lowest=price(old);
        const size_t need=((64*an+15)/16+(64*bn+15)/16)/2;
        const auto input=variable_input(an,bn,16);
        for(unsigned m:{3u,5u,7u}){unsigned n=256;while(size_t(m)*n<need)n*=2;
            if(size_t(m)*n<=131072||size_t(m)*n>524288)continue;
            for(Recipe r:{Recipe::CooleyTukeyPQ}){
                Shape s{m*n,n,m,false,r,16,true};unsigned nb=n;while(!variable_supported(s,input)&&size_t(m)*nb<2*need){nb*=2;s=Shape{m*nb,nb,m,false,r,16,true};}
                if(!variable_supported(s,input)||(budget&&scratch_bytes(s,an,bn,workers,square)>budget))continue;
                const double c=price(s);if(c<lowest){lowest=c;best=s;}}}
        return best;
    }
    Shape candidates[64]{};double costs[64]{};unsigned count=0;double lowest=INFINITY; // up to 4 bits x (1 + 3x4) recipes
    auto consider=[&](Shape s,const VariableInput *input=nullptr){
        if(s.nfull>32768||(s.bits>16&&!(input?variable_supported(s,*input):variable_supported(s,an,bn)))||(budget&&scratch_bytes(s,an,bn,workers,square)>budget))return;
        const double c=price(s);candidates[count]=s;costs[count++]=c;if(c<lowest)lowest=c;
    };
    if(!bits||bits==16)consider(old);
    for(unsigned b=bits?bits:16;b<=(bits?bits:20);++b){
        const auto input=variable_input(an,bn,b);
        const size_t need=(input.unsigned_required+1)/2;
        for(unsigned m:{1u,3u,5u,7u}){unsigned n=m==1?512:m==3?256:b==16?128:64;while(size_t(m)*n<need)n*=2;   // branch >= 64 for M5/M7 (2026-09-09: 20b M5 320 / M7 448 in the small band)
            // The larger wide-M7 tower did not beat the 16-bit alternative
            // in its local confirmation; explicit bit queries retain it.
            if(!bits&&b>16&&m==7&&n>2048)continue;
            Shape s{m*n,n,m,false,b==16&&m==1?Recipe::PfaPQ:Recipe::CooleyTukeyPQ,b};
            if(b==16&&m!=1){
                // 16-bit odd radix: the right-angle band follows execution_shape; beyond it CT/PQ and PFA/PQ compete as before.
                consider(s);s.recipe=Recipe::PfaPQ;consider(s);
            }else{
                consider(s,&input);
                if(b>16){ // balanced digits: same geometry unless the carry digits need the next size; CT/PQ and right-angle, each within its own envelope
                    unsigned nb=n;while(!variable_supported(Shape{m*nb,nb,m,false,Recipe::CooleyTukeyPQ,b,true},input)&&size_t(m)*nb<2*need)nb*=2;
                    Shape t{m*nb,nb,m,false,Recipe::CooleyTukeyPQ,b,true};consider(t,&input);
                }
            }
        }
    }
    // Near ties do not justify a much larger root table and setup cost.
    Shape best{};size_t bytes=SIZE_MAX;double best_cost=INFINITY;
    for(unsigned j=0;j<count;++j)if(costs[j]<best_cost){best=candidates[j];best_cost=costs[j];bytes=table_bytes(best);}
    const size_t worthwhile=bytes-bytes/8;
    for(unsigned j=0;j<count;++j)if(costs[j]<=1.01*lowest){const size_t tb=table_bytes(candidates[j]);
        if(tb<=worthwhile&&tb<bytes){best=candidates[j];bytes=tb;}}
    return best;
}
Tables *prepare(frame &frame,Shape s) noexcept {
    SBN4_REQUIRE(s.nfull, "pq16 supported shape");auto *p=new(frame.take(sizeof(Tables),128)) Tables{};p->shape=s;p->plan.builder=&frame;pq16_plan_ensure(&p->plan,s.branch,s.radix!=1);
    if(s.recipe==Recipe::CooleyTukeyPQ)p->ct=ct_prepare(frame,p->plan,s);
    return p;
}
// The wide codecs' linear product and ring (cyclic) share one instance per (bits, sign): not
// inlined into either caller.
template<unsigned B,bool S>[[gnu::noinline]] static bool multiply_variable(uint64_t *r,const uint64_t *a,size_t an,const uint64_t *b,size_t bn,const CtTables &t,frame &f,bool cyclic,const double *cached=nullptr){
    const unsigned M=t.shape.radix;if(M!=1&&M!=3&&M!=5&&M!=7)return false;
    return vx_multiply<B,S>(r,a,an,b,bn,t,f,cyclic,cached);
}
// wide codec dispatch: bits 17..19 unsigned or balanced, 20-bit balanced, 16-bit balanced (large band); 21-bit measured out
// of the envelope (2026-09-09). 20-bit unsigned has no admitted shape (v3 allowed M1 512, which the envelope sweep does not
// admit), so it is not instantiated (2026-10-21: -62 KB).
static bool multiply_wide(uint64_t *r,const uint64_t *a,size_t an,const uint64_t *b,size_t bn,const Tables &t,frame &f,bool cyclic=false,const double *cached=nullptr){
    const bool s=t.shape.balanced;const bool c=cyclic;
    switch(t.shape.bits){
        case 16:return s&&multiply_variable<16,true>(r,a,an,b,bn,*t.ct,f,c,cached);
        case 17:return s?multiply_variable<17,true>(r,a,an,b,bn,*t.ct,f,c,cached):multiply_variable<17,false>(r,a,an,b,bn,*t.ct,f,c,cached);
        case 18:return s?multiply_variable<18,true>(r,a,an,b,bn,*t.ct,f,c,cached):multiply_variable<18,false>(r,a,an,b,bn,*t.ct,f,c,cached);
        case 19:return s?multiply_variable<19,true>(r,a,an,b,bn,*t.ct,f,c,cached):multiply_variable<19,false>(r,a,an,b,bn,*t.ct,f,c,cached);
        case 20:return s&&multiply_variable<20,true>(r,a,an,b,bn,*t.ct,f,c,cached);}
    return false;
}
void multiply(uint64_t *r,const uint64_t *a,size_t an,const uint64_t *b,size_t bn,const Tables &tables,frame &space) noexcept {
    // The emit step checks that every coefficient rounds unambiguously; a failure means
    // the shape left its numerical envelope, a library defect (contract 02: abort).
    if(tables.ct){
        bool ok=false;
        if(tables.shape.bits>16||tables.shape.balanced){SBN4_INVARIANT(multiply_wide(r,a,an,b,bn,tables,space), "variable FFT numerical emit invariant");return;}
        switch(tables.shape.radix){case 3:ok=ct_multiply<3>(r,a,an,b,bn,*tables.ct,space);break;case 5:ok=ct_multiply<5>(r,a,an,b,bn,*tables.ct,space);break;case 7:ok=ct_multiply<7>(r,a,an,b,bn,*tables.ct,space);break;}
        SBN4_INVARIANT(ok, "CT numerical emit invariant");return;
    }
    int ok=pq16_mul_core(r,a,an,b,bn,&space,nullptr,1,const_cast<pq16_plan *>(&tables.plan),{tables.shape.nfull,tables.shape.branch,tables.shape.radix});
    SBN4_INVARIANT(ok, "pq16 numerical emit/shape invariant");
}
bool supported(Shape s,size_t an,size_t bn,unsigned workers) noexcept {
    if(!an||!bn||an>(1u<<20)||bn>(1u<<20)||!workers||workers>32||!s.branch||(s.branch&(s.branch-1))||
       s.nfull!=s.branch*s.radix||(s.radix!=1&&s.radix!=3&&s.radix!=5&&s.radix!=7))return false;
    if(s.recipe!=Recipe::PfaPQ && workers!=1)return false;
    if(s.balanced||s.bits>16)return variable_supported(s,an,bn);
    if(s.centered||s.bits!=16||s.branch<128||2*(an+bn)>s.nfull)return false;
    if(s.recipe==Recipe::CooleyTukeyPQ)return s.radix!=1&&s.nfull<=32768;
    if(s.recipe!=Recipe::PfaPQ||s.nfull>PQ16_MAX_N)return false;
    return s.radix!=7||s.nfull<=PQ16_PFA7_MAX_N;
}
// ---- v4: the minus ring (folding, plan/fold.hpp), from v3 src/instances/x86v4ifma/pq16.cpp
// (wide_cyclic_cap, cyclic_supported, cyclic_wide, cyclic_multiply; one worker, no cached
// spectrum, no prefix or tail mode). The same prepared tables serve the linear product.
static unsigned wide_cyclic_cap(Shape s) noexcept {
    if(s.balanced)return cyclic_balanced_cap(s.bits,s.radix);
    return s.bits==17?32768:s.bits==18?(s.radix==5?5120:8192):s.bits==19?2048:0;   // 20-bit unsigned: none (multiply_wide)
}
// v4 (2026-10-20): v3 also bounded the shorter operand (below 9/16 of the ring, 10/16 for balanced
// 16-bit, half for large PFA), a numerical margin, not a code limit: the emit sizes its bias by the
// actual shorter support and every coefficient stays below 2^51 at full support under these caps.
// Here both operands may fill the ring; the measured fold envelope bounds what runs.
bool cyclic_supported(Shape s,size_t an,size_t bn) noexcept {
    if(s.bits>16||s.balanced){const size_t r=cyclic_period(s);
        return s.bits>=16&&s.bits<=20&&!s.centered&&s.recipe==Recipe::CooleyTukeyPQ&&s.branch>=128&&!(s.branch&(s.branch-1))&&
            (s.radix==1||s.radix==3||s.radix==5||s.radix==7)&&s.nfull==s.radix*s.branch&&
            s.nfull<=wide_cyclic_cap(s)&&an&&bn&&sbn4::algo::max(an,bn)<=r;
    }
    if(s.bits!=16||s.centered||s.balanced||s.branch<128||(s.branch&(s.branch-1))||
       (s.radix!=1&&s.radix!=3&&s.radix!=5&&s.radix!=7)||s.nfull!=s.radix*s.branch||!an||!bn)return false;
    if(s.recipe==Recipe::CooleyTukeyPQ)
        return s.radix!=1&&s.nfull<=ct16_cyclic_points&&sbn4::algo::max(an,bn)<=s.nfull/2;
    if(s.recipe!=Recipe::PfaPQ)return false;
    const size_t cap=s.radix==7?PQ16_PFA7_MAX_N/2:PQ16_MAX_N/2,ring=s.nfull/2;
    return s.nfull<=cap && sbn4::algo::max(an,bn)<=ring;
}
size_t cyclic_scratch_bytes(Shape s,bool one) noexcept {
    // Two spectra (one for a square or a stored spectrum) and alignment; the wide emit takes no tail in cyclic mode.
    return (one?16ul:32ul)*s.nfull+1024+PQ16_SPECTRA_SLACK;
}
template<unsigned B,bool S>static bool cyclic_wide(uint64_t *out,const uint64_t *a,size_t an,const uint64_t *b,size_t bn,const Tables &t,frame &f){
    return multiply_variable<B,S>(out,a,an,b,bn,*t.ct,f,true);
}
void cyclic_multiply(uint64_t *out,const uint64_t *a,size_t an,const uint64_t *b,size_t bn,const Tables &t,frame &f) noexcept {
    const auto s=t.shape;const size_t r=cyclic_period(s);const bool square=a==b&&an==bn;bool ok=false;
    if(s.bits==16&&!s.balanced&&s.recipe==Recipe::CooleyTukeyPQ){
        switch(s.radix){case 3:ok=ct_multiply<3>(out,a,an,b,bn,*t.ct,f,true);break;
            case 5:ok=ct_multiply<5>(out,a,an,b,bn,*t.ct,f,true);break;
            case 7:ok=ct_multiply<7>(out,a,an,b,bn,*t.ct,f,true);break;}
    }else if(s.bits>16||s.balanced){
#define WIDE_CYCLE(B) case B:ok=s.balanced?cyclic_wide<B,true>(out,a,an,b,bn,t,f):cyclic_wide<B,false>(out,a,an,b,bn,t,f);break
        // 16-bit digits reach this branch only balanced (an unsigned 16-bit ring is the classic or CT path above)
        switch(s.bits){case 16:ok=cyclic_wide<16,true>(out,a,an,b,bn,t,f);break;WIDE_CYCLE(17);WIDE_CYCLE(18);WIDE_CYCLE(19);
            case 20:ok=s.balanced&&cyclic_wide<20,true>(out,a,an,b,bn,t,f);break;}
#undef WIDE_CYCLE
    }else{
        frame_scope mark(f);const uint32_t n=s.branch,M=s.radix;
        double *work,*other;pq16_spectra(f.take((square?16:32)*size_t(s.nfull)+PQ16_SPECTRA_SLACK),s.nfull,square,&work,&other);
        auto forward=[&](double *d,const uint64_t *x,size_t xn){
            if(M==1){pq16_input_stage_w(d,x,int64_t(xn),n,&t.plan,nullptr,1);pq16_fwd_core_w(d,n,&t.plan,nullptr,1);}
            else pq16_pfa_fwd_w(d,x,int64_t(xn),n,M,&t.plan,nullptr,1);};
        if(!square)forward(other,b,bn);
        forward(work,a,an);
        const int cyc=4*sbn4::algo::min(an,bn)<=(size_t(1)<<16)?3:1;   // the narrow pack where every coefficient has at most 2^16 terms
        ok=pq16_conv_emit_w(out,int64_t(r),work,other,n,M,s.nfull,cyc,const_cast<pq16_plan *>(&t.plan),nullptr,1);
    }
    SBN4_INVARIANT(ok, "pq16 cyclic numerical emit invariant");
    // out may lie in the scratch's dead second spectrum (pq16_cyclic_out_in_scratch), which the branch's frame scope
    // has just released (poisoned under AddressSanitizer); the caller still owns it.
    SBN4_UNPOISON(out,8*r);
    uint64_t all=UINT64_MAX;for(size_t j=0;j<r;++j)all&=out[j];
    if(all==UINT64_MAX)memset(out,0,8*r);
}

// ---- v4 (2026-10-26): stored spectra (docs/design/spectrum.md), from v3 forward_spectrum / apply_spectrum (one
// worker): b's forward transform once, then products a x b with that spectrum as the preserved operand (every path's
// pointwise reads b's spectrum and overwrites a's), linear or the minus ring, bit-identical to multiply /
// cyclic_multiply of the same shape (the same forward, pointwise, inverse and emit). ----
template<unsigned B,bool S>[[gnu::noinline]] static void forward_wide(double *out,const uint64_t *b,size_t bn,const CtTables &t){
    switch(t.shape.radix){case 1:vx_forward<1,B,S>(out,b,bn,t);return;case 3:vx_forward<3,B,S>(out,b,bn,t);return;
        case 5:vx_forward<5,B,S>(out,b,bn,t);return;default:vx_forward<7,B,S>(out,b,bn,t);return;}
}
void forward_spectrum(double *out,const uint64_t *b,size_t bn,const Tables &t) noexcept {
    const auto s=t.shape;
    if(t.ct){
        if(s.bits>16||s.balanced){
            switch(s.bits){
                case 16:forward_wide<16,true>(out,b,bn,*t.ct);return;
                case 17:if(s.balanced)forward_wide<17,true>(out,b,bn,*t.ct);else forward_wide<17,false>(out,b,bn,*t.ct);return;
                case 18:if(s.balanced)forward_wide<18,true>(out,b,bn,*t.ct);else forward_wide<18,false>(out,b,bn,*t.ct);return;
                case 19:if(s.balanced)forward_wide<19,true>(out,b,bn,*t.ct);else forward_wide<19,false>(out,b,bn,*t.ct);return;
                case 20:forward_wide<20,true>(out,b,bn,*t.ct);return;}
        }
        switch(s.radix){case 3:ct_forward<3>(out,b,bn,*t.ct);return;case 5:ct_forward<5>(out,b,bn,*t.ct);return;
            case 7:ct_forward<7>(out,b,bn,*t.ct);return;}
        SBN4_INVARIANT(false, "pq16 spectrum: a CT shape's radix");
    }
    const uint32_t n=s.branch,M=s.radix;
    if(M==1){pq16_input_stage_w(out,b,int64_t(bn),n,&t.plan,nullptr,1);pq16_fwd_core_w(out,n,&t.plan,nullptr,1);}
    else pq16_pfa_fwd_w(out,b,int64_t(bn),n,M,&t.plan,nullptr,1);
}
void apply_spectrum(uint64_t *r,const uint64_t *a,size_t an,const double *cached,size_t bn,bool cyclic,const Tables &t,frame &f) noexcept {
    const auto s=t.shape;bool ok=false;
    if(t.ct){
        if(s.bits>16||s.balanced)ok=multiply_wide(r,a,an,nullptr,bn,t,f,cyclic,cached);
        else switch(s.radix){case 3:ok=ct_multiply<3>(r,a,an,nullptr,bn,*t.ct,f,cyclic,cached);break;
            case 5:ok=ct_multiply<5>(r,a,an,nullptr,bn,*t.ct,f,cyclic,cached);break;
            case 7:ok=ct_multiply<7>(r,a,an,nullptr,bn,*t.ct,f,cyclic,cached);break;}
    }else{
        frame_scope mark(f);const uint32_t n=s.branch,M=s.radix;double *A,*unused;
        pq16_spectra(f.take(16*size_t(s.nfull)+PQ16_SPECTRA_SLACK),s.nfull,true,&A,&unused);
        if(M==1){pq16_input_stage_w(A,a,int64_t(an),n,&t.plan,nullptr,1);pq16_fwd_core_w(A,n,&t.plan,nullptr,1);}
        else pq16_pfa_fwd_w(A,a,int64_t(an),n,M,&t.plan,nullptr,1);
        // as multiply (pq16_mul_core: linear, cyc 0) and cyclic_multiply (the narrow pack where every coefficient has at
        // most 2^16 terms)
        const int cyc=!cyclic?0:4*sbn4::algo::min(an,bn)<=(size_t(1)<<16)?3:1;
        ok=pq16_conv_emit_w(r,cyclic?int64_t(cyclic_period(s)):int64_t(an+bn),A,const_cast<double *>(cached),n,M,s.nfull,cyc,
                            const_cast<pq16_plan *>(&t.plan),nullptr,1);
    }
    SBN4_INVARIANT(ok, "pq16 stored-spectrum numerical emit invariant");
    if(cyclic){const size_t rp=cyclic_period(s);uint64_t all=UINT64_MAX;for(size_t j=0;j<rp;++j)all&=r[j];
        if(all==UINT64_MAX)memset(r,0,8*rp);}
}

// ---- v4 (2026-10-31): the dot of two products on stored spectra (docs/design/gcd.md: the HGCD's matrix products) ----
// r = a0 b0 + a1 b1: both pairs' pointwise products summed in registers into one spectrum D, with the inverse leaves
// fused once (the two-term kernels, core/pq16/engine.hpp pq16_pointwise2_ileaves), then the rest of the inverse and one
// emit, on the multiply's own kernels (pq16_conv_emit, ct_multiply, vx_multiply split at the pointwise); the leaves and
// the inverse are linear, so this is the emit of the sum. T: the digit products in one pair's coefficient; the narrow
// pack and the signed bias are sized for 2 T.
static void ct_pointwise2_any(double *D, const double *A0, const double *B0, const double *A1, const double *B1,
                              const CtTables &t) noexcept {
    switch (t.shape.radix) {
    case 1: ct_pointwise2<1>(D, A0, B0, A1, B1, t); return;
    case 3: ct_pointwise2<3>(D, A0, B0, A1, B1, t); return;
    case 5: ct_pointwise2<5>(D, A0, B0, A1, B1, t); return;
    default: ct_pointwise2<7>(D, A0, B0, A1, B1, t); return;
    }
}
template <unsigned B, bool S>
static bool dot_vx_tail(uint64_t *r, size_t rn, double *W, const CtTables &t, frame &f, size_t T, bool cyclic) noexcept {
    const unsigned n = t.shape.branch, M = t.shape.radix, N = t.shape.nfull;
    for (unsigned s = 0; s < M; ++s) {
        double *p = W + 2 * size_t(s) * n;
        if (M != 1) pq16_odd_inv(p, n, t.core);
        else pq16_inv_r8_only(p, n, t.core);
    }
    uint64_t *tail = nullptr;
    if (S && !cyclic) tail = f.template take<uint64_t>(vx_tail_limbs(t.shape));
    return vx_emit<B, S>(r, cyclic ? size_t(N) * B / 32 : rn, W, t, tail, unsigned(2 * T), cyclic);
}
// The classic recipe's pointwise of a dot: D (W0) = A0 B0 + A1 B1 with the inverse leaves.
static void dot_classic_pointwise(double *W0, const double *A0, const double *B0, const double *A1, const double *B1,
                                  const Tables &t) noexcept {
    const auto s = t.shape;
    const uint32_t n = s.branch, M = s.radix, N = s.nfull;
    pq16_plan *pl = const_cast<pq16_plan *>(&t.plan);
    if (M == 1) {
        pq16_pointwise2_ileaves(W0, A0, B0, A1, B1, n, 1.0 / double(n), pq16_shape_of(n).leaf, pl);
        return;
    }
    const double sc = 1.0 / double(N);
    const double *wrt = M == 3 ? PQ16_W3_RE : M == 5 ? PQ16_W5_RE : PQ16_W7_RE;
    const double *wit = M == 3 ? PQ16_W3_IM : M == 5 ? PQ16_W5_IM : PQ16_W7_IM;
    const uint32_t leaf = pq16_odd_leaf(n);
    pq16_pointwise2_ileaves(W0, A0, B0, A1, B1, n, sc, leaf, pl);
    for (uint32_t b = 1; b <= M / 2u; ++b) {
        const size_t lo = 2u * size_t(n) * b, hi = 2u * size_t(n) * (M - b);
        const double *const S[8] = {A0 + lo, A0 + hi, B0 + lo, B0 + hi, A1 + lo, A1 + hi, B1 + lo, B1 + hi};
        pq16_pointwise2_cross_ileaves(W0 + lo, W0 + hi, S, n, sc, wrt[b], wit[b], leaf, pl);
    }
}
// The rows of a matrix product's pointwise (core/pq16/engine.hpp pq16_pointwise_rows_ileaves): D_rc over A_rc.
// pt: a team's part of it (engine.hpp q_part), nullptr: all of it.
template <unsigned C>
static void rows_pointwise(double *const (*A)[2], const double *const B[2][2], unsigned R, const Tables &t,
                           q_part *pt = nullptr) noexcept {
    const auto s = t.shape;
    if (t.ct) {
        switch (s.radix) {
        case 1: ct_pointwise_rows<1, C>(A, B, R, *t.ct, pt); return;
        case 3: ct_pointwise_rows<3, C>(A, B, R, *t.ct, pt); return;
        case 5: ct_pointwise_rows<5, C>(A, B, R, *t.ct, pt); return;
        default: ct_pointwise_rows<7, C>(A, B, R, *t.ct, pt); return;
        }
    }
    const uint32_t n = s.branch, M = s.radix, N = s.nfull;
    pq16_plan *pl = const_cast<pq16_plan *>(&t.plan);
    if (M == 1) {
        pq16_pointwise_rows_ileaves<C>(A, B, R, n, 1.0 / double(n), pq16_shape_of(n).leaf, pl, pt);
        return;
    }
    const double sc = 1.0 / double(N);
    const double *wrt = M == 3 ? PQ16_W3_RE : M == 5 ? PQ16_W5_RE : PQ16_W7_RE;
    const double *wit = M == 3 ? PQ16_W3_IM : M == 5 ? PQ16_W5_IM : PQ16_W7_IM;
    const uint32_t leaf = pq16_odd_leaf(n);
    pq16_pointwise_rows_ileaves<C>(A, B, R, n, sc, leaf, pl, pt);
    for (uint32_t b = 1; b <= M / 2u; ++b)
        pq16_pointwise_rows_cross_ileaves<C>(A, B, R, 2u * size_t(n) * b, 2u * size_t(n) * (M - b), n, sc, wrt[b], wit[b],
                                             leaf, pl, pt);
}
// A dot after its pointwise (W0: the summed spectrum, the inverse leaves done): the rest of the inverse and the emit on
// the multiply's own kernels (ring: into the ring's limbs, canonical).
static void dot_tail(uint64_t *r, size_t rn, double *W0, size_t T, bool cyclic, const Tables &t, frame &f) noexcept {
    const auto s = t.shape;
    const size_t N = s.nfull;
    frame_scope mark(f);
    bool ok = false;
    if (t.ct) {
        if (s.bits > 16 || s.balanced) {
#define DOT_VX(Bits, Signed) dot_vx_tail<Bits, Signed>(r, rn, W0, *t.ct, f, T, cyclic)
            switch (s.bits) {
            case 16: ok = DOT_VX(16, true); break;
            case 17: ok = s.balanced ? DOT_VX(17, true) : DOT_VX(17, false); break;
            case 18: ok = s.balanced ? DOT_VX(18, true) : DOT_VX(18, false); break;
            case 19: ok = s.balanced ? DOT_VX(19, true) : DOT_VX(19, false); break;
            case 20: ok = DOT_VX(20, true); break;
            }
#undef DOT_VX
        } else {
            const unsigned n = s.branch;
            for (unsigned b = 0; b < s.radix; ++b) pq16_odd_inv(W0 + 2 * size_t(b) * n, n, t.ct->core);
            switch (s.radix) {
            case 3: ok = ct_emit<3>(r, cyclic ? N / 2 : rn, W0, *t.ct, cyclic); break;
            case 5: ok = ct_emit<5>(r, cyclic ? N / 2 : rn, W0, *t.ct, cyclic); break;
            case 7: ok = ct_emit<7>(r, cyclic ? N / 2 : rn, W0, *t.ct, cyclic); break;
            }
        }
    } else {
        const uint32_t n = s.branch, M = s.radix;
        pq16_plan *pl = const_cast<pq16_plan *>(&t.plan);
        const bool narrow = 2 * T <= (size_t(1) << 16);   // as pq16_conv_emit: every coefficient at most 2^16 digit products
        const int cyc = cyclic ? 1 : 0;
        const int64_t rl = int64_t(cyclic ? cyclic_period(s) : rn);
        if (M == 1) {
            pq16_inv_r8_only(W0, n, pl);
            ok = narrow ? pq16_inv_final_emit<true>(r, rl, W0, n, pl, cyc) : pq16_inv_final_emit(r, rl, W0, n, pl, cyc);
        } else {
            for (uint32_t b = 0; b < M; ++b) pq16_odd_inv(W0 + 2u * size_t(n) * b, n, pl);
            ok = narrow ? pq16_pfa_emit<true>(r, rl, W0, n, M, pl, cyc) : pq16_pfa_emit(r, rl, W0, n, M, pl, cyc);
        }
    }
    SBN4_INVARIANT(ok, "pq16 dot numerical emit invariant");
    if (cyclic) {
        const size_t rp = cyclic_period(s);
        uint64_t all = UINT64_MAX;
        for (size_t j = 0; j < rp; ++j) all &= r[j];
        if (all == UINT64_MAX) memset(r, 0, 8 * rp);
    }
}
// r = a0 b0 + a1 b1 (ring: mod B^c - 1 into the ring's limbs; else r[0 .. rn)), from the four stored spectra; terms: the
// shorter operand's limbs of the larger pair. consume: A0 is the work (overwritten), else a spectrum of the scratch.
void dot_spectra(uint64_t *r, size_t rn, const double *A0, const double *B0, const double *A1, const double *B1,
                 size_t terms, bool cyclic, bool consume, const Tables &t, frame &f) noexcept {
    const auto s = t.shape;
    const size_t N = s.nfull, T = (64 * terms + s.bits - 1) / s.bits + 1;
    frame_scope mark(f);
    double *W0 = const_cast<double *>(A0);
    if (!consume) {
        double *unused;
        pq16_spectra(f.take(16 * N + PQ16_SPECTRA_SLACK), uint32_t(N), true, &W0, &unused);
    }
    if (t.ct) ct_pointwise2_any(W0, A0, B0, A1, B1, *t.ct);
    else dot_classic_pointwise(W0, A0, B0, A1, B1, t);
    dot_tail(r, rn, W0, T, cyclic, t, f);
}
// The rows of a matrix product (rows <= 2, cols 1 or 2): r[i][j] = A_i0 B_0j + A_i1 B_1j over A_ij, the pointwise of all
// of them in one pass, then each one's inverse and emit as dot_spectra's.
void dot_rows(uint64_t *const r[2][2], size_t rn, double *const A[2][2], const double *const B[2][2], unsigned rows,
              unsigned cols, size_t terms, bool cyclic, const Tables &t, frame &f) noexcept {
    const size_t T = (64 * terms + t.shape.bits - 1) / t.shape.bits + 1;
    if (cols == 2) rows_pointwise<2>(A, B, rows, t);
    else rows_pointwise<1>(A, B, rows, t);
    for (unsigned i = 0; i < rows; ++i)
        for (unsigned j = 0; j < cols; ++j) dot_tail(r[i][j], rn, A[i][j], T, cyclic, t, f);
}

// ---- v4: the measured envelope (contract 03: worst-case empirical) ----
// A shape runs only if the sweep admitted it (src/gen/znver5/pq16_envelope.hpp, sorted by
// (N, radix, recipe, bits, balanced)); v3's caps alone are not evidence.
// Direct-indexed O(1) lookup tables over (lg(branch) in [6..19], radix in {1,3,5,7}, recipe in {0,1},
// bits in [16..20], balanced in {0,1}): 1120 bytes each in .rodata, verified at compile time against
// every entry of the generated envelope, fold, and rest tables.
constexpr unsigned pq16_lut_lg_min = 6, pq16_lut_lg_max = 19;
constexpr unsigned pq16_lut_size = (pq16_lut_lg_max - pq16_lut_lg_min + 1) * 4 * 2 * 5 * 2;
constexpr int pq16_lut_slot(uint32_t branch, uint32_t radix, uint8_t recipe, uint8_t bits, bool balanced) noexcept {
    if (!branch || (branch & (branch - 1))) return -1;
    const unsigned lg = unsigned(__builtin_ctz(branch));
    if (lg < pq16_lut_lg_min || lg > pq16_lut_lg_max) return -1;
    if (!(radix & 1u) || radix > 7u) return -1;
    if (recipe > 1u || bits < 16u || bits > 20u) return -1;
    return int(((((lg - pq16_lut_lg_min) * 4u + (radix >> 1)) * 2u + recipe) * 5u + (bits - 16u)) * 2u +
               unsigned(balanced));
}
struct AdmittedLut {
    uint8_t idx[pq16_lut_size];
    bool ok;
};
template <class Entry, unsigned N, bool RequireRing = false>
constexpr AdmittedLut make_admitted_lut(const Entry (&arr)[N]) noexcept {
    static_assert(N < 255, "pq16 admitted LUT uses uint8_t indices");
    AdmittedLut lut{};
    for (unsigned i = 0; i < pq16_lut_size; ++i) lut.idx[i] = 255;
    lut.ok = true;
    for (unsigned i = 0; i < N; ++i) {
        const auto &a = arr[i];
        if constexpr (RequireRing) {
            if (!a.ring) continue;
        }
        const int slot = pq16_lut_slot(a.branch, a.radix, a.recipe, a.bits, a.balanced);
        if (slot < 0 || a.nfull != a.branch * a.radix || lut.idx[slot] != 255) {
            lut.ok = false;
            return lut;
        }
        lut.idx[slot] = uint8_t(i);
    }
    return lut;
}
inline constexpr AdmittedLut k_envelope_lut = make_admitted_lut(gen::pq16_envelope_worst);
inline constexpr AdmittedLut k_fold_lut = make_admitted_lut(gen::pq16_fold_worst);
inline constexpr AdmittedLut k_rest_lut = make_admitted_lut<gen::pq16_rest_admitted, gen::pq16_rest_count, true>(gen::pq16_rest_worst);
static_assert(k_envelope_lut.ok && k_fold_lut.ok && k_rest_lut.ok, "pq16 admitted LUT covers all generated entries");

static const gen::pq16_admitted *envelope_entry(Shape s) noexcept {
    if (s.centered) return nullptr;
    const int slot = pq16_lut_slot(s.branch, s.radix, uint8_t(s.recipe), s.bits, s.balanced);
    if (slot >= 0 && s.nfull == s.branch * s.radix) {
        const uint8_t i = k_envelope_lut.idx[slot];
        return i < gen::pq16_envelope_count ? &gen::pq16_envelope_worst[i] : nullptr;
    }
    auto less = [](const gen::pq16_admitted &a, const Shape &b) {
        if (a.nfull != b.nfull) return a.nfull < b.nfull;
        if (a.radix != b.radix) return a.radix < b.radix;
        if (a.recipe != uint8_t(b.recipe)) return a.recipe < uint8_t(b.recipe);
        if (a.bits != b.bits) return a.bits < b.bits;
        return a.balanced < b.balanced;
    };
    unsigned lo = 0, hi = gen::pq16_envelope_count;
    while (lo < hi) {
        const unsigned mid = (lo + hi) / 2;
        if (less(gen::pq16_envelope_worst[mid], s)) lo = mid + 1;
        else hi = mid;
    }
    if (lo == gen::pq16_envelope_count) return nullptr;
    const auto &a = gen::pq16_envelope_worst[lo];
    return a.nfull == s.nfull && a.radix == s.radix && a.recipe == uint8_t(s.recipe) && a.bits == s.bits &&
                   a.balanced == s.balanced
               ? &a
               : nullptr;
}
static bool admitted(Shape s) noexcept { return envelope_entry(s) != nullptr; }

// The fold range of a shape's minus ring (src/gen/znver5/pq16_fold.hpp, same order), or null.
static const gen::pq16_fold_admitted *fold_admitted(Shape s) noexcept {
    if (s.centered) return nullptr;
    const int slot = pq16_lut_slot(s.branch, s.radix, uint8_t(s.recipe), s.bits, s.balanced);
    if (slot < 0 || s.nfull != s.branch * s.radix) return nullptr;
    const uint8_t i = k_fold_lut.idx[slot];
    return i < gen::pq16_fold_count ? &gen::pq16_fold_worst[i] : nullptr;
}

// The (ring, rest) bound of a shape's minus ring (src/gen/znver5/pq16_rest.hpp, same order), or null.
static const gen::pq16_rest_admitted *rest_admitted(Shape s) noexcept {
    if (s.centered) return nullptr;
    const int slot = pq16_lut_slot(s.branch, s.radix, uint8_t(s.recipe), s.bits, s.balanced);
    if (slot < 0 || s.nfull != s.branch * s.radix) return nullptr;
    const uint8_t i = k_rest_lut.idx[slot];
    return i < gen::pq16_rest_count ? &gen::pq16_rest_worst[i] : nullptr;
}

// ---- v4: shape families (contract 05: a rule picks a family, the family picks N) ----
// A family is one of the candidate constructions of select() above: the classic 16-bit
// plan, or (bits, radix, variant). shape_of rebuilds the smallest shape of that family for
// a size exactly as select() builds its candidates, without pricing anything.
// (Variants 1, 3, 5 and 7 were the right-angle ones, dropped 2026-10-20.)
enum : uint8_t { v_base = 0, v_pfa16 = 2, v_bal_ct = 4, v_large_ct = 6 };
static Shape shape_of(Family f, size_t an, size_t bn) noexcept {
    if (f.classic) return execution_shape(query(an, bn), 1);
    const unsigned b = f.bits, m = f.radix;
    if (f.variant == v_large_ct) {
        const Recipe r = Recipe::CooleyTukeyPQ;
        const size_t need = ((64 * an + 15) / 16 + (64 * bn + 15) / 16) / 2;
        const auto input = variable_input(an, bn, 16);
        unsigned n = 256;
        while (size_t(m) * n < need) n *= 2;
        Shape s{m * n, n, m, false, r, 16, true};
        unsigned nb = n;
        while (!variable_supported(s, input) && size_t(m) * nb < 2 * need) { nb *= 2; s = Shape{m * nb, nb, m, false, r, 16, true}; }
        return s;
    }
    const auto input = variable_input(an, bn, b);
    const size_t need = (input.unsigned_required + 1) / 2;
    unsigned n = m == 1 ? 512 : m == 3 ? 256 : b == 16 ? 128 : 64;
    while (size_t(m) * n < need) n *= 2;
    Shape s{m * n, n, m, false, b == 16 && m == 1 ? Recipe::PfaPQ : Recipe::CooleyTukeyPQ, b};
    switch (f.variant) {
    case v_base: return s;
    case v_pfa16: s.recipe = Recipe::PfaPQ; return s;
    default: {
        const Recipe r = Recipe::CooleyTukeyPQ;
        unsigned nb = n;
        while (!variable_supported(Shape{m * nb, nb, m, false, Recipe::CooleyTukeyPQ, b, true}, input) && size_t(m) * nb < 2 * need)
            nb *= 2;
        return Shape{m * nb, nb, m, false, r, b, true};
    }
    }
}
// select() with the winner's family recorded (W1, no bit restriction, no budget).
static Family search_family(size_t an, size_t bn, bool square) noexcept {
    const unsigned workers = 1;
    auto price = [&](Shape s) { return native_cost(s, an, bn); };
    const Family classic{true, 16, 0, 0};
    const Shape old = execution_shape(query(an, bn), workers);
    if (!old.nfull || an + bn < 256 || an + bn > 262144) return classic;
    if (an + bn > 16384) {
        Family best = classic;
        double lowest = admitted(old) ? price(old) : INFINITY;
        const size_t need = ((64 * an + 15) / 16 + (64 * bn + 15) / 16) / 2;
        const auto input = variable_input(an, bn, 16);
        for (unsigned m : {3u, 5u, 7u}) {
            unsigned n = 256;
            while (size_t(m) * n < need) n *= 2;
            if (size_t(m) * n <= 131072 || size_t(m) * n > 524288) continue;
            for (uint8_t v : {v_large_ct}) {
                const Family f{false, 16, uint8_t(m), v};
                const Shape s = shape_of(f, an, bn);
                if (!variable_supported(s, input) || !admitted(s)) continue;
                const double c = price(s);
                if (c < lowest) { lowest = c; best = f; }
            }
        }
        return best;
    }
    Family families[64]{};
    Shape candidates[64]{};
    double costs[64]{};
    unsigned count = 0;
    double lowest = INFINITY;
    auto consider = [&](Family f, const VariableInput *input) {
        const Shape s = shape_of(f, an, bn);
        if (s.nfull > 32768 || (s.bits > 16 && !(input ? variable_supported(s, *input) : variable_supported(s, an, bn)))) return;
        if (!admitted(s) || !supported(s, an, bn, 1)) return;
        const double c = price(s);
        families[count] = f;
        candidates[count] = s;
        costs[count++] = c;
        if (c < lowest) lowest = c;
    };
    consider(classic, nullptr);
    for (unsigned b = 16; b <= 20; ++b) {
        const auto input = variable_input(an, bn, b);
        const size_t need = (input.unsigned_required + 1) / 2;
        for (unsigned m : {1u, 3u, 5u, 7u}) {
            unsigned n = m == 1 ? 512 : m == 3 ? 256 : b == 16 ? 128 : 64;
            while (size_t(m) * n < need) n *= 2;
            if (b > 16 && m == 7 && n > 2048) continue;
            const uint8_t bb = uint8_t(b), mm = uint8_t(m);
            if (b == 16 && m != 1) {
                consider(Family{false, bb, mm, v_base}, nullptr);
                consider(Family{false, bb, mm, v_pfa16}, nullptr);
            } else {
                consider(Family{false, bb, mm, v_base}, &input);
                if (b > 16) consider(Family{false, bb, mm, v_bal_ct}, &input);
            }
        }
    }
    // Near ties do not justify a much larger root table and setup cost (as select()).
    unsigned best = 0;
    size_t bytes = SIZE_MAX;
    double best_cost = INFINITY;
    for (unsigned j = 0; j < count; ++j)
        if (costs[j] < best_cost) { best = j; best_cost = costs[j]; bytes = table_bytes(candidates[j]); }
    const size_t worthwhile = bytes - bytes / 8;
    for (unsigned j = 0; j < count; ++j)
        if (costs[j] <= 1.01 * lowest) {
            const size_t tb = table_bytes(candidates[j]);
            if (tb <= worthwhile && tb < bytes) { best = j; bytes = tb; }
        }
    (void)square;
    return families[best];
}
}  // namespace sbn4::core::pq16

namespace sbn4::core {

bool pq16_supported(pq16_shape s, size_t an, size_t bn) noexcept { return pq16::supported(s, an, bn, 1) && pq16::admitted(s); }
bool pq16_code_supported(pq16_shape s, size_t an, size_t bn) noexcept { return pq16::supported(s, an, bn, 1); }

size_t pq16_linear_capacity(pq16_shape s, size_t bn) noexcept {
    using namespace pq16;
    constexpr size_t top = size_t(1) << 20;   // supported's operand bound
    if (!bn || bn > top || !s.branch || (s.branch & (s.branch - 1)) || s.nfull != s.branch * s.radix ||
        (s.radix != 1 && s.radix != 3 && s.radix != 5 && s.radix != 7))
        return 0;
    size_t an = 0;
    if (s.balanced || s.bits > 16) {   // variable_supported: digits within 2 nfull, the length caps
        if (s.centered || s.bits < 16 || s.bits > 20 || s.recipe != Recipe::CooleyTukeyPQ || s.branch < 128) return 0;
        const unsigned cap = s.balanced ? balanced_cap(s.bits, s.radix)
                                        : s.bits == 17 ? 32768 : s.bits == 18 ? (s.radix == 5 ? 5120 : 8192) : s.bits == 19 ? 2048 : 0;
        const size_t limit = s.bits == 16 ? 262144 : 16384;
        if (s.nfull > cap || (s.bits == 16 && !s.balanced) || bn >= limit) return 0;
        const size_t d2 = 2 * size_t(s.nfull), b64 = 64 * bn, qb = b64 / s.bits;
        if (s.balanced) {   // floor(64 an / bits) + qb + 1 <= 2 nfull
            if (qb + 1 > d2) return 0;
            an = ((d2 - qb) * s.bits - 1) / 64;
        } else {   // ceil(64 an / bits) + ceil(64 bn / bits) - 1 <= 2 nfull
            const size_t cb = qb + (b64 % s.bits != 0);
            if (cb > d2 + 1) return 0;
            an = (d2 + 1 - cb) * s.bits / 64;
        }
        an = sbn4::algo::min(an, limit - bn);
        if (an + bn < 256) return 0;
    } else {   // 16-bit unsigned PFA / CT: 2 (an + bn) <= nfull
        if (s.centered || s.bits != 16 || s.branch < 128) return 0;
        if (s.recipe == Recipe::CooleyTukeyPQ ? (s.radix == 1 || s.nfull > 32768)
                                              : (s.recipe != Recipe::PfaPQ || s.nfull > PQ16_MAX_N ||
                                                 (s.radix == 7 && s.nfull > PQ16_PFA7_MAX_N)))
            return 0;
        if (2 * bn >= s.nfull) return 0;
        an = s.nfull / 2 - bn;
    }
    return sbn4::algo::min(an, top);
}

size_t pq16_table_bytes(pq16_shape s) noexcept { return pq16::table_bytes(s); }

const pq16::Tables *pq16_prepare(frame &tables, pq16_shape s) noexcept { return pq16::prepare(tables, s); }

size_t pq16_scratch_bytes(pq16_shape s, size_t an, size_t bn, bool one) noexcept {
    // v3's bound plus 64 bytes so the first allocation can be aligned to 64.
    return pq16::scratch_bytes(s, an, bn, 1, one) + 64;
}

void mul_pq16(limb *r, const limb *a, size_t an, const limb *b, size_t bn, const pq16::Tables &t, void *scratch,
              size_t scratch_bytes) noexcept {
    // contract 03 (range): the shape runs an x bn (admitted), its scratch; contract 01: r apart from a and b
    SBN4_REQUIRE(pq16_supported(t.shape, an, bn) && scratch_bytes >= pq16_scratch_bytes(t.shape, an, bn, a == b && an == bn),
                 "mul_pq16: pq16_supported(shape, an, bn) and its scratch");
    SBN4_REQUIRE(disjoint_limbs(r, an + bn, a, an) && disjoint_limbs(r, an + bn, b, bn), "mul_pq16: r apart from a and b");
    frame space(scratch, scratch_bytes);
    pq16::multiply(r, a, an, b, bn, t, space);
}

pq16_shape pq16_search(size_t an, size_t bn, bool square) noexcept { return pq16::select(an, bn, 1, 0, 0, square, 0); }

pq16_family pq16_search_family(size_t an, size_t bn, bool square) noexcept { return pq16::search_family(an, bn, square); }

pq16_shape pq16_shape_of(pq16_family f, size_t an, size_t bn) noexcept { return pq16::shape_of(f, an, bn); }

double pq16::native_cost_of(Shape s, size_t an, size_t bn) noexcept { return native_cost(s, an, bn); }

bool pq16_cyclic_code_supported(pq16_shape s, size_t an, size_t bn) noexcept { return pq16::cyclic_supported(s, an, bn); }

bool pq16_fold_range(pq16_shape s, uint64_t &lo, uint64_t &hi) noexcept {
    const auto *f = pq16::fold_admitted(s);
    if (!f) return false;
    lo = f->lo;
    hi = f->hi;
    return true;
}

bool pq16_ring_rest(pq16_shape s, uint64_t &rest_hi) noexcept {
    const auto *f = pq16::rest_admitted(s);
    if (!f) return false;
    rest_hi = f->rest_hi;
    return true;
}

size_t pq16_cyclic_scratch_bytes(pq16_shape s, bool one) noexcept { return pq16::cyclic_scratch_bytes(s, one) + 64; }

void mul_pq16_cyclic(limb *r, const limb *a, size_t an, const limb *b, size_t bn, const pq16::Tables &t, void *scratch,
                     size_t scratch_bytes) noexcept {
    const size_t ring = pq16_ring_limbs(t.shape);
    SBN4_REQUIRE(pq16_cyclic_code_supported(t.shape, an, bn) && scratch_bytes >= pq16_cyclic_scratch_bytes(t.shape, a == b && an == bn),
                 "mul_pq16_cyclic: pq16_cyclic_code_supported(shape, an, bn) and its scratch");
    SBN4_REQUIRE(disjoint_limbs(r, ring, b, bn) && (r == a || disjoint_limbs(r, ring, a, an)), "mul_pq16_cyclic: r apart from b, a or apart");
    frame space(scratch, scratch_bytes);
    pq16::cyclic_multiply(r, a, an, b, bn, t, space);
}

limb *pq16_cyclic_out_in_scratch(pq16_shape s, void *scratch) noexcept {
    if (!(s.recipe == pq16::Recipe::CooleyTukeyPQ || s.bits > 16 || s.balanced)) return nullptr;   // cyclic_multiply's branches
    double *A, *D;   // the engine's first take: its frame on the scratch, 64-byte aligned (pq16_spectra)
    pq16::pq16_spectra(reinterpret_cast<void *>((uintptr_t(scratch) + 63) & ~uintptr_t(63)), s.nfull, false, &A, &D);
    return reinterpret_cast<limb *>(D);
}

size_t pq16_spectrum_bytes(pq16_shape s) noexcept { return 16 * size_t(s.nfull) + 4096 + 64; }

const double *pq16_spectrum_at(const void *storage) noexcept {
    return pq16::pq16_page_at(uintptr_t(storage), 2048 + 256);   // the engine's second spectrum's page offset (pq16_spectra)
}

void pq16_forward(void *storage, const limb *b, size_t bn, const pq16::Tables &t) noexcept {
    pq16::forward_spectrum(const_cast<double *>(pq16_spectrum_at(storage)), b, bn, t);
}

size_t pq16_apply_scratch_bytes(pq16_shape s, size_t an, size_t bn, bool ring) noexcept {
    return ring ? pq16_cyclic_scratch_bytes(s, true) : pq16_scratch_bytes(s, an, bn, true);   // a's spectrum only
}

void pq16_apply(limb *r, const limb *a, size_t an, const void *storage, size_t bn, bool ring, const pq16::Tables &t,
                void *scratch, size_t scratch_bytes) noexcept {
    frame space(scratch, scratch_bytes);
    pq16::apply_spectrum(r, a, an, pq16_spectrum_at(storage), bn, ring, t, space);
}

// The summed coefficient of `terms` limbs' digit products within the emit's exact range.
static bool dot_range(pq16_shape s, size_t terms) noexcept {
    using u128 = unsigned __int128;
    const unsigned B = s.bits;
    const u128 two = 2 * u128((64 * terms + B - 1) / B + 1);   // digit products of the summed coefficient
    if (s.recipe == pq16::Recipe::CooleyTukeyPQ && B == 16 && !s.balanced && two > (u128(1) << 16)) return false;  // narrow
    if (s.balanced) return (two << (2 * B - 2)) < (u128(1) << 50);   // the bias and the value within the exact range
    const u128 D = (u128(1) << B) - 1;
    return two * D * D < (u128(1) << 51);
}

bool pq16_dot_admits(pq16_shape s, size_t terms) noexcept {
    const auto *w = pq16::envelope_entry(s);
    // The sum's error at most twice the product's, below the 0.25.
    return w && w->max_error <= 0.125 && dot_range(s, terms);
}

bool pq16_dot_ring_admits(pq16_shape s, size_t an, size_t bn) noexcept {
    const uint64_t c = pq16_ring_limbs(s), t = uint64_t(an) + bn;
    if (!an || !bn || an > c || bn > c || !pq16::cyclic_supported(s, an, bn)) return false;
    if (t <= c) return pq16_code_supported(s, an, bn) && pq16_dot_admits(s, sbn4::algo::min(an, bn));   // no wrap
    // The fold sweep's worst over its range (both splits; the error falls with the shorter support), as mulmid's ring.
    const auto *f = pq16::fold_admitted(s);
    return f && f->max_error <= 0.125 && t >= f->lo && t <= f->hi && dot_range(s, sbn4::algo::min(an, bn));
}

size_t pq16_dot_scratch_bytes(pq16_shape s, bool consume) noexcept {
    return (consume ? 0 : 16 * size_t(s.nfull) + PQ16_SPECTRA_SLACK) + 64 + 8 * pq16::vx_tail_limbs(s) + 128;
}

void pq16_dot(limb *r, size_t rn, void *a0, const void *b0, void *a1, const void *b1, size_t terms, bool ring,
              bool consume, const pq16::Tables &t, void *scratch, size_t scratch_bytes) noexcept {
    frame space(scratch, scratch_bytes);
    pq16::dot_spectra(r, rn, pq16_spectrum_at(a0), pq16_spectrum_at(b0), pq16_spectrum_at(a1), pq16_spectrum_at(b1), terms,
                      ring, consume, t, space);
}

void pq16_dot_rows(limb *const r[2][2], size_t rn, void *const a[2][2], const void *const b[2][2], unsigned rows,
                   unsigned cols, size_t terms, bool ring, const pq16::Tables &t, void *scratch,
                   size_t scratch_bytes) noexcept {
    SBN4_INVARIANT(rows >= 1 && rows <= 2 && cols >= 1 && cols <= 2, "pq16 dot rows: a 2 x 2 matrix's rows");
    frame space(scratch, scratch_bytes);
    double *A[2][2] = {};
    const double *B[2][2] = {};
    for (unsigned i = 0; i < 2; ++i)
        for (unsigned j = 0; j < 2; ++j) {
            if (i < rows) A[i][j] = const_cast<double *>(pq16_spectrum_at(a[i][j]));
            if (j < cols) B[i][j] = pq16_spectrum_at(b[i][j]);
        }
    pq16::dot_rows(r, rn, A, B, rows, cols, terms, ring, t, space);
}

void pq16_dot_rows_pointwise(void *const a[2][2], const void *const b[2][2], unsigned rows, unsigned cols,
                             const pq16::Tables &t, unsigned part, unsigned parts) noexcept {
    SBN4_INVARIANT(rows >= 1 && rows <= 2 && cols >= 1 && cols <= 2 && part < parts,
                   "pq16 dot rows: a 2 x 2 matrix's rows, a part of them");
    double *A[2][2] = {};
    const double *B[2][2] = {};
    for (unsigned i = 0; i < 2; ++i)
        for (unsigned j = 0; j < 2; ++j) {
            if (i < rows) A[i][j] = const_cast<double *>(pq16_spectrum_at(a[i][j]));
            if (j < cols) B[i][j] = pq16_spectrum_at(b[i][j]);
        }
    // The part's share of the spectrum's N / 64 groups (the last part to the end).
    const uint64_t groups = t.shape.nfull / 64u;
    pq16::q_part own{uint32_t(groups * part / parts), part + 1 == parts ? UINT32_MAX : uint32_t(groups * (part + 1) / parts), 0};
    pq16::q_part *pt = parts > 1 ? &own : nullptr;
    if (cols == 2) pq16::rows_pointwise<2>(A, B, rows, t, pt);
    else pq16::rows_pointwise<1>(A, B, rows, t, pt);
}

void pq16_dot_tail(limb *r, size_t rn, void *a, size_t terms, bool ring, const pq16::Tables &t, void *scratch,
                   size_t scratch_bytes) noexcept {
    frame space(scratch, scratch_bytes);
    const size_t T = (64 * terms + t.shape.bits - 1) / t.shape.bits + 1;
    pq16::dot_tail(r, rn, const_cast<double *>(pq16_spectrum_at(a)), T, ring, t, space);
}

// ---- v4: products on a team (bench/runs/2026-10-22_mt/PLAN.md P1a; core/pq16/mt.hpp) ----
// The wide-codec CT shapes (vx_multiply; radix 3, 5, 7 where the branch plan is the classic one); every other shape
// has no split yet.
#define PQ16_VX_DISPATCH(CALL)                                                                               \
    switch (t.shape.bits) {                                                                                  \
    case 16: if (t.shape.balanced) ran = CALL(16, true); break;                                              \
    case 17: ran = t.shape.balanced ? CALL(17, true) : CALL(17, false); break;                               \
    case 18: ran = t.shape.balanced ? CALL(18, true) : CALL(18, false); break;                               \
    case 19: ran = t.shape.balanced ? CALL(19, true) : CALL(19, false); break;                               \
    case 20: if (t.shape.balanced) ran = CALL(20, true); break;                                              \
    }
static bool team_split(const pq16::Tables &t) noexcept {
    return t.ct && (t.shape.bits > 16 || t.shape.balanced);
}

// The linear product (cyclic false) or the minus ring (true) on the team.
static bool vx_team(limb *r, const limb *a, size_t an, const limb *b, size_t bn, const pq16::Tables &t, void *scratch,
                    size_t scratch_bytes, team_view tm, bool cyclic, const double *cached = nullptr) noexcept {
#ifdef SBN4_MT_PROFILE
    if (!tm.t || tm.width < 1 || !team_split(t)) return false;
#else
    if (!tm.t || tm.width < 2 || !team_split(t)) return false;
#endif
    frame space(scratch, scratch_bytes);
    bool ran = false, ok = false;
#define PQ16_VX_TEAM(B, S) pq16::vx_multiply_team<B, S>(r, a, an, b, bn, *t.ct, space, cyclic, tm, ok, cached)
    PQ16_VX_DISPATCH(PQ16_VX_TEAM)
#undef PQ16_VX_TEAM
    if (ran) SBN4_INVARIANT(ok, "variable FFT numerical emit invariant (team)");
    return ran;
}

bool mul_pq16_cyclic_team(limb *r, const limb *a, size_t an, const limb *b, size_t bn, const pq16::Tables &t,
                          void *scratch, size_t scratch_bytes, team_view tm) noexcept {
    if (!(t.shape.bits > 16 || t.shape.balanced)) return false;  // the wide codecs' ring (cyclic_multiply's branch)
    if (!vx_team(r, a, an, b, bn, t, scratch, scratch_bytes, tm, true)) return false;
    const size_t ring = pq16_ring_limbs(t.shape);
    SBN4_UNPOISON(r, 8 * ring);   // as cyclic_multiply: r may lie in the released scratch
    uint64_t all = UINT64_MAX;
    for (size_t j = 0; j < ring; ++j) all &= r[j];
    if (all == UINT64_MAX) memset(r, 0, 8 * ring);
    return true;
}

bool pq16_forward_team(void *storage, const limb *b, size_t bn, const pq16::Tables &t, void *scratch, size_t scratch_bytes,
                       team_view tm) noexcept {
    if (!tm.t || tm.width < 2 || !team_split(t)) return false;
    frame space(scratch, scratch_bytes);
    double *D = const_cast<double *>(pq16_spectrum_at(storage));
    bool ran = false;
#define PQ16_VX_FWD(B, S) pq16::vx_forward_team<B, S>(D, b, bn, *t.ct, space, tm)
    PQ16_VX_DISPATCH(PQ16_VX_FWD)
#undef PQ16_VX_FWD
    return ran;
}

size_t pq16_apply_team_scratch_bytes(pq16_shape s, size_t an, size_t bn, bool ring, unsigned width) noexcept {
    return ring ? pq16_cyclic_team_scratch_bytes(s, width, true) : pq16_team_scratch_bytes(s, an, bn, width, true);
}

size_t pq16_forward_team_scratch_bytes(pq16_shape s, unsigned width) noexcept {
    // vx_mt_setup_forward takes no spectrum (it writes the storage's), only the rows mode's share (no logical limbs)
    if (width < 2 || !(s.bits > 16 || s.balanced) || s.recipe != pq16::Recipe::CooleyTukeyPQ) return 0;
    return pq16::mt_rows_bytes(s.nfull, s.branch, width, false) + 64;
}

bool pq16_apply_team(limb *r, const limb *a, size_t an, const void *storage, size_t bn, bool ring, const pq16::Tables &t,
                     void *scratch, size_t scratch_bytes, team_view tm) noexcept {
    if (!vx_team(r, a, an, nullptr, bn, t, scratch, scratch_bytes, tm, ring, pq16_spectrum_at(storage))) return false;
    if (ring) {   // mul_pq16_cyclic's canonical zero
        const size_t rp = pq16_ring_limbs(t.shape);
        uint64_t all = UINT64_MAX;
        for (size_t j = 0; j < rp; ++j) all &= r[j];
        if (all == UINT64_MAX) memset(r, 0, 8 * rp);
    }
    return true;
}

bool pq16_team_splits(pq16_shape s, unsigned width) noexcept {
    const bool codec = s.bits == 16 ? s.balanced : s.bits >= 17 && s.bits <= 19 ? true : s.bits == 20 && s.balanced;
    return codec && !s.centered && s.recipe == pq16::Recipe::CooleyTukeyPQ && pq16::vx_mt_splits(s.radix, s.branch, width);
}

pq16_shape pq16_team_shape(size_t an, size_t bn, unsigned width) noexcept {
    // The wide-codec CT families of the W1 search that can split. Radix 3, 5, 7 split from branch 16384 (the classic
    // plan, nfull >= 49152), where only 16-bit balanced digits are admitted, and 17-20-bit digits run to an + bn =
    // 16384 only: up to that total radix 1 with 16-bit balanced, 17-19 unsigned and balanced, 20 balanced; above it
    // 16-bit balanced at radix 1, 3, 5, 7. Per family the smallest shape that holds the product, its branch doubled
    // (twice at most) to a split; the cheapest by the W1 cost model. (Every codec at every radix: 0.6-1 us a call, W2
    // 3025 limbs +1 us; this set: picks unchanged.)
    using pq16::Family;
    pq16_shape best{};
    double lowest = INFINITY;
    auto consider = [&](Family f) {
        pq16_shape s = pq16::shape_of(f, an, bn);
        for (int k = 0; s.nfull && k < 3; ++k, s = {2 * s.nfull, 2 * s.branch, s.radix, false, s.recipe, s.bits, s.balanced}) {
            if (!pq16_supported(s, an, bn) || !pq16_team_splits(s, width)) continue;
            const double c = pq16::native_cost(s, an, bn);
            if (c < lowest) lowest = c, best = s;
            return;
        }
    };
    if (an + bn > 16384) {
        for (uint8_t m : {1, 3, 5, 7}) consider(Family{false, 16, m, pq16::v_large_ct});
        return best;
    }
    consider(Family{false, 16, 1, pq16::v_large_ct});
    for (uint8_t b : {17, 18, 19}) {
        consider(Family{false, b, 1, pq16::v_base});
        consider(Family{false, b, 1, pq16::v_bal_ct});
    }
    consider(Family{false, 20, 1, pq16::v_bal_ct});
    return best;
}

size_t pq16_cyclic_team_scratch_bytes(pq16_shape s, unsigned width, bool one) noexcept {
    const size_t serial = pq16_cyclic_scratch_bytes(s, one);
    if (width < 2 || !(s.bits > 16 || s.balanced) || s.recipe != pq16::Recipe::CooleyTukeyPQ) return serial;
    return serial + pq16::mt_rows_bytes(s.nfull, s.branch, width);
}

bool mul_pq16_team(limb *r, const limb *a, size_t an, const limb *b, size_t bn, const pq16::Tables &t, void *scratch,
                   size_t scratch_bytes, team_view tm) noexcept {
    SBN4_REQUIRE(pq16_supported(t.shape, an, bn), "mul_pq16_team: pq16_supported(shape, an, bn)");
    SBN4_REQUIRE(disjoint_limbs(r, an + bn, a, an) && disjoint_limbs(r, an + bn, b, bn), "mul_pq16_team: r apart from a and b");
    return vx_team(r, a, an, b, bn, t, scratch, scratch_bytes, tm, false);
}
size_t pq16_team_scratch_bytes(pq16_shape s, size_t an, size_t bn, unsigned width, bool one) noexcept {
    const size_t serial = pq16_scratch_bytes(s, an, bn, one);
    if (width < 2 || !(s.bits > 16 || s.balanced) || s.recipe != pq16::Recipe::CooleyTukeyPQ) return serial;
    return serial + pq16::mt_rows_bytes(s.nfull, s.branch, width);
}

size_t pq16_mt_check_bytes(pq16_shape s, size_t an, size_t bn) noexcept {
    return pq16_scratch_bytes(s, an, bn) + pq16_team_scratch_bytes(s, an, bn, 8) + pq16::mt_rows_bytes(s.nfull, s.branch, 2) +
           8 * sbn4::algo::max(an + bn, pq16_ring_limbs(s)) + 16 * size_t(s.nfull) + 1024;
}

unsigned pq16_mt_check(limb *r, const limb *a, size_t an, const limb *b, size_t bn, const pq16::Tables &t,
                       void *scratch, size_t scratch_bytes, unsigned width, unsigned mode, bool cyclic) noexcept {
    if (!team_split(t)) return 16;
    frame space(scratch, scratch_bytes);
    bool ran = false;
    unsigned bad = 16;
#define PQ16_VX_CHECK(B, S) \
    ((bad = pq16::vx_mt_check<B, S>(r, a, an, b, bn, *t.ct, space, width, pq16::mt_mode(mode & 3), cyclic)), true)
    PQ16_VX_DISPATCH(PQ16_VX_CHECK)
#undef PQ16_VX_CHECK
    return ran ? bad : 16;
}
unsigned pq16_team_mode(const pq16::Tables &t, size_t, size_t, void *scratch, size_t scratch_bytes, unsigned width,
                        bool cyclic, bool one) noexcept {
    if (!team_split(t)) return 0;
    bool ran = false;
    unsigned mode = 0;
#define PQ16_VX_MODE(B, S) \
    ((mode = unsigned(pq16::vx_mt_mode_for<B, S>(*t.ct, scratch, scratch_bytes, width, cyclic, one))), true)
    PQ16_VX_DISPATCH(PQ16_VX_MODE)
#undef PQ16_VX_MODE
    return ran ? mode : 0;
}
#ifdef SBN4_MT_PROFILE
bool pq16_phase_bench(const limb *a, size_t an, const pq16::Tables &t, void *scratch, size_t scratch_bytes, team *tm,
                      unsigned width, unsigned reps, unsigned phase) noexcept {
    if (!team_split(t)) return false;
    frame space(scratch, scratch_bytes);
    bool ran = false;
#define PQ16_VX_PH(B, S) pq16::vx_mt_phase_bench<B, S>(a, an, *t.ct, space, team_view{tm, 0, width}, reps, phase)
    PQ16_VX_DISPATCH(PQ16_VX_PH)
#undef PQ16_VX_PH
    return ran;
}
#endif
#undef PQ16_VX_DISPATCH

}  // namespace sbn4::core
