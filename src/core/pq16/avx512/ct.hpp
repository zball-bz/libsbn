/* SPDX-License-Identifier: LGPL-3.0-or-later
 * Ported from libsbn v3 src/backend/pq16/ct.hpp: namespace, include paths, checks and the
 * frame adapter only. */
#pragma once
#include "common/algo.hpp"
#include <new>
// CT/PQ layout: global frequency k=b+M*k2. Nonzero branch partners are
// (M-b,n-1-k2), a full reversal in bit-reversed/pi storage.
namespace sbn4::core::pq16 {
struct CtTables {
    const pq16_plan *core;Shape shape;
    const double *tw,*coarse=nullptr;unsigned fine_log2=0,fine_stride=0;double phase_re[7],phase_im[7];
};
inline constexpr unsigned ct_coarse_branch=root_bank::ct_coarse_branch;
static inline bool ct_factored(Shape s){return s.radix!=1&&s.branch>ct_coarse_branch&&root_bank::ct_twiddle(s.radix,ct_coarse_branch);}
static inline size_t ct_table_bytes(Shape s){
    if(s.radix==1||root_bank::ct_twiddle(s.radix,s.branch)||root_bank::ct_fine_twiddle(s.radix,s.branch))return sizeof(CtTables)+256;
    const size_t words=ct_factored(s)?size_t(s.radix-1)*sbn4::algo::max(8u,s.branch/ct_coarse_branch):size_t(s.nfull-s.branch);
    return sizeof(CtTables)+256+PQ16_TABLE_SLACK+16*words;
}
static inline void ct_root_ratio(long double &c,long double &s,uint64_t k,uint64_t n){
    k%=n;const uint64_t quadrant=k/(n/4);k%=n/4;bool reflect=k>n/8;if(reflect)k=n/4-k;
    const uint64_t num=k<<PQ16_ROOT_GRID_LOG2,index=num/n,rem=num%n;
    const auto *a=PQ16_ROOT_COARSE[index>>8],*b=PQ16_ROOT_FINE[index&255];
    c=a[0]*b[0]-a[1]*b[1];s=a[0]*b[1]+a[1]*b[0];
    if(rem){
        // |d|<2*pi/2^19: omitted cosine term is below 9e-22.
        const long double d=0xc.90fdaa22168c235p-1L*(long double)rem/((long double)n*(1u<<PQ16_ROOT_GRID_LOG2));
        const long double dc=1-d*d/2,ds=d-d*d*d/6,x=c;c=x*dc-s*ds;s=s*dc+x*ds;
    }
    if(reflect){auto t=c;c=s;s=t;}const auto x=c,y=s;
    switch(quadrant){case 0:break;case 1:c=-y;s=x;break;case 2:c=-x;s=-y;break;default:c=y;s=-x;}
}
static inline CtTables *ct_prepare(frame &f,const pq16_plan &core,Shape s){
    auto *p=new(f.take(sizeof(CtTables),128)) CtTables{};p->core=&core;p->shape=s;
    if(s.radix==1)return p;
    p->tw=root_bank::ct_twiddle(s.radix,s.branch);
    if(p->tw){
        for(unsigned b=1;b<s.radix;++b){const size_t at=2*size_t(b-1)*s.branch+1;
            p->phase_re[b]=p->tw[at];p->phase_im[b]=p->tw[at+8];}
        return p;
    }
    if(ct_factored(s)){
        const unsigned factor=s.branch/ct_coarse_branch,stride=sbn4::algo::max(8u,factor);
        p->coarse=root_bank::ct_twiddle(s.radix,ct_coarse_branch);
        p->fine_log2=unsigned(__builtin_ctz(factor));p->fine_stride=stride;
        p->tw=root_bank::ct_fine_twiddle(s.radix,s.branch);
        if(p->tw){
            for(unsigned b=1;b<s.radix;++b){p->phase_re[b]=p->tw[2*size_t(b-1)*stride+1];p->phase_im[b]=p->tw[2*size_t(b-1)*stride+9];}
            return p;
        }
        auto *fine=static_cast<double *>(f.take(16*size_t(s.radix-1)*stride,PQ16_TABLE_SLACK));p->tw=fine;
        for(unsigned b=1;b<s.radix;++b){
            for(unsigned j=0;j<stride;++j){long double re,im;ct_root_ratio(re,im,uint64_t(b)*(j%factor),s.nfull);
                const size_t at=2*size_t(b-1)*stride+2*(j&~7u)+(j&7u);fine[at]=double(re);fine[at+8]=double(im);}
            p->phase_re[b]=fine[2*size_t(b-1)*stride+1];p->phase_im[b]=fine[2*size_t(b-1)*stride+9];
        }
        return p;
    }
    auto *tw=static_cast<double *>(f.take(16*size_t(s.nfull-s.branch),PQ16_TABLE_SLACK));p->tw=tw;
    long double step_re[8],step_im[8];step_re[0]=1;step_im[0]=0;
    for(unsigned k=1;k<8;++k)ct_root_ratio(step_re[k],step_im[k],k,s.nfull);
    for(unsigned b=1;b<s.radix;++b){p->phase_re[b]=(double)step_re[b];p->phase_im[b]=(double)step_im[b];}
    // One accurately reduced root per eight positions. Each lane is formed
    // directly from that seed and an accurate small offset: no recurrence
    // drifts across positions. Extended precision keeps the extra product's
    // error below double rounding scale; numerical-domain gates cover it.
    for(unsigned base=0;base<s.branch;base+=8){
        long double br,bi;ct_root_ratio(br,bi,base,s.nfull);
        for(unsigned lane=0;lane<8;++lane){
            const unsigned j=base+lane;
            const long double wr=br*step_re[lane]-bi*step_im[lane],
                              wi=br*step_im[lane]+bi*step_re[lane];
            long double cr=wr,ci=wi;
            for(unsigned b=1;b<s.radix;++b){
                long double re=cr,im=ci;const uint64_t exponent=uint64_t(b)*j;
                if(exponent==0){re=1;im=0;}
                else if(exponent==s.nfull/4){re=0;im=1;}
                else if(exponent==s.nfull/2){re=-1;im=0;}
                else if(exponent==3*s.nfull/4){re=0;im=-1;}
                const size_t at=2*size_t(b-1)*s.branch+2*base+lane;
                tw[at]=(double)re;tw[at+8]=(double)im;
                const long double next=cr*wr-ci*wi;ci=cr*wi+ci*wr;cr=next;
            }
        }
    }

    return p;
}
// j is aligned to eight lanes. W_(M*n)^(b*j) factors into a root from
// the immutable 4096-branch prefix and a short fine rotation. No recurrence
// crosses blocks; each root has one double complex multiplication of two
// independently rounded constants, checked by coefficient-envelope gates.
static inline qcv ct_cross_root(const CtTables &t,unsigned b,unsigned j){
    if(!t.coarse)return q_ld(t.tw+2*size_t(b-1)*t.shape.branch+2*j);
    const unsigned lg=t.fine_log2,factor=1u<<lg,index=j>>lg;
    const auto *coarse=t.coarse+2*size_t(b-1)*ct_coarse_branch;
    qcv c;
    if(lg>=3){const unsigned at=2*(index&~7u)+(index&7u);c={sb_set1_d(coarse[at]),sb_set1_d(coarse[at+8])};}
    else{
        const auto k=_mm512_add_epi64(_mm512_set1_epi64(index&7u),_mm512_srli_epi64(_mm512_set_epi64(7,6,5,4,3,2,1,0),lg));
        const qcv roots=q_ld(coarse+2*(index&~7u));
        c={_mm512_permutexvar_pd(k,roots.re),_mm512_permutexvar_pd(k,roots.im)};
    }
    return q_mul(c,q_ld(t.tw+2*size_t(b-1)*t.fine_stride+2*(j&(factor-1))));
}
template<unsigned M>static inline void ct_forward(double *data,const uint64_t *a,size_t count,const CtTables &t){
    const unsigned n=t.shape.branch;const auto *pl=t.core;
    alignas(64) uint64_t tail[16];q_tail_init(tail,a,int64_t(count));
    auto run=[&]<bool Half>(){
        constexpr unsigned active=Half?(M+1)/2:M;
        for(unsigned j=0;j<n;j+=16){
            qcv x0[active],x1[active],y[M];
            for(unsigned s=0;s<active;++s){const size_t first=(size_t(s)*n+j)/2;
                const auto raw=first<count?q_raw8(a+first,int64_t(count-first),tail):sb_zero();q_dec2(x0+s,x1+s,raw,pq16_dec_idx());}
            for(unsigned u=0;u<2;++u){q_pfa_bfly<Half>(u?x1:x0,y,M,1);
                for(unsigned b=0;b<M;++b){if(b)y[b]=q_mul(y[b],ct_cross_root(t,b,j+8*u));q_st(data+2*size_t(b)*n+2*j+16*u,y[b]);}}
        }
    };
    if(count<=size_t((M+1)/2)*(n/2))run.template operator()<true>();
    else run.template operator()<false>();
    for(unsigned b=0;b<M;++b)pq16_odd_fwd(data+2*size_t(b)*n,n,pl);
}
template<unsigned M>static inline void ct_pointwise(double *A,double *B,const CtTables &t){
    const unsigned n=t.shape.branch,N=t.shape.nfull,leaf=M==1?pq16_shape_of(n).leaf:pq16_odd_leaf(n);const auto *pl=t.core;
    pq16_pointwise_ileaves(A,B,n,1./N,leaf,pl);const auto sc=sb_set1_d(1./N),qsc=sb_set1_d(.25/N);
    for(unsigned b=1;b<=M/2;++b){auto *L=A+2*size_t(b)*n,*R=A+2*size_t(M-b)*n,*x=B+2*size_t(b)*n,*y=B+2*size_t(M-b)*n;
        for(unsigned gl=0;gl<n/64;++gl){unsigned gr=n/64-1-gl;
            if(A==B)q_pw_groups_cross<true>(L,R,x,y,gl,gr,pl,t.phase_re[b],t.phase_im[b],sc,qsc);
            else q_pw_groups_cross<false>(L,R,x,y,gl,gr,pl,t.phase_re[b],t.phase_im[b],sc,qsc);
            if(leaf!=128){q_ileaf_group(L,gl,leaf,pl);q_ileaf_group(R,gr,leaf,pl);}
            else if(gl&1){pq16_ileaf128_run(L+128*size_t(gl-1),128,pl);pq16_ileaf128_run(R+128*size_t(gr),128,pl);}}
    }
}
// v4 (2026-10-31): D = A0 B0 + A1 B1 as ct_pointwise runs one pair (core/pq16/engine.hpp pq16_pointwise2_ileaves): the
// dot's two pointwise products summed in registers, the leaves once on D; D may be A0.
template<unsigned M>static inline void ct_pointwise2(double *D,const double *A0,const double *B0,const double *A1,const double *B1,const CtTables &t){
    const unsigned n=t.shape.branch,N=t.shape.nfull,leaf=M==1?pq16_shape_of(n).leaf:pq16_odd_leaf(n);const auto *pl=t.core;
    pq16_pointwise2_ileaves(D,A0,B0,A1,B1,n,1./N,leaf,pl);const auto sc=sb_set1_d(1./N),qsc=sb_set1_d(.25/N);
    for(unsigned b=1;b<=M/2;++b){const size_t lo=2*size_t(b)*n,hi=2*size_t(M-b)*n;
        const double *const S[8]={A0+lo,A0+hi,B0+lo,B0+hi,A1+lo,A1+hi,B1+lo,B1+hi};double *L=D+lo,*R=D+hi;
        for(unsigned gl=0;gl<n/64;++gl){unsigned gr=n/64-1-gl;
            q_pw2_groups_cross(L,R,S,gl,gr,pl,t.phase_re[b],t.phase_im[b],sc,qsc);
            if(leaf!=128){q_ileaf_group(L,gl,leaf,pl);q_ileaf_group(R,gr,leaf,pl);}
            else if(gl&1){pq16_ileaf128_run(L+128*size_t(gl-1),128,pl);pq16_ileaf128_run(R+128*size_t(gr),128,pl);}}
    }
}
// v4 (2026-10-31): the rows of a matrix product as ct_pointwise2 runs one dot (core/pq16/engine.hpp
// pq16_pointwise_rows_ileaves): D_rc = A_r0 B_0c + A_r1 B_1c over A_rc, every input's group read once.
// pt: a team's part (engine.hpp q_part; the cross pairs' units two groups of each branch).
template<unsigned M,unsigned C>static inline void ct_pointwise_rows(double *const (*A)[2],const double *const B[2][2],unsigned R,const CtTables &t,q_part *pt=nullptr){
    const unsigned n=t.shape.branch,N=t.shape.nfull,leaf=M==1?pq16_shape_of(n).leaf:pq16_odd_leaf(n);const auto *pl=t.core;
    pq16_pointwise_rows_ileaves<C>(A,B,R,n,1./N,leaf,pl,pt);const auto sc=sb_set1_d(1./N),qsc=sb_set1_d(.25/N);
    for(unsigned b=1;b<=M/2;++b){const size_t lo=2*size_t(b)*n,hi=2*size_t(M-b)*n;
        for(unsigned gl=0;gl<n/64;++gl){
            if(gl%2==0&&!q_take(pt,n/64-gl>=2?4u:2u)){++gl;continue;}
            unsigned gr=n/64-1-gl;
            for(unsigned r=0;r<R;++r)q_pwr_groups_cross<C>(A[r],B,lo,hi,gl,gr,pl,t.phase_re[b],t.phase_im[b],sc,qsc);
            for(unsigned r=0;r<R;++r)for(unsigned c=0;c<C;++c){double *L=A[r][c]+lo,*Rb=A[r][c]+hi;
                if(leaf!=128){q_ileaf_group(L,gl,leaf,pl);q_ileaf_group(Rb,gr,leaf,pl);}
                else if(gl&1){pq16_ileaf128_run(L+128*size_t(gl-1),128,pl);pq16_ileaf128_run(Rb+128*size_t(gr),128,pl);}}}
    }
}
template<unsigned M>static inline bool ct_emit(uint64_t *r,size_t size,double *data,const CtTables &t,bool cyclic){
    const unsigned n=t.shape.branch;q_chain chains[M]{};
    for(unsigned j=0;j<n;j+=16){alignas(64) double stage[M][32];
        for(unsigned u=0;u<2;++u){qcv x[M],y[M];for(unsigned b=0;b<M;++b){
            x[b]=q_ld(data+2*size_t(b)*n+2*j+16*u);if(b)x[b]=q_mulc(x[b],ct_cross_root(t,b,j+8*u));}
            q_pfa_bfly(x,y,M,0);for(unsigned s=0;s<M;++s)q_st(stage[s]+16*u,y[s]);}
        for(unsigned s=0;s<M;++s){const size_t off=(size_t(s)*n+j)/2;
            const auto q=q_pack2<true>(q_ld(stage[s]),q_ld(stage[s]+16),off);const auto out=q_chain_step(chains+s,q);
            if(off<size)q_st_tail(r+off,out,int64_t(size-off));}
    }
    if(cyclic)return q_chains_close_cyc(r,size,chains,M,n/2);
    else return q_chains_close(r,size,chains,M,n/2);
}
// One instance per radix for the linear product and the ring (cyclic: a run-time flag, see vx_emit);
// not inlined, so the two callers share it.
// cached (docs/design/spectrum.md): b's stored spectrum, the preserved operand; b's limbs unread.
template<unsigned M>[[gnu::noinline]] static bool ct_multiply(uint64_t *r,const uint64_t *a,size_t an,const uint64_t *b,size_t bn,const CtTables &t,frame &f,bool cyclic=false,const double *cached=nullptr){
    // Recipe query proves non-centered LIN and N<=32768, hence narrow pack.
    const bool square=!cached && a==b && an==bn, one=square||cached;
    const unsigned n=t.shape.branch,N=t.shape.nfull;frame_scope mark(f);double *A,*B;pq16_spectra(f.take((one?16:32)*size_t(N)+PQ16_SPECTRA_SLACK),N,one,&A,&B);
    if(cached)B=const_cast<double *>(cached);   // the pointwise reads B and overwrites A only
    if(!square&&!cached)ct_forward<M>(B,b,bn,t);
    ct_forward<M>(A,a,an,t);ct_pointwise<M>(A,B,t);
    for(unsigned s=0;s<M;++s)pq16_odd_inv(A+2*size_t(s)*n,n,t.core);
    return ct_emit<M>(r,cyclic?N/2:an+bn,A,t,cyclic);
}
}
