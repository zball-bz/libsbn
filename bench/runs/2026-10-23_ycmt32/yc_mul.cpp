// SPDX-License-Identifier: LGPL-3.0-or-later
// Research adapter: y-cruncher 0.8.7.9547 (24-ZN5 ~ Komari, sha256 828c5e5a...bb23) multiplication and squaring,
// called in-process through the pinned binary's own entries (the gdb launcher of the 2026-10-17 YC drivers).
// No y-cruncher kernels or implementation source are included here; only entry addresses and argument layouts
// read from the binary (README §1).
//
// Protocol warm_engine_fresh_call: the engine and its root tables were built by y-cruncher before the helper
// takes over (as v4's PQ16/NTT48 root tables are static data); every timed call is one complete product through
// y-cruncher's own size dispatch (basecase / multiplier list 0x129bde0 / plan / kernels), with the math pool
// (ctx[5], ctx[6]) allocated once outside the timer. Inputs are generated exactly as bench/ops/mul.cpp does,
// so both libraries multiply the same numbers.
// 2026-10-22 (bench/runs/2026-10-22_ycmt, from 2026-10-21_yc_mul): built with v4's harness (bench/perf: bh
// driver_cpus_env, no GMP), outputs checked by residues as bench/ops/mul.cpp does (owner: no GMP output check), and
// any width y-cruncher was launched with (-TD:w, its push pool): every y-cruncher thread runs on the bh set.
#include "perf.hpp"
#include <cstdlib>
#include <unistd.h>
#include <dirent.h>
#include <sched.h>
extern "C" {
__attribute__((visibility("default"))) const uint64_t *yc_root_recipe=nullptr;
}
namespace perf {
// BigFloat (0x481b50): data, length, exponent (words), sign byte, storage, capacity.
struct BF {U*data;U n;int64_t exponent;U positive;U*storage;U capacity;U spare[10];};
// BigInt (0x48ba20): data, length, sign byte, storage, capacity.
struct BI {U*data;U n;U positive;U*storage;U capacity;U spare[10];};
// out, ctx, precision (words), a, b: the exact product when precision >= an+bn.
using Multiply=void(*)(BF*,const U*,U,const BF*,const BF*);
// out, ctx, a: the full square (2n words; capacity checked by the callee).
using Square=void(*)(BI*,const U*,const BI*);
static constexpr uintptr_t mul_run=0x481b50,sqr_run=0x48ba20;
static U captured_ctx[16],root_bytes;
// After the harness pinned the controller: every y-cruncher thread (its push pool at W > 1) on the controller CPU (W1)
// or on the bh set (SBN_PERF_CPUS, as many CPUs as y-cruncher's thread width); threads it starts later inherit it.
void adapter_affinity(){
    cpu_set_t mask;CPU_ZERO(&mask);
    const unsigned workers=unsigned(captured_ctx[0]);
    if(workers!=1&&workers!=2&&workers!=4&&workers!=8&&workers!=16&&workers!=32)fail("YC thread width");
    if(workers==1)CPU_SET(unsigned(controller_cpu()),&mask);
    else{
        const char*list=getenv("SBN_PERF_CPUS");if(!list||!*list)fail("YC W>1 requires SBN_PERF_CPUS");
        unsigned n=0;
        for(const char*p=list;;){char*end=nullptr;const long c=strtol(p,&end,10);
            if(end==p||c<0||c>=CPU_SETSIZE||(*end&&*end!=','))fail("YC CPUs");
            CPU_SET(unsigned(c),&mask);++n;if(!*end)break;p=end+1;}
        if(n!=workers)fail("YC CPUs differ from its thread width");
    }
    DIR *tasks=opendir("/proc/self/task");if(!tasks)fail("YC task inventory");
    while(auto *e=readdir(tasks)){const int tid=atoi(e->d_name);if(tid>0&&sched_setaffinity(tid,sizeof mask,&mask))fail("YC affinity");}
    closedir(tasks);
}
bool adapter_threads(){return true;}   // y-cruncher's own pool: the harness builds no team
// The output check of bench/ops/mul.cpp: residues modulo 2^64 - 59, 2^64 - 83, 2^64 - 95.
constexpr unsigned residue_primes=3;
constexpr U residue_c[residue_primes]={59,83,95};
struct Residues{U r[residue_primes]={};bool operator==(const Residues&o)const{return !memcmp(r,o.r,sizeof r);}};
static inline U fold_mod(unsigned __int128 x,U c){while(x>>64)x=(x>>64)*c+U(x);const U v=U(x),p=U(0)-c;return v>=p?v-p:v;}
static Residues residues(const U*w,size_t n){Residues out;
    for(size_t i=n;i-->0;)for(unsigned k=0;k<residue_primes;++k)out.r[k]=fold_mod((unsigned __int128)out.r[k]*residue_c[k]+w[i],residue_c[k]);
    return out;}
static Residues product_residues(const Residues&a,const Residues&b){Residues out;
    for(unsigned k=0;k<residue_primes;++k)out.r[k]=U(((unsigned __int128)a.r[k]*b.r[k])%(U(0)-residue_c[k]));return out;}
// The math-pool bytes of y-cruncher's multiplier for a product of `words` words: the list at 0x129bde0 (pairs of
// [maximum words, object]) and the object's plan maker (vtable slot 12), as the divrem adapter sizes it.
static size_t multiply_space(U words,U workers){const U*list=reinterpret_cast<const U*>(0x129bde0);const U*object=nullptr;
    for(const U*p=reinterpret_cast<const U*>(list[0]);p<reinterpret_cast<const U*>(list[1]);p+=2)if(words<=p[0]){object=reinterpret_cast<const U*>(p[1]);break;}
    if(!object)fail("YC multiply capacity");alignas(128) U plan[128]{};
    using Make=void(*)(const U*,U*,U,U);reinterpret_cast<Make>(reinterpret_cast<const U*>(object[0])[12])(object,plan,workers,words);
    return 2*plan[3]+plan[4];
}
static U word(const BF&x,int64_t n){n-=x.exponent;return n>=0&&U(n)<x.n?x.data[n]:0;}
struct ProductValue {
    Buffer a,b,out;Residues want;U ah=0,bh=0;BF fp{};BI ip{};
    ProductValue(size_t an,size_t bn):a(an*8),b(bn*8),out((an+bn+16)*8){}
};
struct YCProduct:Case {
    size_t an,bn;bool square;U ctx[16]{};size_t space=0,pool_bytes=0;Buffer pool;std::vector<ProductValue> values;
    std::vector<U> words;   // a BigFloat product as an+bn words, for its residues (outside the timer)
    explicit YCProduct(const Request&r):Case(r),an(r.n),bn(r.operation=="sqr"?r.n:r.nn),square(r.operation=="sqr"){
        memcpy(ctx,captured_ctx,sizeof ctx);
        const bool valid=r.workers==ctx[0]&&an>0&&bn>0&&an+bn<=(size_t(1)<<24)&&
            r.mode=="warm_engine_fresh_call"&&(r.data_class=="normalized_random"||r.data_class=="random");
        if(valid){
            // The registry is not monotone in the product size (yc_divrem.cpp): take the envelope over nearby sizes.
            for(size_t w=an+bn>2?an+bn-2:1;w<=an+bn+2;++w)space=std::max(space,multiply_space(w,ctx[0]));
            pool_bytes=up(space+4096,4096);
        }
        for(const auto&sel:r.selections){Job j;j.selection=sel;j.context=this;auto&a=j.admission;a.implementation=sel.name;
            a.allocation_free=false;j.batch=batch;
            if(sel.name!="yc.product"){a.status="unsupported";a.reason="YC implementation";}
            if(!valid){a.status="unsupported";a.reason="pinned YC product adapter: width = y-cruncher's (-TD), an+bn<=2^24, warm_engine_fresh_call";}
            a.storage=pool_bytes;a.values=r.inputs*(an+bn)*16;a.output=r.inputs*(an+bn+16)*8;
            // Conservative process admission allowance; not a measurement of YC's live memory.
            a.session_bytes=root_bytes+(16u<<20)+size_t(r.workers)*(8u<<20);
            a.geometry="{\"runtime_root_bytes\":"+std::to_string(root_bytes)+",\"math_query_bytes\":"+std::to_string(space)+
                ",\"pool_capacity\":"+std::to_string(pool_bytes)+",\"entry\":\""+(square?"bigint_square_0x48ba20":"bigfloat_multiply_0x481b50")+"\"}";
            jobs.push_back(std::move(j));
        }
    }
    void one(ProductValue&v){
        if(square){
            BI a{v.a.words(),an,1,v.a.words(),an,{}};
            v.ip={v.out.words(),0,1,v.out.words(),an+bn,{}};
            reinterpret_cast<Square>(sqr_run)(&v.ip,ctx,&a);
        }else{
            BF a{v.a.words(),an,0,1,v.a.words(),an,{}},b{v.b.words(),bn,0,1,v.b.words(),bn,{}};
            v.fp={v.out.words(),0,0,1,v.out.words(),an+bn,{}};
            reinterpret_cast<Multiply>(mul_run)(&v.fp,ctx,an+bn,&a,&b);
        }
    }
    static void batch(void*p,size_t calls){auto&c=*static_cast<YCProduct*>(p);
        for(size_t j=0;j<calls;++j)c.one(c.values[j&(c.request.inputs-1)]);}
    void initialize()override{
        pool.reset(pool_bytes);ctx[5]=reinterpret_cast<U>(pool.data);ctx[6]=pool_bytes;
        values.reserve(request.inputs);
        Rng rng{(request.seed^(an*0x1234567+bn))|1};   // bench/ops/mul.cpp's generator: the same operands as v4
        for(unsigned j=0;j<request.inputs;++j){
            values.emplace_back(an,bn);auto&v=values.back();
            for(size_t i=0;i<an;++i)v.a.words()[i]=rng.next();
            for(size_t i=0;i<bn;++i)v.b.words()[i]=rng.next();
            if(request.data_class=="normalized_random"){v.a.words()[an-1]|=U(1)<<63;v.b.words()[bn-1]|=U(1)<<63;}
            const Residues ra=residues(v.a.words(),an);
            v.want=product_residues(ra,square?ra:residues(v.b.words(),bn));
            v.ah=hash(v.a.data,v.a.bytes);v.bh=hash(v.b.data,v.b.bytes);
        }
    }
    void poison()override{for(auto&v:values){memset(v.out.data,0xa5,v.out.bytes);v.fp={};v.ip={};}}
    bool verify()override{
        for(auto&v:values){
            if(square){
                if(!v.ip.positive||v.ip.n>an+bn||v.ip.data!=v.out.words())return false;
                if(!(residues(v.ip.data,v.ip.n)==v.want))return false;
            }else{
                if(!v.fp.positive)return false;
                words.resize(an+bn);
                for(size_t j=0;j<an+bn;++j)words[j]=word(v.fp,int64_t(j));
                if(!(residues(words.data(),an+bn)==v.want))return false;
                if(word(v.fp,int64_t(an+bn))||(v.fp.exponent<0))return false;
            }
            if(hash(v.a.data,v.a.bytes)!=v.ah||hash(v.b.data,v.b.bytes)!=v.bh)return false;
        }
        return true;
    }
    U input_fingerprint()const override{U h=1469598103934665603ULL;
        for(const auto&v:values){h=(h^v.ah)*1099511628211ULL;h=(h^v.bh)*1099511628211ULL;}return h;}
};
std::unique_ptr<Case>make_case(const Request&r){
    return r.operation=="mul"||r.operation=="sqr"?std::make_unique<YCProduct>(r):nullptr;}
const char*registry(){return "{\"adapter\":\"yc_mul\",\"oracle_policies\":[\"residue\"],\"verification_by_policy\":{\"residue\":\"the product's residues modulo 2^64-59, 2^64-83, 2^64-95 from the operands' outside the timer, input hashes\"},\"data_classes\":[\"normalized_random\",\"random\"],\"operations\":[\"mul\",\"sqr\"],\"protocols\":[\"warm_engine_fresh_call\"],\"implementations\":[\"yc.product\"],\"contracts\":{\"yc.product\":\"exact_product\"},\"required_retained_state\":\"runtime_engine_roots\",\"verification\":\"residues outside the timer\"}";}
}
extern "C" __attribute__((visibility("default"))) const char*perf_registry_json(){static const std::string registry=perf::registry_with_features();return registry.c_str();}
// Entered by launch.gdb at y-cruncher's first raw multiply (0x730020) with its context pointer as the argument.
extern "C" __attribute__((visibility("default"),noreturn)) void yc_newton_entry(const uint64_t*captured){
    FILE*f=fopen("/proc/self/status","r");char line[256];int tracer=-1;while(f&&fgets(line,sizeof line,f))if(sscanf(line,"TracerPid: %d",&tracer)==1)break;if(f)fclose(f);
    if(tracer!=0)_exit(90);memcpy(perf::captured_ctx,captured,sizeof perf::captured_ctx);
    if(perf::captured_ctx[0]!=strtoull(getenv("YC_TD"),nullptr,10)||!yc_root_recipe)_exit(91);
    perf::root_bytes=reinterpret_cast<uint64_t(*)(const uint64_t*)>(0x702a10)(yc_root_recipe);
    if(!freopen(getenv("YC_RESULT"),"w",stdout))_exit(92);
    char name[]="yc-adapter",seconds[64];const uint64_t deadline=strtoull(getenv("YC_DEADLINE_RAW_NS"),nullptr,10);
    const uint64_t tick=perf::now();snprintf(seconds,sizeof seconds,"%.9f",deadline>tick?double(deadline-tick)/1e9:0.);
    char*args[]={name,getenv("YC_MODE"),getenv("YC_CASES"),seconds};const int result=perf::run(4,args);fflush(stdout);_exit(result);
}
