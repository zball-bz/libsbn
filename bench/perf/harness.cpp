// SPDX-License-Identifier: LGPL-3.0-or-later
// libsbn v4 copy of the bh perfrun-v2 harness: libsbn_bench_2026-10-17/build/int/harness/harness_gate.cpp
// (sha256 7ba1b60c6163e1a8...), itself a copy of EX/bench/common/harness.cpp (sha256 1cbfd9e3a430d8dd..., 2026-10-17) for bh perfrun (perfrun-v2).
// One change (PLAN A7, supervisor 04:01): the per-sample thermal gate is SBN_PERF_GATE_TEMP (default 70 C) -> wait
// until SBN_PERF_GATE_COOL (default 58 C), instead of the frozen 62 -> 61 C. Waits are still counted per sample
// (cool_waits). Downclocking below the gate temperature is part of the measured performance (the owner).
#include "perf.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <csignal>
#include <climits>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#include <sched.h>
extern "C" void allocation_watch_start();
extern "C" uint64_t allocation_watch_stop();
namespace perf {
static volatile sig_atomic_t cancelled=0;
static void cancel(int){cancelled=1;}
namespace {
cpu_set_t available_cpus;
bool affinity_known=false;
struct ProcessTeam {
    sbn4::team_options options;
    std::vector<int> cpus;
    sbn4::team *value = nullptr;
    void *storage = nullptr;
    size_t bytes = 0;
    U preparation_ns = 0, last_call_end = 0;
    unsigned capacity = 0, gap_us = 2000;
    bool sparse = false, explicit_cpus = false;
    ~ProcessTeam() { if (value) sbn4::team_destroy(value); std::free(storage); }

    void configure(unsigned width, bool query) {
        if (capacity) { if (capacity != width) fail("mixed process team capacities"); return; }
        capacity = width;
        const char *idle = std::getenv("SBN_PERF_IDLE_MODE");
        if (idle && std::strcmp(idle,"continuous") && std::strcmp(idle,"park")) fail("invalid idle mode");
        sparse = idle && !std::strcmp(idle,"park");
        if (const char *gap = std::getenv("SBN_PERF_GAP_US")) {
            char *end = nullptr; const auto v = std::strtoul(gap,&end,10);
            if (!*gap || !end || *end || v < 2000 || v > 1000000) fail("invalid sparse gap");
            gap_us = unsigned(v);
        }
        const char *list = std::getenv("SBN_PERF_CPUS");
        explicit_cpus = list && *list;
        if (explicit_cpus) {
            std::istringstream in(list); std::string item;
            while (std::getline(in,item,',')) {
                char *end = nullptr; const long cpu = std::strtol(item.c_str(),&end,10);
                if (item.empty() || !end || *end || cpu < 0 || cpu >= CPU_SETSIZE ||
                    std::find(cpus.begin(),cpus.end(),cpu) != cpus.end()) fail("invalid ordered team CPUs");
                cpus.push_back(int(cpu));
            }
            if (list[std::strlen(list)-1] == ',' || cpus.size() != width || cpus.front() != controller_cpu())
                fail("team CPU order/capacity differs from controller request");
        } else {
            if (width > 1 && !query) fail("workers > 1 requires SBN_PERF_CPUS");
            for (unsigned i=0;i<width;++i) cpus.push_back(query ? int(i) : controller_cpu());
        }
        if (!query) for (int cpu : cpus)
            if (!affinity_known || !CPU_ISSET(cpu,&available_cpus)) fail("team CPU outside driver launch mask");
        options.cpus = cpus.data(); options.width = width;
        options.park_us = sparse ? 500 : 50000;
        if (adapter_threads()) return;   // the adapter's own threads (y-cruncher's pool) take the CPUs: no team
        bytes = width > 1 ? sbn4::team_storage_bytes(options) : 0;
        if (width > 1 && !bytes) fail("team quote");
    }
    void prepare() {
        if (capacity <= 1 || value || adapter_threads()) return;
        const U begin=now();
        storage=std::aligned_alloc(4096,up(bytes,4096));
        if (!storage) fail("team resident allocation",bytes);
        if (!sbn4::team_prepare(&value,options,storage,bytes).ok()) fail("team prepare");
        preparation_ns=now()-begin;
        if (!value || sbn4::team_width(value)!=capacity) fail("team capacity after prepare");
    }
    unsigned parked() const {
        if (!value) return 0;
        const uint64_t bits=value->parked.load(std::memory_order_acquire);
        const uint64_t workers=(capacity>=64 ? ~uint64_t(0) : (uint64_t(1)<<capacity)-1) & ~uint64_t(1);
        if (bits & ~workers) fail("parked bitmap contains controller or out-of-capacity rank");
        return unsigned(__builtin_popcountll(bits));
    }
    std::string metadata() const {
        std::string list="[";
        for (size_t i=0;i<cpus.size();++i) { if(i)list+=',';list+=std::to_string(cpus[i]); }
        list+=']';
        return "{\"capacity\":"+std::to_string(capacity)+",\"cpus\":"+list+
            ",\"storage_bytes\":"+std::to_string(bytes)+",\"prepare_ns\":"+std::to_string(preparation_ns)+
            ",\"spin_ns\":"+std::to_string(options.spin_ns)+",\"park_us\":"+std::to_string(options.park_us)+
            ",\"mwaitx\":"+(value && value->mwaitx ? "true" : "false")+
            ",\"parked_representation\":\"rank_bitmap\"}";
    }
};
ProcessTeam &session() { static ProcessTeam s; return s; }

struct BatchTiming {
    U duration=0, wall=0, min_gap=UINT64_MAX, max_gap=0;
    size_t calls=0, checks=0;
    unsigned parked_min=UINT_MAX, parked_max=0;
    void observe(unsigned n) { parked_min=std::min(parked_min,n);parked_max=std::max(parked_max,n);++checks; }
    std::string metadata() const {
        const auto &s=session();
        return "{\"condition\":"+quote(s.sparse ? (s.capacity>1 ? "park" : "serial_gap") : "continuous")+
            ",\"requested_gap_us\":"+std::to_string(s.sparse ? s.gap_us : 0)+
            ",\"parked_representation\":\"rank_bitmap\""+
            ",\"parked_counter_verified\":"+(s.sparse && s.capacity>1 && calls && parked_min==s.capacity-1 ? "true" : "false")+
            ",\"parked_before_min\":"+std::to_string(checks ? parked_min : 0)+
            ",\"parked_before_max\":"+std::to_string(parked_max)+",\"park_checks\":"+std::to_string(checks)+
            ",\"batch_wall_ns\":"+std::to_string(wall)+",\"timed_calls\":"+std::to_string(calls)+
            ",\"min_gap_ns\":"+std::to_string(min_gap==UINT64_MAX ? 0 : min_gap)+
            ",\"max_gap_ns\":"+std::to_string(max_gap)+
            ",\"observation_scope\":"+quote(s.sparse ? "each call; popcount of parked rank bitmap, not kernel sleep proof" :
               "batch entry only; spin/MWAITX within batch unobserved")+"}";
    }
};

BatchTiming invoke(Job &j,size_t calls,U deadline) {
    auto &s=session(); BatchTiming result;
    const U wall_begin=now();
    if (!s.sparse) {
        result.observe(s.parked());
        if (s.last_call_end) result.min_gap=result.max_gap=now()-s.last_call_end;
        const U begin=now(); j.batch(j.context,calls); result.duration=now()-begin;
        s.last_call_end=now(); result.calls=calls;
    } else {
        for (size_t i=0;i<calls;++i) {
            const U previous=s.last_call_end ? s.last_call_end : now();
            const U target=previous+U(s.gap_us)*1000;
            while (!cancelled && now()<target && now()<deadline) {
                const U current=now();if(current>=target)break;
                const U remaining=target-current;
                if (remaining<1000) break;
                usleep(unsigned(std::min<U>(remaining/1000,1000)));
            }
            unsigned observed=0;
            while (!cancelled && now()<deadline) {
                observed=s.parked();
                if(now()>=target && observed==s.capacity-1)break;
                usleep(10);
            }
            if (cancelled || now()>=deadline) break;
            result.observe(observed);
            const U gap=now()-previous;
            result.min_gap=std::min(result.min_gap,gap);result.max_gap=std::max(result.max_gap,gap);
            const U begin=now();j.batch(j.context,1);result.duration+=now()-begin;
            s.last_call_end=now();++result.calls;
        }
    }
    result.wall=now()-wall_begin;
    return result;
}
std::string sample_metadata(const Case &c,const BatchTiming &timing) {
    std::string out=c.result_metadata();
    if(out.empty() || out.back()!='}')fail("result metadata object");
    out.pop_back(); if(out.size()>1)out+=',';
    return out+"\"team_session\":"+session().metadata()+",\"idle\":"+timing.metadata()+"}";
}
}
sbn4::team *process_team(){return session().value;}
unsigned process_team_width(){return session().capacity;}
size_t process_team_storage_bytes(){return session().bytes;}
int controller_cpu(){
    const char *value=getenv("SBN_PERF_CPU");if(!value)return 0;
    char *end=nullptr;const long cpu=strtol(value,&end,10);
    if(!*value||!end||*end||cpu<0||cpu>=CPU_SETSIZE)fail("invalid benchmark CPU");
    return int(cpu);
}
std::string registry_with_features(){
    std::string result=registry();if(result.empty()||result.back()!='}')fail("adapter registry object");
    result.pop_back();return result+",\"controller_cpu_env\":\"SBN_PERF_CPU\",\"driver_cpus_env\":\"SBN_PERF_CPUS\"}";
}
U now(){timespec t{};clock_gettime(CLOCK_MONOTONIC_RAW,&t);return U(t.tv_sec)*1000000000+U(t.tv_nsec);}
std::string quote(const std::string&s){std::string out="\"";for(unsigned char c:s){if(c=='"'||c=='\\'){out+='\\';out+=char(c);}else if(c<32){char b[8];snprintf(b,sizeof b,"\\u%04x",c);out+=b;}else out+=char(c);}return out+'"';}
[[noreturn]] void fail(const char*what,size_t need,size_t have){fprintf(stdout,"{\"kind\":\"fatal\",\"message\":%s,\"need\":%zu,\"have\":%zu}\n",quote(what).c_str(),need,have);fflush(stdout);std::exit(3);}
struct Thermal {
    int fd=-1;
    Thermal(){for(unsigned i=0;i<128;++i){char path[160],name[64]{};snprintf(path,sizeof path,"/sys/class/hwmon/hwmon%u/name",i);FILE*f=fopen(path,"r");if(!f)continue;const auto*p=fgets(name,sizeof name,f);fclose(f);if(p&&!strncmp(name,"k10temp",7)){snprintf(path,sizeof path,"/sys/class/hwmon/hwmon%u/temp1_input",i);fd=open(path,O_RDONLY);break;}}}
    ~Thermal(){if(fd>=0)close(fd);}
    double read()const{char b[32]{};if(fd<0||pread(fd,b,sizeof b-1,0)<=0)return -1;return strtol(b,nullptr,10)/1000.;}
};
static Request parse(const std::string&line){
    Request r;std::string selections;std::istringstream in(line);
    in>>r.id>>r.operation>>r.n>>r.nn>>r.base>>r.digits>>r.bits>>r.workers>>r.inputs>>r.seed
      >>r.data_class>>r.mode>>r.reuse>>r.budget>>r.target_ns>>r.warm_ns>>selections;
    if(!in||r.id.size()!=24||!r.n||r.n>(size_t(1)<<40)||(r.nn>(size_t(1)<<40)&&r.operation!="const_log")||r.digits>(size_t(1)<<40)||r.bits>(size_t(1)<<46)||!r.inputs||r.inputs>16||(r.inputs&(r.inputs-1))||!r.workers||r.workers>32||!r.reuse||!r.target_ns||!r.budget)fail("invalid request");
    std::string oracle;if(in>>oracle)r.oracle=oracle;
    // The product driver checks outputs by residues (bench/ops/mul.cpp; owner 2026-10-22: no GMP oracle), the middle
    // product's by the exact window of the product (bench/ops/mulmid.cpp).
    if(r.oracle!="residue"&&r.oracle!="window")fail("unknown oracle policy");
    std::string extension;
    if(in>>extension){
        auto&f=r.floating;f.present=true;r.oracle="directed_float_enclosure";
        if(extension!="F1"||r.operation!="bigfloat")fail("unsupported request extension");
        in>>f.operation>>f.precision>>f.heights[0]>>f.heights[1]>>f.heights[2]
          >>f.exponents[0]>>f.exponents[1]>>f.exponents[2]>>f.family>>f.parameter>>f.convention
          >>f.paired>>f.rounding>>f.accuracy>>f.absolute_exponent>>f.guard;
        if(!in||f.precision!=r.n||!f.paired)fail("invalid float/1 request");
        for(auto h:f.heights)if(!h||h>(size_t(1)<<30))fail("invalid float height");
        if(in>>extension)fail("unsupported trailing extension");
    }
    std::istringstream items(selections);std::string item;
    while(std::getline(items,item,';')){const auto at=item.find(':');if(at==std::string::npos)fail("invalid selection");Selection s;s.name=item.substr(0,at);std::istringstream reps(item.substr(at+1));std::string rep;
        while(std::getline(reps,rep,',')){char*end=nullptr;unsigned long x=strtoul(rep.c_str(),&end,10);if(!end||*end||x>1023)fail("invalid repeat");s.repeats.push_back(unsigned(x));}
        if(s.repeats.empty())fail("empty repeats");r.selections.push_back(std::move(s));}
    return r;
}
static void admission(const Request&r,const Admission&a){
    printf("{\"kind\":\"query\",\"case_id\":%s,\"implementation\":%s,\"status\":%s,\"reason\":%s,\"storage_bytes\":%zu,\"value_bytes\":%zu,\"output_bytes\":%zu,\"session_bound_bytes\":%zu,\"published_constants_bound_bytes\":%zu,\"full_bound_bytes\":%zu,\"plan_signature\":%lu,\"recipe\":%u,\"geometry\":%s}\n",
        quote(r.id).c_str(),quote(a.implementation).c_str(),quote(a.status).c_str(),quote(a.reason).c_str(),a.storage,a.values,a.output,a.session_bytes,a.constants_bytes,a.storage+a.values+a.output+a.session_bytes+a.constants_bytes,a.signature,a.recipe,a.geometry.c_str());
}
int run(int argc,char**argv){
    if(argc==2&&!strcmp(argv[1],"--list")){puts(registry_with_features().c_str());return 0;}
    if(argc<3||argc>4){fprintf(stderr,"usage: driver --query|--run requests.tsv [remaining-seconds]\n");return 2;}
    const bool query=!strcmp(argv[1],"--query");if(!query&&strcmp(argv[1],"--run"))return 2;
    const U deadline=now()+U((argc==4?strtod(argv[3],nullptr):120.)*1e9);
    signal(SIGTERM,cancel);signal(SIGINT,cancel);
    Thermal thermal;
    // bh perfrun-v2: the per-sample gate (PLAN A7): Tctl > gate_temp -> wait until <= gate_cool
    auto knob=[](const char*name,double fallback){const char*v=getenv(name);if(!v||!*v)return fallback;char*end=nullptr;const double t=strtod(v,&end);if(!end||*end||!(t>20&&t<110))fail("invalid gate temperature");return t;};
    const double gate_temp=knob("SBN_PERF_GATE_TEMP",70.),gate_cool=knob("SBN_PERF_GATE_COOL",58.);
    if(gate_cool>gate_temp)fail("SBN_PERF_GATE_COOL above SBN_PERF_GATE_TEMP");
    if(!query)controller_affinity();
    std::ifstream file(argv[2]);if(!file)fail("request file");std::string line;
    while(!cancelled&&now()<deadline&&std::getline(file,line)){
        if(line.empty())continue;
        Request r=parse(line);session().configure(r.workers,query);
        if(session().sparse&&r.mode!="fresh_operation")fail("park condition requires fresh_operation mode");
        auto c=make_case(r);if(!c)fail("unknown operation");
        size_t maximum=0;bool any=false;
        for(auto&j:c->jobs){
            auto&a=j.admission;
            a.session_bytes+=process_team_storage_bytes();
            const size_t overhead=a.session_bytes+a.constants_bytes;
            if(a.status=="ok"&&(a.storage>r.budget||a.values+a.output>r.budget-a.storage||overhead>r.budget-a.storage-a.values-a.output)){a.status="resource_refused";a.reason="full storage exceeds RAM budget";}
            admission(r,a);if(a.status=="ok"){any=true;maximum=std::max(maximum,a.storage+a.values+a.output);}
        }
        fflush(stdout);if(query||!any)continue;
        if(thermal.fd<0)fail("Tctl sensor required for native timing");
        session().prepare();c->initialize();(void)maximum;
        const size_t minimum=c->minimum_calls();
        if(!minimum||minimum>r.inputs||(minimum&(minimum-1)))fail("minimum verification batch");
        std::vector<size_t> counts(c->jobs.size(),0);std::vector<bool> primed(c->jobs.size(),false);
        unsigned maximum_rep=0;for(const auto&j:c->jobs)for(auto rep:j.selection.repeats)maximum_rep=std::max(maximum_rep,rep);
        U last_finish=0;size_t previous=c->jobs.size();
        for(unsigned rep=0;rep<=maximum_rep&&!cancelled&&now()<deadline;++rep){
            for(size_t order=0;order<c->jobs.size()&&!cancelled&&now()<deadline;++order){
                const size_t which=rep&1?c->jobs.size()-1-order:order;auto&j=c->jobs[which];
                if(j.admission.status!="ok"||std::find(j.selection.repeats.begin(),j.selection.repeats.end(),rep)==j.selection.repeats.end())continue;
                if(!primed[which]){c->poison();if(!c->verify_after_first_timed_call()){const auto first=invoke(j,minimum,deadline);if(first.calls!=minimum)break;if(!c->verify())fail("pre-timing oracle");}
                    if(r.target_ns==1)counts[which]=minimum;
                    else{const auto calibration=invoke(j,minimum,deadline);if(calibration.calls!=minimum)break;const U elapsed=calibration.duration;
                        const size_t wanted=std::clamp<size_t>(size_t(double(minimum)*r.target_ns/std::max<U>(1,elapsed)),minimum,262144);
                        counts[which]=up(wanted,minimum);}
                    primed[which]=true;}
                double before=thermal.read();unsigned waits=0;size_t warmed=0;
                if(before<0)fail("Tctl read failed");
                // Explicit M1 continuous samples each start from a warm team.
                // Reversed job order can repeat the same implementation across
                // rep boundaries; oracle/hash work between them is still idle.
                const bool explicit_continuous=!session().sparse&&std::getenv("SBN_PERF_IDLE_MODE");
                bool need_warm=explicit_continuous||previous!=which||!last_finish||now()-last_finish>2000000;
                for(;;){
                    if(before>gate_temp){while(before>gate_cool&&!cancelled&&now()<deadline){usleep(10000);++waits;before=thermal.read();}need_warm=true;}
                    if(cancelled||now()>=deadline)break;
                    if(need_warm&&r.warm_ns){U t=now();do{const auto warm=invoke(j,minimum,deadline);warmed+=warm.calls;}while(now()-t<r.warm_ns&&!cancelled&&now()<deadline);}
                    before=thermal.read();if(before<0)fail("Tctl read failed");if(before<=gate_temp)break;need_warm=true;
                }
                if(cancelled||now()>=deadline)break;
                const int cpu_before=sched_getcpu();
                rusage a{},b{};getrusage(RUSAGE_SELF,&a);const bool watch=j.admission.allocation_free||getenv("SBN_PERF_ALLOCATION_DIAGNOSTIC");if(watch)allocation_watch_start();const auto timing=invoke(j,counts[which],deadline);const U duration=timing.duration;const U heap=watch?allocation_watch_stop():0;getrusage(RUSAGE_SELF,&b);last_finish=now();previous=which;
                if(timing.calls!=counts[which])break;
                const int cpu_after=sched_getcpu();
                const double after=thermal.read();const bool verified=c->verify();
                printf("{\"kind\":\"result\",\"case_id\":%s,\"implementation\":%s,\"rep\":%u,\"metadata\":%s,\"peak_rss_bytes\":%ld}\n",quote(r.id).c_str(),quote(j.selection.name).c_str(),rep,sample_metadata(*c,timing).c_str(),b.ru_maxrss*1024);
                printf("{\"kind\":\"output_check\",\"case_id\":%s,\"implementation\":%s,\"rep\":%u,\"oracle\":%s,\"output_fingerprint\":\"%016lx\"}\n",
                    quote(r.id).c_str(),quote(j.selection.name).c_str(),rep,quote(r.oracle).c_str(),c->output_fingerprint());
                // These counters are already sampled outside the timed interval.
                // Retain scheduling evidence without filtering or changing time.
                auto micros=[](const timeval&t){return int64_t(t.tv_sec)*1000000+t.tv_usec;};
                const int64_t cpu_ns=1000*(micros(b.ru_utime)+micros(b.ru_stime)-micros(a.ru_utime)-micros(a.ru_stime));
                const bool idle_ok=!session().sparse || (timing.checks==timing.calls && timing.min_gap>=U(session().gap_us)*1000 &&
                    timing.parked_min==session().capacity-1 && timing.parked_max==session().capacity-1);
                const bool ok=verified&&idle_ok&&(!j.admission.allocation_free||heap==0)&&b.ru_majflt==a.ru_majflt;
                printf("{\"kind\":\"sample\",\"case_id\":%s,\"implementation\":%s,\"rep\":%u,\"status\":\"%s\",\"calls\":%zu,\"executions_per_call\":%u,\"input_fingerprint\":\"%016lx\",\"duration_ns\":%lu,\"ns_per_call\":%.9g,\"temperature_before\":%.3f,\"temperature_after\":%.3f,\"warm_calls\":%zu,\"cool_waits\":%u,\"heap\":%lu,\"allocation_free_required\":%s,\"major_faults\":%ld,\"minor_faults\":%ld,\"process_cpu_ns\":%lld,\"voluntary_switches\":%ld,\"involuntary_switches\":%ld,\"cpu_before\":%d,\"cpu_after\":%d,\"batch_wall_ns\":%lu,\"idle_condition\":%s,\"verified\":%s}\n",
                    quote(r.id).c_str(),quote(j.selection.name).c_str(),rep,ok?"ok":"verification_failed",counts[which],r.mode=="reuse_k"?r.reuse:1,c->input_fingerprint(),duration,double(duration)/counts[which],before,after,warmed,waits,heap,j.admission.allocation_free?"true":"false",b.ru_majflt-a.ru_majflt,b.ru_minflt-a.ru_minflt,(long long)cpu_ns,b.ru_nvcsw-a.ru_nvcsw,b.ru_nivcsw-a.ru_nivcsw,cpu_before,cpu_after,timing.wall,quote(session().sparse ? (session().capacity>1 ? "park" : "serial_gap") : "continuous").c_str(),verified?"true":"false");fflush(stdout);
                if(!ok)return 3;
            }
        }
    }
    const char*status=cancelled?"cancelled":now()>=deadline?"budget_exhausted":"done";
    printf("{\"kind\":\"end\",\"status\":\"%s\"}\n",status);fflush(stdout);
    return cancelled?130:now()>=deadline?75:0;
}
// From EX/bench/common/session.cpp (sha256 68973cf5d4a09a11...): pin the controller.
void controller_affinity(){
    if(!affinity_known){
        if(sched_getaffinity(0,sizeof available_cpus,&available_cpus))fail("query benchmark CPUs");
        affinity_known=true;
    }
    const int cpu=controller_cpu();cpu_set_t one;CPU_ZERO(&one);CPU_SET(cpu,&one);
    if(!CPU_ISSET(cpu,&available_cpus)||sched_setaffinity(0,sizeof one,&one))fail("pin benchmark CPU");
    adapter_affinity();
}
// Defaults for adapters that run on the harness's threads (bench/ops/mul.cpp); an adapter with threads of its own
// (y-cruncher's pool, bench/runs/2026-10-22_ycmt) overrides both: it pins them, and the harness builds no team.
__attribute__((weak)) void adapter_affinity(){}
__attribute__((weak)) bool adapter_threads(){return false;}
} // namespace perf
#ifndef PERF_NO_MAIN   // an adapter loaded into another process (the y-cruncher helper .so) has no main
int main(int argc,char**argv){return perf::run(argc,argv);}
#endif
