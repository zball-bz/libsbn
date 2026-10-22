#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later
// The bh perfrun-v2 driver protocol, copied from libsbn v3 research bench/common/perf.hpp
// (sha256 89fb2ec35a4a139a...) without the v3 arena session. No arithmetic is implemented here.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace sbn4 { class team; }
namespace perf {
using U=uint64_t;
enum class Mode {Fresh,Reuse,Cold};
struct Selection {std::string name;std::vector<unsigned> repeats;};
struct FloatRequest {
    bool present=false;
    std::string operation,family,convention,rounding,accuracy,guard;
    size_t precision=0,paired=0,heights[3]{};
    int64_t exponents[3]{},parameter=0,absolute_exponent=0;
};
struct Request {
    std::string id,operation,data_class,mode,oracle="residue";
    size_t n=0,nn=0,digits=0,bits=0,budget=0;
    unsigned base=10,workers=1,inputs=1,reuse=1;
    U seed=1,target_ns=1000000,warm_ns=2000000;
    std::vector<Selection> selections;
    FloatRequest floating{};
};
U now();
void controller_affinity(); // capture the allowed mask once, then pin the driver
void adapter_affinity();    // called after the controller is pinned (weak no-op unless the adapter has threads)
bool adapter_threads();     // true: the adapter brings its own threads; the harness builds no team (weak false)
int controller_cpu(); // research-only W1 override; default CPU 0
sbn4::team *process_team(); // prepared once per driver process, outside operation timing
unsigned process_team_width();
size_t process_team_storage_bytes(); // the resident quote, including worker stacks
std::string registry_with_features();
std::string quote(const std::string&);
[[noreturn]] void fail(const char*,size_t=0,size_t=0);
inline size_t up(size_t x,size_t a){return (x+a-1)/a*a;}
struct Buffer {
    void *data=nullptr;size_t bytes=0;
    Buffer()=default;explicit Buffer(size_t n){reset(n);}
    Buffer(const Buffer&)=delete;Buffer&operator=(const Buffer&)=delete;
    Buffer(Buffer&&b) noexcept:data(b.data),bytes(b.bytes){b.data=nullptr;b.bytes=0;}
    ~Buffer(){free(data);}
    void reset(size_t n){free(data);data=nullptr;bytes=n;if(posix_memalign(&data,128,up(std::max<size_t>(1,n),128)))fail("caller buffer allocation",n);memset(data,0,n);}
    U *words(){return static_cast<U*>(data);}
    unsigned char *digits(){return static_cast<unsigned char*>(data);}
};
struct Rng {U value;U next(){value^=value<<13;value^=value>>7;value^=value<<17;return value;}};
inline U hash(const void *p,size_t n){U h=1469598103934665603ULL;const auto*a=static_cast<const unsigned char*>(p);for(size_t j=0;j<n;++j)h=(h^a[j])*1099511628211ULL;return h;}
struct Admission {
    std::string implementation,status="ok",reason;
    size_t storage=0,values=0,output=0;U signature=0;
    unsigned recipe=0;
    size_t session_bytes=0,constants_bytes=0;
    bool allocation_free=true;
    std::string geometry="{}";
};
// Called once per entire timing window; its inner loop statically invokes
// one chosen adapter. There is no virtual/std::function dispatch per operation.
using Batch=void(*)(void*,size_t);
struct Job {Selection selection;Admission admission;Batch batch=nullptr;void*context=nullptr;};
struct Case {
    const Request request;std::vector<Job> jobs;
    explicit Case(const Request&r):request(r){}
    virtual ~Case()=default;
    virtual void initialize()=0;
    virtual bool verify()=0;
    virtual U output_fingerprint()const{return 0;}
    virtual std::string result_metadata()const{return "{}";}
    virtual bool verify_after_first_timed_call()const{return false;}
    virtual void poison()=0;
    virtual U input_fingerprint()const=0;
    // Minimum complete sequences needed to write every verification output.
    // A rotating REUSE_K sequence can already cover all inputs by itself.
    virtual size_t minimum_calls()const{return request.inputs;}
};
std::unique_ptr<Case> make_case(const Request&);
const char *registry();
int run(int argc,char**argv);
} // namespace perf
