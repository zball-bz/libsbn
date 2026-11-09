// The Stirling shift as a memory-time switch (bench/runs/2026-11-09_lowmem): src/special/gamma.cpp compiled into this
// probe with -DSBN4_GAMMA_BETA=b (zmin = ceil(b p)); per p the context's storage and frame, its build time, and the call
// with it (x = 3 + a p-bit random fraction; the best of 3, one run from 2^18 bits).
// usage: gb p ...
#include "special/gamma.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace sbn4;
using namespace sbn4::special;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    region reg;
    region_options o;
    o.bytes = uint64_t(48) << 30;
    if (!reg.create(o).ok()) return 5;
    const exec &e = reg.exec();
    for (int i = 1; i < argc; ++i) {
        const long p = atol(argv[i]);
        gamma_ctx_plan cp;
        if (!gamma_ctx_query(p + 16, gamma_limits{}, cp).ok()) return 6;
        const size_t xl = size_t(p / 64) + 1;
        std::vector<uint64_t> xd(xl + 1);
        uint64_t s = 0x9E3779B97F4A7C15ull ^ uint64_t(p);
        for (size_t k = 0; k < xl; ++k) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; xd[k] = s; }
        xd[xl] = 3;
        const fx x{xd.data(), 1, uint64_t(xl + 1)};
        const int64_t leps = 1 - p;   // Gamma(3.x) in [2, 7)
        std::vector<uint64_t> z(size_t(gamma_need(x, leps, gamma_fn::gamma)) + 4);
        double tb = 1e30, tc = 1e30;
        for (int r = 0; r < (p >= 262144 ? 1 : 3); ++r) {
            std::vector<uint64_t> st(cp.storage_bytes / 8 + 1);
            gamma_ctx ctx;
            double t0 = now();
            {
                frame_scope sc(e.stack);
                if (!gamma_ctx_execute(cp, e, st.data(), ctx).ok()) return 7;
            }
            tb = std::min(tb, now() - t0);
            fxr out{0, 0};
            t0 = now();
            {
                frame_scope sc(e.stack);
                if (!gamma_call(e, out, z.data(), x, leps, gamma_fn::gamma, &ctx).ok()) return 8;
            }
            tc = std::min(tc, now() - t0);
        }
        std::printf("p %6ld zmin %8llu terms %7llu: storage %9.3g B frame %9.3g B, context %9.2f ms, call %9.2f ms\n", p,
                    (unsigned long long)cp.zmin, (unsigned long long)cp.n, double(cp.storage_bytes), double(cp.frame_bytes),
                    tb * 1e3, tc * 1e3);
    }
}
