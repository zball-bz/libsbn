#include "plan/fexp.hpp"
#include <cstdio>
using namespace sbn4;
int main() {
    for (int64_t k : {182000, 1830000, 5782000}) {
        const double V = 8.0 * double(k);
        for (double lim : {0.0, 300.0, 200.0, 120.0, 80.0, 50.0}) {
            plan::fp_exp_plan p;
            if (!plan::fp_exp_query(k, false, plan::mul_limits{uint64_t(lim * V), 16}, p).ok()) { std::printf("k %lld lim %.0fV: none\n", (long long)k, lim); continue; }
            std::printf("k %lld lim %4.0fV: method %u leaf_w %u quote %.1f V\n", (long long)k, lim, p.method, p.leaf_w, p.frame_bytes / V);
        }
    }
}
