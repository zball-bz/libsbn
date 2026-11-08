#include "partitions/pn.hpp"
#include "plan/fexp.hpp"
#include "series/constant.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
using namespace sbn4;
using namespace sbn4::partitions;
int main() {
    for (int e10 : {10, 12, 13, 14, 15, 16}) {
        u128 n = 1;
        for (int i = 0; i < e10; ++i) n *= 10;
        for (unsigned W : {1u, 4u, 8u, 16u}) {
            pn_limits lim; lim.threads = W;
            pn_plan p;
            if (!pn_query(n, lim, p).ok()) { std::puts("query"); continue; }
            const double V = 8.0 * double(p.limbs);
            const double rank = double(((p.rank_frame + 2 * 8 * p.rank_acc_limbs + p.cursor_bytes + 63) & ~uint64_t(63)) * W);
            const int64_t kE = int64_t(p.limbs) + 2;   // (about exp(C)'s limbs)
            plan::fp_exp_plan ep;
            double fexp = 0;
            if (plan::fp_exp_query(kE, false, plan::mul_limits{0, W}, ep).ok()) fexp = double(ep.frame_bytes);
            series::series_limits sl; sl.threads = W;
            series::constant_plan cp;
            double fpi = 0;
            if (series::constant_query(series::constant_id::pi, -64 * int64_t(p.fc + 2), sl, {}, cp).ok()) fpi = double(cp.frame_bytes);
            std::printf("10^%d W%-2u: quote %8.1f MB = %6.1f V | exp(C) frame %6.1f V (method %u) | pi %5.1f V | ranks %6.1f V (frame %.1f MB x %u, acc %llu limbs) | kbt %llu kb %llu\n",
                        e10, W, p.frame_bytes / 1e6, p.frame_bytes / V, fexp / V, ep.method, fpi / V, rank / V, p.rank_frame / 1e6, W,
                        (unsigned long long)p.rank_acc_limbs, (unsigned long long)p.kbt, (unsigned long long)p.kb);
        }
    }
}
