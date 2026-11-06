// Scratch probe (docs/proofs/fp-pow.md section 4b; the switch fp_root_route_default): fp root x^(1/n) by the exp / log
// route and by Newton's inverse root, forced (plan::fp_root_query_route), on 32 rotating x of k limbs (top limb at bit 63,
// x.e = 1 + slot mod 3: every exponent residue), ns per call, the minimum over 7 rounds with the two routes interleaved.
// usage: route_probe [n,n,..] [k,k,..]. Built and run by route.sh (scratch binaries, not kept).
#include "plan/fpow.hpp"
#include "region/region.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>
namespace pl = sbn4::plan;
volatile uint64_t sink;
double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
std::vector<long> list(const char *s, std::vector<long> d) {
    if (!s) return d;
    std::vector<long> v; for (const char *p = s; *p;) { v.push_back(strtol(p, (char **)&p, 10)); if (*p == ',') ++p; }
    return v;
}
int main(int argc, char **argv) {
    sbn4::region reg; sbn4::region_options o; o.bytes = uint64_t(1) << 30; if (!reg.create(o).ok()) return 1;
    const auto ns = list(argc > 1 ? argv[1] : nullptr, {4, 5, 7, 10, 16, 32, 64, 100, 257, 1000, 4096, 65536});
    const auto ks = list(argc > 2 ? argv[2] : nullptr, {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 180});
    uint64_t s = 88172645463325252ull;
    std::printf("n k exp_log newton newton/exp_log (ns)\n");
    for (long n : ns) for (long k : ks) {
        std::vector<sbn4::fp::limb> A(32 * k), Z(4 * k + 64);
        sbn4::fp::fx x[32];
        for (int i = 0; i < 32; ++i) {
            for (long j = 0; j < k; ++j) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; A[i * k + j] = s; }
            A[i * k + k - 1] |= 1ull << 63;
            x[i] = {&A[i * k], 1 + i % 3, uint64_t(k)};
        }
        pl::fp_root_plan pe, pn;
        if (!pl::fp_root_query_route(k, n, pl::fp_root_route::exp_log, {0, 1}, pe).ok() ||
            !pl::fp_root_query_route(k, n, pl::fp_root_route::newton, {0, 1}, pn).ok()) { std::printf("%ld %ld -\n", n, k); continue; }
        // k is the result's limbs for x.e = 1 .. 3 only up to ceil(e / n) = 1: the plans' k fixed, the inputs' tops vary
        double best[2] = {1e30, 1e30};
        const int reps = int(std::max(1L, 20000 / (k * k + 20)));
        for (int round = 0; round < 7; ++round)
            for (int w = 0; w < 2; ++w) {
                const pl::fp_root_plan &p = w ? pn : pe;
                const double t0 = now();
                for (int r = 0; r < reps; ++r) for (int i = 0; i < 32; ++i) {
                    const sbn4::fp::fxr out = pl::fp_root_execute(p, reg.exec(), Z.data(), x[i]);
                    sink += out.ns + Z[0];
                }
                const double t = (now() - t0) / (reps * 32.0);
                if (t < best[w]) best[w] = t;
            }
        std::printf("%ld %ld %.1f %.1f %.3f\n", n, k, best[0], best[1], best[1] / best[0]);
        std::fflush(stdout);
    }
}
