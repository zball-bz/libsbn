// (README.md 3) fp::exp at k limbs with a basis of n primes against the burst method (no basis): inputs x in [1/2, 1)
// (A of them) and x = m + f, m in [16, 40] (B of them, e^m's case), each timed interleaved with every variant, best
// of R rounds; the ratio basis / burst per input class
// usage: exp_cost R A B K N...
#include "api/fp.hpp"
#include "region/region.hpp"
#include "series/exp_basis.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
using namespace sbn4;
int main(int argc, char **argv) {
    region reg; region_options o; o.bytes = uint64_t(1) << 36; if (!reg.create(o).ok()) return 1;
    const int R = atoi(argv[1]), A = atoi(argv[2]), Bn = atoi(argv[3]);
    const int64_t k = atol(argv[4]);
    std::vector<unsigned> ns;
    for (int i = 5; i < argc; ++i) ns.push_back(unsigned(atoi(argv[i])));
    std::vector<void *> blocks;
    std::vector<plan::fp_exp_basis> views;
    for (unsigned n : ns) {
        series::exp_basis_plan p;
        if (!series::exp_basis_query(n, k, {0, 1}, p).ok()) return 2;
        void *b = aligned_alloc(64, (p.bytes + 63) & ~uint64_t(63));
        series::exp_basis_build(p, reg.exec(), b);
        plan::fp_exp_basis v;
        if (!plan::fp_exp_basis_open(b, p.bytes, v).ok()) return 3;
        blocks.push_back(b), views.push_back(v);
    }
    uint64_t rng = 0x243f6a8885a308d3ull ^ uint64_t(k); auto nx = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    const int NI = A + Bn;
    std::vector<std::vector<uint64_t>> xd(NI);
    std::vector<fp::fx> xs;
    for (int i = 0; i < NI; ++i) {
        xd[i].resize(size_t(k) + 2);
        for (auto &w : xd[i]) w = nx();
        if (i < A) { xd[i][size_t(k) - 1] |= uint64_t(1) << 63; xs.push_back({xd[i].data(), 0, uint64_t(k) | (i & 1 ? fp::sign_bit : 0)}); }
        else { xd[i][size_t(k)] = 16 + nx() % 25; xs.push_back({xd[i].data(), 1, uint64_t(k + 1) | (i & 1 ? fp::sign_bit : 0)}); }
    }
    const size_t V = ns.size() + 1;   // variant 0: burst
    std::vector<std::vector<double>> best(V, std::vector<double>(NI, 1e30));
    std::vector<uint64_t> z(size_t(k) + 16);
    for (int r = 0; r < R; ++r)
        for (int i = 0; i < NI; ++i)
            for (size_t v = 0; v < V; ++v) {
                const fp::fx &x = xs[i];
                const int64_t leps = 64 * (fp::exp_top(x) - k) + 2;
                fp::fxr out;
                const double t = now();
                const status s = v == 0 ? fp::exp(reg.exec(), out, z.data(), x, leps) : fp::exp(reg.exec(), out, z.data(), x, leps, views[v - 1]);
                const double d = now() - t;
                if (!s.ok()) return 4;
                best[v][i] = std::min(best[v][i], d);
            }
    auto gm = [&](size_t v, int lo, int hi) { double s = 0; for (int i = lo; i < hi; ++i) s += std::log(best[v][i]); return std::exp(s / (hi - lo)); };
    std::printf("k %6lld burst: [1/2,1) %9.3f ms", (long long)k, gm(0, 0, A) * 1e3);
    if (Bn) std::printf("  m+f %9.3f ms", gm(0, A, NI) * 1e3);
    std::printf("\n");
    for (size_t v = 1; v < V; ++v) {
        std::printf("k %6lld n %2u: [1/2,1) %9.3f ms (%.3f)", (long long)k, ns[v - 1], gm(v, 0, A) * 1e3, gm(v, 0, A) / gm(0, 0, A));
        if (Bn) std::printf("  m+f %9.3f ms (%.3f)", gm(v, A, NI) * 1e3, gm(v, A, NI) / gm(0, A, NI));
        std::printf("\n");
    }
    for (void *b : blocks) free(b);
}
