// hash: every ball function's need and output (limbs, exponent, ns, radius) over p in {2, 53, 64, 128, 300, 1000, 5000},
// inputs exact / radius 2^(top - p + d) / wide / tiny, magnitudes 2^-300 .. 2^200; time: cycles per call, exact and rel
#include "ball/elem.hpp"
#include "region/region.hpp"
#include <cstdio>
#include <cstring>
#include <vector>
#include <x86intrin.h>
using namespace sbn4;
namespace bl = sbn4::ball;
uint64_t rs = 88172645463325252ull;
uint64_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
volatile uint64_t sink;
static inline uint64_t cyc() { unsigned a; return __rdtscp(&a); }
int main(int argc, char **argv) {
    region reg; region_options o; o.bytes = uint64_t(1) << 32; if (!reg.create(o).ok()) return 1;
    const exec e = reg.exec();
    std::vector<uint64_t> z(1 << 16);
    if (argc > 1 && !strcmp(argv[1], "hash")) {
        for (int fi = 0; fi < bl::fn_count; ++fi) {
            uint64_t h = 1469598103934665603ull; auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
            rs = 88172645463325252ull + fi;
            for (int64_t p : {2, 53, 64, 128, 300, 1000, 5000}) for (int i = 0; i < 300; ++i) {
                const int64_t n = 1 + int64_t(rnd() % 6); std::vector<uint64_t> d(static_cast<size_t>(n)); for (auto &w : d) w = rnd(); d[size_t(n - 1)] |= 1;
                const int64_t e0 = int64_t(rnd() % 12) - 7 + (i % 17 == 0 ? int64_t(rnd() % 7) - 3 : 0);
                fp::fx m{d.data(), e0, uint64_t(n) | ((rnd() & 1) ? fp::sign_bit : 0)};
                if (i % 5 == 0) m.ns &= ~fp::sign_bit;
                const int64_t t = 64 * m.e - __builtin_clzll(m.d[n - 1]);
                const int kind = int(rnd() % 4);
                const bl::mag r = kind == 0 ? bl::mag_zero() : kind == 1 ? bl::mag_pow2(t - p + int64_t(rnd() % 40) - 8)
                                : kind == 2 ? bl::mag_pow2(t + int64_t(rnd() % 3)) : bl::mag_pow2(t - p - 3000);
                const bl::bx x{m, r};
                const int64_t need = bl::fn_need(bl::fn(fi), x, p); mix(uint64_t(need));
                bl::bxr out{}; const status st = bl::fn_call(bl::fn(fi), e, out, z.data(), x, p);
                mix(uint64_t(st.c)); mix(uint64_t(out.m.e)); mix(out.m.ns); mix(out.r.m); mix(uint64_t(out.r.e));
                for (uint64_t j = 0; j < fp::len(out.m.ns); ++j) mix(z[j]);
            }
            printf("%s %016llx\n", bl::fn_name(bl::fn(fi)), (unsigned long long)h);
        }
        return 0;
    }
    for (int fi = 0; fi < bl::fn_count; ++fi) { const bl::fn f = bl::fn(fi); for (int rel = 0; rel < 2; ++rel) for (int64_t k : {1, 2, 4, 8}) {
        const int S = 512; rs = 88172645463325252ull;
        std::vector<uint64_t> d(size_t(S * (k + 1))); std::vector<bl::bx> xs;
        for (int i = 0; i < S; ++i) { uint64_t *x = d.data() + i * (k + 1); for (int64_t j = 0; j <= k; ++j) x[j] = rnd();
            fp::fx m = f == bl::fn::acosh ? (x[k] = 1, fp::fx{x, 1, uint64_t(k + 1)}) : (x[k - 1] |= 1ull << 63, fp::fx{x, 0, uint64_t(k)});
            const int64_t t = 64 * m.e - __builtin_clzll(m.d[fp::len(m.ns) - 1]);
            xs.push_back(bl::bx{m, rel ? bl::mag_pow2(t - 64 * k + 8) : bl::mag_zero()}); }
        double bb = 1e30;
        for (int rep = 0; rep < 9; ++rep) { uint64_t t0 = cyc();
            for (int i = 0; i < S; ++i) { bl::bxr r; (void)bl::fn_call(f, e, r, z.data(), xs[i], 64 * k); sink += r.m.ns; }
            bb = std::min(bb, double(cyc() - t0) / S); }
        printf("%s %d %lld %.1f\n", bl::fn_name(f), rel, (long long)k, bb);
    } }
}
