// R1 A/B timer (bench/runs/2026-11-11_tiny/README.md): the S kernels' tiny paths, hot. expm1, log1p, sin, atan at k = 1, 2,
// 4, 16, 64, 200, x of k + 1 limbs (top bit set, positive) at two exponents: "edge", the largest at which the kernel's tiny
// test holds (the products' widest), and "mid", twice as deep. Per case: iterations for about 1 ms, then REPS
// measurements round-robin over the cases; the median ns per call. Output: "case ns" lines.
#include "core/fp/kernel.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

using sbn4::fp::fx;
using sbn4::fp::fxr;
using sbn4::fp::limb;
namespace fp = sbn4::fp;

namespace {
using kfn = fxr (*)(limb *, const fx *, int64_t);
struct tcase {
    std::string id;
    kfn f;
    std::vector<limb> d;
    fx x;
    int64_t leps, iters = 1;
    std::vector<double> ns;
};
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
volatile limb sink;
std::vector<limb> Z(4096);
double time_it(tcase &c, int64_t iters) {
    limb s = 0;
    const double t0 = now();
    for (int64_t i = 0; i < iters; ++i) {
        const fxr r = c.f(Z.data(), &c.x, c.leps);
        s += Z[0] + uint64_t(r.e);
    }
    const double t = now() - t0;
    sink = s;
    return t;
}
}  // namespace

int main(int argc, char **argv) {
    const int REPS = argc > 1 ? std::atoi(argv[1]) : 7;
    struct fn {
        const char *name;
        kfn f;
        bool trig;
    };
    const fn fns[] = {{"expm1", sbn4_fp_expm1, false}, {"log1p", sbn4_fp_log1p, false}, {"sin", sbn4_fp_sin, true},
                      {"atan", sbn4_fp_atan, true}};
    uint64_t S = 0x9e3779b97f4a7c15ull;
    auto rnd = [&] { S ^= S << 13; S ^= S >> 7; S ^= S << 17; return S; };
    std::vector<tcase> cs;
    for (const fn &F : fns)
        for (int64_t k : {1, 2, 4, 16, 64, 200}) {
            auto top = [&](const fx &x) { return F.trig ? (F.f == sbn4_fp_sin ? fp::sin_top(x) : fp::atan_top(x)) : (F.f == sbn4_fp_expm1 ? fp::expm1_top(x) : fp::log1p_top(x)); };
            auto tiny = [&](const fx &x, int64_t l) { return F.trig ? fp::trig_tiny(x, l) : fp::expm1_tiny(x, l); };
            std::vector<limb> d(size_t(k + 1));
            for (auto &w : d) w = rnd();
            d.back() |= limb(1) << 63;
            int64_t edge = -1;
            for (;; --edge) {
                const fx x{d.data(), edge, uint64_t(k + 1)};
                if (tiny(x, 64 * (top(x) - k) + 2)) break;
            }
            for (int64_t e : {edge, 2 * edge}) {
                tcase c;
                c.id = std::string(F.name) + " k" + std::to_string(k) + (e == edge ? " edge" : " mid");
                c.f = F.f;
                c.d = d;
                c.x = fx{c.d.data(), e, uint64_t(k + 1)};
                c.leps = 64 * (top(c.x) - k) + 2;
                if (!tiny(c.x, c.leps)) return 3;
                cs.push_back(std::move(c));
            }
        }
    for (tcase &c : cs) {   // warm, then the iterations for about 1 ms
        int64_t n = 16;
        while (time_it(c, n) < 2e-4) n *= 2;
        c.iters = std::max<int64_t>(1, int64_t(double(n) * 1e-3 / time_it(c, n)));
    }
    for (int r = 0; r < REPS; ++r)
        for (tcase &c : cs) c.ns.push_back(1e9 * time_it(c, c.iters) / double(c.iters));
    for (tcase &c : cs) {
        std::sort(c.ns.begin(), c.ns.end());
        std::printf("%s\t%.3f\n", c.id.c_str(), c.ns[c.ns.size() / 2]);
    }
}
