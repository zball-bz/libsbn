// R3 A timer for small values (README.md here): the statements of bench/runs/2026-11-06_cxx's pilot (probe.cpp) on
// sbn4::Integer, n = 1 .. 128 limbs, 16 rotating operand sets, without a scope and in a scope (a region's exec): c = a + b,
// c = a * b, acc += a, acc = (acc x + y) % m, add(c, a, b), mul(c, a, b). Per case: iterations for about 1 ms, then REPS
// measurements round-robin; the median ns per statement. "case<TAB>ns" lines. Built against each side's own headers.
#include "cxx/integer.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <vector>

using sbn4::Integer;
using sbn4::cxx::limb;
namespace cx = sbn4::cxx;

namespace {
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
volatile uint64_t sink;
uint64_t S = 0x9e3779b97f4a7c15ull;
uint64_t rnd() { S ^= S << 13, S ^= S >> 7, S ^= S << 17; return S; }
constexpr int SETS = 16;
sbn4::region *REG;
struct tcase {
    std::string id;
    bool scoped;
    std::function<uint64_t(int)> f;
    int64_t iters = 1;
    std::vector<double> ns;
};
double time_it(tcase &c, int64_t iters) {
    uint64_t s = 0;
    double t = 0;
    if (c.scoped) {
        cx::scope sc(*REG);
        const double t0 = now();
        for (int64_t i = 0; i < iters; ++i) s += c.f(int(i & (SETS - 1)));
        t = now() - t0;
    } else {
        const double t0 = now();
        for (int64_t i = 0; i < iters; ++i) s += c.f(int(i & (SETS - 1)));
        t = now() - t0;
    }
    sink = s;
    return t;
}
Integer rint(size_t n, int top) {
    std::vector<limb> d(n);
    for (auto &w : d) w = rnd();
    d[n - 1] |= limb(1) << top;
    return Integer::from_limbs(d.data(), n, false);
}
}  // namespace

int main(int argc, char **argv) {
    const int REPS = argc > 1 ? std::atoi(argv[1]) : 7;
    static sbn4::region reg;
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 28;
    if (!reg.create(o).ok()) return 2;
    REG = &reg;
    std::vector<tcase> cs;
    for (size_t n : {1, 2, 4, 8, 16, 32, 64, 128}) {
        auto A = std::make_shared<std::vector<Integer>>(), B = std::make_shared<std::vector<Integer>>();
        for (int i = 0; i < SETS; ++i) A->push_back(rint(n, 63)), B->push_back(rint(n, 62));
        auto C = std::make_shared<Integer>((*A)[0]), acc = std::make_shared<Integer>((*A)[1]);
        auto m = std::make_shared<Integer>((*B)[2]), x = std::make_shared<Integer>((*A)[3]), y = std::make_shared<Integer>((*B)[4]);
        for (bool sc : {false, true}) {
            const std::string tail = " n" + std::to_string(n) + (sc ? " scope" : " free");
            cs.push_back({"c=a+b" + tail, sc, [=](int i) { *C = (*A)[i] + (*B)[i]; return uint64_t(C->size()); }, 1, {}});
            cs.push_back({"c=a*b" + tail, sc, [=](int i) { *C = (*A)[i] * (*B)[i]; return uint64_t(C->size()); }, 1, {}});
            cs.push_back({"acc+=a" + tail, sc, [=](int i) { *acc += (*A)[i]; return uint64_t(acc->size()); }, 1, {}});
            cs.push_back({"acc=(acc*x+y)%m" + tail, sc, [=](int) {
                              *acc = (*acc * *x + *y) % *m;
                              return uint64_t(acc->size());
                          }, 1, {}});
            cs.push_back({"add(c,a,b)" + tail, sc, [=](int i) { cx::add(*C, (*A)[i], (*B)[i]); return uint64_t(C->size()); }, 1, {}});
            cs.push_back({"mul(c,a,b)" + tail, sc, [=](int i) { cx::mul(*C, (*A)[i], (*B)[i]); return uint64_t(C->size()); }, 1, {}});
        }
    }
    for (tcase &c : cs) {
        int64_t n = 64;
        while (time_it(c, n) < 2e-4) n *= 2;
        c.iters = std::max<int64_t>(16, int64_t(double(n) * 1e-3 / time_it(c, n)) / 16 * 16);
    }
    for (int r = 0; r < REPS; ++r)
        for (tcase &c : cs) c.ns.push_back(1e9 * time_it(c, c.iters) / double(c.iters));
    for (tcase &c : cs) {
        std::sort(c.ns.begin(), c.ns.end());
        std::printf("%s\t%.3f\n", c.id.c_str(), c.ns[c.ns.size() / 2]);
    }
}
