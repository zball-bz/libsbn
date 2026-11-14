// R3 B timer for the ball layer's existing one calls (README.md here): fn_call (atan, tanh, atanh, exp, sin), atan2 and
// pow at k = 1, 4, 16 limbs (p = 64 k), inputs exact, with the last 8 bits' radius, and wide (radius 2^(top - 32): the
// midpoint trimmed to about 64 bits, bh's slice radius = -32), 64 rotating sets in [1/2, 1) (atanh: [1/4, 1/2)), a
// region's exec, the result into a buffer. The calls the C++ layer no longer makes (it runs the prepared forms) but
// ballbench and every caller of the layer does; R3 rebuilt them from shared always_inline halves. Per case: iterations
// for about 1 ms, then REPS measurements round-robin; the median ns. "case<TAB>ns" lines.
#include "ball/elem.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace bl = sbn4::ball;
using bl::limb;

namespace {
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
volatile uint64_t sink;
uint64_t S = 0x9e3779b97f4a7c15ull;
uint64_t rnd() { S ^= S << 13, S ^= S >> 7, S ^= S << 17; return S; }
constexpr int SETS = 64;
struct tcase {
    std::string id;
    std::function<uint64_t(int)> f;
    int64_t iters = 1;
    std::vector<double> ns;
};
double time_it(tcase &c, int64_t iters) {
    uint64_t s = 0;
    const double t0 = now();
    for (int64_t i = 0; i < iters; ++i) s += c.f(int(i & (SETS - 1)));
    sink = s;
    return now() - t0;
}
struct ballv {
    std::vector<limb> d;
    bl::bx b{};
};
// k limbs in [1/2, 1) (shift: [2^-shift-1, 2^-shift)), radius: 0 none, 1 the last 8 bits, 2 wide (top - 32)
ballv operand(size_t k, int radius, int shift) {
    ballv v;
    v.d.resize(k);
    for (auto &w : v.d) w = rnd();
    v.d[k - 1] |= limb(1) << 63;
    v.d[k - 1] >>= shift;
    const int64_t top = -shift;
    bl::mag r = bl::mag_zero();
    if (radius == 1) r = bl::mag{(uint64_t(1) << 29) | (rnd() >> 35), -64 * int64_t(k) + 8};
    if (radius == 2) r = bl::mag{(uint64_t(1) << 29) | (rnd() >> 35), top - 32};
    v.b = bl::bx{sbn4::fp::fx{v.d.data(), 0, uint64_t(k)}, r};
    return v;
}
}  // namespace

int main(int argc, char **argv) {
    const int REPS = argc > 1 ? std::atoi(argv[1]) : 7;
    static sbn4::region reg;
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 28;
    if (!reg.create(o).ok()) return 2;
    static const sbn4::exec e = reg.exec();
    std::vector<tcase> cs;
    const char *rn[3] = {"exact", "radius", "wide"};
    for (size_t k : {1, 4, 16})
        for (int rad = 0; rad < 3; ++rad) {
            const int64_t p = 64 * int64_t(k);
            auto A = std::make_shared<std::vector<ballv>>(), B = std::make_shared<std::vector<ballv>>();
            auto H = std::make_shared<std::vector<ballv>>();
            for (int i = 0; i < SETS; ++i) A->push_back(operand(k, rad, 0)), B->push_back(operand(k, rad, 0)), H->push_back(operand(k, rad, 1));
            auto Z = std::make_shared<std::vector<limb>>(4 * k + 64);
            const std::string tail = " k" + std::to_string(k) + " " + rn[rad];
            for (bl::fn f : {bl::fn::atan, bl::fn::tanh, bl::fn::atanh, bl::fn::exp, bl::fn::sin}) {
                auto in = f == bl::fn::atanh ? H : A;
                cs.push_back({std::string(bl::fn_name(f)) + tail, [=](int i) {
                                  bl::bxr out{};
                                  (void)bl::fn_call(f, e, out, Z->data(), (*in)[i].b, p);
                                  return uint64_t(out.m.ns) + uint64_t(out.r.e);
                              }, 1, {}});
            }
            cs.push_back({"atan2" + tail, [=](int i) {
                              bl::bxr out{};
                              (void)bl::atan2(e, out, Z->data(), (*A)[i].b, (*B)[i].b, p);
                              return uint64_t(out.m.ns) + uint64_t(out.r.e);
                          }, 1, {}});
            cs.push_back({"pow" + tail, [=](int i) {
                              bl::bxr out{};
                              (void)bl::pow(e, out, Z->data(), (*A)[i].b, (*B)[i].b, p);
                              return uint64_t(out.m.ns) + uint64_t(out.r.e);
                          }, 1, {}});
        }
    for (tcase &c : cs) {
        int64_t n = 64;
        while (time_it(c, n) < 2e-4) n *= 2;
        c.iters = std::max<int64_t>(64, int64_t(double(n) * 1e-3 / time_it(c, n)) / 64 * 64);
    }
    for (int r = 0; r < REPS; ++r)
        for (tcase &c : cs) c.ns.push_back(1e9 * time_it(c, c.iters) / double(c.iters));
    for (tcase &c : cs) {
        std::sort(c.ns.begin(), c.ns.end());
        std::printf("%s\t%.3f\n", c.id.c_str(), c.ns[c.ns.size() / 2]);
    }
}
