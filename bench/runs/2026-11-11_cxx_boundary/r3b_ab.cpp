// R3b timer (README.md here, §12): sbn4::Ball's mul and div into a target with room and into new values, k = 1, 2, 4,
// 16 limbs (p = 64 k bits), exact inputs and inputs with a radius of the midpoint's last 8 bits, 64 rotating operand
// sets (midpoints in [1/2, 1), either sign), no scope (k <= 16: every fp call inline, no frame):
//   proc     the procedural form into a target with room: cxx::mul(r, a, b, p)
//   fresh    the procedural form into a new value each time: Ball t; cxx::mul(t, a, b, p) (one block of the need, freed)
//   newval   the operator into a new value: Ball t = a * b (R3: make(); before: the operator's value)
//   oper     the operator into a target with room: r = a * b (R3: the proxy, eval(); before: a value moved into r)
// As ball_ab.cpp: per case iterations for about 1 ms, then REPS measurements round-robin; the median ns per call,
// "case<TAB>ns" lines. Built against each side's own headers.
//   r3b_ab REPS                  every case (ab_run.py time)
//   r3b_ab 0 CASE ITERS          one case, ITERS calls, nothing printed but its ns (perf stat)
#include "cxx/ball.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <vector>

using sbn4::Ball;
using sbn4::Integer;
using sbn4::cxx::limb;
namespace cx = sbn4::cxx;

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
    const double t = now() - t0;
    sink = s;
    return t;
}
// a ball of k limbs in [1/2, 1) (signed: either sign), precision p, exact or with a radius of its last 8 bits
Ball operand(size_t k, int64_t p, bool radius, bool signed_) {
    std::vector<limb> d(k);
    for (auto &w : d) w = rnd();
    d[k - 1] |= limb(1) << 63;
    Ball x(Integer::from_limbs(d.data(), k, signed_ && (rnd() & 1)), p);
    cx::mul_2exp(x, x, -64 * int64_t(k));
    if (radius) x.add_error_2exp(-64 * int64_t(k) + 8);
    return x;
}
}  // namespace

int main(int argc, char **argv) {
    const int REPS = argc > 1 ? std::atoi(argv[1]) : 7;
    std::vector<tcase> cs;
    for (size_t k : {1, 2, 4, 16})
        for (int rad = 0; rad < 2; ++rad) {
            const int64_t p = 64 * int64_t(k);
            auto A = std::make_shared<std::vector<Ball>>(), B = std::make_shared<std::vector<Ball>>();
            for (int i = 0; i < SETS; ++i) A->push_back(operand(k, p, rad, true)), B->push_back(operand(k, p, rad, true));
            auto R = std::make_shared<Ball>(operand(4 * k + 8, 64, false, false));
            const std::string tail = " k" + std::to_string(k) + (rad ? " radius" : " exact");
            for (int op = 0; op < 2; ++op) {   // mul, div
                const std::string nm = op ? "div" : "mul";
                cs.push_back({nm + tail + " proc", [=](int i) {
                                  op ? cx::div(*R, (*A)[i], (*B)[i], p) : cx::mul(*R, (*A)[i], (*B)[i], p);
                                  return uint64_t(R->view().m.ns);
                              }, 1, {}});
                cs.push_back({nm + tail + " fresh", [=](int i) {
                                  Ball t;
                                  op ? cx::div(t, (*A)[i], (*B)[i], p) : cx::mul(t, (*A)[i], (*B)[i], p);
                                  return uint64_t(t.view().m.ns);
                              }, 1, {}});
                cs.push_back({nm + tail + " newval", [=](int i) {
                                  if (op) {
                                      Ball t = (*A)[i] / (*B)[i];
                                      return uint64_t(t.view().m.ns);
                                  }
                                  Ball t = (*A)[i] * (*B)[i];
                                  return uint64_t(t.view().m.ns);
                              }, 1, {}});
                cs.push_back({nm + tail + " oper", [=](int i) {
                                  if (op) *R = (*A)[i] / (*B)[i];
                                  else *R = (*A)[i] * (*B)[i];
                                  return uint64_t(R->view().m.ns);
                              }, 1, {}});
            }
        }
    if (REPS == 0 && argc > 3) {   // one case for perf stat
        const std::string want = argv[2];
        const int64_t iters = std::atoll(argv[3]);
        for (tcase &c : cs)
            if (c.id == want) {
                time_it(c, 1 << 16);
                std::printf("%s\t%.3f\n", c.id.c_str(), 1e9 * time_it(c, iters) / double(iters));
                return 0;
            }
        std::fprintf(stderr, "no case %s\n", want.c_str());
        return 2;
    }
    for (tcase &c : cs) {   // warm, then the iterations for about 1 ms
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
