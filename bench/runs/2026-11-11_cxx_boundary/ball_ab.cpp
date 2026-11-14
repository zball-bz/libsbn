// R3 B / C timer (README.md here): sbn4::Ball's layers at k = 1, 2, 4, 16 limbs (p = 64 k bits), exact inputs and inputs
// with a radius of the midpoint's last 8 bits, 64 rotating operand sets (midpoints in [1/2, 1), mul and div of either
// sign), no scope (k <= 16: every fp call inline, no frame):
//   layer      the ball layer's one call into a buffer (ball::mul(e, out, z, a, b, p), ball::fn_call(f, ...)), a region's exec
//   needcall   the layer's protocol: X_need, then the call (the C++ layer's work before R3, its allocation left out)
//   proc       the procedural form into a target with room: cxx::mul(r, a, b, p), cxx::apply(r, f, a, p)
//   fresh      the procedural form into a new value each time (one block of the need, freed)
//   oper       the operator into a target with room: r = a * b, r = sqrt(a), r = exp(a) (R3: the proxy for * and /; the
//              functions return values)
//   compound   x = a (a copy into x's room), then x *= b (the target an operand: a new block)
// mul, div: all six; sqrt: layer, needcall, proc, fresh, oper; atan, exp, sin, log: layer, needcall, proc, fresh, oper.
// Per case: iterations for about 1 ms, then REPS measurements round-robin; the median ns per call. "case<TAB>ns" lines.
// Built against each side's own headers (the old operators return values, the new ones proxies).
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
namespace bl = sbn4::ball;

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
    static sbn4::region reg;
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 28;
    if (!reg.create(o).ok()) return 2;
    static const sbn4::exec e = reg.exec();
    std::vector<tcase> cs;
    for (size_t k : {1, 2, 4, 16})
        for (int rad = 0; rad < 2; ++rad) {
            const int64_t p = 64 * int64_t(k);
            auto A = std::make_shared<std::vector<Ball>>(), B = std::make_shared<std::vector<Ball>>();
            for (int i = 0; i < SETS; ++i) A->push_back(operand(k, p, rad, true)), B->push_back(operand(k, p, rad, true));
            auto P = std::make_shared<std::vector<Ball>>();   // (positive: sqrt, log)
            for (int i = 0; i < SETS; ++i) P->push_back(operand(k, p, rad, false));
            auto Z = std::make_shared<std::vector<limb>>(4 * k + 64);
            auto R = std::make_shared<Ball>(operand(4 * k + 8, 64, false, false)), X = std::make_shared<Ball>(operand(4 * k + 8, 64, false, false));
            const std::string tail = " k" + std::to_string(k) + (rad ? " radius" : " exact");
            auto bx = [](const Ball &x) { return x.view(); };
            for (int op = 0; op < 2; ++op) {   // mul, div
                const std::string nm = op ? "div" : "mul";
                cs.push_back({nm + tail + " layer", [=](int i) {
                                  bl::bxr out{};
                                  const bl::bx a = bx((*A)[i]), b = bx((*B)[i]);
                                  (void)(op ? bl::div(e, out, Z->data(), a, b, p) : bl::mul(e, out, Z->data(), a, b, p));
                                  return uint64_t(out.m.ns) + (*Z)[0];
                              }, 1, {}});
                cs.push_back({nm + tail + " needcall", [=](int i) {
                                  bl::bxr out{};
                                  const bl::bx a = bx((*A)[i]), b = bx((*B)[i]);
                                  const int64_t n = op ? bl::div_need(a, b, p) : bl::mul_need(a, b, p);
                                  (void)(op ? bl::div(e, out, Z->data(), a, b, p) : bl::mul(e, out, Z->data(), a, b, p));
                                  return uint64_t(out.m.ns) + (*Z)[0] + uint64_t(n);
                              }, 1, {}});
                cs.push_back({nm + tail + " proc", [=](int i) {
                                  op ? cx::div(*R, (*A)[i], (*B)[i], p) : cx::mul(*R, (*A)[i], (*B)[i], p);
                                  return uint64_t(R->view().m.ns);
                              }, 1, {}});
                cs.push_back({nm + tail + " fresh", [=](int i) {
                                  Ball t;
                                  op ? cx::div(t, (*A)[i], (*B)[i], p) : cx::mul(t, (*A)[i], (*B)[i], p);
                                  return uint64_t(t.view().m.ns);
                              }, 1, {}});
                cs.push_back({nm + tail + " oper", [=](int i) {
                                  if (op) *R = (*A)[i] / (*B)[i];
                                  else *R = (*A)[i] * (*B)[i];
                                  return uint64_t(R->view().m.ns);
                              }, 1, {}});
                cs.push_back({nm + tail + " compound", [=](int i) {
                                  *X = (*A)[i];
                                  if (op) *X /= (*B)[i];
                                  else *X *= (*B)[i];
                                  return uint64_t(X->view().m.ns);
                              }, 1, {}});
            }
            cs.push_back({"sqrt" + tail + " layer", [=](int i) {
                              bl::bxr out{};
                              (void)bl::sqrt(e, out, Z->data(), bx((*P)[i]), p);
                              return uint64_t(out.m.ns) + (*Z)[0];
                          }, 1, {}});
            cs.push_back({"sqrt" + tail + " needcall", [=](int i) {
                              bl::bxr out{};
                              const bl::bx a = bx((*P)[i]);
                              const int64_t n = bl::sqrt_need(a, p);
                              (void)bl::sqrt(e, out, Z->data(), a, p);
                              return uint64_t(out.m.ns) + (*Z)[0] + uint64_t(n);
                          }, 1, {}});
            cs.push_back({"sqrt" + tail + " proc", [=](int i) { cx::sqrt(*R, (*P)[i], p); return uint64_t(R->view().m.ns); }, 1, {}});
            cs.push_back({"sqrt" + tail + " fresh", [=](int i) {
                              Ball t;
                              cx::sqrt(t, (*P)[i], p);
                              return uint64_t(t.view().m.ns);
                          }, 1, {}});
            cs.push_back({"sqrt" + tail + " oper", [=](int i) { *R = cx::sqrt((*P)[i]); return uint64_t(R->view().m.ns); }, 1, {}});
            for (bl::fn f : {bl::fn::atan, bl::fn::exp, bl::fn::sin, bl::fn::log}) {
                const std::string nm = bl::fn_name(f);
                auto in = f == bl::fn::log ? P : A;
                cs.push_back({nm + tail + " layer", [=](int i) {
                                  bl::bxr out{};
                                  (void)bl::fn_call(f, e, out, Z->data(), bx((*in)[i]), p);
                                  return uint64_t(out.m.ns) + (*Z)[0];
                              }, 1, {}});
                cs.push_back({nm + tail + " needcall", [=](int i) {
                                  bl::bxr out{};
                                  const bl::bx a = bx((*in)[i]);
                                  const int64_t n = bl::fn_need(f, a, p);
                                  (void)bl::fn_call(f, e, out, Z->data(), a, p);
                                  return uint64_t(out.m.ns) + (*Z)[0] + uint64_t(n);
                              }, 1, {}});
                cs.push_back({nm + tail + " proc", [=](int i) { cx::apply(*R, f, (*in)[i], p); return uint64_t(R->view().m.ns); }, 1, {}});
                cs.push_back({nm + tail + " fresh", [=](int i) {
                                  Ball t;
                                  cx::apply(t, f, (*in)[i], p);
                                  return uint64_t(t.view().m.ns);
                              }, 1, {}});
                cs.push_back({nm + tail + " oper", [=](int i) {
                                  const Ball &x = (*in)[i];
                                  if (f == bl::fn::atan) *R = cx::atan(x);
                                  else if (f == bl::fn::exp) *R = cx::exp(x);
                                  else if (f == bl::fn::sin) *R = cx::sin(x);
                                  else *R = cx::log(x);
                                  return uint64_t(R->view().m.ns);
                              }, 1, {}});
            }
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
