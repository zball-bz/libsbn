// R1b A/B timer (README.md here): expm1 and sinh through the api (fp::expm1, fp::sinh on a region's exec) and expm1
// through a prepared plan (query once, execute timed in a frame of the quote), hot. k = 64, 200 (controls), 384, 448, 512;
// x of k + 1 limbs, top limb in [2^62, 2^63), positive, at:
//   half     x in [1/2, 1) (top bit set);
//   in512    x below 1 where exp on expm1's grid takes 512 limbs (the S kernel's widest non-tiny argument; for sinh: its
//            expm1 piece's), where k allows it;
//   tiny     the first exponent on the tiny path (the piece's for sinh);
//   out513   exp at 513 limbs (outside the S kernel's tier: the gap), only with argument "gap" (the new library: the old one
//            dies there), timed after every other case in a pass of its own;
//   widest   the deepest non-tiny exponent (the gap's widest exp), the same.
// Per case: iterations for about 1 ms, then REPS measurements round-robin over the cases; the median ns per call.
// Output: "fn kK arg<TAB>ns" lines.
#include "api/fp.hpp"
#include "core/fp/kernel.hpp"
#include "plan/fexp.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <vector>

using namespace sbn4;
using fp::fx;
using fp::fxr;
using fp::limb;
namespace pl = sbn4::plan;

namespace {
enum route { API_EXPM1, API_SINH, PLAN_EXPM1 };
struct tcase {
    std::string id;
    route r;
    std::vector<limb> d;
    fx x;
    int64_t leps, iters = 1;
    pl::fp_exp_plan p{};
    bool gap = false;
    std::vector<double> ns;
};
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
volatile limb sink;
std::vector<limb> Z(4096);
const exec *E = nullptr;
uint8_t *mem = nullptr;
constexpr size_t mem_n = size_t(1) << 28;
double time_it(tcase &c, int64_t iters) {
    limb s = 0;
    fxr r{};
    const double t0 = now();
    for (int64_t i = 0; i < iters; ++i) {
        switch (c.r) {
        case API_EXPM1: (void)fp::expm1(*E, r, Z.data(), c.x, c.leps); break;
        case API_SINH: (void)fp::sinh(*E, r, Z.data(), c.x, c.leps); break;
        default: {
            frame f(mem + mem_n - c.p.frame_bytes, c.p.frame_bytes);
            r = pl::fp_exp_execute(c.p, exec{f}, Z.data(), c.x);
        }
        }
        s += Z[0] + uint64_t(r.e);
    }
    const double t = now() - t0;
    sink = s;
    return t;
}
// sinh's expm1 piece (plan/fhyp.cpp sinh_run: expm1(s) on grid L2 - 2) for s = x > 0, x.e <= 0
fx piece_leps(const fx &x, int64_t k, int64_t &pl_out) {
    const int64_t L2 = fp::sinh_top(x) - k, kk = fp::expm1_top(x) - (L2 - 2);
    pl_out = 64 * (fp::expm1_top(x) - kk) + 2;
    return x;
}
}  // namespace

int main(int argc, char **argv) {
    const int REPS = argc > 1 ? std::atoi(argv[1]) : 7;
    const bool with_gap = argc > 2 && !std::strcmp(argv[2], "gap");
    region reg;
    region_options o;
    o.bytes = uint64_t(1) << 30;
    if (!reg.create(o).ok()) return 2;
    const exec e = reg.exec();
    E = &e;
    mem = static_cast<uint8_t *>(mmap(nullptr, mem_n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    if (mem == MAP_FAILED) return 2;
    uint64_t S = 0x9e3779b97f4a7c15ull;
    auto rnd = [&] { S ^= S << 13; S ^= S >> 7; S ^= S << 17; return S; };
    std::vector<tcase> cs;
    for (route r : {API_EXPM1, PLAN_EXPM1, API_SINH})
        for (int64_t k : {64, 200, 384, 448, 512}) {
            std::vector<limb> d(size_t(k + 1));
            for (auto &w : d) w = rnd();
            const limb top = (d.back() >> 2) | limb(1) << 62;
            const bool sh = r == API_SINH;
            // the expm1 call's (or piece's) leps, exp limbs and tiny test at x.e = -E
            auto probe = [&](int64_t Ex, int64_t &l, int64_t &ke, bool &tiny) {
                d.back() = top;
                const fx x{d.data(), -Ex, uint64_t(k + 1)};
                l = 64 * ((sh ? fp::sinh_top(x) : fp::expm1_top(x)) - k) + 2;
                int64_t lp = l;
                if (sh) piece_leps(x, k, lp);
                ke = fp::exp_need(x, lp);
                tiny = fp::expm1_tiny(x, lp);
                return x;
            };
            int64_t widest = 0, in512 = -1, out513 = -1, first_tiny = 0;
            for (int64_t Ex = 1;; ++Ex) {
                int64_t l, ke;
                bool tiny;
                probe(Ex, l, ke, tiny);
                if (tiny) { first_tiny = Ex; break; }
                widest = Ex;
                if (ke == 512) in512 = Ex;
                if (ke == 513) out513 = Ex;
            }
            struct arg { const char *name; int64_t Ex; bool half; };
            std::vector<arg> args = {{"half", 0, true}, {"tiny", first_tiny, false}};
            if (in512 > 0) args.push_back({"in512", in512, false});
            if (out513 > 0) args.push_back({"out513", out513, false});
            if (widest > 0 && widest != out513 && widest != in512) args.push_back({"widest", widest, false});
            for (const arg &a : args) {
                tcase c;
                c.id = std::string(r == API_EXPM1 ? "expm1" : r == API_SINH ? "sinh" : "expm1_plan") + " k" + std::to_string(k) + " " + a.name;
                c.r = r;
                c.d = d;
                c.d.back() = a.half ? top | limb(1) << 63 : top;
                c.x = fx{c.d.data(), -a.Ex, uint64_t(k + 1)};
                c.leps = 64 * ((sh ? fp::sinh_top(c.x) : fp::expm1_top(c.x)) - k) + 2;
                int64_t lp = c.leps;
                if (sh) piece_leps(c.x, k, lp);
                // the gap: the expm1 call (or piece) of k <= 512 outside the S kernel's tier
                c.gap = fp::expm1_need(c.x, lp) <= 512 && !core::fp::expm1_s_tier(c.x, lp);
                if (c.gap && !with_gap) continue;
                if (r == PLAN_EXPM1 && (!pl::fp_exp_query(fp::expm1_need(c.x, c.leps), true, {0, 1}, c.p).ok() || c.p.frame_bytes > mem_n))
                    return 3;
                cs.push_back(std::move(c));
            }
        }
    // the gap's cases last (both arms then warm and time the common cases in the same order)
    std::stable_partition(cs.begin(), cs.end(), [](const tcase &c) { return !c.gap; });
    for (tcase &c : cs) {   // warm, then the iterations for about 1 ms
        int64_t n = 4;
        while (time_it(c, n) < 2e-4) n *= 2;
        c.iters = std::max<int64_t>(1, int64_t(double(n) * 1e-3 / time_it(c, n)));
    }
    for (int pass = 0; pass < 2; ++pass)   // the cases both libraries run, then the gap's (the new library's only)
        for (int rep = 0; rep < REPS; ++rep)
            for (tcase &c : cs)
                if (c.gap == bool(pass)) c.ns.push_back(1e9 * time_it(c, c.iters) / double(c.iters));
    for (tcase &c : cs) {
        std::sort(c.ns.begin(), c.ns.end());
        std::printf("%s\t%.3f\n", c.id.c_str(), c.ns[c.ns.size() / 2]);
    }
}
