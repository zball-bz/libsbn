// R2 A/B timer (bench/runs/2026-11-11_backstops/README.md): the one calls whose frames take most often relative to their
// work, on a region's exec (no team): sbn4::mul at 300, 600, 2000 limbs, fp div and sqrt at k = 300 and 1000, pi to 10^4
// decimal digits (constant_digits_query + constant_digits: the fresh call), format and parse at 1000 limbs. Used twice:
// old (5b52cf93) against new (R2: F's retire checks on these paths), and new against new with an always-on bound check in
// frame::take (E). Per case: iterations for about 1 ms, then REPS measurements round-robin over the cases; the median ns
// per call. Output: "case<TAB>ns" lines.
#include "api/fp.hpp"
#include "api/mul.hpp"
#include "api/radix.hpp"
#include "region/region.hpp"
#include "series/constant.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <vector>

using sbn4::core::limb;
namespace fp = sbn4::fp;
namespace se = sbn4::series;

namespace {
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
volatile limb sink;
struct tcase {
    std::string id;
    std::function<limb()> f;
    int64_t iters = 1;
    std::vector<double> ns;
};
double time_it(tcase &c, int64_t iters) {
    limb s = 0;
    const double t0 = now();
    for (int64_t i = 0; i < iters; ++i) s += c.f();
    const double t = now() - t0;
    sink = s;
    return t;
}
}  // namespace

int main(int argc, char **argv) {
    const int REPS = argc > 1 ? std::atoi(argv[1]) : 7;
    sbn4::region reg;
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 30;
    if (!reg.create(o).ok()) return 2;
    static sbn4::exec e = reg.exec();
    uint64_t S = 0x9e3779b97f4a7c15ull;
    auto rnd = [&] { S ^= S << 13; S ^= S >> 7; S ^= S << 17; return S; };
    static std::vector<limb> A(8192), B(8192), Z(32768);
    for (auto &w : A) w = rnd() | (limb(1) << 63);
    for (auto &w : B) w = rnd() | (limb(1) << 63);
    static std::vector<uint8_t> text(1 << 20), digits(19 * 1000, '7');
    std::vector<tcase> cs;
    for (size_t n : {300, 600, 2000})
        cs.push_back({"mul k" + std::to_string(n), [n] {
                           (void)sbn4::mul(e, Z.data(), A.data(), n, B.data(), n);
                           return Z[n];
                       }, 1, {}});
    for (int64_t k : {300, 1000}) {
        cs.push_back({"fpdiv k" + std::to_string(k), [k] {
                          fp::fxr r{};
                          (void)fp::div(e, r, Z.data(), {A.data(), 0, uint64_t(k)}, {B.data(), 0, uint64_t(k)}, -64 * k);
                          return Z[0] + uint64_t(r.e);
                      }, 1, {}});
        cs.push_back({"fpsqrt k" + std::to_string(k), [k] {
                          fp::fxr r{};
                          (void)fp::sqrt(e, r, Z.data(), {A.data(), 0, uint64_t(k)}, -64 * k);
                          return Z[0] + uint64_t(r.e);
                      }, 1, {}});
    }
    cs.push_back({"pi k10000", [] {   // (k: decimal digits here)
                      auto p = std::make_unique<se::digits_plan>();
                      if (!se::constant_digits_query(se::constant_id::pi, 10000, {}, {}, *p).ok()) std::abort();
                      const auto r = se::constant_digits(*p, e, text.data());
                      return limb(text[100]) + r.integer_first + r.fraction_digits;
                  }, 1, {}});
    cs.push_back({"format k1000", [] {
                      sbn4::format_result fr{};
                      (void)sbn4::format(e, text.data(), fr, A.data(), {10, 1000, 0, 0, sbn4::radix_mode::exact});
                      return limb(text[7]) + fr.integer_first;
                  }, 1, {}});
    cs.push_back({"parse k1000", [] {
                      uint64_t bad = 0;
                      (void)sbn4::parse(e, Z.data(), bad, digits.data(), {10, 19 * 1000, 0, 0});
                      return Z[3] + bad;
                  }, 1, {}});
    for (tcase &c : cs) {   // warm, then the iterations for about 1 ms
        int64_t n = 4;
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
