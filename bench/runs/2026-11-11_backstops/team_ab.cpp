// R2 team A/B timer (bench/runs/2026-11-11_backstops/README.md): a region with a team of W ranks (team_options' defaults,
// the region's own team slab: the guards and their VMAs as a user gets them), the caller pinned to cpus[0] (team.hpp; the
// workers pin themselves), sbn4::mul at 100000 and 1000000 limbs and fp::exp at k = 100000 (x in [1/2, 1)) on the whole
// team. Usage: team_ab REPS CPU0,CPU1,... (W = the CPUs given). Per case: warm once, then REPS measurements round-robin over
// the cases; the median ns per call. Output: "case<TAB>ns" lines.
#include "api/fp.hpp"
#include "api/mul.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <sched.h>
#include <string>
#include <vector>

using sbn4::core::limb;
namespace fp = sbn4::fp;

namespace {
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
volatile limb sink;
}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const int REPS = std::atoi(argv[1]);
    std::vector<int> cpus;
    for (const char *p = argv[2]; *p;) {
        cpus.push_back(int(std::strtol(p, const_cast<char **>(&p), 10)));
        if (*p == ',') ++p;
    }
    cpu_set_t self;
    CPU_ZERO(&self);
    CPU_SET(cpus[0], &self);
    if (sched_setaffinity(0, sizeof self, &self)) return 3;
    sbn4::region reg;
    sbn4::region_options o;
    o.bytes = uint64_t(8) << 30;
    o.team.cpus = cpus.data();
    o.team.width = unsigned(cpus.size());
    if (!reg.create(o).ok()) return 4;
    const sbn4::exec &e = reg.exec();
    uint64_t S = 0x9e3779b97f4a7c15ull;
    auto rnd = [&] { S ^= S << 13; S ^= S >> 7; S ^= S << 17; return S; };
    std::vector<limb> A(1000000), B(1000000), Z(2000000 + 64);
    for (auto &w : A) w = rnd() | (limb(1) << 63);
    for (auto &w : B) w = rnd() | (limb(1) << 63);
    struct tcase {
        std::string id;
        std::function<limb()> f;
        std::vector<double> ns;
    };
    const std::string W = "w" + std::to_string(cpus.size());
    std::vector<tcase> cs;
    for (size_t n : {100000, 1000000})
        cs.push_back({"mul" + W + " k" + std::to_string(n), [&, n] {
                          (void)sbn4::mul(e, Z.data(), A.data(), n, B.data(), n);
                          return Z[n];
                      }, {}});
    cs.push_back({"exp" + W + " k100000", [&] {
                      fp::fxr r{};
                      (void)fp::exp(e, r, Z.data(), {A.data(), 0, 100000}, -64 * 100000);
                      return Z[0] + uint64_t(r.e);
                  }, {}});
    for (tcase &c : cs) sink = c.f();   // warm (tables, pages)
    for (int r = 0; r < REPS; ++r)
        for (tcase &c : cs) {
            const double t0 = now();
            sink = c.f();
            c.ns.push_back(1e9 * (now() - t0));
        }
    for (tcase &c : cs) {
        std::sort(c.ns.begin(), c.ns.end());
        std::printf("%s\t%.1f\n", c.id.c_str(), c.ns[c.ns.size() / 2]);
    }
}
