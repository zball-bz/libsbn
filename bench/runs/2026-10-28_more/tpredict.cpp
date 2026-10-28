// The team's plans of two tuning blobs (owner 2026-10-28, the cost planner on a team): per listed an x bn, each blob's
// plan on a team of the listed CPUs (mul_query with that many threads: tier, algorithm, ring, chunk, width) and the
// one-call path's time on the team (mul_fresh, median of R).
// usage: tpredict R A.bin B.bin CPUS an:bn ...   (CPUS: 12,13,14,15,8,9,10,11; the caller on the first)
#include "plan/mul.hpp"
#include "plan/tuning.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <vector>
using namespace sbn4;
using namespace sbn4::plan;
using core::limb;
static double now() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    if (argc < 6) return 2;
    const unsigned R = unsigned(std::atoi(argv[1]));
    std::vector<int> cpus;
    for (const char *c = argv[4]; *c;) {
        char *e;
        cpus.push_back(int(std::strtol(c, &e, 10)));
        c = *e == ',' ? e + 1 : e;
    }
    cpu_set_t self;
    CPU_ZERO(&self);
    CPU_SET(cpus[0], &self);
    sched_setaffinity(0, sizeof self, &self);
    region reg;
    region_options o;
    o.bytes = uint64_t(8) << 30;
    o.team.cpus = cpus.data();
    o.team.width = unsigned(cpus.size());
    if (!reg.create(o).ok()) return 1;
    const exec e = reg.exec();
    std::vector<uint64_t> tbuf(1 << 19), sbuf(1 << 19);
    frame tf(tbuf.data(), tbuf.size() * 8), sf(sbuf.data(), sbuf.size() * 8);
    const tuning *T[2] = {};
    for (int k = 0; k < 2; ++k)
        if (!tuning_load(tf, sf, argv[2 + k], T[k]).ok()) return 1;
    // the operands in the region (as the bench driver's values; PLACE=heap: std::vector storage)
    const bool heap = std::getenv("PLACE") && !std::strcmp(std::getenv("PLACE"), "heap");
    std::vector<limb> HA(heap ? 1 << 22 : 0), HB(heap ? 1 << 21 : 0), HR(heap ? (1 << 22) + (1 << 21) : 0);
    struct span { limb *p; size_t n; limb *data() { return p; } limb *begin() { return p; } limb *end() { return p + n; } };
    span A{heap ? HA.data() : e.stack.take<limb>(1 << 22), size_t(1) << 22}, B{heap ? HB.data() : e.stack.take<limb>(1 << 21), size_t(1) << 21},
        Rr{heap ? HR.data() : e.stack.take<limb>((1 << 22) + (1 << 21)), (size_t(1) << 22) + (size_t(1) << 21)};
    uint64_t x = 1;
    for (auto &v : A) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;
    for (auto &v : B) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;
    for (int i = 5; i < argc; ++i) {
        size_t an, bn;
        std::sscanf(argv[i], "%zu:%zu", &an, &bn);
        for (int k = 0; k < 2; ++k) {
            mul_plan p;
            (void)mul_query(an, bn, false, {0, unsigned(cpus.size())}, p, *T[k]);
            const mul_info d = mul_describe(p);
            double v[31];
            (void)mul_fresh(e, Rr.data(), A.data(), an, B.data(), bn, false, *T[k]);
            for (unsigned r = 0; r < R; ++r) {
                const double t0 = now();
                (void)mul_fresh(e, Rr.data(), A.data(), an, B.data(), bn, false, *T[k]);
                v[r] = now() - t0;
            }
            std::sort(v, v + R);
            // the team planner's prediction (tuning::bcost_w) and its route by the total's line
            const unsigned th = unsigned(cpus.size()), w = team_width_for(an + bn, th), uw = th > 8 && w > 1 ? std::min(th, 16u) : w;
            unbal_entry u{};
            const mul_tier tier = route_mul(an, bn, false, *T[k], nullptr, w, &u, uw);
            double P = 0, W = 0;
            const int ci = unbal_width_index(uw);
            if (ci >= 0 && T[k]->bcost_w[ci].shape) {
                const auto &tc = T[k]->bcost_w[ci];
                const cost_line &l = query(tc.total, uint64_t(an + bn));
                W = l.base + l.per_limb * double(an + bn);
                if (tier == mul_tier::blocked && !u.m) {
                    const auto &c = tc.shape[u.ratio16 & 255];
                    const size_t q = u.ratio16 >> 8;
                    P = c.round_rest_ns + double((q + uw - 1) / uw) * c.round_ns;
                }
            }
            std::printf("%zu x %zu blob %d: %s ring %llu chunk %llu width %u kernel %u team %u  %.0f ns  (P %.0f, W %.0f)\n", an, bn,
                        k, mul_algorithm_name(d.algorithm), (unsigned long long)d.ring, (unsigned long long)d.chunk,
                        unsigned(d.width), unsigned(p.kernel), unsigned(u.team), v[R / 2], P, W);
        }
    }
}
