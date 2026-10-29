// Blocked PQ16 against the route by the total, dense: per shape (an, bn) the tuner's protocol (mul_fresh, calibrated
// sample, an untimed call before each, median of R rounds) for configs interleaved within each round:
//   W  the default tables without the unbalanced routes (every shape by its total)
//   D  the default tables (what the library routes today)
//   Bm forced blocked PQ16, chunks of at most m bn (one-row table at ratio 2), m in 1 2 4 8
// usage: pqblk bn_lo bn_hi j_lo j_hi [rounds] -- bn on the 1/16 octave grid in [bn_lo, bn_hi], an = bn 2^(j/16)
//        pqblk -p an:bn ...           -- listed shapes
// prints one TSV line per shape: an bn W D B1 B2 B4 B8 (ns, -1 where the kernel refuses) then the facts:
// whole tier and ring, each Bm's chunk, chunk count and ring.
#include "core/pq16.hpp"
#include "plan/mul.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <vector>
#include <thread>

using namespace sbn4;
using namespace sbn4::plan;
using core::limb;

static double now() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// bh's gate: above 70 C between shapes, wait for 58 C
static double tctl() {
    FILE *f = std::fopen("/sys/class/hwmon/hwmon3/temp1_input", "r");
    long v = 0;
    if (f) { if (std::fscanf(f, "%ld", &v) != 1) v = 0; std::fclose(f); }
    return v / 1000.0;
}
static void cool() {
    if (tctl() <= 70) return;
    while (tctl() > 58) std::this_thread::sleep_for(std::chrono::milliseconds(200));
}

static uint16_t prefix[1] = {0};
static uint32_t keyv[3] = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
static unbal_entry ent[4][1];

int main(int argc, char **argv) {
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(3, &cs);
    sched_setaffinity(0, sizeof cs, &cs);
    region reg;
    region_options o;
    o.bytes = uint64_t(2) << 30;
    if (!reg.create(o).ok()) return 1;
    const exec e = reg.exec();
    std::vector<std::pair<size_t, size_t>> shapes;
    unsigned rounds = 5;
    if (argc >= 2 && !std::strcmp(argv[1], "-p")) {
        for (int i = 2; i < argc; ++i) {
            size_t an = 0, bn = 0;
            std::sscanf(argv[i], "%zu:%zu", &an, &bn);
            shapes.push_back({an, bn});
        }
    } else if (argc >= 5) {
        const double blo = std::atof(argv[1]), bhi = std::atof(argv[2]);
        const int jlo = std::atoi(argv[3]), jhi = std::atoi(argv[4]);
        if (argc >= 6) rounds = unsigned(std::atoi(argv[5]));
        size_t prevb = 0;
        for (int i = 0; i < 400; ++i) {
            const size_t bn = size_t(std::llround(8.0 * std::exp2(i / 16.0)));
            if (bn < blo || bn == prevb) continue;
            if (bn > bhi) break;
            prevb = bn;
            size_t preva = 0;
            for (int j = jlo; j <= jhi; ++j) {
                const size_t an = size_t(std::llround(bn * std::exp2(j / 16.0)));
                if (an != preva) shapes.push_back({an, bn});
                preva = an;
            }
        }
    } else {
        std::fprintf(stderr, "usage\n");
        return 2;
    }
    size_t amax = 0, bmax = 0;
    for (auto &s : shapes) amax = std::max(amax, s.first), bmax = std::max(bmax, s.second);
    std::vector<limb> A(amax), B(bmax), R(amax + bmax);
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (auto &v : A) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;
    for (auto &v : B) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;

    const tuning &D = default_tuning();
    tuning W = D;
    W.unbal = {};
    for (auto &w : W.unbal_w) w = {};
    tuning Bm[4];
    const unsigned ms[4] = {1, 2, 4, 8};
    for (int k = 0; k < 4; ++k) {
        Bm[k] = W;
        ent[k][0] = {32, uint8_t(unbal_kernel::pq16), uint8_t(ms[k]), 0, 0};
        Bm[k].unbal = {uint16_t(key_class(8)), 1, 1, 4, 8, prefix, keyv, ent[k]};
    }
    const tuning *cfg[6] = {&W, &D, &Bm[0], &Bm[1], &Bm[2], &Bm[3]};
    std::printf("an\tbn\tW\tD\tB1\tB2\tB4\tB8\twtier\twring\tdtier\tc1\tq1\tL1\tc2\tq2\tL2\tc4\tq4\tL4\tc8\tq8\tL8\tncW\tnc1\tnc2\tnc4\tnc8\tnf1\tnf2\tnf4\tnf8\tnfW\n");
    for (auto [an, bn] : shapes) {
        cool();
        bool on[6];
        mul_plan p[6];
        for (int c = 0; c < 6; ++c) {
            on[c] = mul_query(an, bn, false, {}, p[c], *cfg[c]).ok();
            if (c >= 2 && on[c] && mul_tier(p[c].tier) != mul_tier::blocked) on[c] = false;
        }
        size_t k[6] = {};
        double v[6][16];
        for (int c = 0; c < 6; ++c) {
            if (!on[c]) continue;
            auto call = [&] { (void)mul_fresh(e, R.data(), A.data(), an, B.data(), bn, false, *cfg[c]); };
            call();
            const double t0 = now();
            call();
            k[c] = std::max<size_t>(1, size_t(1e5 / std::max(now() - t0, 1.0)));
        }
        for (unsigned r = 0; r < rounds; ++r)
            for (int c = 0; c < 6; ++c) {
                if (!on[c]) continue;
                auto call = [&] { (void)mul_fresh(e, R.data(), A.data(), an, B.data(), bn, false, *cfg[c]); };
                call();
                const double t0 = now();
                for (size_t i = 0; i < k[c]; ++i) call();
                v[c][r] = (now() - t0) / double(k[c]);
            }
        std::printf("%zu\t%zu", an, bn);
        for (int c = 0; c < 6; ++c) {
            if (!on[c]) {
                std::printf("\t-1");
                continue;
            }
            std::sort(v[c], v[c] + rounds);
            std::printf("\t%.0f", v[c][rounds / 2]);
        }
        auto ring = [&](const mul_plan &q) -> size_t {
            const mul_tier t = mul_tier(q.tier);
            if (t == mul_tier::pq16 || t == mul_tier::pq16_fold || t == mul_tier::blocked) return core::pq16_ring_limbs(plan_shape(q));
            return 0;
        };
        std::printf("\t%u\t%zu\t%u", unsigned(p[0].tier), ring(p[0]), on[1] ? unsigned(p[1].tier) : 99u);
        for (int c = 2; c < 6; ++c) {
            if (!on[c]) std::printf("\t0\t0\t0");
            else std::printf("\t%zu\t%zu\t%zu", size_t(p[c].chunk), (an + p[c].chunk - 1) / p[c].chunk, ring(p[c]));
        }
        auto nc = [&](const mul_plan &q, size_t x, size_t y) -> double {
            const mul_tier t = mul_tier(q.tier);
            if (t != mul_tier::pq16 && t != mul_tier::blocked) return 0;
            return core::pq16::native_cost_of(plan_shape(q), x, y);
        };
        std::printf("\t%.0f", nc(p[0], an, bn));
        for (int c = 2; c < 6; ++c) std::printf("\t%.0f", on[c] ? nc(p[c], size_t(p[c].chunk), bn) : 0.0);
        for (int c = 2; c < 6; ++c) std::printf("\t%u", on[c] ? unsigned(p[c].nfull) : 0u);
        std::printf("\t%u", unsigned(p[0].nfull));
        std::printf("\n");
        std::fflush(stdout);
    }
    return 0;
}
