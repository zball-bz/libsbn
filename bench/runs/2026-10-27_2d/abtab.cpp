// Two tuning blobs on the same unbalanced shapes, off the tuner's grid: random an x bn (bn log-uniform in [bn_lo,
// bn_hi], the ratio log-uniform in [2, ratio_hi], an <= 2^20); shapes both route alike are not timed. Per shape the
// tuner's protocol (mul_fresh, a sample calibrated to 100 us, an untimed call before each), the two interleaved within
// each round (order alternating), the median of R rounds.
// usage: abtab A.bin B.bin N seed [bn_lo bn_hi ratio_hi rounds]
//        abtab A.bin B.bin -p rounds an:bn ...   (listed shapes)
// prints: an bn tA tB tierA tierB chunkA chunkB (t -1: the same plan, not timed)
#include "plan/mul.hpp"
#include "plan/tuning.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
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
    if (argc < 5) {
        std::fprintf(stderr, "usage: abtab A.bin B.bin N seed [bn_lo bn_hi ratio_hi rounds]\n");
        return 2;
    }
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(3, &cs);
    sched_setaffinity(0, sizeof cs, &cs);
    const bool listed = !std::strcmp(argv[3], "-p");
    std::vector<std::pair<size_t, size_t>> shapes;
    if (listed)
        for (int i = 5; i < argc; ++i) {
            size_t an = 0, bn = 0;
            if (std::sscanf(argv[i], "%zu:%zu", &an, &bn) == 2) shapes.push_back({an, bn});
        }
    const unsigned n = listed ? unsigned(shapes.size()) : unsigned(std::atoi(argv[3]));
    uint64_t x = (listed ? 7 : std::strtoull(argv[4], nullptr, 10)) * 0x9e3779b97f4a7c15ull + 1;
    const double blo = !listed && argc > 5 ? std::atof(argv[5]) : 76, bhi = !listed && argc > 6 ? std::atof(argv[6]) : 65536,
                 rhi = !listed && argc > 7 ? std::atof(argv[7]) : 128;
    const unsigned rounds = std::min(31u, listed ? unsigned(std::atoi(argv[4])) : argc > 8 ? unsigned(std::atoi(argv[8])) : 7);
    region reg;
    region_options o;
    o.bytes = uint64_t(3) << 30;
    if (!reg.create(o).ok()) return 1;
    const exec e = reg.exec();
    std::vector<uint64_t> tbuf(1 << 17), sbuf(1 << 17);
    frame tf(tbuf.data(), tbuf.size() * 8), sf(sbuf.data(), sbuf.size() * 8);
    const tuning *T[2] = {};
    for (int k = 0; k < 2; ++k)
        if (!tuning_load(tf, sf, argv[1 + k], T[k]).ok()) {
            std::fprintf(stderr, "cannot load %s\n", argv[1 + k]);
            return 1;
        }
    auto rnd = [&] {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        return double(x >> 11) / double(uint64_t(1) << 53);
    };
    const size_t amax = size_t(1) << 20;
    std::vector<limb> A(amax), B(size_t(bhi) + 1), R(amax + size_t(bhi) + 1);
    for (auto &v : A) v = limb(rnd() * 1.8e19);
    for (auto &v : B) v = limb(rnd() * 1.8e19);
    std::printf("an\tbn\ttA\ttB\ttierA\ttierB\tchunkA\tchunkB\n");
    for (unsigned i = 0; i < n; ++i) {
        size_t an, bn;
        if (listed) {
            an = shapes[i].first, bn = shapes[i].second;
        } else {
            bn = size_t(std::llround(std::exp(std::log(blo) + rnd() * std::log(bhi / blo))));
            const double rmax = std::min(rhi, double(amax) / double(bn));
            if (rmax < 2) continue;
            an = size_t(std::llround(double(bn) * std::exp(std::log(2.0) + rnd() * std::log(rmax / 2))));
        }
        mul_plan p[2];
        for (int k = 0; k < 2; ++k) (void)mul_query(an, bn, false, {}, p[k], *T[k]);
        if (!std::memcmp(&p[0], &p[1], sizeof p[0])) {
            std::printf("%zu\t%zu\t-1\t-1\t%u\t%u\t%llu\t%llu\n", an, bn, unsigned(p[0].tier), unsigned(p[1].tier),
                        (unsigned long long)p[0].chunk, (unsigned long long)p[1].chunk);
            continue;
        }
        size_t k[2];
        double v[2][32];
        for (int c = 0; c < 2; ++c) {
            auto call = [&] { (void)mul_fresh(e, R.data(), A.data(), an, B.data(), bn, false, *T[c]); };
            call();
            const double t0 = now();
            call();
            k[c] = std::max<size_t>(1, size_t(1e5 / std::max(now() - t0, 1.0)));
        }
        for (unsigned r = 0; r < rounds; ++r)
            for (int cc = 0; cc < 2; ++cc) {
                const int c = (r & 1) ? 1 - cc : cc;
                auto call = [&] { (void)mul_fresh(e, R.data(), A.data(), an, B.data(), bn, false, *T[c]); };
                call();
                const double t0 = now();
                for (size_t j = 0; j < k[c]; ++j) call();
                v[c][r] = (now() - t0) / double(k[c]);
            }
        for (int c = 0; c < 2; ++c) std::sort(v[c], v[c] + rounds);
        std::printf("%zu\t%zu\t%.0f\t%.0f\t%u\t%u\t%llu\t%llu\n", an, bn, v[0][rounds / 2], v[1][rounds / 2], unsigned(p[0].tier),
                    unsigned(p[1].tier), (unsigned long long)p[0].chunk, (unsigned long long)p[1].chunk);
        std::fflush(stdout);
    }
    return 0;
}
