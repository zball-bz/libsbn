// One PQ16 shape's product in a loop (after warm-up) for perf stat: argv[1] = shape name, argv[2] = seconds.
#include "core/pq16.cpp"
#include <cstdio>
#include <cstring>
#include <ctime>
#include <vector>
using namespace sbn4;
using namespace sbn4::core;
using namespace sbn4::core::pq16;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return 1e9 * t.tv_sec + t.tv_nsec; }
int main(int argc, char **argv) {
    static std::vector<uint8_t> tmem(64 << 20), smem(256 << 20);
    uint8_t *S = reinterpret_cast<uint8_t *>((uintptr_t(smem.data()) + 4095) & ~uintptr_t(4095)) + (getenv("SOFF") ? atol(getenv("SOFF")) : 0);
    static std::vector<uint64_t> A(1 << 18), Bv(1 << 18), R(1 << 19);
    uint64_t x = 0x9e3779b97f4a7c15ull; for (auto *v : {&A, &Bv}) for (auto &w : *v) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; w = x; }
    for (unsigned i = 0; i < gen::pq16_envelope_count; ++i) {
        const auto &e = gen::pq16_envelope_worst[i];
        char nm[64]; std::snprintf(nm, sizeof nm, "%s-%u%s-M%u-%u", e.recipe ? "ct" : "pfa", e.bits, e.balanced ? "b" : "u", e.radix, e.nfull);
        if (std::strcmp(nm, argv[1])) continue;
        const Shape s{e.nfull, e.branch, e.radix, false, Recipe(e.recipe), e.bits, e.balanced};
        const bool sq = getenv("SQR") != nullptr;
        const size_t an = argc > 3 ? size_t(atol(argv[3])) : e.an, bn = argc > 3 ? an : e.bn;
        const uint64_t *bp = sq ? A.data() : Bv.data();
        frame f(tmem.data(), tmem.size()); const Tables *t = prepare(f, s); const size_t sb = pq16_scratch_bytes(s, an, bn);
        double t0 = now(); while (now() - t0 < 2e8) mul_pq16(R.data(), A.data(), an, bp, bn, *t, S, sb);
        const double secs = atof(argv[2]); long n = 0; t0 = now();
        while (now() - t0 < secs * 1e9) { for (int k = 0; k < 16; ++k) mul_pq16(R.data(), A.data(), an, bp, bn, *t, S, sb); n += 16; }
        std::fprintf(stderr, "%s %.1f ns\n", nm, (now() - t0) / n);
        return 0;
    }
    return 1;
}
