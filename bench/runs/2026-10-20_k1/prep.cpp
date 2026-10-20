// SPDX-License-Identifier: LGPL-3.0-or-later
// K1 probe: per-call PQ16 table work (supported + table_bytes + prepare + scratch_bytes) against
// the product itself, per admitted shape, steady state, in-process. Includes the production unit.
#include "core/pq16.cpp"
#include <algorithm>
#include <cstdio>
#include <ctime>
#include <vector>
#include <cstring>
using namespace sbn4;
using namespace sbn4::core;
using namespace sbn4::core::pq16;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return 1e9 * t.tv_sec + t.tv_nsec; }
static std::vector<uint8_t> tmem(64 << 20), smem(256 << 20);
static std::vector<uint64_t> A(1 << 18), Bv(1 << 18), R(1 << 19);
template <class F> static double med(F &&f, int inner) {
    std::vector<double> x;
    for (int rep = 0; rep < 15; ++rep) { const double t0 = now(); for (int i = 0; i < inner; ++i) f(); x.push_back((now() - t0) / inner); }
    std::sort(x.begin(), x.end()); return x[x.size() / 2];
}
volatile size_t sink;
int main(int argc, char **argv) {
    uint64_t x = 0x9e3779b97f4a7c15ull; for (auto *v : {&A, &Bv}) for (auto &w : *v) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; w = x; }
    const unsigned maxn = argc > 1 ? unsigned(atoi(argv[1])) : 1u << 30;
    const char *only = argc > 2 ? argv[2] : nullptr;
    const size_t soff = getenv("SOFF") ? size_t(atol(getenv("SOFF"))) : 0;   // scratch offset in bytes
    uint8_t *S = smem.data() + soff;
    std::printf("%-22s %8s %8s %8s %8s %8s %8s %9s %6s\n", "shape", "an", "supp", "bytes", "prep", "leaf", "ovh", "mul", "ovh%");
    for (unsigned i = 0; i < gen::pq16_envelope_count; ++i) {
        const auto &e = gen::pq16_envelope_worst[i];
        if (e.nfull > maxn) continue;
        char nm[64]; std::snprintf(nm, sizeof nm, "%s-%u%s-M%u-%u", e.recipe ? "ct" : "pfa", e.bits, e.balanced ? "b" : "u", e.radix, e.nfull);
        if (only && !std::strstr(nm, only)) continue;
        const Shape s{e.nfull, e.branch, e.radix, false, Recipe(e.recipe), e.bits, e.balanced};
        const size_t an = e.an, bn = e.bn;
        frame f(tmem.data(), tmem.size()); const Tables *t = prepare(f, s); const size_t sb = pq16_scratch_bytes(s, an, bn);
        const int inner = std::max(1, int(200000 / s.nfull));
        { const double t0 = now(); while (now() - t0 < 2e6) mul_pq16(R.data(), A.data(), an, Bv.data(), bn, *t, S, sb); }   // 2 ms of the product itself first
        const double mul = med([&] { mul_pq16(R.data(), A.data(), an, Bv.data(), bn, *t, S, sb); }, inner);
        const double supp = med([&] { sink = pq16_supported(s, an, bn); }, 2000);
        const double bytes = med([&] { sink = pq16_table_bytes(s); }, 2000);
        const double prep = med([&] { frame g(tmem.data() + (32 << 20), 32 << 20); sink = uintptr_t(prepare(g, s)); }, 500);
        const double leaf = med([&] { frame g(tmem.data() + (32 << 20), 32 << 20); sink = uintptr_t(new (g.take(sizeof(Tables), 128)) Tables{}); }, 2000);
        const double ovh = med([&] { sink = pq16_supported(s, an, bn); const size_t tb = pq16_table_bytes(s); frame g(tmem.data() + (32 << 20), tb + 128);
            sink = uintptr_t(prepare(g, s)) + pq16_scratch_bytes(s, an, bn); }, 500);
        char name[64]; std::snprintf(name, sizeof name, "%s-%u%s-M%u-%u", e.recipe ? "ct" : "pfa", e.bits, e.balanced ? "b" : "u", e.radix, e.nfull);
        std::printf("%-22s %8zu %8.1f %8.1f %8.1f %8.1f %8.1f %9.1f %5.1f%%\n", name, an, supp, bytes, prep, leaf, ovh, mul, 100 * ovh / (ovh + mul));
    }
}
