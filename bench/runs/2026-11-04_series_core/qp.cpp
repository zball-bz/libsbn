// the series query's pieces for a constant's first component at digits (ns, least of many)
#include "series/constant.hpp"
#include "series/engine.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
using namespace sbn4::series;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
template <class F> static double best(F &&f) {
    double b = 1e30;
    for (int r = 0; r < 7; ++r) { const double a = now(); for (int i = 0; i < 2000; ++i) f(); b = std::min(b, (now() - a) / 2000); }
    return b * 1e9;
}
static volatile uint64_t sink;
int main(int argc, char **argv) {
    const unsigned id = unsigned(atoi(argv[1]));
    const uint64_t digits = strtoull(argv[2], nullptr, 10);
    const int64_t leps = -int64_t(std::ceil(double(digits) * 3.3219280948873623) + 64);
    constant_plan p;
    if (!constant_query(constant_id(id), leps, series_limits{}, series_switches{}, p).ok()) return 1;
    const series_plan &sp = p.comp[0];
    const series_facts F = sp.F;
    const double bits = sp.bits + 1;
    const uint64_t a = F.term.begin, b = sp.end;
    uint64_t cut[2] = {a, b};
    std::printf("id %u digits %llu terms %llu blocks %u leaf %u n %u\n", id, (unsigned long long)digits, (unsigned long long)(b - a), sp.blocks, sp.sw.tree.leaf, p.n);
    std::printf("  constant_query      %8.0f ns\n", best([&] { constant_plan q; constant_query(constant_id(id), leps, series_limits{}, series_switches{}, q); sink += q.limbs; }));
    std::printf("  constant_plan{}     %8.0f ns\n", best([&] { constant_plan q{}; sink += *(volatile uint64_t *)&q.limbs; }));
    std::printf("  series_analyze      %8.0f ns\n", best([&] { series_facts G; series_analyze(F.term, G); sink += G.factored; }));
    std::printf("  series_query        %8.0f ns\n", best([&] { series_plan q; series_query(F, sp.bits, series_limits{}, series_switches{}, q); sink += q.end; }));
    std::printf("  series_terms        %8.0f ns\n", best([&] { sink += series_terms(F, bits); }));
    std::printf("  series_auto_leaf    %8.0f ns\n", best([&] { sink += series_auto_leaf(F, b, 2); }));
    std::printf("  kept_words(a)       %8.0f ns\n", best([&] { sink += series_kept_words(F, bits, a, 1); }));
    std::printf("  exact_room t+d      %8.0f ns\n", best([&] { sink += series_exact_room(F, part::t, a, b) + series_exact_room(F, part::d, a, b); }));
    std::printf("  series_bits t,d,u   %8.0f ns\n", best([&] { sink += series_bits(F, part::t, a, b) + series_bits(F, part::d, a, b) + series_bits(F, part::u, a, b); }));
    std::printf("  series_twos t,d,u   %8.0f ns\n", best([&] { sink += series_twos(F, part::t, a, b) + series_twos(F, part::d, a, b) + series_twos(F, part::u, a, b); }));
    std::printf("  tail_bits(b)        %8.0f ns\n", best([&] { sink += uint64_t(series_tail_bits(F, b)); }));
    std::printf("  limited_bytes       %8.0f ns\n", best([&] { uint64_t st; double ns; sink += series_limited_bytes(F, cut, 1, bits, sp.sw.tree, 1, &st, &ns); }));
    {
        bounds_memo warm;
        uint64_t st; double ns;
        series_limited_bytes(F, cut, 1, bits, sp.sw.tree, 1, &st, &ns, &warm);
        std::printf("  limited_bytes warm  %8.0f ns\n", best([&] { uint64_t st2; double ns2; sink += series_limited_bytes(F, cut, 1, bits, sp.sw.tree, 1, &st2, &ns2, &warm); }));
        std::printf("  bounds_memo{}       %8.0f ns\n", best([&] { bounds_memo m; sink += *(volatile uint32_t *)&m.e[3].key; }));
    }
    std::printf("  limited_room        %8.0f ns\n", best([&] { sink += series_limited_room(F, cut, 1, bits); }));
    std::printf("  exact_bytes         %8.0f ns\n", best([&] { sink += series_exact_bytes(F, a, b, need_t | need_d, sp.sw.tree, 1); }));
}
