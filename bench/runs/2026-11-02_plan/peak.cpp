// where the chain's frame goes: the kept words at begin, the first and last blocks' trees, the chain
#include "series/catalog.hpp"
#include "series/plan.hpp"
#include <cmath>
#include <cstdio>
#include <vector>
using namespace sbn4::series;
int main() {
    for (series_term t : {chudnovsky(), zeta3(), acoth(26), e_minus_one()}) {
        series_facts F{}; series_analyze(t, F);
        const double bits = 1e7 * std::log2(10.0);
        for (unsigned w : {1u, 8u}) {
            series_limits lim; lim.threads = w;
            series_plan p; series_query(F, bits, lim, series_switches{}, p);
            std::vector<uint64_t> cut(p.blocks + 1); series_blocks(p, cut.data());
            const uint64_t kw = series_kept_words(F, bits + 1, cut[0], p.blocks);
            const double v = kw * 8 / 1e6;   // one value of the kept words, MB
            const uint64_t b0 = series_exact_bytes(F, cut[0], cut[1], need_t | need_d | need_u, p.sw.tree, w);
            const uint64_t bl = series_exact_bytes(F, cut[p.blocks - 1], cut[p.blocks], need_t | need_d, p.sw.tree, w);
            printf("kind %u w%u blocks %u: value %.2f MB; frame %.1f MB = %.1f values; first block's tree %.1f MB (%.1f), last's %.1f MB (%.1f); block 0 D %.2f MB\n",
                   unsigned(F.kind), w, p.blocks, v, p.frame_bytes / 1e6, p.frame_bytes / 1e6 / v, b0 / 1e6, b0 / 1e6 / v, bl / 1e6, bl / 1e6 / v,
                   series_exact_room(F, part::d, cut[0], cut[1]) * 8 / 1e6);
        }
    }
}
