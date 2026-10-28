#include "plan/mul.hpp"
#include "plan/tuning.hpp"
#include <cmath>
#include <cstdio>
#include <vector>
using namespace sbn4; using namespace sbn4::plan;
int main(int argc, char **argv) {
    std::vector<uint64_t> tbuf(1 << 19), sbuf(1 << 19);
    frame tf(tbuf.data(), tbuf.size() * 8), sf(sbuf.data(), sbuf.size() * 8);
    const tuning *t = nullptr;
    if (!tuning_load(tf, sf, argv[1], t).ok()) return 1;
    const blocked_costs &bc = t->bcost;
    for (int i = 2; i < argc; ++i) {
        size_t an, bn; std::sscanf(argv[i], "%zu:%zu", &an, &bn);
        const cost_line &l = query(bc.total, uint64_t(an + bn));
        const uint32_t ri = query(bc.ntt_row, bn);
        std::printf("%zu x %zu: W %.0f (line %g + %g T), row %u ratio16 %u\n", an, bn, l.base + l.per_limb * double(an + bn), l.base, l.per_limb, ri, ri < bc.nntt ? bc.ntt[ri].ratio16 : 0);
        if (ri >= bc.nntt) continue;
        for (size_t q = 2; q <= 8; ++q) {
            const size_t c = (an + q - 1) / q;
            const double x = double(c) / bn, lx = 2 * std::log2(x);
            const unsigned j = unsigned(lx);
            if (j + 1 >= blocked_ntt_ratios) continue;
            const auto &r = bc.ntt[ri];
            const double f = lx - j, a = r.apply[j] + f * (r.apply[j + 1] - r.apply[j]), g = r.forward[j] + f * (r.forward[j + 1] - r.forward[j]);
            std::printf("   q %zu c %zu x %.2f: a %.2f f %.2f (next %.2f) cost %.0f\n", q, c, x, a, g, r.apply[j + 1], g * double(c + bn) + q * a * double(c));
        }
    }
}
