// G4 estimate: a block's merges by the tuning's measured product costs (the engine's product_ns), D-normalized against
// H-lcm (C, E normalized by M = mu D, mu per level from g4), W1
#include "plan/tuning.hpp"
#include "plan/mul.hpp"
#include "plan/tune.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace sbn4;
static double line_at(const plan::key_table<uint32_t, plan::cost_line> &t, uint64_t T) {
    const plan::cost_line &l = plan::query(t, T);
    return double(l.base) + double(l.per_limb) * double(T);
}
static double pns(uint64_t an, uint64_t bn) {   // the engine's product_ns, one rank
    const plan::tuning &tu = plan::default_tuning();
    if (!an || !bn) return 0;
    if (an < bn) std::swap(an, bn);
    if (an > 3 * bn) return double((an + 3 * bn - 1) / (3 * bn)) * pns(3 * bn, bn);
    const uint64_t T = an + bn;
    const auto *tab = &tu.bcost.total;
    if (!tab->count) return 0.4 * double(T) * std::log2(double(T));
    constexpr uint64_t lo = 3 * plan::tune_bcost_bn_lo;
    if (T < lo) return std::max(line_at(*tab, lo), 1.0) * double(T) * double(T) / double(lo * lo);
    const uint64_t hi = tab->count >= 2 ? tab->key[tab->count - 2] : lo;
    if (T > hi && hi > lo) return line_at(*tab, hi) * double(T) / double(hi) * std::log2(double(T)) / std::log2(double(hi));
    return std::max(line_at(*tab, T), 1.0);
}
int main(int argc, char **argv) {
    // args: terms of the block, D bits per term, T bits per term, then mu per depth (from the root)
    const double len0 = atof(argv[1]), dpt = atof(argv[2]), tpt = atof(argv[3]);
    std::vector<double> mu;
    for (int i = 4; i < argc; ++i) mu.push_back(atof(argv[i]));
    double t0 = 0, t1 = 0;
    for (unsigned d = 0; d + 1 < mu.size() + 1; ++d) {
        const double len = len0 / std::exp2(d + 1);   // the children's terms
        if (len < 16) break;
        const double m = mu[std::min<size_t>(d + 1, mu.size() - 1)];   // the children's mu
        const uint64_t Dn = uint64_t(dpt * len / 64) + 1, Tn = uint64_t(tpt * len / 64) + 1, Cn = Dn, En = Tn + Cn;
        const uint64_t Mn = uint64_t(m * dpt * len / 64) + 1, Cp = Mn, Ep = Tn + Mn, An = Mn;
        const double nodes = std::exp2(d);
        const double o = pns(Dn, Dn) * 0.67 + pns(2 * Dn, Dn) + pns(Dn, Dn) + pns(Tn, 2 * Dn) + pns(Cn, Dn) + pns(Dn, Cn) +
                         pns(En, 3 * Dn) + pns(Cn + Dn, Tn) + pns(Dn, En);
        const uint64_t g = std::min<uint64_t>(32, uint64_t(1.44 * 2 * len / 64) + 1);
        const double h = pns(Dn, Dn) * 0.67 + pns(2 * Dn, An) + pns(Dn, Dn) + pns(Tn, 2 * Dn) + pns(Mn, An) + pns(Cp, An) +
                         pns(Cp, An) + pns(Ep, 2 * Dn + An) + pns(Cp + An, Tn) + pns(An, Ep) + 2 * pns(Mn, g);
        t0 += nodes * o, t1 += nodes * h;
        std::printf("  depth %2u children %9.0f terms mu %.3f: merge %10.0f -> %10.0f ns (%.3f), level %.4f -> %.4f s\n", d,
                    len, m, o, h, h / o, nodes * o * 1e-9, nodes * h * 1e-9);
    }
    std::printf("block merges %.4f -> %.4f s (%.3f)\n", t0 * 1e-9, t1 * 1e-9, t1 / t0);
}
