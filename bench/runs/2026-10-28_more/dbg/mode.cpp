#include "plan/mul.hpp"
#include "plan/tuning.hpp"
#include <cstdio>
#include <vector>
using namespace sbn4; using namespace sbn4::plan;
int main(int argc, char **argv) {
    std::vector<uint64_t> tbuf(1 << 19), sbuf(1 << 19);
    frame tf(tbuf.data(), tbuf.size() * 8), sf(sbuf.data(), sbuf.size() * 8);
    const tuning *t = nullptr;
    if (!tuning_load(tf, sf, argv[1], t).ok()) return 1;
    const unsigned th = unsigned(std::atoi(argv[2]));
    size_t an, bn; double r;
    while (std::scanf("%zu %zu %lf", &an, &bn, &r) == 3) {
        const unsigned w = team_width_for(an + bn, th), uw = th > 8 && w > 1 ? std::min(th, 16u) : w;
        unbal_entry u{};
        const mul_tier tier = route_mul(an, bn, false, *t, nullptr, w, &u, uw);
        std::printf("%zu x %zu ratio %.3f: tier %u %s q %u\n", an, bn, r, unsigned(tier), tier == mul_tier::blocked ? (u.team ? "product" : "chunks") : "-", u.ratio16 >> 8);
    }
}
