// the first block's tree: its root merge's parts (rooms, sum temporaries, product needs at the bounds)
#include "series/catalog.hpp"
#include "series/plan.hpp"
#include "plan/mul.hpp"
#include <cmath>
#include <cstdio>
#include <vector>
using namespace sbn4; using namespace sbn4::series;
int main() {
    for (series_term t : {chudnovsky(), zeta3(), e_minus_one()}) {
        series_facts F{}; series_analyze(t, F);
        series_limits lim; series_plan p; series_query(F, 1e7 * std::log2(10.0), lim, series_switches{}, p);
        std::vector<uint64_t> cut(p.blocks + 1); series_blocks(p, cut.data());
        const uint64_t a = cut[0], b = cut[1], m = a + (b - a) / 2;
        const unsigned need = F.kind == recipe::common ? 7 : 3;
        series_tree tr = p.sw.tree; tr.forks = 0;
        const double MB = 8 / 1e6;
        auto R = [&](part x, uint64_t u, uint64_t v) { return double(series_exact_room(F, x, u, v)); };
        const double lt = R(part::t, a, m), ld = R(part::d, a, m), lu = F.kind == recipe::common ? R(part::u, a, m) : 0;
        const double rt = R(part::t, m, b), rd = R(part::d, m, b), ru = F.kind == recipe::common ? R(part::u, m, b) : 0;
        const plan::mul_rule rule{&plan::default_tuning(), 1, false};
        auto need_mb = [&](double x, double y) { return plan::mul_need_of(size_t(x), size_t(y), false, rule).frame / 1e6; };
        printf("kind %u block [%llu, %llu): tree %.1f MB; out T %.2f D %.2f U %.2f MB\n", unsigned(F.kind), (unsigned long long)a,
               (unsigned long long)b, series_exact_bytes(F, a, b, need, tr, 1) / 1e6, R(part::t, a, b) * MB, R(part::d, a, b) * MB,
               F.kind == recipe::common ? R(part::u, a, b) * MB : 0.0);
        printf("  children: L %.2f + %.2f + %.2f, R %.2f + %.2f + %.2f = %.2f MB\n", lt * MB, ld * MB, lu * MB, rt * MB, rd * MB, ru * MB,
               (lt + ld + lu + rt + rd + ru) * MB);
        printf("  T phase: p0 %.2f + p1 %.2f MB, needs %.2f / %.2f MB; D need %.2f MB; U need %.2f MB\n", (lt + rd) * MB,
               F.kind == recipe::common ? (lu + rt) * MB : 0.0, need_mb(lt, rd), F.kind == recipe::common ? need_mb(lu, rt) : 0.0,
               need_mb(ld, rd), F.kind == recipe::common ? need_mb(lu, ru) : 0.0);
        printf("  children's subtree (R, need %u): %.1f MB\n", need, series_exact_bytes(F, m, b, need, tr, 1) / 1e6);
    }
}
