// Whether the square root's quote ever leads the large exp's sub-needs (README.md 6: the mutation "sqrt not quoted").
#include "plan/fp.hpp"
#include "plan/slot.hpp"
#include <cstdio>
using namespace sbn4;
int main() {
    long worst = -1; int64_t wk = 0; long cnt = 0;
    for (int64_t kk = 513; kk <= 4101; ++kk) {
        const int64_t Wd = kk + 2, cap = Wd + 3;
        plan::mul_rule rule{&plan::default_tuning(), 1u, false};
        uint64_t other = plan::slot_bytes(plan::slot_of(size_t(cap), size_t(cap), rule)), sq = 0;
        for (int64_t w : {Wd, Wd + 1}) {
            plan::fp_plan a{}, d{};
            if (!plan::fp_sqrt_query(w, w, {0, 1}, a).ok() || !plan::fp_div_query(w + 1, cap, {0, 1}, d).ok()) { printf("fail %ld\n", (long)kk); return 1; }
            sq = std::max(sq, a.frame_bytes); other = std::max(other, d.frame_bytes);
        }
        if (sq > other) ++cnt;
        if (long(sq) - long(other) > worst) worst = long(sq) - long(other), wk = kk;
    }
    printf("k with sqrt > others: %ld; max(sqrt - others) %ld at k %ld\n", cnt, worst, (long)wk);
}
