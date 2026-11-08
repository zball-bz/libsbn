// The large exp's run shapes against its quote (README.md 6): expm1 at k 513..3073, W k - 1 .. 4 k / 3 + 4 (the square
// root at W + 2, the quotient at W + 3 over cap) and exp at W below k - 1 against the routes' room in a frame of the quote.
#include "plan/fp.hpp"
#include "plan/slot.hpp"
#include <algorithm>
#include <cstdio>
using namespace sbn4;
int main() {
    const plan::mul_rule rule{&plan::default_tuning(), 1, false};
    long cnt = 0, cnts = 0; int printed = 0;
    for (int64_t k = 513; k <= 3073; ++k) {
        const int64_t kp = 4 * k / 3 + 3, Wp = kp + 2, cap = Wp + 3;
        uint64_t room = plan::slot_bytes(plan::slot_of(size_t(cap), size_t(cap), rule));
        plan::fp_plan a{}, d{};
        for (int64_t kk : {Wp, Wp + 1}) {
            plan::fp_sqrt_query(kk, kk, {0, 1}, a); plan::fp_div_query(kk + 1, cap, {0, 1}, d);
            room = std::max({room, a.frame_bytes, d.frame_bytes});
        }
        for (int64_t W = k - 1; W <= kp + 1; ++W) {
            plan::fp_sqrt_query(W + 2, W + 2, {0, 1}, a); plan::fp_div_query(W + 3, cap, {0, 1}, d);
            if (d.frame_bytes > room) { ++cnt; if (printed++ < 6) printf("k %ld W %ld (kp %ld): div %llu > room %llu\n", (long)k, (long)W, (long)kp, (unsigned long long)d.frame_bytes, (unsigned long long)room); }
            if (a.frame_bytes > room) ++cnts;
        }
    }
    printf("expm1 (k, W) with div over: %ld, sqrt over: %ld\n", cnt, cnts);
    // exp: W in {k - 1 .. k + 1} only
    long ce = 0;
    for (int64_t k = 513; k <= 4101; ++k) {
        const int64_t Wp = k + 2, cap = Wp + 3;
        uint64_t room = plan::slot_bytes(plan::slot_of(size_t(cap), size_t(cap), rule));
        plan::fp_plan a{}, d{};
        for (int64_t kk : {Wp, Wp + 1}) {
            plan::fp_sqrt_query(kk, kk, {0, 1}, a); plan::fp_div_query(kk + 1, cap, {0, 1}, d);
            room = std::max({room, a.frame_bytes, d.frame_bytes});
        }
        for (int64_t W = 1; W <= k - 1; ++W) {
            plan::fp_sqrt_query(W + 2, W + 2, {0, 1}, a); plan::fp_div_query(W + 3, cap, {0, 1}, d);
            if (d.frame_bytes > room || a.frame_bytes > room) { ++ce; break; }
        }
    }
    printf("exp: k with some smaller W over (huge x only): %ld\n", ce);
}
