// The fp routes' frame needs by shape (README.md 6): sqrt (k, k) for k 1..4108 against the largest earlier need; div
// (k, cap) for cap 518..4106: the most of the shorter quotients against the quoted ones (cap - 1, cap).
#include "plan/fp.hpp"
#include <chrono>
#include <cstdio>
#include <vector>
using namespace sbn4;
int main() {
    auto t0 = std::chrono::steady_clock::now();
    // sqrt (k', k'): need nondecreasing?
    uint64_t best = 0; int nonmono = 0; int64_t first = 0;
    std::vector<uint64_t> sq(4110);
    for (int64_t k = 1; k <= 4108; ++k) {
        plan::fp_plan a{};
        if (!plan::fp_sqrt_query(k, k, {0, 1}, a).ok()) { printf("sqrt fail %ld\n", (long)k); return 1; }
        sq[k] = a.frame_bytes;
        if (a.frame_bytes < best) { if (!nonmono++) first = k; }
        best = std::max(best, a.frame_bytes);
    }
    printf("sqrt: %d k' below an earlier need (first %ld)\n", nonmono, (long)first);
    // div (k', cap) for k' <= cap + 1: max over k' < kq of need vs need(kq) at kq in {cap - 1, cap} (the quoted ones: Wd + 2 = cap - 1, Wd + 3 = cap)
    long bad = 0, q = 0; int64_t bcap = 0, bk = 0; double worst = 1;
    for (int64_t cap = 518; cap <= 4106; cap += 1) {
        uint64_t mx = 0, qv = 0;
        for (int64_t k = 4; k <= cap; ++k) {
            plan::fp_plan d{};
            if (!plan::fp_div_query(k, cap, {0, 1}, d).ok()) { printf("div fail %ld %ld\n", (long)k, (long)cap); return 1; }
            ++q;
            if (k >= cap - 1) qv = std::max(qv, d.frame_bytes); else mx = std::max(mx, d.frame_bytes);
        }
        if (mx > qv) { ++bad; if (double(mx) / qv > worst) worst = double(mx) / qv, bcap = cap; }
        if (cap == 600) { auto t1 = std::chrono::steady_clock::now(); printf("(%.0f ns per div query)\n", std::chrono::duration<double, std::nano>(t1 - t0).count() / q); }
    }
    printf("div: %ld caps where a smaller quotient needs more than the quoted ones (worst %.3fx at cap %ld)\n", bad, worst, (long)bcap);
    printf("%.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}
