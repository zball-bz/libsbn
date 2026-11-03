// SPDX-License-Identifier: LGPL-3.0-or-later
// log(n)'s formulas (series/logn.hpp) for the n given: primary and secondary, their x, numerators, denominator, cost
// (units) and the query's time. One JSON line per n.  pformula <n,n,...>   (or "random <count> <seed>": n below 2^31)
#include "series/logn.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace sbn4::series;
static void print(const char *name, const log_formula &f) {
    std::printf("\"%s\":{\"count\":%u,\"d\":%lld,\"cost\":%.4f,\"terms\":[", name, f.count, (long long)f.d, f.cost);
    for (unsigned i = 0; i < f.count; ++i)
        std::printf("%s[%llu,%lld]", i ? "," : "", (unsigned long long)f.term[i].x, (long long)f.term[i].a);
    std::printf("]}");
}
int main(int argc, char **argv) {
    std::vector<uint64_t> ns;
    if (argc > 3 && !strcmp(argv[1], "random")) {
        uint64_t s = strtoull(argv[3], nullptr, 10);
        for (int i = 0; i < atoi(argv[2]); ++i) {
            s += 0x9e3779b97f4a7c15ull;
            uint64_t z = s;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull, z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            ns.push_back(2 + (z ^ (z >> 31)) % (log_n_max - 1));
        }
    } else {
        for (const char *p = argv[1]; *p;) {
            ns.push_back(strtoull(p, (char **)&p, 10));
            if (*p == ',') ++p;
        }
    }
    for (uint64_t n : ns) {
        log_formula a, b;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = log_formula_query(n, a, b).ok();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        std::printf("{\"n\":%llu,\"ok\":%d,\"us\":%.1f,", (unsigned long long)n, ok, us);
        print("primary", a);
        std::printf(",");
        print("secondary", b);
        std::printf("}\n");
    }
}
