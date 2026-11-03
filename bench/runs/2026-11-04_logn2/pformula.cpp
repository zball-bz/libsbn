// SPDX-License-Identifier: LGPL-3.0-or-later
// log(n)'s formulas (series/logn.hpp, v2) for the n given: primary and secondary, their pairs [u, v, a, kind],
// denominator, cost (units at 10^7 digits) and the query's time. One JSON line per n.
//   pformula <n,n,...>   or   pformula random <count> <seed> <bits>   (n uniform below 2^bits, bits to 64)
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
        std::printf("%s[%llu,%llu,%lld,%u]", i ? "," : "", (unsigned long long)f.term[i].u, (unsigned long long)f.term[i].v,
                    (long long)f.term[i].a, f.term[i].kind);
    std::printf("]}");
}
int main(int argc, char **argv) {
    std::vector<uint64_t> ns;
    if (argc > 4 && !strcmp(argv[1], "random")) {
        uint64_t s = strtoull(argv[3], nullptr, 10);
        const unsigned bits = unsigned(atoi(argv[4]));
        for (int i = 0; i < atoi(argv[2]); ++i) {
            s += 0x9e3779b97f4a7c15ull;
            uint64_t z = s;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull, z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            z ^= z >> 31;
            if (bits < 64) z &= (uint64_t(1) << bits) - 1;
            ns.push_back(z < 2 ? 2 : z);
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
        std::printf("{\"n\":%llu,\"ok\":%d,\"us\":%.1f,", (unsigned long long)n, ok ? 1 : 0, us);
        print("primary", a);
        std::printf(",");
        print("secondary", b);
        std::printf("}\n");
    }
}
