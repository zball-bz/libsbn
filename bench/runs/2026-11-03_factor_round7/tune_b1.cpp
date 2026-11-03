// SPDX-License-Identifier: LGPL-3.0-or-later
// Round 7: B1 per bit length of the part ECM splits (factor_plans::b1). For each bit length b, the balanced
// semiprimes of the half-bit points s = b - 1 and b - 1/2 (n of b bits; common.hpp), B1[b] alone times each factor of
// the list, the candidates timed in rotation (each a pass over the same set, at least 20 ms in all), mean ns per n.
// One JSON line per bit length.
//   tune_b1 <bits,bits,...> [count divisor] [factor%,factor%,...]
#include "common.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace round7;

int main(int argc, char **argv) {
    if (argc < 2) return std::fprintf(stderr, "tune_b1 <bits,...> [divisor] [factor%%,...]\n"), 2;
    const unsigned divisor = argc > 2 ? unsigned(atoi(argv[2])) : 1;
    std::vector<unsigned> bits;
    std::vector<double> fs;
    for (const char *p = argv[1]; *p;) {
        bits.push_back(unsigned(atoi(p)));
        p = strchr(p, ',');
        p = p ? p + 1 : "";
    }
    for (const char *p = argc > 3 ? argv[3] : "50,71,100,141,200"; *p;) {
        fs.push_back(atof(p) / 100);
        p = strchr(p, ',');
        p = p ? p + 1 : "";
    }
    const factor_plans &D = factor_defaults();
    for (const unsigned b : bits) {
        std::vector<u128> v = inputs(b - 1.0, true, divisor), w = inputs(b - 0.5, true, divisor);
        v.insert(v.end(), w.begin(), w.end());
        std::vector<factor_plans> P(fs.size(), D);
        for (size_t i = 0; i < fs.size(); ++i) P[i].b1[b] = uint16_t(D.b1[b] * fs[i] + 0.5);
        std::vector<double> t(fs.size(), 0.0);
        for (const auto &p : P) pass(v, p);   // warm
        double total = 0;
        int rounds = 0;
        do {
            for (size_t k = 0; k < fs.size(); ++k) {
                const size_t i = (k + size_t(rounds)) % fs.size();   // rotated order
                const double dt = pass(v, P[i]);
                t[i] += dt, total += dt;
            }
            ++rounds;
        } while (total < 0.02 * double(fs.size()) && rounds < 32);
        std::printf("{\"bits\":%u,\"n\":%zu,\"b1_default\":%u,\"rounds\":%d,\"candidates\":[", b, v.size(), D.b1[b],
                    rounds);
        for (size_t i = 0; i < fs.size(); ++i)
            std::printf("%s{\"b1\":%u,\"ns\":%.1f}", i ? "," : "", P[i].b1[b], t[i] * 1e9 / (rounds * double(v.size())));
        std::printf("],\"bad\":%u}\n", bad);
        std::fflush(stdout);
    }
    return bad != 0;
}
