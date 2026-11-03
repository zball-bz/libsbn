// SPDX-License-Identifier: LGPL-3.0-or-later
// Round 7 A/B of factor_word's switches (nt/factor_tune.hpp) on the half-bit inputs of ../2026-11-03_factor_halfbit
// (random n in [2^s, 2^(s + 1/2)), balanced semiprimes with p, q in [2^(s/2), 2^(s/2 + 1/4)), the same seeds): plans A
// and B in one process, ABBA passes over the same set (each pass of a set at least 20 ms), B / A of the summed times
// per point; every answer's product checked. One JSON line per point.
//   ab <experiment> <s,s,...> [count divisor]
// experiments: stage2 (A branch, B pairs), td_sqrt (A off, B on), first (A first_likely off, B on), rho<bits> (A
// default, B rho to <bits>), rho_lanes<bits> (B rho on lanes to <bits>), b1x<factor> (B every class's B1 times factor
// / 100), b1old (A the B1 classes of rounds 5-6), vectors2 (B two vectors), pp (A old perfect powers), mont (A Montgomery
// constants per algorithm), nosmallramp (B no small first round to 52 bits), smallramp<bits> (B the small ramp from
// <bits>)
#include "common.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace round7;

int main(int argc, char **argv) {
    if (argc < 3) return std::fprintf(stderr, "ab <experiment> <s,s,...> [count divisor]\n"), 2;
    const std::string ex = argv[1];
    const unsigned divisor = argc > 3 ? unsigned(atoi(argv[3])) : 1;
    factor_plans A = factor_defaults(), B = factor_defaults();
    if (ex == "stage2") A.stage2 = ecm_stage2::branch, B.stage2 = ecm_stage2::pairs;
    else if (ex == "td_sqrt") A.td_sqrt = false, B.td_sqrt = true;
    else if (ex == "pp") A.pp_filter = false, B.pp_filter = true;
    else if (ex == "mont") A.mont_once = false, B.mont_once = true;
    else if (ex == "nosmallramp") B.ramp_small_max = 0;
    else if (ex.rfind("smallramp", 0) == 0) B.ramp_start_small = uint8_t(atoi(ex.c_str() + 9));
    else if (ex == "first") A.first_likely = false, B.first_likely = true;
    else if (ex == "vectors2") B.vectors = 2;
    else if (ex.rfind("rho_lanes", 0) == 0) B.rho_lanes_bits = uint8_t(atoi(ex.c_str() + 9));
    else if (ex.rfind("rho", 0) == 0) B.rho_bits = uint8_t(atoi(ex.c_str() + 3));
    else if (ex.rfind("b1x", 0) == 0) {
        const double f = atof(ex.c_str() + 3) / 100;
        for (unsigned b = 0; b <= ecm_bits_max; ++b) B.b1[b] = uint16_t(B.b1[b] * f + 0.5);
    } else if (ex == "b1old") {   // A: the classes of rounds 5-6 (B1 by 4-8-bit classes), B: the defaults
        constexpr uint8_t bits[] = {32, 36, 44, 52, 56, 64, 72, 76, 80, 88, 96, 100, 104};
        constexpr uint16_t b1[] = {25, 35, 33, 60, 90, 128, 250, 347, 495, 820, 1000, 2000, 2200};
        for (unsigned b = 0; b <= ecm_bits_max; ++b) {
            unsigned c = 0;
            while (c + 1 < sizeof bits && b > bits[c]) ++c;
            A.b1[b] = b1[c];
        }
    } else return std::fprintf(stderr, "unknown experiment %s\n", ex.c_str()), 2;
    std::vector<double> points;
    for (const char *p = argv[2]; *p;) {
        points.push_back(atof(p));
        p = strchr(p, ',');
        p = p ? p + 1 : "";
    }
    for (const double s : points)
        for (int semi = 0; semi < 2; ++semi) {
            const auto v = inputs(s, semi, divisor);
            pass(v, A), pass(v, B);   // warm
            double ta = 0, tb = 0;
            int rounds = 0;
            do {
                ta += pass(v, A), tb += pass(v, B), tb += pass(v, B), ta += pass(v, A);
                ++rounds;
            } while (ta < 0.04 && rounds < 64);
            std::printf("{\"experiment\":\"%s\",\"s\":%g,\"input\":\"%s\",\"n\":%zu,\"a_ns\":%.2f,\"b_ns\":%.2f,"
                        "\"b_over_a\":%.4f,\"bad\":%u}\n",
                        ex.c_str(), s, semi ? "semiprime" : "random", v.size(), ta * 1e9 / (2.0 * rounds * v.size()),
                        tb * 1e9 / (2.0 * rounds * v.size()), tb / ta, bad);
            std::fflush(stdout);
        }
    return bad != 0;
}
