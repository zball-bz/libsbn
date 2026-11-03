// SPDX-License-Identifier: LGPL-3.0-or-later
// factor_word's switches (nt/factor_tune.hpp) on balanced semiprimes: mean us per factorization over a fixed seeded
// set per size. rho: rho for every part below 64 bits against ECM for every part, 20..56 bits. ecm <bits>: B1 (x the
// default), B2 / B1 and vectors swept for the class of that size. Build against build/native/libsbn4.a; one pinned CPU.
#include "nt/factor_tune.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace sbn4::nt;
using u128 = unsigned __int128;
static uint64_t st = 77;
static uint64_t rnd() { st += 0x9e3779b97f4a7c15ull; uint64_t z = st; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
static u128 bits(unsigned b) { const u128 x = (u128(rnd()) << 64) | rnd(); return (x & ((u128(1) << (b - 1)) - 1)) | (u128(1) << (b - 1)); }
static u128 prime(unsigned b) { for (;;) { const u128 x = bits(b) | 1; if (is_prime_word(x)) return x; } }
static std::vector<u128> semis(unsigned b, unsigned count) {
    std::vector<u128> v(count);
    for (auto &x : v) x = prime(b / 2) * prime(b - b / 2);
    return v;
}
static double mean_us(const std::vector<u128> &v, const factor_plans &p, int passes = 2) {
    double best = 1e30;
    for (int r = 0; r < passes; ++r) {
        word_factor f[word_factor_max];
        unsigned c = 0;
        auto t = std::chrono::steady_clock::now();
        for (u128 x : v) c += factor_word_with(x, f, p);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / v.size();
        (void)c;
        if (us < best) best = us;
    }
    return best;
}
int main(int argc, char **argv) {
    const factor_plans &d = factor_defaults();
    if (argc > 1 && !strcmp(argv[1], "rho")) {
        std::printf("bits  rho_us  rho_lanes_us  ecm_us   (balanced semiprimes)\n");
        for (unsigned b = 28; b <= 48; b += 2) {
            const auto v = semis(b, b <= 40 ? 3000 : 1000);
            factor_plans pr = d, pl = d, pe = d;
            pr.rho_bits = 64, pr.rho_lanes_bits = 0;
            pl.rho_bits = 0, pl.rho_lanes_bits = 64;
            pe.rho_bits = 0, pe.rho_lanes_bits = 0;
            std::printf("%4u  %6.2f  %12.2f  %6.2f\n", b, mean_us(v, pr), mean_us(v, pl), mean_us(v, pe));
            std::fflush(stdout);
        }
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "ramp")) {   // the B1 ramp on semiprimes and random n
        std::printf("bits  start step  semiprime_us  random_us\n");
        for (unsigned b = 64; b <= 104; b += 8) {
            const auto sv = semis(b, b <= 72 ? 600 : b <= 88 ? 160 : 80);
            std::vector<u128> rv(b <= 72 ? 4000 : 1500);
            for (auto &x : rv) x = bits(b);
            for (unsigned start : {24u, 32u, 40u})
                for (unsigned step : {0u, 2u, 4u, 8u, 12u}) {
                    if (!step && start != 32) continue;
                    factor_plans p = d;
                    p.ramp_min = 0, p.ramp_start = uint8_t(start), p.ramp_step = uint8_t(step);
                    std::printf("%4u  %5u %4u  %12.2f  %9.2f\n", b, start, step, mean_us(sv, p, 1), mean_us(rv, p, 1));
                    std::fflush(stdout);
                }
        }
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "likely")) {   // the first primality test's order
        std::printf("bits  first_likely  semiprime_us  random_us\n");
        for (unsigned b = 24; b <= 72; b += 8) {
            const auto sv = semis(b, 2000);
            std::vector<u128> rv(20000);
            for (auto &x : rv) x = bits(b);
            for (int fl = 0; fl < 2; ++fl) {
                factor_plans p = d;
                p.first_likely = fl;
                std::printf("%4u  %12d  %12.3f  %9.3f\n", b, fl, mean_us(sv, p, 3), mean_us(rv, p, 3));
                std::fflush(stdout);
            }
        }
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "first")) {   // below 76 bits: one small first round (class 40), then the target
        std::printf("bits  first round  semiprime_us  random_us\n");
        for (unsigned b = 40; b <= 72; b += 8) {
            const auto sv = semis(b, b <= 56 ? 2000 : 600);
            std::vector<u128> rv(b <= 56 ? 16000 : 4000);
            for (auto &x : rv) x = bits(b);
            for (unsigned start : {0u, 32u, 36u, 40u, 44u}) {
                factor_plans p = d;
                p.ramp_step_small = start ? 64 : 0, p.ramp_small_max = 75;
                if (start) p.ramp_start = uint8_t(start);
                std::printf("%4u  %11u  %12.3f  %9.3f\n", b, start, mean_us(sv, p, 2), mean_us(rv, p, 2));
                std::fflush(stdout);
            }
        }
        return 0;
    }
    const unsigned b = argc > 2 ? unsigned(atoi(argv[2])) : 64;
    unsigned c = 0;
    while (c + 1 < d.classes && b > d.bits[c]) ++c;
    const unsigned count = argc > 4 ? unsigned(atoi(argv[4])) : b <= 64 ? 1000 : b <= 80 ? 300 : b <= 92 ? 120 : 60;
    const auto v = semis(b, count);
    std::printf("bits %u (class %u, default B1 %u B2 %u, %u semiprimes)\n", b, c, d.ecm[c].b1, d.ecm[c].b2, count);
    std::printf("   B1    B2  vectors  stage1   us\n");
    const char *what = argc > 3 ? argv[3] : "b1";
    if (!strcmp(what, "big")) {   // B1 above the defaults, 25 B2, one vector, PRAC
        for (unsigned B1 : {900u, 1300u, 1800u, 2200u, 2700u, 3300u, 4000u, 5000u}) {
            factor_plans p = d;
            p.vectors = 1, p.rho_bits = 0, p.stage1 = ecm_stage1::prac;
            p.ecm[c] = {B1, 25 * B1};
            std::printf("%5u %6u  %7u  %6s  %8.2f\n", B1, 25 * B1, 1u, "prac", mean_us(v, p, 1));
            std::fflush(stdout);
        }
        return 0;
    }
    for (double x : {0.5, 0.7, 1.0, 1.4, 2.0, 2.8})
        for (unsigned ratio : {25u, 50u})
            for (unsigned vec : {1u, 2u})
                for (unsigned st1 = 0; st1 < 2; ++st1) {
                    if (!strcmp(what, "b1") && (vec != 1 || st1 != 0)) continue;              // B1 x B2 / B1
                    if (!strcmp(what, "switch") && (ratio != 25 || (x != 1.0 && x != 0.7 && x != 1.4))) continue;
                    unsigned B1 = unsigned(d.ecm[c].b1 * x + 0.5), B2 = B1 * ratio;
                    if (B1 > 5000 || B2 > 125000) continue;
                    factor_plans p = d;
                    p.vectors = uint8_t(vec), p.rho_bits = 0, p.stage1 = st1 ? ecm_stage1::ladder : ecm_stage1::prac;
                    p.ecm[c] = {B1, B2};
                    std::printf("%5u %5u  %7u  %6s  %8.2f\n", B1, B2, vec, st1 ? "ladder" : "prac", mean_us(v, p, 1));
                    std::fflush(stdout);
                }
}
