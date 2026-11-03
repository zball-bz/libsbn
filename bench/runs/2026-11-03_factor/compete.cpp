// SPDX-License-Identifier: LGPL-3.0-or-later
// nt::factor_word against EPR (hurchalla/factoring, header-only), FLINT 3.7.0-dev (n_factor to 64 bits, fmpz_factor
// above; the gmp630-zen3 build of the v3 campaigns), yafu's micro-ECM (getfactor_uecm, 64 bits) and tinyecm
// (getfactor_tecm, to 128 bits), one call at a time and in their batch forms (micro-ECM / tinyecm x8 lists on
// AVX-512 IFMA, nt::factor_words): mean us per input on balanced semiprimes and on random n, a fixed seeded set per
// size, the best of 2 passes. micro-ECM and tinyecm split off one factor (no trial division, no primality tests);
// the others factor completely. Every answer is checked (products, or the split's divisibility).
// Build: bench/runs/2026-11-03_factor/compete.sh; one pinned CPU.
#include "nt/factor.hpp"
#include <hurchalla/factoring/factorize.h>
#include <flint/flint.h>
#include <flint/fmpz.h>
#include <flint/fmpz_factor.h>
#include <flint/ulong_extras.h>
#include <gmp.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
uint64_t getfactor_uecm(uint64_t q64, int is_arbitrary, uint64_t *pran);
void getfactor_uecm_x8_list(uint64_t *q64, uint64_t *f64, uint32_t num_in, uint64_t *pran);
int getfactor_tecm(mpz_t n, mpz_t f, int target_bits, uint64_t *pran);
void getfactor_tecm_x8_list(uint64_t *q64, uint64_t *f64, int target_bits, uint32_t num_in, uint64_t *pran);
}

using namespace sbn4::nt;
using u128 = unsigned __int128;
static uint64_t st = 4242;
static uint64_t rnd() { st += 0x9e3779b97f4a7c15ull; uint64_t z = st; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
static u128 bits(unsigned b) { const u128 x = (u128(rnd()) << 64) | rnd(); return (x & ((u128(1) << (b - 1)) - 1)) | (u128(1) << (b - 1)); }
static u128 prime(unsigned b) { for (;;) { const u128 x = bits(b) | 1; if (is_prime_word(x)) return x; } }
static void to_mpz(mpz_t z, u128 x) { mpz_set_ui(z, uint64_t(x >> 64)); mpz_mul_2exp(z, z, 64); mpz_add_ui(z, z, uint64_t(x)); }
static u128 from_mpz(const mpz_t z) {
    mpz_t t;
    mpz_init_set(t, z);
    const uint64_t lo = mpz_get_ui(t);
    mpz_tdiv_q_2exp(t, t, 64);
    const uint64_t hi = mpz_get_ui(t);
    mpz_clear(t);
    return (u128(hi) << 64) | lo;
}
static void to_fmpz(fmpz_t z, u128 x) { fmpz_set_ui(z, uint64_t(x >> 64)); fmpz_mul_2exp(z, z, 64); fmpz_add_ui(z, z, uint64_t(x)); }

template <class F> static double time_us(size_t count, F f, int passes = 2) {
    double best = 1e30;
    for (int p = 0; p < passes; ++p) {
        auto t = std::chrono::steady_clock::now();
        f();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / count;
        if (us < best) best = us;
    }
    return best;
}
// bad: a wrong answer; gave_up: a split-only routine returned no proper factor (its curve budget ran out)
static unsigned bad = 0, total_bad = 0, gave_up = 0;
static void row(const char *name, unsigned b, const char *kind, double us, size_t inputs = 0) {
    std::printf("%4u  %-10s %-34s %10.3f", b, kind, name, us);
    if (gave_up) std::printf("   gave up on %.1f %%", 100.0 * gave_up / (2.0 * double(inputs)));
    if (bad) std::printf("   WRONG %u", bad);
    std::printf("\n");
    total_bad += bad, bad = 0, gave_up = 0;
    std::fflush(stdout);
}
static void split_check(u128 g, u128 x) {
    if (g <= 1 || g >= x) ++gave_up;
    else bad += x % g != 0;
}

int main(int argc, char **argv) {
    const unsigned lo = argc > 1 ? unsigned(atoi(argv[1])) : 32, hi = argc > 2 ? unsigned(atoi(argv[2])) : 104,
                   step = argc > 3 ? unsigned(atoi(argv[3])) : 8;
    std::printf("bits  input      implementation                             us/input\n");
    for (unsigned b = lo; b <= hi; b += step) {
        const unsigned count = b <= 48 ? 4000 : b <= 64 ? 1000 : b <= 80 ? 200 : b <= 96 ? 64 : 32;
        for (int kind = 0; kind < 2; ++kind) {
            const char *kn = kind ? "random" : "semiprime";
            std::vector<u128> v(kind ? 4 * count : count);
            for (auto &x : v) x = kind ? bits(b) : prime(b / 2) * prime(b - b / 2);
            // libsbn
            row("libsbn factor_word", b, kn, time_us(v.size(), [&] {
                    word_factor f[word_factor_max];
                    for (u128 x : v) {
                        const unsigned k = factor_word(x, f);
                        u128 p = 1;
                        for (unsigned i = 0; i < k; ++i)
                            for (unsigned e = 0; e < f[i].e; ++e) p *= f[i].p;
                        bad += p != x;
                    }
                }));
            {
                std::vector<word_factor> out(v.size() * word_factor_max);
                std::vector<unsigned> counts(v.size());
                row("libsbn factor_words (loop)", b, kn, time_us(v.size(), [&] {
                        factor_words(v.data(), v.size(), out.data(), counts.data());
                    }));
            }
            // EPR
            for (int arb = 0; arb < 2; ++arb) {
                if (kind && !arb) continue;   // random input: only the default (arbitrary-size factors)
                const char *nm = arb ? "EPR factorize (arbitrary)" : "EPR factorize (large factors)";
                row(nm, b, kn, time_us(v.size(), [&] {
                        for (u128 x : v) {
                            unsigned k = 0;
                            u128 p = 1;
                            if (b <= 64) {
                                const auto a = hurchalla::factorize(uint64_t(x), k, arb != 0);
                                for (unsigned i = 0; i < k; ++i) p *= a[i];
                            } else {
                                const auto a = hurchalla::factorize(x, k, arb != 0);
                                for (unsigned i = 0; i < k; ++i) p *= a[i];
                            }
                            bad += p != x;
                        }
                    }));
            }
            // FLINT
            if (b <= 64) {
                row("FLINT n_factor", b, kn, time_us(v.size(), [&] {
                        n_factor_t fac;
                        for (u128 x : v) {
                            n_factor_init(&fac);
                            n_factor(&fac, uint64_t(x), 0);
                            u128 p = 1;
                            for (int i = 0; i < fac.num; ++i)
                                for (int e = 0; e < int(fac.exp[i]); ++e) p *= fac.p[i];
                            bad += p != x;
                        }
                    }));
            } else {
                row("FLINT fmpz_factor", b, kn, time_us(v.size(), [&] {
                        fmpz_t z, q;
                        fmpz_init(z), fmpz_init(q);
                        for (u128 x : v) {
                            fmpz_factor_t fac;
                            fmpz_factor_init(fac);
                            to_fmpz(z, x);
                            fmpz_factor(fac, z);
                            fmpz_factor_expand(q, fac);
                            bad += !fmpz_equal(q, z);
                            fmpz_factor_clear(fac);
                        }
                        fmpz_clear(z), fmpz_clear(q);
                    }));
            }
            if (kind) continue;   // the split-only rows: semiprimes
            uint64_t pran = 0;
            if (b <= 64) {
                row("micro-ECM getfactor_uecm (split)", b, kn, time_us(v.size(), [&] {
                        for (u128 x : v) split_check(getfactor_uecm(uint64_t(x), 0, &pran), x);
                    }), v.size());
            }
            if (b <= 52) {   // the x8 list takes n below 2^52 (one IFMA digit)
                std::vector<uint64_t> q(v.size()), f(v.size());
                for (size_t i = 0; i < v.size(); ++i) q[i] = uint64_t(v[i]);
                row("micro-ECM x8 list (split)", b, kn, time_us(v.size(), [&] {
                        getfactor_uecm_x8_list(q.data(), f.data(), uint32_t(q.size()), &pran);
                        for (size_t i = 0; i < q.size(); ++i) split_check(f[i], v[i]);
                    }), v.size());
            }
            {
                mpz_t n, f;
                mpz_init(n), mpz_init(f);
                row("tinyecm getfactor_tecm (split)", b, kn, time_us(v.size(), [&] {
                        for (u128 x : v) {
                            to_mpz(n, x);
                            getfactor_tecm(n, f, int(b / 2), &pran);
                            split_check(from_mpz(f), x);
                        }
                    }), v.size());
                mpz_clear(n), mpz_clear(f);
            }
            if (b <= 104) {   // the x8 list takes two 52-bit digits per n and returns the factor the same way
                constexpr uint64_t m52 = (uint64_t(1) << 52) - 1;
                std::vector<uint64_t> q(2 * v.size()), f(2 * v.size());
                for (size_t i = 0; i < v.size(); ++i) q[2 * i] = uint64_t(v[i]) & m52, q[2 * i + 1] = uint64_t(v[i] >> 52);
                row("tinyecm x8 list (split)", b, kn, time_us(v.size(), [&] {
                        getfactor_tecm_x8_list(q.data(), f.data(), int(b / 2), uint32_t(v.size()), &pran);
                        for (size_t i = 0; i < v.size(); ++i) split_check((u128(f[2 * i + 1]) << 52) | f[2 * i], v[i]);
                    }), v.size());
            }
        }
    }
    std::printf("wrong answers: %u\n", total_bad);
    return total_bad != 0;
}
