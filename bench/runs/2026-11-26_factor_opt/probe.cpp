// SPDX-License-Identifier: LGPL-3.0-or-later
// Same-process ABBA benchmarks for <=104-bit factorization optimizations (bench/runs/2026-11-26_factor_opt).
#include "../2026-11-03_factor_round7/common.hpp"
#include "bench/ops/factor_comp.hpp"
#include "nt/ecm_lanes.hpp"
#include "nt/factor.hpp"
#include "nt/factor_tune.hpp"
#include "nt/prime_lanes.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace sbn4::nt;
using round7::inputs;
using round7::pow2_ceil;
using round7::prime_in;
using round7::rng;
using round7::uniform;
using u128 = unsigned __int128;

namespace {

unsigned bad_cnt = 0;

// Old main sequential BPSW baseline (16 bases in 2 vectors + sequential extra-strong Lucas) for exp1 ABBA comparison
template <bool Lazy>
bool old_big_prime(u128 n, bool do_seq_lucas) {
    lane_moduli<2> c;
    lane_setup_same<2, Lazy>(n, c);
    const ring8<2, Lazy> R(c, false);
    u128 d = n - 1;
    const unsigned s = ctz128(d);
    d >>= s;
    const uint32_t b0[8] = {2, 3, 5, 7, 11, 13, 17, 19}, b1[8] = {23, 29, 31, 37, 41, 43, 47, 53};
    const typename ring8<2, Lazy>::value b[2] = {small_multiple(R, b0, 5), small_multiple(R, b1, 6)};
    if (sprp_same(R, b, d, s) != 0xffff) return false;
    if (!do_seq_lucas && n < psi_13) return true;
    const uint64_t q = isqrt(n);
    if (u128(q) * q == n) return false;
    uint32_t P = 3;
    for (;; ++P) {
        const int j = jacobi(uint64_t(P) * P - 4, n);
        if (j == -1) break;
        if (j == 0) return false;
    }
    u128 e = n + 1;
    const unsigned t = ctz128(e);
    e >>= t;
    const uint32_t p8[8] = {P, P, P, P, P, P, P, P};
    return lucas_same(R, small_multiple(R, p8, 32 - unsigned(__builtin_clz(P))), e, t) & 1;
}
bool old_is_prime_word_above64(u128 n) {
    constexpr uint64_t odd_product = 16294579238595022365ull;
    const uint64_t r = uint64_t(n % odd_product);
    for (uint32_t p : {3u, 5u, 7u, 11u, 13u, 17u, 19u, 23u, 29u, 31u, 37u, 41u, 43u, 47u, 53u})
        if (r % p == 0) return false;
    return n >> 102 ? old_big_prime<false>(n, false) : old_big_prime<true>(n, false);
}

template <class F>
double time_pass(F &&fn) {
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void abba_word(const char *tag, double s, bool semi, const std::vector<u128> &v, const factor_plans &A,
               const factor_plans &B) {
    auto run_one = [&](const factor_plans &P) {
        word_factor f[word_factor_max];
        for (u128 x : v) {
            const unsigned k = factor_word_with(x, f, P);
            u128 q = 1;
            for (unsigned i = 0; i < k; ++i)
                for (uint32_t e = 0; e < f[i].e; ++e) q *= f[i].p;
            bad_cnt += q != x;
        }
    };
    run_one(A), run_one(B);
    double ta = 0, tb = 0;
    int rounds = 0;
    do {
        ta += time_pass([&] { run_one(A); });
        tb += time_pass([&] { run_one(B); });
        tb += time_pass([&] { run_one(B); });
        ta += time_pass([&] { run_one(A); });
        ++rounds;
    } while ((ta + tb) < 0.08 && rounds < 128);
    const double den = 2.0 * double(rounds) * double(v.size());
    std::printf("{\"exp\":\"%s\",\"s\":%g,\"input\":\"%s\",\"n\":%zu,\"a_ns\":%.2f,\"b_ns\":%.2f,\"b_over_a\":%.4f,\"bad\":%u}\n",
                tag, s, semi ? "semiprime" : "random", v.size(), ta * 1e9 / den, tb * 1e9 / den, tb / ta, bad_cnt);
    std::fflush(stdout);
}

void run_exp1() {
    rng g{0x123456789abcdef0ull};
    for (unsigned bits : {82u, 90u, 96u, 103u}) {
        const size_t N = 2048;
        std::vector<u128> primes(N), semis(N), rands(N);
        const u128 lo = pow2_ceil(bits), hi = pow2_ceil(bits + 0.5L);
        const u128 plo = pow2_ceil(bits / 2.0), phi = pow2_ceil(bits / 2.0 + 0.25L);
        for (size_t i = 0; i < N; ++i) {
            primes[i] = prime_in(g, lo, hi);
            semis[i] = prime_in(g, plo, phi) * prime_in(g, plo, phi);
            rands[i] = uniform(g, lo, hi) | 1;
        }
        auto bench = [&](const char *kind, const std::vector<u128> &v, bool likely) {
            uint64_t chk = 0;
            auto run_old = [&] {
                unsigned c = 0;
                for (u128 x : v) c += old_is_prime_word_above64(x);
                chk += c;
            };
            auto run_new = [&] {
                unsigned c = 0;
                for (u128 x : v) c += is_prime_word(x, nullptr, likely);
                chk += c;
            };
            run_old(), run_new();
            double ta = 0, tb = 0;
            int rounds = 0;
            do {
                ta += time_pass(run_old);
                tb += time_pass(run_new);
                tb += time_pass(run_new);
                ta += time_pass(run_old);
                ++rounds;
            } while ((ta + tb) < 0.06 && rounds < 128);
            const double den = 2.0 * double(rounds) * double(v.size());
            std::printf("{\"exp\":\"exp1_bpsw\",\"bits\":%u,\"kind\":\"%s\",\"likely\":%d,\"old_ns\":%.2f,\"new_ns\":%.2f,\"ratio\":%.4f,\"chk\":%llu}\n",
                        bits, kind, likely ? 1 : 0, ta * 1e9 / den, tb * 1e9 / den, tb / ta,
                        static_cast<unsigned long long>(chk));
        };
        bench("prime", primes, true);
        bench("prime", primes, false);
        bench("semiprime", semis, true);
        bench("semiprime", semis, false);
        bench("random_odd", rands, false);
    }
}

void run_exp2() {
    // Baseline (projective a24, pairs Stage 2) vs affine a24 (pairs Stage 2) across all sizes
    factor_plans A = factor_defaults(), B = factor_defaults();
    A.stage2 = ecm_stage2::pairs, A.affine_a24_bits = 255, A.mont64_ecm_k = 0;
    B.stage2 = ecm_stage2::pairs, B.affine_a24_bits = 0, B.mont64_ecm_k = 0;
    for (double s : {32.0, 36.0, 40.0, 44.0, 48.0, 52.0, 56.0, 64.0, 72.0, 80.0, 88.0, 96.0, 101.0}) {
        const unsigned div = s >= 80 ? 2 : 1;
        for (int semi = 0; semi < 2; ++semi) abba_word("exp2_aff_a24", s, semi, inputs(s, semi, div), A, B);
    }
}

void run_exp3() {
    // Compare old pairs (D=60) vs pairs210 (D=210 projective) vs affine210 (KC=32), all with projective Stage 1
    factor_plans p_pairs = factor_defaults();
    p_pairs.stage2 = ecm_stage2::pairs, p_pairs.affine_a24_bits = 255, p_pairs.mont64_ecm_k = 0;
    factor_plans p_p210 = p_pairs;
    p_p210.stage2 = ecm_stage2::pairs210;
    factor_plans p_aff210 = p_pairs;
    p_aff210.stage2 = ecm_stage2::affine210;

    for (double s : {48.0, 52.0, 56.0, 60.0, 64.0, 72.0, 80.0, 88.0, 96.0, 101.0}) {
        const unsigned div = s >= 80 ? 2 : 1;
        for (int semi = 0; semi < 2; ++semi) {
            const auto v = inputs(s, semi, div);
            abba_word("exp3v2_pairs_vs_p210", s, semi, v, p_pairs, p_p210);
            abba_word("exp3v2_pairs_vs_aff210", s, semi, v, p_pairs, p_aff210);
            abba_word("exp3v2_p210_vs_aff210", s, semi, v, p_p210, p_aff210);
        }
    }
}

void run_exp4() {
    factor_plans p_ifma = factor_defaults();
    p_ifma.mont64_ecm_k = 0;
    factor_plans p_k2 = p_ifma, p_k4 = p_ifma;
    p_k2.mont64_ecm_k = 2;
    p_k4.mont64_ecm_k = 4;
    for (double s : {50.0, 52.0, 53.0, 54.0, 56.0, 58.0, 60.0, 62.0, 63.5}) {
        for (int semi = 0; semi < 2; ++semi) {
            const auto v = inputs(s, semi, 1);
            abba_word("exp4_ifma_vs_mont2", s, semi, v, p_ifma, p_k2);
            abba_word("exp4_ifma_vs_mont4", s, semi, v, p_ifma, p_k4);
        }
    }
}

void run_exp5() {
    factor_plans p_ecm = factor_defaults();
    p_ecm.rho_bits = 0, p_ecm.mont64_ecm_k = 0;
    factor_plans p_rho = p_ecm;
    p_rho.rho_bits = 50;
    for (double s : {32.0, 33.0, 34.0, 35.0, 36.0, 38.0, 40.0}) {
        for (int semi = 0; semi < 2; ++semi) {
            const auto v = inputs(s, semi, 1);
            abba_word("exp5_ecm_vs_rhofast", s, semi, v, p_ecm, p_rho);
        }
    }
}

void run_exp6() {
    factor_plans p_ecm = factor_defaults();
    p_ecm.batch_rho_bits = 0;
    factor_plans p_br44 = p_ecm, p_br50 = p_ecm;
    p_br44.batch_rho_bits = 44;
    p_br50.batch_rho_bits = 50;

    for (double s : {32.0, 36.0, 40.0, 44.0, 48.0, 52.0, 56.0, 64.0, 72.0, 80.0, 88.0, 96.0, 101.0}) {
        const unsigned div = s >= 80 ? 2 : 1;
        for (int semi = 0; semi < 2; ++semi) {
            const auto v = inputs(s, semi, div);
            for (size_t bsz : {size_t(64), size_t(512), size_t(1024)}) {
                if (bsz > v.size()) continue;
                if (bsz == 512 && s < 80) continue;
                std::vector<u128> bv(v.begin(), v.begin() + ptrdiff_t(bsz));
                std::vector<word_factor> out(bsz * word_factor_max);
                std::vector<unsigned> cnt(bsz);
                auto run_loop = [&] {
                    word_factor f[word_factor_max];
                    for (size_t i = 0; i < bsz; ++i) {
                        const unsigned k = factor_word_with(bv[i], f, p_ecm);
                        u128 q = 1;
                        for (unsigned j = 0; j < k; ++j)
                            for (uint32_t e = 0; e < f[j].e; ++e) q *= f[j].p;
                        bad_cnt += q != bv[i];
                    }
                };
                auto run_batch = [&](const factor_plans &P) {
                    factor_words_with(bv.data(), bsz, out.data(), cnt.data(), P);
                    for (size_t i = 0; i < bsz; ++i) {
                        u128 q = 1;
                        for (unsigned j = 0; j < cnt[i]; ++j)
                            for (uint32_t e = 0; e < out[word_factor_max * i + j].e; ++e) q *= out[word_factor_max * i + j].p;
                        bad_cnt += q != bv[i];
                    }
                };
                auto run_epr = [&] {
                    for (u128 x : bv) bad_cnt += epr_factor_product(x, !semi) != x;
                };
                auto run_flint = [&] {
                    for (u128 x : bv) bad_cnt += flint_factor_product(x) != x;
                };

                auto time_fn = [&](auto &&fn) {
                    fn();
                    double t = 0;
                    int r = 0;
                    do {
                        t += time_pass(fn);
                        ++r;
                    } while (t < 0.03 && r < 64);
                    return t * 1e9 / (double(r) * double(bsz));
                };

                const double t_loop = time_fn(run_loop);
                const double t_becm = time_fn([&] { run_batch(p_ecm); });
                const double t_br44 = s <= 52 ? time_fn([&] { run_batch(p_br44); }) : t_becm;
                const double t_br50 = s <= 52 ? time_fn([&] { run_batch(p_br50); }) : t_becm;
                const double t_epr = (bsz == 64 || s <= 64) ? time_fn(run_epr) : -1.0;
                const double t_flint = (s <= 64) ? time_fn(run_flint) : -1.0;

                std::printf("{\"exp\":\"exp6_batch\",\"bsz\":%zu,\"s\":%g,\"input\":\"%s\",\"loop_ns\":%.2f,"
                            "\"becm_ns\":%.2f,\"br44_ns\":%.2f,\"br50_ns\":%.2f,\"epr_ns\":%.2f,\"flint_ns\":%.2f,"
                            "\"becm_over_loop\":%.4f,\"bad\":%u}\n",
                            bsz, s, semi ? "semiprime" : "random", t_loop, t_becm, t_br44, t_br50, t_epr, t_flint,
                            t_becm / t_loop, bad_cnt);
                std::fflush(stdout);
            }
        }
    }
}

void run_final(const char *tag) {
    // End-to-end comparison with current factor_defaults vs baseline pairs-Stage2, batched factor_words, EPR and FLINT
    const factor_plans &D = factor_defaults();
    factor_plans P_old = D;
    P_old.stage2 = ecm_stage2::pairs, P_old.affine_a24_bits = 255, P_old.mont64_ecm_k = 0;
    for (double s : {16.0, 24.0, 32.0, 40.0, 48.0, 52.0, 56.0, 64.0, 72.0, 80.0, 88.0, 96.0, 101.0}) {
        const unsigned div = s >= 80 ? 2 : 1;
        for (int semi = 0; semi < 2; ++semi) {
            const auto v = inputs(s, semi, div);
            auto time_fn = [&](auto &&fn) {
                fn();
                double t = 0;
                int r = 0;
                do {
                    t += time_pass(fn);
                    ++r;
                } while (t < 0.04 && r < 64);
                return t * 1e9 / (double(r) * double(v.size()));
            };
            const double t_old = time_fn([&] {
                word_factor f[word_factor_max];
                for (u128 x : v) {
                    const unsigned k = factor_word_with(x, f, P_old);
                    u128 q = 1;
                    for (unsigned i = 0; i < k; ++i)
                        for (uint32_t e = 0; e < f[i].e; ++e) q *= f[i].p;
                    bad_cnt += q != x;
                }
            });
            const double t_new = time_fn([&] {
                word_factor f[word_factor_max];
                for (u128 x : v) {
                    const unsigned k = factor_word_with(x, f, D);
                    u128 q = 1;
                    for (unsigned i = 0; i < k; ++i)
                        for (uint32_t e = 0; e < f[i].e; ++e) q *= f[i].p;
                    bad_cnt += q != x;
                }
            });
            std::vector<word_factor> out(v.size() * word_factor_max);
            std::vector<unsigned> cnt(v.size());
            const double t_batch = time_fn([&] {
                factor_words(v.data(), v.size(), out.data(), cnt.data());
                for (size_t i = 0; i < v.size(); ++i) {
                    u128 q = 1;
                    for (unsigned j = 0; j < cnt[i]; ++j)
                        for (uint32_t e = 0; e < out[word_factor_max * i + j].e; ++e) q *= out[word_factor_max * i + j].p;
                    bad_cnt += q != v[i];
                }
            });
            const double t_epr = time_fn([&] {
                for (u128 x : v) bad_cnt += epr_factor_product(x, !semi) != x;
            });
            const double t_flint = s < 64.0 ? time_fn([&] {
                for (u128 x : v) bad_cnt += flint_factor_product(x) != x;
            }) : -1.0;
            std::printf("{\"exp\":\"%s\",\"s\":%g,\"input\":\"%s\",\"old_ns\":%.2f,\"new_ns\":%.2f,\"batch_ns\":%.2f,"
                        "\"epr_ns\":%.2f,\"flint_ns\":%.2f,\"new_over_old\":%.4f,\"new_over_epr\":%.4f,"
                        "\"batch_over_new\":%.4f,\"batch_over_epr\":%.4f,\"bad\":%u}\n",
                        tag, s, semi ? "semiprime" : "random", t_old, t_new, t_batch, t_epr, t_flint, t_new / t_old,
                        t_new / t_epr, t_batch / t_new, t_batch / t_epr, bad_cnt);
            std::fflush(stdout);
        }
    }
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: probe <exp1|exp2|exp3|exp4|exp5|exp6|final> [tag]\n");
        return 2;
    }
    const std::string what = argv[1];
    if (what == "exp1") run_exp1();
    else if (what == "exp2") run_exp2();
    else if (what == "exp3") run_exp3();
    else if (what == "exp4") run_exp4();
    else if (what == "exp5") run_exp5();
    else if (what == "exp6") run_exp6();
    else if (what == "final") run_final(argc > 2 ? argv[2] : "final");
    else return std::fprintf(stderr, "unknown exp: %s\n", what.c_str()), 2;
    return bad_cnt != 0;
}
