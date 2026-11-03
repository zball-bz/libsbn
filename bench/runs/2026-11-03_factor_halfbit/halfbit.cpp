// SPDX-License-Identifier: LGPL-3.0-or-later
// Word factorization below 2^102 at half-bit resolution (owner 2026-11-03: "请你按照0.5bit的精度做<102bit factorization
// benchmark，让我们看看究竟什么地方为什么慢"). Size s = 16, 16.5, ..., 101.5:
//   random     n uniform in [2^s, 2^(s + 1/2))
//   semiprime  p q, p and q primes uniform in [2^(s/2), 2^(s/2 + 1/4)) (so p q lies in [2^s, 2^(s + 1/2)))
// one fixed seeded set per (s, input), the same for every implementation and both builds. One timed call = one complete
// factorization of one n and the product of its factors (as in bh's perf_factor_v4); every answer is checked.
//
// Two builds (halfbit.sh):
//   HALFBIT_TIME     libsbn factor_word (the library archive), EPR (expect_arbitrary_size_factors true on random n,
//                    false on semiprimes, as bh), FLINT n_factor (n < 2^64): mean ns per n. One JSON line per point.
//   HALFBIT_PROFILE  includes nt/factor_word.cpp with ECM's phase hooks. libsbn's time split by replay: every n's steps
//                    (trial division; the primality tests, first and of parts, by result; perfect powers; find_factor by
//                    kind: rho, ECM on the one-digit lazy / strict ring, the two-digit lazy ring) recorded once, then
//                    each kind timed alone over its recorded arguments (the rest of the total = the residual: the
//                    factor list, sorting, the recursion, and the interleaving the replay takes apart). ECM's phases by
//                    rdtsc stamps in another pass (their cost subtracted), as fractions of the replayed ECM time.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>
#include <x86intrin.h>

#ifdef HALFBIT_PROFILE
namespace halfbit {
enum ev { ev_begin, ev_setup, ev_curves, ev_stage1, ev_found1, ev_check1, ev_prep2, ev_stage2, ev_found2, ev_check2,
          ev_fail, ev_count };
struct ecm_acc {
    uint64_t cyc[ev_count], cnt[ev_count];
};
inline bool on = false;
inline ecm_acc acc[4];   // (D - 1) * 2 + strict: one-digit lazy, one-digit strict, two-digit lazy, two-digit strict
inline uint64_t last = 0;
inline void ecm_event(ev e, unsigned D, bool lazy) {
    if (!on) return;
    const uint64_t t = __rdtsc();
    ecm_acc &a = acc[(D - 1) * 2 + (lazy ? 0 : 1)];
    if (e != ev_begin) a.cyc[e] += t - last;
    ++a.cnt[e];
    last = __rdtsc();   // the stamp's own cost stays out of the phases (the rest of it is subtracted below)
}
}  // namespace halfbit
#define SBN4_NT_ECM_PROBE(event) ::halfbit::ecm_event(::halfbit::ev_##event, D, Lazy)
#include "nt/factor_word.cpp"
#else
#include "nt/factor.hpp"
#include "ops/factor_comp.hpp"
#endif

using u128 = unsigned __int128;
using sbn4::nt::word_factor;
using sbn4::nt::word_factor_max;

namespace {

struct rng {
    uint64_t s;
    uint64_t next() {
        s += 0x9e3779b97f4a7c15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    u128 next128() { return (u128(next()) << 64) | next(); }
};
// ceil(2^e) (exact for integers e; at the precision of a long double otherwise)
u128 pow2_ceil(long double e) {
    const long double v = exp2l(e);
    u128 r = u128(v);
    if ((long double)r < v) ++r;
    return r;
}
u128 uniform(rng &g, u128 lo, u128 hi) { return lo + g.next128() % (hi - lo); }
u128 prime_in(rng &g, u128 lo, u128 hi) {
    for (;;) {
        const u128 x = uniform(g, lo, hi) | 1;
        if (x < hi && sbn4::nt::is_prime_word(x)) return x;
    }
}
size_t count_of(double s, bool semi) {
    if (!semi) return s < 64 ? 16384 : 8192;
    return s < 64 ? 4096 : s < 80 ? 2048 : 1024;
}
std::vector<u128> inputs(double s, bool semi) {
    rng g{0x6a09e667f3bcc909ull ^ (uint64_t(2 * s) << 20) ^ (semi ? 0x5e : 0x7a)};
    for (int i = 0; i < 4; ++i) g.next();
    std::vector<u128> v(count_of(s, semi));
    const u128 lo = pow2_ceil(s), hi = pow2_ceil(s + 0.5L);
    const u128 plo = pow2_ceil(s / 2), phi = pow2_ceil(s / 2 + 0.25L);
    for (auto &x : v) {
        if (semi) {
            const u128 p = prime_in(g, plo, phi), q = prime_in(g, plo, phi);
            x = p * q;
        } else {
            x = uniform(g, lo, hi);
        }
        if (x < lo || x >= hi) std::fprintf(stderr, "input out of range at %g\n", s), std::exit(2);
    }
    return v;
}
u128 product(const word_factor *f, unsigned k) {
    u128 q = 1;
    for (unsigned i = 0; i < k; ++i)
        for (uint32_t e = 0; e < f[i].e; ++e) q *= f[i].p;
    return q;
}
// mean ns per element of one pass of f over v: passes until 30 ms (at most 8), the fastest
template <class F>
double ns_per(size_t count, F f) {
    double best = 1e300, spent = 0;
    for (int pass = 0; pass < 8 && (pass == 0 || spent < 0.03); ++pass) {
        const auto t = std::chrono::steady_clock::now();
        f();
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        spent += dt;
        if (dt < best) best = dt;
    }
    return count ? best * 1e9 / double(count) : 0;
}
unsigned bad = 0;

}  // namespace

#ifdef HALFBIT_TIME
// halfbit [lo hi [impls]] or halfbit s,s,... [impls] (the points again, for re-timing a disturbed run)
int main(int argc, char **argv) {
    std::vector<double> points;
    const bool list = argc > 1 && strchr(argv[1], ',');
    if (list) {
        for (const char *p = argv[1]; *p;) {
            points.push_back(atof(p));
            p = strchr(p, ',');
            p = p ? p + 1 : "";
        }
    } else {
        const double lo = argc > 1 ? atof(argv[1]) : 16, hi = argc > 2 ? atof(argv[2]) : 101.5;
        for (double s = lo; s <= hi; s += 0.5) points.push_back(s);
    }
    const int ia = list ? 2 : 3;
    const char *which = argc > ia ? argv[ia] : "v4,epr,flint";
    for (const double s : points)
        for (int semi = 0; semi < 2; ++semi) {
            const auto v = inputs(s, semi);
            std::string line = "{\"s\":" + std::to_string(s) + ",\"input\":\"" + (semi ? "semiprime" : "random") +
                               "\",\"n\":" + std::to_string(v.size());
            auto add = [&](const char *name, double ns) {
                char b[64];
                std::snprintf(b, sizeof b, ",\"%s\":%.2f", name, ns);
                line += b;
            };
            if (strstr(which, "v4"))
                add("v4", ns_per(v.size(), [&] {
                        word_factor f[word_factor_max];
                        for (u128 x : v) bad += product(f, sbn4::nt::factor_word(x, f)) != x;
                    }));
            if (strstr(which, "epr"))
                add("epr", ns_per(v.size(), [&] {
                        for (u128 x : v) bad += epr_factor_product(x, !semi) != x;
                    }));
            if (strstr(which, "flint") && s + 0.5 <= 64)
                add("flint", ns_per(v.size(), [&] {
                        for (u128 x : v) bad += flint_factor_product(x) != x;
                    }));
            line += ",\"bad\":" + std::to_string(bad) + "}";
            std::printf("%s\n", line.c_str());
            std::fflush(stdout);
        }
    return bad != 0;
}
#endif

#ifdef HALFBIT_PROFILE
using namespace sbn4::nt;

namespace {

// one n's steps, recorded by a copy of factor_word_with and split (checked against factor_word's answer)
enum find_kind { k_rho, k_d1l, k_d1s, k_d2l, k_d2s, k_count };
const char *find_names[k_count] = {"rho", "ecm_d1_lazy", "ecm_d1_strict", "ecm_d2_lazy", "ecm_d2_strict"};
struct trace {
    std::vector<u128> test[2][2];   // [first test, part test][composite, prime]
    std::vector<std::pair<u128, uint32_t>> pp;   // perfect power checks (n, q0)
    std::vector<u128> find[k_count];
    size_t cut = 0, pp_hits = 0, unfactored = 0;
};
find_kind kind_of(u128 n, const factor_plans &P) {
    const unsigned b = bit_length(n);
    if (b <= P.rho_bits) return k_rho;
    return n >> 50 == 0 ? k_d1l : n >> 52 == 0 ? k_d1s : n >> 102 == 0 ? k_d2l : k_d2s;
}
void tsplit(u128 n, unsigned e, factors &out, bool first, const factor_plans &P, const td_bound &B, trace &T) {
    proof how = proof::proven;
    bool prime;
    if (n < B.cutoff) {
        prime = true, ++T.cut;
    } else {
        prime = n >> 64 ? is_prime_word(n, &how, !first || P.first_likely)
                        : is_prime_word_mont(mont64(uint64_t(n)), !first || P.first_likely);
        T.test[first ? 0 : 1][prime].push_back(n);
    }
    if (prime) return out.add(n, e, how);
    u128 m;
    unsigned k;
    T.pp.push_back({n, B.q0});
    if (P.pp_filter ? perfect_power(n, B.q0, m, k) : perfect_power_rooted(n, m, k))
        return ++T.pp_hits, tsplit(m, e * k, out, false, P, B, T);
    T.find[kind_of(n, P)].push_back(n);
    const mont64 M(n >> 64 ? 1 : uint64_t(n));
    const u128 d = find_factor(n, P, n >> 64 ? nullptr : &M);
    if (!d) return ++T.unfactored, out.add(n, e, proof::composite_unfactored);
    tsplit(d, e, out, false, P, B, T);
    tsplit(n / d, e, out, false, P, B, T);
}
// factor_word_with's trial division: the odd cofactor and what it leaves
u128 td_part(u128 n, td_bound &B, unsigned &sink) {
    const factor_plans &P = defaults_plans;
    if (const unsigned z = ctz128(n)) sink += z, n >>= z;
    auto add = [&](unsigned p, unsigned e) { sink += p * e; };
    const unsigned count = td_count < P.td_primes ? td_count : P.td_primes < 171 ? 171 : P.td_primes;
    const bool whole = P.td_sqrt && n >> 32 == 0;
    const unsigned taken = whole ? td1_count : trial_count(n, count);
    n = n >> 64 ? trial(n, 0, taken, add) : u128(trial(uint64_t(n), 0, taken, add));
    const uint32_t q0 = td_next(taken);
    B = {q0, whole ? u128(1) << 64 : u128(q0) * q0};
    return n;
}
void record(u128 n0, trace &T) {
    const factor_plans &P = defaults_plans;
    word_factor buf[word_factor_max];
    factors F{buf};
    td_bound B;
    unsigned sink = 0;
    const u128 n = td_part(n0, B, sink);
    if (n > 1) tsplit(n, 1, F, true, P, B, T);
    // the copy against factor_word: the same parts (the product of the parts found here times trial division's)
    word_factor f[word_factor_max];
    const unsigned k = factor_word(n0, f);
    u128 q = 1;
    for (unsigned i = 0; i < F.k; ++i)
        for (uint32_t e = 0; e < F.f[i].e; ++e) q *= F.f[i].p;
    bool same = n0 % q == 0 && product(f, k) == n0;
    for (unsigned i = 0; i < F.k && same; ++i) {
        bool hit = false;
        for (unsigned j = 0; j < k; ++j) hit |= f[j].p == F.f[i].p && f[j].e >= F.f[i].e;
        same = hit;
    }
    bad += !same;
}
uint64_t rdtsc_cost() {   // cycles of one stamp pair as ecm_event takes them (the median of 1001)
    std::vector<uint64_t> d(1001);
    for (auto &x : d) {
        const uint64_t a = __rdtsc();
        const uint64_t b = __rdtsc();
        x = b - a;
    }
    std::sort(d.begin(), d.end());
    return d[500];
}

}  // namespace

int main(int argc, char **argv) {
    const double lo = argc > 1 ? atof(argv[1]) : 16, hi = argc > 2 ? atof(argv[2]) : 101.5;
    const factor_plans &P = defaults_plans;
    const uint64_t stamp = rdtsc_cost();
    for (double s = lo; s <= hi; s += 0.5)
        for (int semi = 0; semi < 2; ++semi) {
            const auto v = inputs(s, semi);
            const size_t N = v.size();
            trace T;
            for (u128 x : v) record(x, T);
            std::string line = "{\"s\":" + std::to_string(s) + ",\"input\":\"" + (semi ? "semiprime" : "random") +
                               "\",\"n\":" + std::to_string(N);
            char b[256];
            auto num = [&](const char *name, double x) {
                std::snprintf(b, sizeof b, ",\"%s\":%.3f", name, x);
                line += b;
            };
            // the total and the parts, ns per n
            num("total", ns_per(N, [&] {
                    word_factor f[word_factor_max];
                    for (u128 x : v) bad += product(f, factor_word(x, f)) != x;
                }));
            unsigned sink = 0;
            num("td", ns_per(N, [&] {
                    for (u128 x : v) {
                        td_bound c;
                        sink += unsigned(td_part(x, c, sink));
                    }
                }));
            const char *tn[2][2] = {{"test1_composite", "test1_prime"}, {"test2_composite", "test2_prime"}};
            for (int a = 0; a < 2; ++a)
                for (int r = 0; r < 2; ++r) {
                    const auto &w = T.test[a][r];
                    const double ns = ns_per(w.size(), [&] {
                        proof how;
                        for (u128 x : w)
                            sink += x >> 64 ? is_prime_word(x, &how, a == 1 || P.first_likely)
                                            : is_prime_word_mont(mont64(uint64_t(x)), a == 1 || P.first_likely);
                    });
                    num(tn[a][r], ns * double(w.size()) / double(N));
                }
            num("pp", ns_per(T.pp.size(), [&] {
                    u128 m;
                    unsigned k;
                    for (const auto &x : T.pp)
                        sink += defaults_plans.pp_filter ? perfect_power(x.first, x.second, m, k)
                                                         : perfect_power_rooted(x.first, m, k);
                }) * double(T.pp.size()) / double(N));
            double find_ns[k_count];
            for (int k = 0; k < k_count; ++k) {
                const auto &w = T.find[k];
                find_ns[k] = ns_per(w.size(), [&] {
                    for (u128 x : w) {
                        const mont64 M(x >> 64 ? 1 : uint64_t(x));
                        sink += unsigned(find_factor(x, P, x >> 64 ? nullptr : &M));
                    }
                }) * double(w.size()) / double(N);
                num(find_names[k], find_ns[k]);
            }
            // counts per n
            line += ",\"count\":{";
            std::snprintf(b, sizeof b,
                          "\"test1_composite\":%.4f,\"test1_prime\":%.4f,\"test2_composite\":%.4f,\"test2_prime\":%.4f,"
                          "\"cut\":%.4f,\"pp\":%.4f,\"pp_hits\":%.5f,\"unfactored\":%zu",
                          double(T.test[0][0].size()) / N, double(T.test[0][1].size()) / N,
                          double(T.test[1][0].size()) / N, double(T.test[1][1].size()) / N, double(T.cut) / N,
                          double(T.pp.size()) / N, double(T.pp_hits) / N, T.unfactored);
            line += b;
            for (int k = 0; k < k_count; ++k) {
                std::snprintf(b, sizeof b, ",\"%s\":%.4f", find_names[k], double(T.find[k].size()) / N);
                line += b;
            }
            line += "}";
            // ECM's phases: one stamped pass over the recorded ECM arguments
            std::memset(halfbit::acc, 0, sizeof halfbit::acc);
            halfbit::on = true;
            for (int k = k_d1l; k <= k_d2s; ++k)
                for (u128 x : T.find[k]) {
                    const mont64 M(x >> 64 ? 1 : uint64_t(x));
                    sink += unsigned(find_factor(x, P, x >> 64 ? nullptr : &M));
                }
            halfbit::on = false;
            static const char *ev_names[halfbit::ev_count] = {"begin", "setup", "curves", "stage1", "found1", "check1",
                                                              "prep2", "stage2", "found2", "check2", "fail"};
            line += ",\"ecm\":{";
            bool firstk = true;
            for (int k = 0; k < 4; ++k) {
                const auto &a = halfbit::acc[k];
                if (!a.cnt[halfbit::ev_begin]) continue;
                line += std::string(firstk ? "" : ",") + "\"" + find_names[k + 1] + "\":{\"cycles\":{";
                firstk = false;
                for (int e = 1; e < halfbit::ev_count - 1; ++e) {
                    const double c = double(a.cyc[e]) - double(a.cnt[e]) * double(stamp);
                    std::snprintf(b, sizeof b, "%s\"%s\":%.0f", e == 1 ? "" : ",", ev_names[e], c > 0 ? c : 0);
                    line += b;
                }
                line += "},\"count\":{";
                for (int e = 0; e < halfbit::ev_count; ++e) {
                    std::snprintf(b, sizeof b, "%s\"%s\":%llu", e ? "," : "", ev_names[e],
                                  (unsigned long long)a.cnt[e]);
                    line += b;
                }
                line += "}}";
            }
            line += "}";
            std::snprintf(b, sizeof b, ",\"stamp_cycles\":%llu,\"bad\":%u,\"sink\":%u}", (unsigned long long)stamp, bad,
                          sink & 1);
            line += b;
            std::printf("%s\n", line.c_str());
            std::fflush(stdout);
        }
    return bad != 0;
}
#endif
