// SPDX-License-Identifier: LGPL-3.0-or-later
// libsbn v4 word factorization adapter for the bh perfrun-v2 driver protocol (bench/perf; docs/design/factor.md 5):
// operations factor_random (uniform n of exactly x bits) and factor_semiprime (p q with primes of x / 2 and x - x / 2
// bits), x = bh's x (the request's n) = n's bit length, 16 .. 104; protocol fresh_operation, one timed call = one
// complete factorization of one n:
//   v4.factor_word  sbn4::nt::factor_word (trial division to 16381, MR / BPSW, ECM on the IFMA lanes)
//   epr.factorize   EPR (hurchalla/factoring), expect_arbitrary_size_factors true for factor_random, false (its
//                   large-factor mode, its best on semiprimes) for factor_semiprime (bench/ops/factor_comp.cpp)
//   flint.factor    FLINT 3.7.0-dev n_factor to 64 bits, fmpz_factor above (it allocates)
// Inputs: 4096 per case to 64 bits, 1024 above (a window there takes tens of calls), from the request's seed, the
// operation and x (the same for every implementation); every timing window starts at input 0 and takes them in order,
// so a window of k calls averages the first min(k, count) inputs, the same ones for every repetition. ECM's time per n is heavy-tailed: a window covers enough of them when
// the spec's target_ns is large (100 ms) and large_s keeps every case calibrated.
// The check: every 64th call's factors multiply to its n (inside the window, a few ns per 64 calls), and before timing
// every implementation's answer on the first 8 inputs.
#include "../perf/perf.hpp"
#include "factor_comp.hpp"
#include "nt/factor.hpp"
#include <cstring>
#include <string>
#include <vector>

namespace perf {

namespace {

using u128 = unsigned __int128;
constexpr size_t input_max = 4096;
constexpr size_t check_inputs = 8;   // the pre-timing check per implementation

struct Factor : Case {
    const unsigned bits;
    const bool semiprime;
    std::vector<u128> in;
    size_t count = 0;
    size_t bad = 0, start = 0;   // start: the first input of a window (0 except in the pre-timing check)
    u128 last = 0;

    static u128 random_bits(Rng &g, unsigned b) {
        const u128 x = (u128(g.next()) << 64) | g.next();
        return b >= 128 ? x : (x & ((u128(1) << (b - 1)) - 1)) | (u128(1) << (b - 1));
    }
    static u128 random_prime(Rng &g, unsigned b) {
        if (b < 2) b = 2;
        for (;;) {
            const u128 x = b == 2 ? 2 + (g.next() & 1) : random_bits(g, b) | 1;
            if (sbn4::nt::is_prime_word(x)) return x;
        }
    }

    template <class F>
    static void run(Factor &c, size_t calls, F factor_product) {
        for (size_t i = 0, k = c.start; i < calls; ++i, k = k + 1 == c.count ? 0 : k + 1) {
            const u128 n = c.in[k];
            const u128 p = factor_product(n);
            if (!(i & 63)) c.bad += p != n, c.last = n;
        }
    }
    static void batch_v4(void *p, size_t calls) {
        run(*static_cast<Factor *>(p), calls, [](u128 n) {
            sbn4::nt::word_factor f[sbn4::nt::word_factor_max];
            const unsigned k = sbn4::nt::factor_word(n, f);
            u128 q = 1;
            for (unsigned i = 0; i < k; ++i)
                for (uint32_t e = 0; e < f[i].e; ++e) q *= f[i].p;
            return q;
        });
    }
    static void batch_epr_random(void *p, size_t calls) {
        run(*static_cast<Factor *>(p), calls, [](u128 n) { return epr_factor_product(n, true); });
    }
    static void batch_epr_large(void *p, size_t calls) {
        run(*static_cast<Factor *>(p), calls, [](u128 n) { return epr_factor_product(n, false); });
    }
    static void batch_flint(void *p, size_t calls) {
        run(*static_cast<Factor *>(p), calls, [](u128 n) { return flint_factor_product(n); });
    }

    explicit Factor(const Request &r)
        : Case(r), bits(unsigned(r.n)), semiprime(r.operation == "factor_semiprime") {
        for (const auto &sel : r.selections) {
            Job j;
            j.selection = sel;
            j.context = this;
            auto &a = j.admission;
            a.implementation = sel.name;
            a.output = 8;
            if (bits < 16 || bits > 104) {
                a.status = "unsupported";
                a.reason = "bit lengths 16 .. 104";
            } else if (sel.name == "v4.factor_word") {
                j.batch = batch_v4;
                a.geometry = "{\"algorithm\":\"trial division, MR / BPSW, ECM on IFMA lanes\"}";
            } else if (sel.name == "epr.factorize") {
                j.batch = semiprime ? batch_epr_large : batch_epr_random;
                a.geometry = std::string("{\"algorithm\":\"EPR\",\"expect_arbitrary_size_factors\":") +
                             (semiprime ? "false" : "true") + ",\"version\":" + quote(epr_version()) + "}";
            } else if (sel.name == "flint.factor") {
                j.batch = batch_flint;
                a.allocation_free = false;
                a.geometry = std::string("{\"algorithm\":\"") + (bits <= 64 ? "n_factor" : "fmpz_factor") +
                             "\",\"version\":" + quote(flint_version_string()) + "}";
            } else {
                a.status = "unsupported";
                a.reason = "unknown implementation for this operation";
            }
            jobs.push_back(j);
        }
    }
    void initialize() override {
        Rng g{request.seed * 0x9e3779b97f4a7c15ull ^ (uint64_t(bits) << 8) ^ (semiprime ? 0x5e : 0x7a)};
        for (int i = 0; i < 4; ++i) g.next();
        count = bits <= 64 ? input_max : input_max / 4;
        in.resize(count);
        for (auto &x : in) x = semiprime ? random_prime(g, bits / 2) * random_prime(g, bits - bits / 2) : random_bits(g, bits);
        // every implementation's answer on the first 64 inputs, outside timing
        for (const Job &j : jobs)
            if (j.batch)
                for (start = 0; start < check_inputs; ++start) {
                    bad = 0;
                    j.batch(this, 1);
                    if (bad) fail("factor: an implementation's factors do not multiply to n", start);
                }
        start = 0, bad = 0;
    }
    void poison() override { bad = 0, last = 0; }
    bool verify() override { return bad == 0 && last != 0; }
    U output_fingerprint() const override { return U(last) ^ U(last >> 64); }
    U input_fingerprint() const override { return hash(in.data(), in.size() * sizeof(u128)); }
};

}  // namespace

std::unique_ptr<Case> make_case(const Request &r) {
    return r.operation == "factor_random" || r.operation == "factor_semiprime" ? std::make_unique<Factor>(r) : nullptr;
}

const char *registry() {
    return "{\"adapter\":\"factor-v4\",\"operations\":[\"factor_random\",\"factor_semiprime\"],"
           "\"protocols\":[\"fresh_operation\"],\"implementations\":[\"v4.factor_word\",\"epr.factorize\","
           "\"flint.factor\"]}";
}

}  // namespace perf
