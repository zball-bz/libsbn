// SPDX-License-Identifier: LGPL-3.0-or-later
// Contract 02 "纯查询" (and 05): every query is a pure function. Each is called twice with the allocation watch on
// (no allocation, no mapping), then twice at the same moment on two threads; the four plans must be the same bytes
// (each starts zeroed: padding left to chance shows as a difference) and the four statuses equal. Shapes across the
// tiers: integer products (S, M, L, unbalanced, squares), the middle product, NTT48 and spectra, division and square
// root (each want), gcd, gcdext, jacobi, radix both ways, every fp route (S tier and planned), the series queries
// (series, constants, digits, harmonic sums, the exp and trig bases), the prime and polynomial sieves.
#include "api/fp.hpp"
#include "api/gcd.hpp"
#include "api/radix.hpp"
#include "nt/poly_sieve.hpp"
#include "nt/prime_sieve.hpp"
#include "plan/div.hpp"
#include "plan/mul.hpp"
#include "plan/mulmid.hpp"
#include "plan/ntt48.hpp"
#include "plan/spectrum.hpp"
#include "plan/sqrt.hpp"
#include "series/catalog.hpp"
#include "series/constant.hpp"
#include "series/exp_basis.hpp"
#include "series/harmonic.hpp"
#include "series/trig_basis.hpp"
#include "support/gate.hpp"
#include <atomic>
#include "partitions/pn.hpp"
#include <cstring>
#include <memory>
#include <thread>

namespace {

namespace pl = sbn4::plan;
namespace se = sbn4::series;
unsigned queries = 0;

bool same(const sbn4::status &a, const sbn4::status &b) {
    return a.c == b.c && a.about == b.about && a.value == b.value && a.needed == b.needed && a.limit == b.limit;
}

// q(Plan &) -> status: twice watched, twice at once on two threads; byte-identical plans, equal statuses
template <class Plan, class Q> void pure(const char *name, Q &&q) {
    auto p = std::make_unique<Plan[]>(4);   // (the series plans are tens of KB: off the stack)
    std::memset(static_cast<void *>(p.get()), 0, 4 * sizeof(Plan));
    const sbn4::status s0 = gate::watched([&] { return q(p[0]); }, name);
    const sbn4::status s1 = gate::watched([&] { return q(p[1]); }, name);
    std::atomic<int> go{0};
    sbn4::status s3{};
    std::thread t([&] {
        while (!go.load(std::memory_order_acquire)) {
        }
        s3 = q(p[3]);
    });
    go.store(1, std::memory_order_release);
    const sbn4::status s2 = q(p[2]);
    t.join();
    CHECK_MSG(same(s0, s1) && same(s0, s2) && same(s0, s3), "%s: the statuses differ", name);
    for (int i = 1; i < 4; ++i)
        CHECK_MSG(!std::memcmp(&p[0], &p[i], sizeof(Plan)), "%s: plan %d differs from the first (%zu bytes)", name, i,
                  sizeof(Plan));
    ++queries;
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    const pl::mul_limits lim{};
    // integer products, the middle product, NTT48, spectra
    for (auto [an, bn] : {std::pair<size_t, size_t>{3, 3}, {40, 40}, {2000, 2000}, {100000, 100000}, {5000, 300},
                          {300000, 70000}}) {
        for (bool sq : {false, true}) {
            if (sq && an != bn) continue;
            pure<pl::mul_plan>("mul_query", [&](pl::mul_plan &p) { return pl::mul_query(an, bn, sq, lim, p); });
        }
        pure<pl::mul_plan>("mul_query (limited)", [&](pl::mul_plan &p) { return pl::mul_query(an, bn, false, {4096, 1}, p); });
    }
    for (auto [an, bn] : {std::pair<size_t, size_t>{3000, 1000}, {100000, 50000}})
        pure<pl::mulmid_plan>("mulmid_query", [&](pl::mulmid_plan &p) { return pl::mulmid_query(an, bn, lim, p); });
    pure<pl::ntt48_plan>("ntt48_query", [&](pl::ntt48_plan &p) { return pl::ntt48_query(100000, 100000, false, {}, p); });
    {
        const pl::spectrum_use u[2] = {{3000, 3000, pl::spectrum_mode::linear}, {3000, 1000, pl::spectrum_mode::middle}};
        pure<pl::spectrum_plan>("spectrum_query", [&](pl::spectrum_plan &p) { return pl::spectrum_query(0, u, 2, p); });
    }
    // division, square root, the gcd family
    for (auto [na, nb] : {std::pair<size_t, size_t>{20, 10}, {6000, 3000}, {200000, 100000}})
        for (auto w : {pl::residue_want::quotient, pl::residue_want::remainder, pl::residue_want::exact})
            pure<pl::div_plan>("div_query", [&](pl::div_plan &p) { return pl::div_query(na, nb, w, lim, p); });
    for (size_t n : {size_t(5), size_t(3000), size_t(200000)})
        for (auto w : {pl::root_want::root, pl::root_want::remainder, pl::root_want::exact})
            pure<pl::sqrt_plan>("sqrt_query", [&](pl::sqrt_plan &p) { return pl::sqrt_query(n, w, lim, p); });
    for (auto [na, nb] : {std::pair<size_t, size_t>{30, 20}, {5000, 4000}, {60000, 50000}}) {
        pure<pl::gcd_plan>("gcd_query", [&](pl::gcd_plan &p) { return pl::gcd_query(na, nb, lim, p); });
        pure<pl::gcd_plan>("gcdext_query", [&](pl::gcd_plan &p) { return pl::gcdext_query(na, nb, 3, lim, p); });
        pure<pl::gcd_plan>("jacobi_query", [&](pl::gcd_plan &p) { return pl::jacobi_query(na, nb, lim, p); });
    }
    // radix both ways
    for (uint64_t n : {uint64_t(3), uint64_t(3000), uint64_t(100000)})
        for (unsigned base : {10u, 16u, 37u}) {
            const sbn4::format_shape fs{base, n, 0, 0, sbn4::radix_mode::exact};
            pure<pl::format_plan>("format_query", [&](pl::format_plan &p) { return pl::format_query(fs, nullptr, lim, p); });
            const sbn4::parse_shape ps{base, 20 * n, 0, 0};
            pure<pl::parse_plan>("parse_query", [&](pl::parse_plan &p) { return pl::parse_query(ps, nullptr, lim, p); });
        }
    // fp routes (S tier and planned)
    static const sbn4::core::limb ylimbs[2] = {0x5555555555555555ull, 0xc000000000000000ull};
    const sbn4::fp::fx y{ylimbs, 0, 2};
    for (int64_t k : {int64_t(8), int64_t(600), int64_t(6000)}) {
        pure<pl::fp_plan>("fp_mul_query", [&](pl::fp_plan &p) { return pl::fp_mul_query({k, k, k, false}, false, lim, p); });
        pure<pl::fp_plan>("fp_inv_query", [&](pl::fp_plan &p) { return pl::fp_inv_query(k, k, lim, p); });
        pure<pl::fp_plan>("fp_rsqrt_query", [&](pl::fp_plan &p) { return pl::fp_rsqrt_query(k, k, lim, p); });
        pure<pl::fp_plan>("fp_div_query", [&](pl::fp_plan &p) { return pl::fp_div_query(k, k, lim, p); });
        pure<pl::fp_plan>("fp_sqrt_query", [&](pl::fp_plan &p) { return pl::fp_sqrt_query(k, k, lim, p); });
        pure<pl::fp_plan>("fp_cbrt_query", [&](pl::fp_plan &p) { return pl::fp_cbrt_query(k, k, lim, p); });
        for (bool m1 : {false, true}) {
            pure<pl::fp_exp_plan>("fp_exp_query", [&](pl::fp_exp_plan &p) { return pl::fp_exp_query(k, m1, lim, p); });
            pure<pl::fp_log_plan>("fp_log_query", [&](pl::fp_log_plan &p) { return pl::fp_log_query(k, m1, lim, p); });
        }
        for (int f = 0; f <= 5; ++f)
            pure<pl::fp_trig_plan>("fp_trig_query", [&](pl::fp_trig_plan &p) { return pl::fp_trig_query(k, pl::fp_trig_fn(f), lim, p); });
        for (int f = 0; f <= 5; ++f)
            pure<pl::fp_hyp_plan>("fp_hyp_query", [&](pl::fp_hyp_plan &p) { return pl::fp_hyp_query(k, pl::fp_hyp_fn(f), lim, p); });
        for (uint64_t n : {uint64_t(3), uint64_t(7)})
            pure<pl::fp_root_plan>("fp_root_query", [&](pl::fp_root_plan &p) { return pl::fp_root_query(k, n, lim, p); });
        pure<pl::fp_pow_plan>("fp_pow_query", [&](pl::fp_pow_plan &p) { return pl::fp_pow_query(k, y, lim, p); });
    }
    // series
    const se::series_limits sl{};
    const se::series_switches sw{};
    for (auto id : {se::constant_id::pi, se::constant_id::e, se::constant_id::log2, se::constant_id::gamma})
        for (int64_t leps : {int64_t(-10000), int64_t(-3000000)})
            pure<se::constant_plan>("constant_query", [&](se::constant_plan &p) { return se::constant_query(id, leps, sl, sw, p); });
    for (const se::series_term &t : {se::chudnovsky(), se::e_minus_one(), se::acoth(26), se::catalan_pilehrood()}) {
        se::series_facts F{};
        CHECK(se::series_analyze(t, F).ok());
        for (double bits : {3000.0, 2e6})
            pure<se::series_plan>("series_query", [&](se::series_plan &p) { return se::series_query(F, bits, sl, sw, p); });
    }
    pure<se::digits_plan>("constant_digits_query", [&](se::digits_plan &p) { return se::constant_digits_query(se::constant_id::pi, 100000, sl, sw, p); });
    pure<se::harmonic_plan>("harmonic_query", [&](se::harmonic_plan &p) { return se::harmonic_query(1000, 4000, 20000, sl, sw, p); });
    for (int64_t k : {int64_t(4200), int64_t(20000)}) {
        pure<se::exp_basis_plan>("exp_basis_query", [&](se::exp_basis_plan &p) { return se::exp_basis_query(13, k, sl, p); });
        pure<se::trig_basis_plan>("trig_basis_query", [&](se::trig_basis_plan &p) { return se::trig_basis_query(13, k, sl, p); });
    }
    // the prime sieve
    for (auto [a, b] : {std::pair<uint64_t, uint64_t>{0, 1000}, {uint64_t(1) << 40, (uint64_t(1) << 40) + 100000000}})
        pure<sbn4::nt::prime_sieve_plan>("prime_sieve_query", [&](sbn4::nt::prime_sieve_plan &p) { return sbn4::nt::prime_sieve_query(a, b, {}, p); });

    // the polynomial value sieve
    {
        const sbn4::nt::poly_form f[2] = {sbn4::nt::linear_form(6, 1), sbn4::nt::linear_form(6, 5)};
        const sbn4::nt::poly_sieve_spec spec{f, 2, 1, 100000, 0};
        pure<sbn4::nt::poly_sieve_plan>("poly_sieve_query", [&](sbn4::nt::poly_sieve_plan &p) { return sbn4::nt::poly_sieve_query(spec, {}, p); });
        pure<sbn4::partitions::pn_plan>("pn_query", [&](sbn4::partitions::pn_plan &p) { return sbn4::partitions::pn_query(10000000, {0, 4}, p); });
    }

    std::printf("query_gate: %u queries pure (twice watched, twice at once on two threads), %.2f s\n", queries,
                gate::seconds() - t0);
    return gate::finish("query_gate");
}
