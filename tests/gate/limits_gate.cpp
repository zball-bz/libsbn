// SPDX-License-Identifier: LGPL-3.0-or-later
// Contract 02 "上限": every limit of spec/entries.json (gen/entries.hpp) has a boundary case: just inside, the query or
// call succeeds (or, where another limit dominates this one at its bound, reports that one: named in the case); just
// outside, unsupported, subject::size_limit, value = the limit's id. A limit of kind precondition is the entries' (no
// query reports it: checked builds assert it); a limit no input can reach is listed below with the reason. Every other
// registered limit must have a case here: the gate fails on one without. The limits computed in code (the fp routes'
// k) must equal their registered bounds. Composites past the product tier: each composite query refuses with the
// product's limit (101) where an inner product is past NTT48, at and past the tier's edge, never an abort (contract 02;
// plan::mul_rule::beyond).
#include "api/fp.hpp"
#include "api/radix.hpp"
#include "gen/entries.hpp"
#include "nt/poly_sieve.hpp"
#include "partitions/pn.hpp"
#include "special/bernoulli.hpp"
#include "special/gamma.hpp"
#include "nt/prime_sieve.hpp"
#include "plan/div.hpp"
#include "plan/gcd.hpp"
#include "plan/mulmid.hpp"
#include "plan/ntt48.hpp"
#include "plan/sqrt.hpp"
#include "region/region.hpp"
#include "series/catalog.hpp"
#include "series/constant.hpp"
#include "series/harmonic.hpp"
#include "series/exp_basis.hpp"
#include "series/facts.hpp"
#include "series/logn.hpp"
#include "series/plan.hpp"
#include "series/trig_basis.hpp"
#include "support/gate.hpp"
#include <cmath>
#include <memory>
#include <set>
#include <vector>

namespace {

namespace pl = sbn4::plan;
namespace se = sbn4::series;
namespace sp = sbn4::spec;
using sbn4::code;
using sbn4::status;
using sbn4::subject;
std::set<unsigned> covered;

bool reports(const status &s, unsigned id) {
    return s.c == code::unsupported && s.about == subject::size_limit && s.value == id;
}
// the case of limit L: inside succeeds (or reports the limit dominating L there), outside reports L
void boundary(const sp::limit &L, const status &inside, const status &outside, unsigned dominated_by = 0) {
    const bool in_ok = dominated_by ? reports(inside, dominated_by) : inside.ok();
    CHECK_MSG(in_ok, "limit %u %s: just inside gave code %d subject %d value %u (expected %s %u)", L.id, L.name,
              int(inside.c), int(inside.about), inside.value, dominated_by ? "limit" : "ok", dominated_by);
    CHECK_MSG(reports(outside, L.id), "limit %u %s: just outside gave code %d subject %d value %u", L.id, L.name,
              int(outside.c), int(outside.about), outside.value);
    covered.insert(L.id);
}
// the registered bound against the code's (sizes below the bound)
void bound(const sp::limit &L, uint64_t code_max) {
    CHECK_MSG(L.bound == code_max + 1, "limit %u %s: registered bound %llu, the code's largest %llu", L.id, L.name,
              (unsigned long long)L.bound, (unsigned long long)code_max);
}

// no input reaches these (the reason; contract 02 asks a case of every limit: the others have one)
struct unreachable {
    unsigned id;
    const char *why;
};
const unreachable no_case[] = {
    {102, "dominated by 101: the CRT bound at the narrowest trunk (4 primes: 80 bits) needs over 5e9 limbs, beyond the root "
          "order's 3.09e9 (10 primes: never); probed 2026-11-07 on every query variant"},
    {312, "no n of 19847 random ones in [2, 2^64) lacked a formula (2026-11-07); the status is kept rather than an abort"},
};

}  // namespace

int main() {
    const double t0 = gate::seconds();
    sbn4::region reg;
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 30;
    CHECK(reg.create(o).ok());
    const sbn4::exec e = reg.exec();
    const pl::mul_limits lim{};

    // NTT48: the root order (the first refused size, balanced and against one limb), the threads
    {
        pl::ntt48_plan p;
        boundary(sp::limit_ntt48_root_order, pl::ntt48_query(1476395008, 1476395008, false, {}, p),
                 pl::ntt48_query(1476395009, 1476395009, false, {}, p));
        boundary(sp::limit_ntt48_root_order, pl::ntt48_query(3087007744, 1, false, {}, p),
                 pl::ntt48_query(3087007745, 1, false, {}, p));
        pl::ntt48_limits t0l{}, t1l{};
        t0l.threads = 0, t1l.threads = 1;
        boundary(sp::limit_ntt48_threads, pl::ntt48_query(100000, 100000, false, t1l, p),
                 pl::ntt48_query(100000, 100000, false, t0l, p));
    }
    // radix (the parse cases at the bounds in base 2: no products; in base 10 their top products are past NTT48)
    {
        auto format = [&](const sbn4::format_shape &x) { pl::format_plan f; return pl::format_query(x, nullptr, lim, f); };
        auto parse = [&](const sbn4::parse_shape &x) { pl::parse_plan q; return pl::parse_query(x, nullptr, lim, q); };
        const auto exact = sbn4::radix_mode::exact;
        const uint64_t L = uint64_t(1) << 30, X = uint64_t(1) << 46, D = uint64_t(1) << 36;
        const int64_t Xs = int64_t(X);
        boundary(sp::limit_radix_limbs, format({10, L, 0, 0, exact}), format({10, L + 1, 0, 0, exact}));
        boundary(sp::limit_radix_exponent, format({10, 1, -Xs, 10, exact}), format({10, 1, -Xs - 1, 10, exact}));
        boundary(sp::limit_radix_exponent, parse({2, 1, 10, X}), parse({2, 1, 10, X + 1}));
        boundary(sp::limit_radix_digits, format({10, 1, -64, D, exact}), format({10, 1, -64, D + 1, exact}));
        boundary(sp::limit_radix_digits, parse({2, D, 0, 0}), parse({2, D + 1, 0, 0}));
        CHECK_MSG(reports(parse({10, D, 0, 0}), sp::limit_ntt48_root_order.id), "parse: 2^36 decimal digits past the products");
    }
    // series: the term's representation and convergence (series_facts_gate's cases), the terms
    {
        se::series_facts F{};
        auto lin = [](uint64_t a, int64_t b) { return se::linear_factor{a, b, 1, 0}; };
        const status ok = se::series_analyze(se::e_minus_one(), F);
        se::series_term t = se::e_minus_one();
        t.R.f[t.R.nf++] = lin(1, 1);   // R = k + 1, Q = k: no geometric decay
        boundary(sp::limit_series_divergent, ok, se::series_analyze(t, F));
        t = se::e_minus_one();
        t.Q.f[0] = lin(1, -3);   // k - 3 at k = 1
        boundary(sp::limit_series_positive, ok, se::series_analyze(t, F));
        t = se::e_minus_one();
        t.Q.c[t.Q.nc++] = se::prime_power{4, 1, 0};   // p = 4
        boundary(sp::limit_series_prime, ok, se::series_analyze(t, F));
        t = se::log2_binary();
        t.R.f[t.R.nf++] = lin(1, 0);   // a binary series with R != 1
        boundary(sp::limit_series_shape, se::series_analyze(se::log2_binary(), F), se::series_analyze(t, F));
        CHECK(se::series_analyze(se::chudnovsky(), F).ok());
        se::series_plan sp1;
        boundary(sp::limit_series_terms, se::series_query(F, 0x1p50, {}, {}, sp1), se::series_query(F, 0x1p51, {}, {}, sp1),
                 sp::limit_ntt48_root_order.id);   // (2^50 bits: past the products)
    }
    // constants and harmonic sums
    {
        const se::series_limits sl{};
        const se::series_switches sw{};
        auto cq = [&](se::constant_id id, int64_t leps) {
            auto p = std::make_unique<se::constant_plan>();   // (62 KB)
            return se::constant_query(id, leps, sl, sw, *p);
        };
        auto fq = [&](const se::constant_formula &f, int64_t leps) {
            auto p = std::make_unique<se::constant_plan>();
            return se::constant_query(f, leps, sl, sw, *p);
        };
        auto dq = [&](se::constant_id id, uint64_t digits) {
            auto p = std::make_unique<se::digits_plan>();
            return se::constant_digits_query(id, digits, sl, sw, *p);
        };
        const auto last = se::constant_id(se::constant_count - 1), past = se::constant_id(se::constant_count);
        boundary(sp::limit_constant_id, cq(last, -640), cq(past, -640));
        boundary(sp::limit_constant_id, dq(last, 100), dq(past, 100));
        bound(sp::limit_constant_id, se::constant_count - 1);
        const se::constant_formula lf = se::constant_of(se::constant_id::log2_machin);
        const int64_t P40 = int64_t(1) << 40;
        boundary(sp::limit_constant_precision, fq(lf, 0), fq(lf, 1));
        boundary(sp::limit_constant_precision, fq(lf, -P40), fq(lf, -P40 - 1), sp::limit_ntt48_root_order.id);
        se::constant_formula g = lf, h = lf;
        g.divisor = (uint64_t(1) << 63) - 1, h.divisor = uint64_t(1) << 63;
        boundary(sp::limit_constant_formula, fq(g, -640), fq(h, -640));
        h = lf, h.n = 0;
        CHECK(reports(fq(h, -640), sp::limit_constant_formula.id));
        // e^(2^39) - 1 (its sum's log2 0.72 * 2^40: its series then past the products), e^(2^40) - 1
        auto grows = [](uint32_t e) {
            se::constant_formula f{};
            f.kind = se::terminal::ratio, f.n = 1, f.coeff[0] = 1, f.divisor = 1, f.log2_value = 0x1p41;
            f.term[0] = se::e_minus_one();
            f.term[0].R.c[f.term[0].R.nc++] = se::prime_power{2, e, 0};   // term ratio R / Q = 2^e / k
            return f;
        };
        boundary(sp::limit_constant_magnitude, fq(grows(39), -640), fq(grows(40), -640), sp::limit_ntt48_root_order.id);
        auto hq = [&](uint64_t n, uint64_t terms, double bits) {
            auto p = std::make_unique<se::harmonic_plan>();
            return se::harmonic_query(n, terms, bits, sl, sw, *p);
        };
        boundary(sp::limit_harmonic_n, hq(uint64_t(1) << 30, 64, 64), hq(uint64_t(1) << 31, 64, 64));
        CHECK(reports(hq(0, 64, 64), sp::limit_harmonic_n.id));
        boundary(sp::limit_harmonic_odd, hq(65535, 64, 64), hq(65537, 64, 64));
        boundary(sp::limit_harmonic_terms, hq(5, 2, 64), hq(5, 1, 64));
        CHECK(reports(hq(5, uint64_t(1) << 32, 64), sp::limit_harmonic_terms.id));
        boundary(sp::limit_harmonic_bits, hq(5, 64, 64), hq(5, 64, 63.5));
        // gamma: Brent-McMillan's n from the precision (2^36 bits: n about 6e9)
        CHECK(reports(cq(se::constant_id::gamma, -(int64_t(1) << 36)), sp::limit_harmonic_n.id));
    }
    // composites past the product tier (3 2^30-limb halves: past NTT48's balanced 2.95e9-limb total): the product's
    // limit, not an abort; a short divisor's quotient of that length plans (its products short)
    {
        const size_t n = size_t(3) << 30;
        const unsigned P = sp::limit_ntt48_root_order.id;
        pl::div_plan dp;
        pl::sqrt_plan qp;
        pl::gcd_plan gp;
        pl::mulmid_plan mp;
        CHECK(reports(pl::div_query(2 * n, n, pl::residue_want::remainder, lim, dp), P));
        CHECK(pl::div_query(2 * n, 1000, pl::residue_want::remainder, lim, dp).ok());
        CHECK(reports(pl::sqrt_query(2 * n, pl::root_want::remainder, lim, qp), P));
        CHECK(reports(pl::gcd_query(n, n, lim, gp), P));
        CHECK(reports(pl::gcdext_query(n, n, 3, lim, gp), P));
        CHECK(reports(pl::jacobi_query(n, n, lim, gp), P));
        CHECK(reports(pl::gcd_query(size_t(1) << 61, size_t(1) << 61, lim, gp), P));   // (deeper than the levels hold)
        CHECK(reports(pl::mulmid_query(2 * n, n, lim, mp), P));
        const se::series_limits sl{};
        const se::series_switches sw{};
        auto cp = std::make_unique<se::constant_plan>();
        CHECK(reports(se::constant_query(se::constant_id::pi, -64 * int64_t(n), sl, sw, *cp), P));
        se::series_facts F{};
        CHECK(se::series_analyze(se::chudnovsky(), F).ok());
        auto spl = std::make_unique<se::series_plan>();
        CHECK(reports(se::series_query(F, 64.0 * double(n), sl, sw, *spl), P));
    }
    // log n: n >= 2
    {
        se::log_formula a, b;
        boundary(sp::limit_logn_argument, se::log_formula_query(2, a, b), se::log_formula_query(1, a, b));
    }
    // the polynomial sieve (polysieve_gate's cases) and the prime sieve's end
    {
        using sbn4::nt::linear_form;
        using sbn4::nt::poly_form;
        auto q = [&](const poly_form &f, uint64_t k0, uint64_t k1) {
            sbn4::nt::poly_sieve_plan p;
            return sbn4::nt::poly_sieve_query({&f, 1, k0, k1, 0}, {}, p);
        };
        const status ok = q(linear_form(6, 1), 1, 1000);
        boundary(sp::limit_poly_forms, ok, q(linear_form(1, 0), 5, 5));
        boundary(sp::limit_poly_magnitude, q(poly_form{{1, 0, 0, 0, 1}, 4, 0}, 0, uint64_t(1) << 15),
                 q(poly_form{{1, 0, 0, 0, 1}, 4, 0}, 0, uint64_t(1) << 20));
        boundary(sp::limit_poly_monotone, ok, q(poly_form{{2500 + 1, -100, 1, 0, 0}, 2, 0}, 0, 100));
        boundary(sp::limit_poly_positive, ok, q(linear_form(1, -5), 0, 10));
        boundary(sp::limit_poly_content, ok, q(linear_form(2, 4), 0, 10));
        sbn4::nt::prime_sieve_plan p;
        const uint64_t end = UINT64_MAX - (uint64_t(1) << 34);
        boundary(sp::limit_prime_sieve_end, sbn4::nt::prime_sieve_query(end - 1000, end, {}, p),
                 sbn4::nt::prime_sieve_query(end - 1000, end + 1, {}, p));
        bound(sp::limit_prime_sieve_end, int64_t(end));
    }
    // the fp routes' k (and their registered bounds)
    {
        auto k_limit = [&](const sp::limit &L, int64_t kmax, auto &&query) {
            bound(L, kmax);
            boundary(L, query(kmax), query(kmax + 1));
        };
        k_limit(sp::limit_fp_exp_limbs, pl::fp_exp_kmax(false), [&](int64_t k) { pl::fp_exp_plan p; return pl::fp_exp_query(k, false, lim, p); });
        k_limit(sp::limit_fp_expm1_limbs, pl::fp_exp_kmax(true), [&](int64_t k) { pl::fp_exp_plan p; return pl::fp_exp_query(k, true, lim, p); });
        k_limit(sp::limit_fp_log_limbs, pl::fp_log_kmax(), [&](int64_t k) { pl::fp_log_plan p; return pl::fp_log_query(k, false, lim, p); });
        k_limit(sp::limit_fp_trig_limbs, pl::fp_trig_kmax(), [&](int64_t k) { pl::fp_trig_plan p; return pl::fp_trig_query(k, pl::fp_trig_fn::sin, lim, p); });
        k_limit(sp::limit_fp_hyp_limbs, pl::fp_hyp_kmax(), [&](int64_t k) { pl::fp_hyp_plan p; return pl::fp_hyp_query(k, pl::fp_hyp_fn::sinh, lim, p); });
        // (an index past Newton's: exp and log; up to it: the cube root's and Newton's products, divisions and roots)
        k_limit(sp::limit_fp_root_limbs, pl::fp_root_kmax(),
                [&](int64_t k) { pl::fp_root_plan p; return pl::fp_root_query(k, pl::fp_root_newton_nmax + 1, lim, p); });
        k_limit(sp::limit_fp_root_newton_limbs, pl::fp_root_newton_kmax(), [&](int64_t k) { pl::fp_root_plan p; return pl::fp_root_query(k, 3, lim, p); });
        {
            pl::fp_root_plan p;
            CHECK(pl::fp_root_query(pl::fp_root_newton_kmax(), 1000, lim, p).ok() && p.route == uint8_t(pl::fp_root_route::newton));
            CHECK(pl::fp_root_query_route(pl::fp_root_kmax() + 1, 1000, pl::fp_root_route::exp_log, lim, p).c == sbn4::code::unsupported);
        }
        static const sbn4::core::limb half = sbn4::core::limb(1) << 63;
        const sbn4::fp::fx y{&half, 0, 1};   // y = 1/2: no integer limbs
        k_limit(sp::limit_fp_pow_limbs, pl::fp_pow_kmax(), [&](int64_t k) { pl::fp_pow_plan p; return pl::fp_pow_query(k, y, lim, p); });
    }
    // p(n): beyond the exp's range for exp(C) (fp_exp_limbs; n_max about 3.4e20, beyond 64 bits: no registered bound)
    {
        const unsigned __int128 nmax = sbn4::partitions::pn_n_max();
        sbn4::partitions::pn_plan p;
        // (the query just inside meters phase B's large terms, about 0.8 s at 3.4e20 natively: the sanitizers check the
        // refusal alone)
        if (!gate::asan && !gate::tsan)
            boundary(sp::limit_fp_exp_limbs, sbn4::partitions::pn_query(nmax, {}, p), sbn4::partitions::pn_query(nmax + 1, {}, p));
        else
            CHECK(reports(sbn4::partitions::pn_query(nmax + 1, {}, p), sp::limit_fp_exp_limbs.id));
    }
    // fp calls: sin's argument exponent, tan near a pole, pow beyond the format
    {
        std::vector<sbn4::core::limb> z(64);
        sbn4::fp::fxr r{};
        static const sbn4::core::limb one = 1;
        const int64_t top = int64_t(sbn4::core::fp::trig_max_exp);
        boundary(sp::limit_fp_trig_argument, sbn4::fp::sin(e, r, z.data(), {&one, top, 1}, 64 * (-2)),
                 sbn4::fp::sin(e, r, z.data(), {&one, top + 1, 1}, 64 * (-2)));
        bound(sp::limit_fp_trig_argument, top);
        // x = pi / 2 to 300 limbs, the pole about 2^-19200 away (past the S tier's k + 2 lz + 3 <= 510): tan to 2^-64
        // places it (k above the distance's limbs), tan to 2^16000 not (the planned route's k below them)
        std::vector<sbn4::core::limb> h(310), w(1024);
        static const sbn4::core::limb unit = 1;
        sbn4::fp::fxr hp{};
        CHECK(sbn4::fp::atan2(e, hp, h.data(), {&unit, 1, 1}, {nullptr, 0, 0}, -64 * 300).ok());
        const sbn4::fp::fx near_pole{h.data(), hp.e, hp.ns};
        boundary(sp::limit_fp_tan_pole, sbn4::fp::tan(e, r, w.data(), near_pole, -64),
                 sbn4::fp::tan(e, r, w.data(), near_pole, 64 * 250));
        static const sbn4::core::limb big = sbn4::core::limb(1) << 62, ybig = 4;
        boundary(sp::limit_fp_pow_format, sbn4::fp::pow(e, r, z.data(), {&big, 1, 1}, {&ybig, 1, 1}, -64),
                 sbn4::fp::pow(e, r, z.data(), {&big, 1, 1}, {&big, 1, 1}, -64));
        // exp, expm1, sinh, cosh beyond the format (owner 2026-11-07): at the coarsest leps the need is 1 or 2 limbs, so
        // the top alone decides: t the largest x in [1, B) whose exp_top is the format's bound (binary search; exp_top
        // is monotone in x), t + 1 past it
        sbn4::core::limb lo = sbn4::core::limb(1) << 59, hi = sbn4::core::limb(1) << 62;
        auto top_of = [](sbn4::core::limb t) { return sbn4::fp::exp_top({&t, 1, 1}); };
        CHECK(top_of(lo) <= sbn4::fp::max_exponent && top_of(hi) > sbn4::fp::max_exponent);
        while (hi - lo > 1) {
            const sbn4::core::limb mid = lo + (hi - lo) / 2;
            (top_of(mid) <= sbn4::fp::max_exponent ? lo : hi) = mid;
        }
        static sbn4::core::limb t_in, t_out;
        t_in = lo, t_out = hi;
        const int64_t coarse = sbn4::fp::max_leps;
        boundary(sp::limit_fp_exp_format, sbn4::fp::exp(e, r, z.data(), {&t_in, 1, 1}, coarse),
                 sbn4::fp::exp(e, r, z.data(), {&t_out, 1, 1}, coarse));
        CHECK(reports(sbn4::fp::expm1(e, r, z.data(), {&t_out, 1, 1}, coarse), sp::limit_fp_exp_format.id) &&
              sbn4::fp::expm1(e, r, z.data(), {&t_in, 1, 1}, coarse).ok());
        boundary(sp::limit_fp_hyp_format, sbn4::fp::sinh(e, r, z.data(), {&t_in, 1, 1}, coarse),
                 sbn4::fp::sinh(e, r, z.data(), {&t_out, 1, 1}, coarse));
        CHECK(reports(sbn4::fp::cosh(e, r, z.data(), {&t_out, 1, 1}, coarse), sp::limit_fp_hyp_format.id) &&
              sbn4::fp::cosh(e, r, z.data(), {&t_in, 1, 1}, coarse).ok());
    }
    // the exp and trig bases
    {
        const se::series_limits sl{};
        se::exp_basis_plan ep;
        se::trig_basis_plan tp;
        const unsigned NM = pl::fp_exp_basis_primes_max;
        boundary(sp::limit_exp_basis_primes, se::exp_basis_query(NM, 5000, sl, ep), se::exp_basis_query(NM + 1, 5000, sl, ep));
        bound(sp::limit_exp_basis_primes, NM);
        boundary(sp::limit_exp_basis_limbs, se::exp_basis_query(13, pl::fp_exp_basis_kmax(), sl, ep),
                 se::exp_basis_query(13, pl::fp_exp_basis_kmax() + 1, sl, ep));
        bound(sp::limit_exp_basis_limbs, pl::fp_exp_basis_kmax());
        boundary(sp::limit_trig_basis_primes, se::trig_basis_query(NM, 5000, sl, tp), se::trig_basis_query(NM + 1, 5000, sl, tp));
        bound(sp::limit_trig_basis_primes, NM);
        boundary(sp::limit_trig_basis_limbs, se::trig_basis_query(13, pl::fp_trig_kmax(), sl, tp),
                 se::trig_basis_query(13, pl::fp_trig_kmax() + 1, sl, tp));
        bound(sp::limit_trig_basis_limbs, pl::fp_trig_kmax());
    }

    // Bernoulli numbers and the Gamma family: the table's n, a context's p, x for log|Gamma| (2^60) and for Gamma, 1/Gamma
    // (2^54: the value's exponent), each just inside and at the bound (the calls at relative 64 bits)
    {
        namespace sx = sbn4::special;
        sx::bernoulli_plan bp;
        const uint64_t NB = sx::bernoulli_max_n;
        boundary(sp::limit_bernoulli_n, sx::bernoulli_query(NB, NB, {}, bp), sx::bernoulli_query(NB + 2, NB + 2, {}, bp));
        bound(sp::limit_bernoulli_n, NB);
        sx::gamma_ctx_plan gp;
        boundary(sp::limit_gamma_p, sx::gamma_ctx_query(sx::gamma_max_p, {}, gp), sx::gamma_ctx_query(sx::gamma_max_p + 1, {}, gp));
        bound(sp::limit_gamma_p, uint64_t(sx::gamma_max_p));
        std::vector<sbn4::core::limb> z(64);
        sbn4::fp::fxr r{};
        static const sbn4::core::limb x60i = (sbn4::core::limb(1) << 60) - 1, x60o = sbn4::core::limb(1) << 60;
        static const sbn4::core::limb x54i = (sbn4::core::limb(1) << 54) - 1, x54o = sbn4::core::limb(1) << 54;
        auto call = [&](sbn4::core::limb v, sx::gamma_fn fn) {
            const sbn4::fp::fx x{&v, 1, 1};
            const double lg = std::lgamma(double(v)) / 0.6931471805599453;   // log2 Gamma(x)
            const double lf = fn == sx::gamma_fn::lgamma ? std::log2(lg * 0.6931471805599453) : fn == sx::gamma_fn::gamma ? lg : -lg;
            return sx::gamma_call(e, r, z.data(), x, int64_t(std::floor(lf)) - 64, fn);
        };
        boundary(sp::limit_gamma_x, call(x60i, sx::gamma_fn::lgamma), call(x60o, sx::gamma_fn::lgamma));
        bound(sp::limit_gamma_x, x60i);
        boundary(sp::limit_gamma_xv, call(x54i, sx::gamma_fn::gamma), call(x54o, sx::gamma_fn::gamma));
        CHECK(call(x54i, sx::gamma_fn::rgamma).ok() && reports(call(x54o, sx::gamma_fn::rgamma), sp::limit_gamma_xv.id));
        CHECK(call(x54o, sx::gamma_fn::lgamma).ok());
        bound(sp::limit_gamma_xv, x54i);
    }

    // every registered limit: a case, or a precondition, or a reason above
    unsigned unreached = 0;
    for (const sp::limit *L : sp::limits) {
        if (L->kind == sp::limit_kind::precondition) continue;
        bool listed = false;
        for (const unreachable &u : no_case) listed |= u.id == L->id;
        unreached += listed;
        CHECK_MSG(covered.count(L->id) || listed, "limit %u %s: no boundary case and no reason", L->id, L->name);
        CHECK_MSG(!(covered.count(L->id) && listed), "limit %u %s: has a case, yet listed unreachable", L->id, L->name);
    }
    std::printf("limits_gate: %zu limits with boundary cases, %u unreachable (listed), %.2f s\n", covered.size(), unreached,
                gate::seconds() - t0);
    return gate::finish("limits_gate");
}
