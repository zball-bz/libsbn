// R2 quote probe (README.md here): every plan family's query on a grid, team widths 1, 2, 4, 8, 16: one line per query,
// "family arg w : code frame_bytes plan-hash | code needed" (the second pair: the same query at a limit of one byte). The
// integer plans (mul, sqr, mulmid, div 3 wants, sqrt 3 wants, gcd, gcdext, jacobi, format, parse) at 1/4-octave sizes to
// 2^22 limbs; the fp families as bench/runs/2026-11-11_expm1_plan/quotes.cpp at k 1 .. 64, then k += k / 16 to 20000; the
// constants (pi, e: value and digits), Chudnovsky's series, the harmonic sums at 2^6 .. 2^24 bits; the prime and
// polynomial sieves, p(n), Bernoulli, Gamma's context. Then team_storage_bytes per width and stack size (which R2 changes
// by design: a guard per worker). Linked against the old and the new archive; cmp.py compares.
#include "nt/poly_sieve.hpp"
#include "nt/prime_sieve.hpp"
#include "partitions/pn.hpp"
#include "plan/div.hpp"
#include "plan/fexp.hpp"
#include "plan/fhyp.hpp"
#include "plan/flog.hpp"
#include "plan/fp.hpp"
#include "plan/fpow.hpp"
#include "plan/ftrig.hpp"
#include "plan/gcd.hpp"
#include "plan/mul.hpp"
#include "plan/mulmid.hpp"
#include "plan/radix.hpp"
#include "plan/sqrt.hpp"
#include "series/catalog.hpp"
#include "series/constant.hpp"
#include "series/harmonic.hpp"
#include "series/plan.hpp"
#include "special/bernoulli.hpp"
#include "special/gamma.hpp"
#include "team/team.hpp"
#include <cstdio>
#include <memory>

namespace pl = sbn4::plan;
namespace se = sbn4::series;
using sbn4::fp::fx;
using sbn4::fp::limb;

namespace {
template <class P> uint64_t bytes_hash(const P &p) {
    const unsigned char *b = reinterpret_cast<const unsigned char *>(&p);
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < sizeof p; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}
// q(memory_limit, plan&) -> status; the plan's frame from fb(plan)
template <class P, class Q, class F> void line(const char *fam, const char *arg, unsigned w, Q &&q, F &&fb) {
    auto p = std::make_unique<P>(), p1 = std::make_unique<P>();
    std::memset(static_cast<void *>(p.get()), 0, sizeof(P)), std::memset(static_cast<void *>(p1.get()), 0, sizeof(P));
    const sbn4::status s = q(uint64_t(0), *p), s1 = q(uint64_t(1), *p1);
    std::printf("%s %s w %u : %d %llu %016llx | %d %llu\n", fam, arg, w, int(s.c), (unsigned long long)(s.ok() ? fb(*p) : 0),
                (unsigned long long)(s.ok() ? bytes_hash(*p) : 0), int(s1.c), (unsigned long long)s1.needed);
}
template <class P> uint64_t frame_of(const P &p) { return p.frame_bytes; }
std::string num(uint64_t x) { return std::to_string(x); }
}  // namespace

int main() {
    const unsigned W[] = {1, 2, 4, 8, 16};
    for (unsigned w : W) {
        for (double s = 1; s <= double(1 << 22) * 1.0001; s *= 1.189207115) {
            const size_t n = size_t(s + 0.5);
            const std::string a = num(n);
            const auto lim = [w](uint64_t m) { return pl::mul_limits{m, w}; };
            line<pl::mul_plan>("mul", a.c_str(), w, [&](uint64_t m, pl::mul_plan &p) { return pl::mul_query(n, n, false, lim(m), p); },
                               frame_of<pl::mul_plan>);
            line<pl::mul_plan>("sqr", a.c_str(), w, [&](uint64_t m, pl::mul_plan &p) { return pl::mul_query(n, n, true, lim(m), p); },
                               frame_of<pl::mul_plan>);
            line<pl::mul_plan>("mul_unbal", a.c_str(), w,
                               [&](uint64_t m, pl::mul_plan &p) { return pl::mul_query(4 * n, n, false, lim(m), p); }, frame_of<pl::mul_plan>);
            line<pl::mulmid_plan>("mulmid", a.c_str(), w, [&](uint64_t m, pl::mulmid_plan &p) { return pl::mulmid_query(2 * n, n, lim(m), p); },
                                  frame_of<pl::mulmid_plan>);
            for (int r = 0; r < 3; ++r) {
                const std::string ar = a + "/" + num(r);
                line<pl::div_plan>("div", ar.c_str(), w,
                                   [&](uint64_t m, pl::div_plan &p) { return pl::div_query(2 * n, n, pl::residue_want(r), lim(m), p); },
                                   frame_of<pl::div_plan>);
                line<pl::sqrt_plan>("sqrt", ar.c_str(), w,
                                    [&](uint64_t m, pl::sqrt_plan &p) { return pl::sqrt_query(2 * n, pl::root_want(r), lim(m), p); },
                                    frame_of<pl::sqrt_plan>);
            }
            line<pl::gcd_plan>("gcd", a.c_str(), w, [&](uint64_t m, pl::gcd_plan &p) { return pl::gcd_query(n, n, lim(m), p); },
                               frame_of<pl::gcd_plan>);
            line<pl::gcd_plan>("gcdext", a.c_str(), w,
                               [&](uint64_t m, pl::gcd_plan &p) { return pl::gcdext_query(n, n, pl::gcdext_x | pl::gcdext_y, lim(m), p); },
                               frame_of<pl::gcd_plan>);
            line<pl::gcd_plan>("jacobi", a.c_str(), w, [&](uint64_t m, pl::gcd_plan &p) { return pl::jacobi_query(n, n, lim(m), p); },
                               frame_of<pl::gcd_plan>);
            line<pl::format_plan>("format", a.c_str(), w,
                                  [&](uint64_t m, pl::format_plan &p) {
                                      return pl::format_query({10, n, 0, 0, pl::radix_mode::exact}, nullptr, lim(m), p);
                                  },
                                  frame_of<pl::format_plan>);
            line<pl::parse_plan>("parse", a.c_str(), w,
                                 [&](uint64_t m, pl::parse_plan &p) { return pl::parse_query({10, 19 * n, 0, 0}, nullptr, lim(m), p); },
                                 frame_of<pl::parse_plan>);
        }
        static const limb y25[2] = {limb(1) << 63, 2};
        const fx y{y25, 1, 2};
        for (int64_t k = 1; k <= 20000; k += k < 64 ? 1 : k / 16) {
            const auto lim = [w](uint64_t m) { return pl::mul_limits{m, w}; };
            const std::string a = num(uint64_t(k));
            for (int m1 = 0; m1 < 2; ++m1) {
                const std::string am = a + "/" + num(m1);
                line<pl::fp_exp_plan>("exp", am.c_str(), w, [&](uint64_t m, pl::fp_exp_plan &p) { return pl::fp_exp_query(k, m1, lim(m), p); },
                                      frame_of<pl::fp_exp_plan>);
                line<pl::fp_log_plan>("log", am.c_str(), w, [&](uint64_t m, pl::fp_log_plan &p) { return pl::fp_log_query(k, m1, lim(m), p); },
                                      frame_of<pl::fp_log_plan>);
            }
            for (int f = 0; f < 7; ++f)
                line<pl::fp_trig_plan>("trig", (a + "/" + num(f)).c_str(), w,
                                       [&](uint64_t m, pl::fp_trig_plan &p) { return pl::fp_trig_query(k, pl::fp_trig_fn(f), lim(m), p); },
                                       frame_of<pl::fp_trig_plan>);
            for (int f = 0; f < 6; ++f)
                line<pl::fp_hyp_plan>("hyp", (a + "/" + num(f)).c_str(), w,
                                      [&](uint64_t m, pl::fp_hyp_plan &p) { return pl::fp_hyp_query(k, pl::fp_hyp_fn(f), lim(m), p); },
                                      frame_of<pl::fp_hyp_plan>);
            line<pl::fp_plan>("inv", a.c_str(), w, [&](uint64_t m, pl::fp_plan &p) { return pl::fp_inv_query(k, k, lim(m), p); }, frame_of<pl::fp_plan>);
            line<pl::fp_plan>("fdiv", a.c_str(), w, [&](uint64_t m, pl::fp_plan &p) { return pl::fp_div_query(k, k, lim(m), p); }, frame_of<pl::fp_plan>);
            line<pl::fp_plan>("fsqrt", a.c_str(), w, [&](uint64_t m, pl::fp_plan &p) { return pl::fp_sqrt_query(k, k, lim(m), p); }, frame_of<pl::fp_plan>);
            line<pl::fp_plan>("rsqrt", a.c_str(), w, [&](uint64_t m, pl::fp_plan &p) { return pl::fp_rsqrt_query(k, k, lim(m), p); }, frame_of<pl::fp_plan>);
            line<pl::fp_plan>("cbrt", a.c_str(), w, [&](uint64_t m, pl::fp_plan &p) { return pl::fp_cbrt_query(k, k, lim(m), p); }, frame_of<pl::fp_plan>);
            line<pl::fp_plan>("fmul", a.c_str(), w,
                              [&](uint64_t m, pl::fp_plan &p) { return pl::fp_mul_query(sbn4::fp::mulshape{k, k, k, false}, false, lim(m), p); },
                              frame_of<pl::fp_plan>);
            line<pl::fp_root_plan>("root", a.c_str(), w, [&](uint64_t m, pl::fp_root_plan &p) { return pl::fp_root_query(k, 5, lim(m), p); },
                                   frame_of<pl::fp_root_plan>);
            line<pl::fp_pow_plan>("pow", a.c_str(), w, [&](uint64_t m, pl::fp_pow_plan &p) { return pl::fp_pow_query(k, y, lim(m), p); },
                                  frame_of<pl::fp_pow_plan>);
        }
        for (int lb = 6; lb <= 24; ++lb) {
            const uint64_t bits = uint64_t(1) << lb;
            const std::string a = num(bits);
            const auto sl = [w](uint64_t m) { return se::series_limits{m, w}; };
            for (auto id : {se::constant_id::pi, se::constant_id::e}) {
                const std::string ai = a + "/" + num(unsigned(id));
                line<se::constant_plan>("constant", ai.c_str(), w,
                                        [&](uint64_t m, se::constant_plan &p) { return se::constant_query(id, -int64_t(bits), sl(m), {}, p); },
                                        frame_of<se::constant_plan>);
                line<se::digits_plan>("digits", ai.c_str(), w,
                                      [&](uint64_t m, se::digits_plan &p) { return se::constant_digits_query(id, bits * 3 / 10, sl(m), {}, p); },
                                      frame_of<se::digits_plan>);
            }
            se::series_facts F;
            if (se::series_analyze(se::chudnovsky(), F).ok())
                line<se::series_plan>("series", a.c_str(), w,
                                      [&](uint64_t m, se::series_plan &p) { return se::series_query(F, double(bits), sl(m), {}, p); },
                                      frame_of<se::series_plan>);
            uint64_t h = 16;
            while (h < bits / 11) h *= 2;
            line<se::harmonic_plan>("harmonic", a.c_str(), w,
                                    [&](uint64_t m, se::harmonic_plan &p) {
                                        return se::harmonic_query(h, se::harmonic_terms(h, double(bits)), double(bits), sl(m), {}, p);
                                    },
                                    frame_of<se::harmonic_plan>);
            line<sbn4::special::gamma_ctx_plan>("gamma_ctx", a.c_str(), w,
                                                [&](uint64_t m, sbn4::special::gamma_ctx_plan &p) {
                                                    return sbn4::special::gamma_ctx_query(int64_t(bits), {m, w}, p);
                                                },
                                                frame_of<sbn4::special::gamma_ctx_plan>);
        }
        for (int lb = 10; lb <= 30; lb += 2) {
            const uint64_t a0 = uint64_t(1) << 40, span = uint64_t(1) << lb;
            const std::string a = num(span);
            line<sbn4::nt::prime_sieve_plan>("prime_sieve", a.c_str(), w,
                                             [&](uint64_t m, sbn4::nt::prime_sieve_plan &p) {
                                                 return sbn4::nt::prime_sieve_query(a0, a0 + span, {m, w}, p);
                                             },
                                             frame_of<sbn4::nt::prime_sieve_plan>);
            sbn4::nt::poly_form f[2] = {sbn4::nt::linear_form(6, 1), sbn4::nt::linear_form(6, 5)};
            const sbn4::nt::poly_sieve_spec spec{f, 2, 1, 1 + span, 0};
            line<sbn4::nt::poly_sieve_plan>("poly_sieve", a.c_str(), w,
                                            [&](uint64_t m, sbn4::nt::poly_sieve_plan &p) { return sbn4::nt::poly_sieve_query(spec, {m, w}, p); },
                                            [](const sbn4::nt::poly_sieve_plan &p) { return p.table_bytes + p.prepare_bytes; });
        }
        for (uint64_t n = 1000; n <= 100000000; n *= 10)
            line<sbn4::partitions::pn_plan>("pn", num(n).c_str(), w,
                                            [&](uint64_t m, sbn4::partitions::pn_plan &p) { return sbn4::partitions::pn_query(n, {m, w, 0}, p); },
                                            frame_of<sbn4::partitions::pn_plan>);
        for (uint64_t hi = 2; hi <= 32768; hi *= 4)
            line<sbn4::special::bernoulli_plan>("bernoulli", num(hi).c_str(), w,
                                                [&](uint64_t m, sbn4::special::bernoulli_plan &p) {
                                                    return sbn4::special::bernoulli_query(0, hi, {m, w}, p);
                                                },
                                                frame_of<sbn4::special::bernoulli_plan>);
    }
    for (unsigned w : W)
        for (size_t sb : {size_t(64) << 10, size_t(256) << 10, size_t(1) << 20}) {
            sbn4::team_options o;
            o.width = w;
            o.stack_bytes = sb;
            std::printf("team_storage_bytes w %u stack %zu : %zu\n", w, sb, sbn4::team_storage_bytes(o));
        }
}
