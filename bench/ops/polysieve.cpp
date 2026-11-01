// SPDX-License-Identifier: LGPL-3.0-or-later
// libsbn v4 polynomial value sieve adapter for the bh perfrun-v2 driver protocol (bench/perf; docs/design/sieve.md
// section 5): operation polysieve = the factorizations of k, 6k - 5, 2k - 1, 6k - 1 (the Chudnovsky terms' factors,
// bh's forms chud4) at the terms k = 1 .. x (bh's terms, the request's n), protocol fresh_operation (every timed call
// is one complete computation), each consumed into a checksum: the sum over the values of sum p e over their
// factorization p^e (the cofactor a prime of its own):
//   v4.polysieve  sbn4::sieve::poly_sieve_query + poly_sieve_prepare + poly_sieve_run on the region's value stack and
//                 the process team's first `workers` ranks (the exec made once before timing)
//   ref.spf       a smallest-prime-factor table over [0, the largest value] (uint32 per number, in the region), then
//                 each value by its table entries; serial
//   ref.trial     trial division of each value by the primes up to its square root (a plain sieve of them per call);
//                 serial
// The check: per point, outside the timed window, the implementation's checksum equals the v4 sieve's (computed once
// at initialization; the references are independent algorithms).
#include "../perf/perf.hpp"
#include "region/region.hpp"
#include "sieve/poly_sieve.hpp"
#include "sieve/word.hpp"
#include "team/team.hpp"
#include <optional>
#include <string>
#include <vector>

namespace perf {

namespace {

constexpr uint64_t region_bytes = uint64_t(2) << 30;
using namespace sbn4::sieve;

const poly_form chud4[4] = {linear_form(1, 0), linear_form(6, -5), linear_form(2, -1), linear_form(6, -1)};

struct alignas(64) rank_sum {
    uint64_t s = 0;
};
struct run_ctx {
    rank_sum r[64];
};
void visit(void *ctx, unsigned rank, const poly_chunk &ch) {
    auto &c = *static_cast<run_ctx *>(ctx);
    uint64_t s = 0;
    for (uint32_t j = 0; j < ch.terms; ++j)
        for (uint32_t i = 0; i < ch.forms; ++i) {
            const uint64_t cof = poly_cofactor(ch, j, i);
            s += cof > 1 ? cof : 0;
            for (unsigned t = 0; t < poly_count(ch, j, i); ++t) s += uint64_t(poly_prime(ch, j, i, t)) * poly_exponent(ch, j, i, t);
        }
    c.r[rank].s += s;
}
uint64_t value(unsigned i, uint64_t k) { return uint64_t(chud4[i].c[1]) * k + uint64_t(chud4[i].c[0]); }

struct Polysieve : Case {
    const uint64_t x;
    sbn4::region reg;
    std::optional<sbn4::exec> ex;
    uint64_t want = 0, got = 0;

    poly_sieve_spec spec() const { return {chud4, 4, 1, 1 + x, 0}; }
    uint64_t largest() const { return 6 * x - 1; }

    uint64_t run_v4() {
        poly_sieve_plan p{};
        if (!poly_sieve_query(spec(), {region_bytes, request.workers}, p).ok()) fail("v4.polysieve refused");
        sbn4::frame &st = ex->stack;
        sbn4::frame_scope scope(st);
        void *table = st.take(p.table_bytes, 64);
        poly_roots roots;
        {
            sbn4::frame_scope s2(st);
            sbn4::frame f = st.sub(p.prepare_bytes, 64);
            roots = poly_sieve_prepare(p, sbn4::exec{f, ex->team}, table);
        }
        sbn4::frame g = st.sub(p.frame_bytes, 64);
        run_ctx c;
        poly_sieve_run(p, roots, sbn4::exec{g, ex->team}, visit, &c);
        uint64_t s = 0;
        for (const auto &r : c.r) s += r.s;
        return s;
    }
    uint64_t run_spf() {
        const uint64_t L = largest();
        sbn4::frame &st = ex->stack;
        sbn4::frame_scope scope(st);
        auto *spf = static_cast<uint32_t *>(st.take((L + 1) * 4, 64));
        std::memset(spf, 0, (L + 1) * 4);
        for (uint64_t i = 2; i <= L; ++i)
            if (!spf[i])
                for (uint64_t j = i; j <= L; j += i)
                    if (!spf[j]) spf[j] = uint32_t(i);
        uint64_t s = 0;
        for (uint64_t k = 1; k <= x; ++k)
            for (unsigned i = 0; i < 4; ++i) {
                uint64_t v = value(i, k);
                while (v > 1) {
                    const uint32_t q = spf[v];
                    do v /= q, s += q;
                    while (v % q == 0);
                }
            }
        return s;
    }
    uint64_t run_trial() {
        const uint64_t P = isqrt(largest());
        sbn4::frame &st = ex->stack;
        sbn4::frame_scope scope(st);
        auto *comp = static_cast<uint8_t *>(st.take(P + 1, 64));
        auto *pr = static_cast<uint32_t *>(st.take((P / 2 + 2) * 4, 64));
        std::memset(comp, 0, P + 1);
        uint64_t np = 0;
        for (uint64_t i = 2; i <= P; ++i)
            if (!comp[i]) {
                pr[np++] = uint32_t(i);
                for (uint64_t j = i * i; j <= P; j += i) comp[j] = 1;
            }
        uint64_t s = 0;
        for (uint64_t k = 1; k <= x; ++k)
            for (unsigned i = 0; i < 4; ++i) {
                uint64_t v = value(i, k);
                for (uint64_t t = 0; t < np; ++t) {
                    const uint64_t q = pr[t];
                    if (q * q > v) break;
                    if (v % q == 0) do v /= q, s += q;
                        while (v % q == 0);
                }
                s += v > 1 ? v : 0;
            }
        return s;
    }
    static void batch_v4(void *p, size_t calls) {
        auto &c = *static_cast<Polysieve *>(p);
        for (size_t i = 0; i < calls; ++i) c.got = c.run_v4();
    }
    static void batch_spf(void *p, size_t calls) {
        auto &c = *static_cast<Polysieve *>(p);
        for (size_t i = 0; i < calls; ++i) c.got = c.run_spf();
    }
    static void batch_trial(void *p, size_t calls) {
        auto &c = *static_cast<Polysieve *>(p);
        for (size_t i = 0; i < calls; ++i) c.got = c.run_trial();
    }

    explicit Polysieve(const Request &r) : Case(r), x(r.n) {
        for (const auto &sel : r.selections) {
            Job j;
            j.selection = sel;
            j.context = this;
            auto &a = j.admission;
            a.implementation = sel.name;
            a.output = 8;
            if (x < 1) {
                a.status = "unsupported", a.reason = "no terms";
            } else if (sel.name == "v4.polysieve") {
                j.batch = batch_v4;
                poly_sieve_plan p{};
                if (!poly_sieve_query(spec(), {region_bytes, r.workers}, p).ok()) {
                    a.status = "unsupported";
                    a.reason = "the query refused within the driver's region";
                }
                a.storage = p.table_bytes + p.prepare_bytes + p.frame_bytes;
                a.geometry = "{\"algorithm\":\"poly_sieve\",\"forms\":\"chud4\",\"prime_bound\":" + std::to_string(p.prime_bound) +
                             ",\"chunk_terms\":" + std::to_string(p.chunk_terms) + ",\"ranks\":" + std::to_string(p.width) + "}";
            } else if (sel.name == "ref.spf" || sel.name == "ref.trial") {
                const bool spf = sel.name == "ref.spf";
                j.batch = spf ? batch_spf : batch_trial;
                a.storage = spf ? (largest() + 1) * 4 + 64 : isqrt(largest()) * 3 + 256;
                if (r.workers > 1) a.status = "unsupported", a.reason = "a serial reference";
                else if (a.storage > region_bytes / 4 * 3) a.status = "unsupported", a.reason = "the table exceeds the driver's region";
                a.geometry = spf ? "{\"algorithm\":\"spf_table\"}" : "{\"algorithm\":\"trial_division\"}";
            } else {
                a.status = "unsupported";
                a.reason = "unknown implementation for this operation";
            }
            jobs.push_back(j);
        }
    }
    void initialize() override {
        if (!reg.create([] {
                sbn4::region_options o;
                o.bytes = region_bytes;
                return o;
            }()).ok())
            fail("polysieve region");
        sbn4::team *tm = request.workers > 1 ? process_team() : nullptr;
        if (request.workers > 1 && (!tm || sbn4::team_width(tm) < request.workers))
            fail("polysieve team not prepared for the request's width", request.workers, tm ? sbn4::team_width(tm) : 0);
        ex.emplace(sbn4::exec{reg.stack(), sbn4::team_view{tm, 0, tm ? request.workers : 1u}});
        want = run_v4();   // the reference value, outside timing
        // a reference that is requested here must agree
        for (const auto &j : jobs) {
            if (j.admission.status != "ok") continue;
            if (j.admission.implementation == "ref.spf" && run_spf() != want) fail("polysieve: the sieve and the spf table disagree");
            if (j.admission.implementation == "ref.trial" && run_trial() != want) fail("polysieve: the sieve and trial division disagree");
        }
    }
    void poison() override { got = ~uint64_t(0); }
    bool verify() override { return got == want; }
    U output_fingerprint() const override { return got; }
    U input_fingerprint() const override { return hash(&x, sizeof x); }
};

}  // namespace

std::unique_ptr<Case> make_case(const Request &r) {
    return r.operation == "polysieve" ? std::make_unique<Polysieve>(r) : nullptr;
}

const char *registry() {
    return "{\"adapter\":\"polysieve-v4\",\"operations\":[\"polysieve\"],\"protocols\":[\"fresh_operation\"],"
           "\"implementations\":[\"v4.polysieve\",\"ref.spf\",\"ref.trial\"]}";
}

}  // namespace perf
