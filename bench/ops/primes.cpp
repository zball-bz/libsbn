// SPDX-License-Identifier: LGPL-3.0-or-later
// libsbn v4 prime sieve adapter for the bh perfrun-v2 driver protocol (bench/perf; docs/design/sieve.md): operation
// primes = the number of primes below x (bh's x, the request's n), protocol fresh_operation (every timed call is one
// complete library call):
//   v4.primes         sbn4::sieve::prime_sieve_query + prime_sieve_count on the region's value stack and the
//                     process team's first `workers` ranks (the exec made once before timing)
//   primesieve.count  primesieve_count_primes(0, x - 1): primesieve 12.12 (the system's libprimesieve.so.12; its C API
//                     declared here), primesieve_set_num_threads(workers); with workers > 1 the calling thread takes the
//                     driver's CPUs (SBN_PERF_CPUS) for the batch, so the threads primesieve starts in each call inherit
//                     them (the controller is pinned to one CPU); it allocates, so its samples are not allocation-free
// The check: per point, outside the timed window, both counts agree (two independent sieves); after every sample the
// count.
#include "../perf/perf.hpp"
#include "region/region.hpp"
#include "sieve/prime_sieve.hpp"
#include "team/team.hpp"
#include <cstring>
#include <optional>
#include <sched.h>
#include <sstream>
#include <string>
#include <vector>

extern "C" uint64_t primesieve_count_primes(uint64_t start, uint64_t stop);
extern "C" void primesieve_set_num_threads(int threads);

namespace perf {

namespace {

constexpr uint64_t region_bytes = uint64_t(2) << 30;

struct Primes : Case {
    const uint64_t x;
    sbn4::region reg;
    std::optional<sbn4::exec> ex;
    uint64_t want = 0, got = 0;
    cpu_set_t driver_cpus{}, pinned{};
    bool spread = false;   // primesieve with threads: the batch runs on the driver's CPUs

    static void batch_v4(void *p, size_t calls) {
        auto &c = *static_cast<Primes *>(p);
        for (size_t i = 0; i < calls; ++i) {
            sbn4::sieve::prime_sieve_plan plan{};
            const sbn4::status s = sbn4::sieve::prime_sieve_query(0, c.x, {region_bytes, c.request.workers}, plan);
            if (!s.ok()) fail("v4.primes refused", s.needed, s.limit);
            c.got = sbn4::sieve::prime_sieve_count(plan, *c.ex);
        }
    }
    static void batch_primesieve(void *p, size_t calls) {
        auto &c = *static_cast<Primes *>(p);
        if (c.spread) sched_setaffinity(0, sizeof c.driver_cpus, &c.driver_cpus);
        for (size_t i = 0; i < calls; ++i) c.got = c.x ? primesieve_count_primes(0, c.x - 1) : 0;
        if (c.spread) sched_setaffinity(0, sizeof c.pinned, &c.pinned);
    }

    explicit Primes(const Request &r) : Case(r), x(r.n) {
        for (const auto &sel : r.selections) {
            Job j;
            j.selection = sel;
            j.context = this;
            auto &a = j.admission;
            a.implementation = sel.name;
            a.output = 8;
            if (sel.name == "v4.primes") {
                j.batch = batch_v4;
                sbn4::sieve::prime_sieve_plan plan{};
                if (!sbn4::sieve::prime_sieve_query(0, x, {region_bytes, r.workers}, plan).ok()) {
                    a.status = "unsupported";
                    a.reason = "the query refused within the driver's region";
                }
                a.storage = plan.frame_bytes;
                a.geometry = "{\"algorithm\":\"segmented_eratosthenes\",\"frame_bytes\":" + std::to_string(plan.frame_bytes) +
                             ",\"segment_bytes\":" + std::to_string(plan.segment_bytes) + ",\"ranks\":" +
                             std::to_string(plan.width) + "}";
            } else if (sel.name == "primesieve.count") {
                j.batch = batch_primesieve;
                a.allocation_free = false;
                a.geometry = "{\"algorithm\":\"primesieve\",\"version\":\"12.12\",\"threads\":" + std::to_string(r.workers) + "}";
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
            fail("primes region");
        sbn4::team *tm = request.workers > 1 ? process_team() : nullptr;
        if (request.workers > 1 && (!tm || sbn4::team_width(tm) < request.workers))
            fail("primes team not prepared for the request's width", request.workers, tm ? sbn4::team_width(tm) : 0);
        ex.emplace(sbn4::exec{reg.stack(), sbn4::team_view{tm, 0, tm ? request.workers : 1u}});
        primesieve_set_num_threads(int(request.workers));
        if (sched_getaffinity(0, sizeof pinned, &pinned)) fail("primes affinity");
        CPU_ZERO(&driver_cpus);
        if (request.workers > 1) {
            std::istringstream in(std::getenv("SBN_PERF_CPUS") ? std::getenv("SBN_PERF_CPUS") : "");
            std::string item;
            while (std::getline(in, item, ',')) CPU_SET(std::atoi(item.c_str()), &driver_cpus);
            spread = CPU_COUNT(&driver_cpus) > 1;
        }
        // the reference: both sieves, outside timing
        sbn4::sieve::prime_sieve_plan plan{};
        if (!sbn4::sieve::prime_sieve_query(0, x, {region_bytes, request.workers}, plan).ok()) fail("primes reference query");
        want = sbn4::sieve::prime_sieve_count(plan, *ex);
        batch_primesieve(this, 1);
        if (got != want) fail("primes: v4 and primesieve disagree", want, got);
    }
    void poison() override { got = ~uint64_t(0); }
    bool verify() override { return got == want; }
    U output_fingerprint() const override { return got; }
    U input_fingerprint() const override { return hash(&x, sizeof x); }
};

}  // namespace

std::unique_ptr<Case> make_case(const Request &r) {
    return r.operation == "primes" ? std::make_unique<Primes>(r) : nullptr;
}

const char *registry() {
    return "{\"adapter\":\"primes-v4\",\"operations\":[\"primes\"],\"protocols\":[\"fresh_operation\"],"
           "\"implementations\":[\"v4.primes\",\"primesieve.count\"]}";
}

}  // namespace perf
