// SPDX-License-Identifier: LGPL-3.0-or-later
// The prime sieve (sieve/prime_sieve.hpp): counts and generated primes of random ranges in [0, 2^22) against a plain
// sieve; the known pi(10^k) for k <= 10 and pi(2^32) (the 10^10 one also on a team of up to 4 ranks); windows near
// 2^40 and 2^50 against deterministic Miller-Rabin; every call on a frame of exactly the quote, no allocation during
// counting or generation.
#include "gen/entries.hpp"
#include "nt/prime_sieve.hpp"
#include "support/gate.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cstring>
#include <sched.h>
#include <vector>

using namespace sbn4;
using namespace sbn4::nt;
using u128 = unsigned __int128;

static std::vector<uint8_t> room;
static uint64_t mulmod(uint64_t a, uint64_t b, uint64_t m) { return uint64_t(u128(a) * b % m); }
static uint64_t powmod(uint64_t a, uint64_t e, uint64_t m) {
    uint64_t r = 1;
    for (a %= m; e; e >>= 1, a = mulmod(a, a, m))
        if (e & 1) r = mulmod(r, a, m);
    return r;
}
static bool is_prime(uint64_t n) {   // deterministic for n < 2^64 (bases 2 .. 37)
    if (n < 2) return false;
    for (uint64_t p : {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37})
        if (n % p == 0) return n == p;
    uint64_t d = n - 1;
    unsigned s = 0;
    while (!(d & 1)) d >>= 1, ++s;
    for (uint64_t a : {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37}) {
        uint64_t x = powmod(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (unsigned r = 1; r < s && comp; ++r)
            if ((x = mulmod(x, x, n)) == n - 1) comp = false;
        if (comp) return false;
    }
    return true;
}

struct runner {
    team *t = nullptr;
    unsigned width = 1;
    uint64_t count(uint64_t a, uint64_t b, unsigned threads = 1) {
        prime_sieve_plan p{};
        CHECK(prime_sieve_query(a, b, prime_limits{0, threads}, p).ok());
        if (room.size() < p.frame_bytes) std::vector<uint8_t>(p.frame_bytes).swap(room);   // no copy of the poisoned old room
        frame f(room.data(), p.frame_bytes);
        const exec e{f, threads > 1 && t ? team_view{t, 0, std::min(width, threads)} : team_view{}};
        allocation_watch_start();
        const uint64_t c = prime_sieve_count(p, e);
        CHECK(allocation_watch_stop() == 0);
        return c;
    }
    std::vector<uint64_t> generate(uint64_t a, uint64_t b) {
        prime_sieve_plan p{};
        CHECK(prime_sieve_query(a, b, prime_limits{}, p).ok());
        if (room.size() < p.frame_bytes) std::vector<uint8_t>(p.frame_bytes).swap(room);   // no copy of the poisoned old room
        frame f(room.data(), p.frame_bytes);
        const exec e{f};
        std::vector<uint64_t> out(b - a + 64);   // at most every number
        allocation_watch_start();
        const uint64_t n = prime_sieve_generate(p, e, out.data(), out.size());
        CHECK(allocation_watch_stop() == 0);
        CHECK(n <= out.size());
        out.resize(std::min<uint64_t>(n, out.size()));
        return out;
    }
};

int main(int argc, char **argv) {
    const bool extended = argc > 1 && !std::strcmp(argv[1], "extended");
    const double t0 = gate::seconds();
    const bool slow = gate::asan || gate::tsan;
    runner R;
    // the team: up to 4 of the process's CPUs, the caller on the first
    cpu_set_t set;
    CPU_ZERO(&set);
    std::vector<int> cpus;
    if (sched_getaffinity(0, sizeof set, &set) == 0)
        for (int c = 0; c < CPU_SETSIZE && cpus.size() < 4; ++c)
            if (CPU_ISSET(c, &set)) cpus.push_back(c);
    std::vector<uint8_t> store;
    if (cpus.size() >= 2) {
        cpu_set_t self;
        CPU_ZERO(&self);
        CPU_SET(cpus[0], &self);
        sched_setaffinity(0, sizeof self, &self);
        team_options o;
        o.cpus = cpus.data();
        o.width = unsigned(cpus.size());
        store.resize(team_storage_bytes(o));
        CHECK(team_prepare(&R.t, o, store.data(), store.size()).ok());
        R.width = o.width;
    }
    // a plain sieve to 2^22
    const uint64_t N = uint64_t(1) << 22;
    std::vector<uint8_t> comp(N, 0);
    comp[0] = comp[1] = 1;
    for (uint64_t i = 2; i * i < N; ++i)
        if (!comp[i])
            for (uint64_t j = i * i; j < N; j += i) comp[j] = 1;
    std::vector<uint64_t> pi(N + 1, 0);
    for (uint64_t i = 0; i < N; ++i) pi[i + 1] = pi[i] + !comp[i];
    gate::rng g(20261102);
    unsigned ranges = 0;
    for (int k = 0; k < (slow ? 200 : 2000); ++k) {
        uint64_t a = g.below(N), b = g.below(N);
        if (k % 4 == 0) b = a + g.below(400);   // short ranges: the edges and the small primes
        if (k % 4 == 1) a = g.below(300);
        if (a > b) std::swap(a, b);
        b = std::min(b, N);
        CHECK(R.count(a, b) == pi[b] - pi[a]);
        ++ranges;
        if (k % 20 == 0) {
            const auto v = R.generate(a, b);
            bool ok = v.size() == pi[b] - pi[a];
            for (size_t i = 0; ok && i < v.size(); ++i) ok = v[i] >= a && v[i] < b && !comp[v[i]] && (!i || v[i] > v[i - 1]);
            CHECK(ok);
        }
    }
    // the known values
    const uint64_t known[] = {4, 25, 168, 1229, 9592, 78498, 664579, 5761455, 50847534, 455052511};
    uint64_t x = 10;
    for (unsigned k = 0; k < 10; ++k, x *= 10) {
        if (slow && x > 100000000) break;
        CHECK(R.count(0, x + 1) == known[k]);
    }
    if (!slow) {
        CHECK(R.count(0, uint64_t(1) << 32) == 203280221);
        if (R.t) CHECK(R.count(0, 10000000001ull, 4) == 455052511);
    }
    // windows high up against Miller-Rabin
    for (uint64_t base : {uint64_t(1) << 40, (uint64_t(1) << 50) - 12345, uint64_t(1) << 50}) {
        const uint64_t w = slow ? 20000 : 200000;
        uint64_t want = 0;
        for (uint64_t n = base; n < base + w; ++n) want += is_prime(n);
        CHECK(R.count(base, base + w) == want);
        const auto v = R.generate(base, base + std::min<uint64_t>(w, 30000));
        bool ok = true;
        for (uint64_t q : v) ok = ok && is_prime(q);
        uint64_t want2 = 0;
        for (uint64_t n = base; n < base + std::min<uint64_t>(w, 30000); ++n) want2 += is_prime(n);
        CHECK(ok && v.size() == want2);
    }
    // extended (config/extended.json): windows where the sieving primes reach 2^32, against Miller-Rabin: the range's
    // end (2^64 - 2^34, limit 411: big primes' first multiples pass 2^64 there and go to the sink) and below it
    if (extended) {
        const uint64_t end = sbn4::spec::limit_prime_sieve_end.bound - 1;   // the largest b the query takes
        for (uint64_t top : {end, end - (uint64_t(1) << 33) - 777, uint64_t(1) << 63, uint64_t(1) << 60}) {
            const uint64_t w = 300000, base = top - w;
            uint64_t want = 0;
            for (uint64_t n = base; n < top; ++n) want += is_prime(n);
            CHECK_MSG(R.count(base, top) == want, "window [%llu, %llu): the count", (unsigned long long)base,
                      (unsigned long long)top);
            const auto v = R.generate(top - 30000, top);
            bool ok = true;
            for (uint64_t q : v) ok = ok && is_prime(q);
            uint64_t want2 = 0;
            for (uint64_t n = top - 30000; n < top; ++n) want2 += is_prime(n);
            CHECK(ok && v.size() == want2);
        }
        std::printf("primes_gate extended: windows at the range's end (2^64 - 2^34), below it, 2^63, 2^60\n");
    }
    if (R.t) team_destroy(R.t);
    std::printf("primes_gate: %u ranges against a plain sieve, pi(10^k) k <= 10, pi(2^32), windows at 2^40 and 2^50; %.2f s\n",
                ranges, gate::seconds() - t0);
    return gate::finish("primes_gate");
}
