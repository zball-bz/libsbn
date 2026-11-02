// SPDX-License-Identifier: LGPL-3.0-or-later
// The polynomial value sieve (sieve/poly_sieve.hpp): every term's record of every form checked on its own: the listed
// primes are distinct primes up to the form's bound with exact exponents (none divides the cofactor), their product
// with the cofactor is the value, the cofactor is 1 or above the bound, and with the full bound a prime (deterministic
// Miller-Rabin); with a small bound the cofactor has no prime factor up to it (trial division). Forms: random linear
// ones, the Chudnovsky terms' factors, quadratics and a cubic (general roots), values to 1e13 and a window at 1e15;
// cursors on random subranges against the whole range; poly_sieve_run on a team against one rank; the query's limits;
// every call on storage of exactly the quote, no allocation in cursors and runs. Also the word arithmetic's roots and
// square roots against brute force.
#include "sieve/poly_sieve.hpp"
#include "sieve/word.hpp"
#include "support/gate.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <numeric>
#include <sched.h>
#include <cstring>
#include <vector>

using namespace sbn4;
using namespace sbn4::sieve;

static bool sprp(uint64_t n, uint64_t a) {   // n odd > 2: a strong probable prime to base a
    uint64_t d = n - 1;
    unsigned s = 0;
    while (!(d & 1)) d >>= 1, ++s;
    uint64_t x = powmod(a, d, n);
    if (x == 1 || x == n - 1 || x == 0) return true;
    for (unsigned r = 1; r < s; ++r)
        if ((x = mulmod(x, x, n)) == n - 1) return true;
    return false;
}
static bool is_prime_ref(uint64_t n) {   // deterministic for n < 2^64 (bases 2 .. 37)
    if (n < 2) return false;
    for (uint64_t p : {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37})
        if (n % p == 0) return n == p;
    for (uint64_t a : {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37})
        if (!sprp(n, a)) return false;
    return true;
}
static std::vector<uint8_t> composite_bits;   // up to 2^22
static bool listed_prime(uint64_t l) {
    return l < (uint64_t(8) << 19) ? !(composite_bits[l >> 3] >> (l & 7) & 1) : is_prime_ref(l);
}
static std::vector<uint32_t> small_primes_upto(uint32_t n) {
    std::vector<uint8_t> c(n + 1, 0);
    std::vector<uint32_t> out;
    for (uint32_t i = 2; i <= n; ++i)
        if (!c[i]) {
            out.push_back(i);
            for (uint64_t j = uint64_t(i) * i; j <= n; j += i) c[j] = 1;
        }
    return out;
}
static uint64_t value(const poly_form &f, uint64_t k) {
    __int128 v = 0;
    for (int i = int(f.degree); i >= 0; --i) v = v * __int128(k) + f.c[i];
    return uint64_t(v);
}

struct storage {
    std::vector<uint8_t> table, prep, run;
    // fresh buffers of exactly the size (a vector's resize would copy a poisoned old buffer)
    static uint8_t *exact(std::vector<uint8_t> &v, uint64_t n) {
        std::vector<uint8_t>(n + 64).swap(v);
        return reinterpret_cast<uint8_t *>((uintptr_t(v.data()) + 63) & ~uintptr_t(63));
    }
};

struct checker {
    const poly_sieve_plan *plan;
    std::vector<uint32_t> trial;   // primes for a small bound's trial division
    uint64_t records = 0, hits = 0;
    bool ok = true;
    void record(const poly_chunk &ch, uint32_t j, unsigned i) {
        const uint64_t k = ch.k + j;
        const poly_form &f = plan->forms[i];
        const uint64_t v = value(f, k), fb = plan->form_bound[i], c = poly_cofactor(ch, j, i);
        const bool full = fb >= isqrt(plan->largest[i]);
        unsigned __int128 prod = c;
        std::vector<uint32_t> seen;
        bool good = c >= 1;
        for (unsigned s = 0; s < poly_count(ch, j, i) && good; ++s) {
            const uint32_t l = poly_prime(ch, j, i, s);
            const unsigned e = poly_exponent(ch, j, i, s);
            good = l >= 2 && l <= fb && e >= 1 && listed_prime(l) && c % l != 0 &&
                   std::find(seen.begin(), seen.end(), l) == seen.end();
            seen.push_back(l);
            for (unsigned t = 0; t < e && good; ++t) {
                prod *= l;
                good = !(prod >> 64);
            }
        }
        ++hits, hits += poly_count(ch, j, i);
        good = good && uint64_t(prod) == v && (c == 1 || c > fb);
        if (good && c > 1) {
            // with the full bound a prime: a strong probable prime to base 2 each, every 64th record proven
            if (full) good = (c == 2 || (c & 1)) && (c < 4 || sprp(c, 2)) && ((records & 63) || is_prime_ref(c));
            else
                for (uint32_t q : trial) {
                    if (q > fb) break;
                    if (c % q == 0) { good = false; break; }
                }
        }
        if (!good && ok)
            std::fprintf(stderr, "record: form %u k %llu value %llu cofactor %llu count %u\n", i, (unsigned long long)k,
                         (unsigned long long)v, (unsigned long long)c, poly_count(ch, j, i));
        ok = ok && good;
        ++records;
    }
    void chunk(const poly_chunk &ch) {
        for (uint32_t j = 0; j < ch.terms; ++j)
            for (uint32_t i = 0; i < ch.forms; ++i) record(ch, j, i);
    }
};

// a term's factorization, sorted: for comparing cursors
using factors = std::vector<std::pair<uint64_t, unsigned>>;
static factors sorted_record(const poly_chunk &ch, uint32_t j, uint32_t i) {
    factors f;
    for (unsigned s = 0; s < poly_count(ch, j, i); ++s) f.push_back({poly_prime(ch, j, i, s), poly_exponent(ch, j, i, s)});
    std::sort(f.begin(), f.end());
    f.push_back({poly_cofactor(ch, j, i), 0});
    return f;
}

struct runner {
    team *t = nullptr;
    unsigned width = 1;
    storage st;
    poly_sieve_plan plan{};
    poly_roots roots{};

    bool prepare(const poly_sieve_spec &s, unsigned threads = 1) {
        const status q = poly_sieve_query(s, poly_sieve_limits{0, threads}, plan);
        CHECK(q.ok());
        if (!q.ok()) return false;
        uint8_t *tb = storage::exact(st.table, plan.table_bytes);
        uint8_t *pb = storage::exact(st.prep, plan.prepare_bytes);
        frame f(pb, plan.prepare_bytes);
        const exec e{f, threads > 1 && t ? team_view{t, 0, std::min(width, threads)} : team_view{}};
        roots = poly_sieve_prepare(plan, e, tb);
        return true;
    }
    // the whole range by one cursor, every record checked; returns per term the sorted records
    std::vector<factors> check_all(const std::vector<uint32_t> &trial, bool keep) {
        checker ck{&plan, trial};
        std::vector<uint8_t> cs;
        uint8_t *mem = storage::exact(cs, plan.cursor_bytes);
        std::vector<factors> all;
        if (keep) all.reserve((plan.k1 - plan.k0) * plan.count);
        poly_cursor *c = poly_cursor_open(plan, roots, plan.k0, plan.k1, mem);
        poly_chunk ch;
        uint64_t next = plan.k0;
        allocation_watch_start();
        uint64_t allocs = 0;
        while (poly_cursor_next(c, ch)) {
            allocs += allocation_watch_stop();
            CHECK(ch.k == next && ch.terms <= plan.chunk_terms);
            next = ch.k + ch.terms;
            ck.chunk(ch);
            if (keep)
                for (uint32_t j = 0; j < ch.terms; ++j)
                    for (uint32_t i = 0; i < ch.forms; ++i) all.push_back(sorted_record(ch, j, i));
            allocation_watch_start();
        }
        allocs += allocation_watch_stop();
        CHECK(allocs == 0);
        CHECK(next == plan.k1);
        CHECK(ck.ok);
        CHECK(ck.records == (plan.k1 - plan.k0) * plan.count);
        return all;
    }
};

static uint64_t record_hash(const factors &f, uint64_t k, unsigned i) {
    uint64_t h = k * 0x9e3779b97f4a7c15ull + i;
    for (auto [p, e] : f) h = (h ^ (p * 31 + e)) * 0xbf58476d1ce4e5b9ull, h ^= h >> 29;
    return h;
}
struct run_sum {
    uint64_t sum[64] = {}, records[64] = {};
};
static void run_fn(void *ctx, unsigned rank, const poly_chunk &ch) {
    auto &s = *static_cast<run_sum *>(ctx);
    for (uint32_t j = 0; j < ch.terms; ++j)
        for (uint32_t i = 0; i < ch.forms; ++i) {
            s.sum[rank] += record_hash(sorted_record(ch, j, i), ch.k + j, i);
            ++s.records[rank];
        }
}

int main() {
    const double t0 = gate::seconds();
    const bool slow = gate::asan || gate::tsan;
    runner R;
    cpu_set_t set;
    CPU_ZERO(&set);
    std::vector<int> cpus;
    if (sched_getaffinity(0, sizeof set, &set) == 0)
        for (int c = 0; c < CPU_SETSIZE && cpus.size() < 4; ++c)
            if (CPU_ISSET(c, &set)) cpus.push_back(c);
    std::vector<uint8_t> team_store;
    if (cpus.size() >= 2) {
        cpu_set_t self;
        CPU_ZERO(&self);
        CPU_SET(cpus[0], &self);
        sched_setaffinity(0, sizeof self, &self);
        team_options o;
        o.cpus = cpus.data();
        o.width = unsigned(cpus.size());
        team_store.resize(team_storage_bytes(o));
        CHECK(team_prepare(&R.t, o, team_store.data(), team_store.size()).ok());
        R.width = o.width;
    }
    const std::vector<uint32_t> trial = small_primes_upto(1 << 16);
    composite_bits.assign((uint64_t(8) << 19) / 8, 0);
    composite_bits[0] |= 3;
    for (uint64_t i = 2; i * i < (uint64_t(8) << 19); ++i)
        if (!(composite_bits[i >> 3] >> (i & 7) & 1))
            for (uint64_t j = i * i; j < (uint64_t(8) << 19); j += i) composite_bits[j >> 3] |= uint8_t(1u << (j & 7));
    gate::rng g(20261102);

    // the word arithmetic: roots modulo primes against evaluation, square roots
    {
        bool ok = true;
        for (int t = 0; t < (slow ? 200 : 2000) && ok; ++t) {
            const uint64_t p = trial[g.below(trial.size())];
            const unsigned d = 1 + unsigned(g.below(4));
            int64_t c[5] = {};
            for (unsigned i = 0; i <= d; ++i) c[i] = int64_t(g.below(2000)) - 1000;
            if (c[d] % int64_t(p) == 0) c[d] = 1;
            uint32_t roots[4];
            const unsigned n = poly_roots_mod(c, d, p, roots);
            std::vector<uint32_t> want;
            if (p < 5000)
                for (uint64_t x = 0; x < p; ++x) {
                    uint64_t v = 0;
                    for (int i = int(d); i >= 0; --i) v = (v * x + smod(c[i], p)) % p;
                    if (!v) want.push_back(uint32_t(x));
                }
            if (p < 5000) ok = n == want.size() && std::equal(want.begin(), want.end(), roots);
            for (unsigned s = 0; s < n && ok; ++s) {   // every reported root is one, increasing
                uint64_t v = 0;
                for (int i = int(d); i >= 0; --i) v = (v * roots[s] + smod(c[i], p)) % p;
                ok = v == 0 && (s == 0 || roots[s] > roots[s - 1]);
            }
            const uint64_t a = g.below(p);
            const uint64_t r = sqrtmod(a, p);
            ok = ok && (r == UINT64_MAX ? powmod(a, (p - 1) / 2, p) == p - 1 : mulmod(r, r, p) == a % p);
            if (p > 2) {
                const uint64_t r32 = sqrtmod32(a, barrett32(p));
                ok = ok && (r32 == UINT64_MAX ? r == UINT64_MAX : mulmod(r32, r32, p) == a % p);
            }
        }
        CHECK(ok);
    }

    // the query's limits
    {
        poly_sieve_plan p{};
        auto lim = [&](poly_form f, uint64_t k0, uint64_t k1) {
            const poly_sieve_spec s{&f, 1, k0, k1, 0};
            const status q = poly_sieve_query(s, {}, p);
            return q.c == code::unsupported ? q.value : 0u;
        };
        CHECK(lim(linear_form(2, 4), 0, 10) == poly_limit_content);
        CHECK(lim(linear_form(1, -5), 0, 10) == poly_limit_positive);
        CHECK(lim(poly_form{{2500 + 1, -100, 1, 0, 0}, 2, 0}, 0, 100) == poly_limit_monotone);   // (k - 50)^2 + 1
        CHECK(lim(poly_form{{1, 0, 0, 0, 1}, 4, 0}, 0, uint64_t(1) << 20) == poly_limit_magnitude);
        CHECK(lim(linear_form(1, 0), 5, 5) == poly_limit_forms);
        CHECK(lim(linear_form(-3, 1000), 0, 300) == 0);   // decreasing and positive: fine
    }

    // random linear forms, full factorizations, chunk-unaligned ranges
    for (int t = 0; t < (slow ? 6 : 16); ++t) {
        const unsigned n = 1 + unsigned(g.below(6));
        poly_form f[16];
        const uint64_t k0 = g.below(t % 3 == 0 ? 1000 : 100000000), len = 1 + g.below(slow ? 2000 : 10000);
        for (unsigned i = 0; i < n; ++i) {
            int64_t a, b;
            do {
                a = int64_t(1 + g.below(t % 2 ? 1000 : 12));
                b = int64_t(g.below(2000)) - int64_t(std::min<uint64_t>(k0, 1000)) * a / 2;
                if (a * int64_t(k0) + b < 1) b = 1 - a * int64_t(k0);
            } while (std::gcd(a, b < 0 ? -b : b) != 1);
            f[i] = linear_form(a, b);
        }
        const poly_sieve_spec s{f, n, k0, k0 + len, 0};
        if (R.prepare(s)) R.check_all(trial, false);
    }

    // the Chudnovsky terms' factors k, 6k - 5, 2k - 1, 6k - 1: from 1, and a window at 1e9
    const poly_form chud[4] = {linear_form(1, 0), linear_form(6, -5), linear_form(2, -1), linear_form(6, -1)};
    for (uint64_t k0 : {uint64_t(1), uint64_t(1000000000)}) {
        const poly_sieve_spec s{chud, 4, k0, k0 + (slow ? 10000 : 100000), 0};
        if (R.prepare(s)) R.check_all(trial, false);
    }

    // general forms: k^2 + 1, k^2 + k + 41, 2k^2 - 1, and a cubic k^3 + 2 with a small bound
    {
        const poly_form quad[3] = {{{1, 0, 1, 0, 0}, 2, 0}, {{41, 1, 1, 0, 0}, 2, 0}, {{-1, 0, 2, 0, 0}, 2, 0}};
        const poly_sieve_spec s{quad, 3, 1, slow ? 5000 : 60000, 0};
        if (R.prepare(s)) R.check_all(trial, false);
        const poly_form cub[1] = {{{2, 0, 0, 1, 0}, 3, 0}};
        const poly_sieve_spec s3{cub, 1, 1, slow ? 3000 : 20000, 3000};
        if (R.prepare(s3)) R.check_all(trial, false);
    }

    // a partial bound on values to 1e12, then values near 1e13 (full) and a window at 1e15 with a bound
    {
        const poly_form f[2] = {linear_form(1000, 7), linear_form(999, 1000)};
        const poly_sieve_spec s{f, 2, 1000000000, 1000000000 + (slow ? 2000 : 20000), 997};
        if (R.prepare(s)) R.check_all(trial, false);
        const poly_form h[1] = {linear_form(1, 10000000000000ll)};
        const poly_sieve_spec s2{h, 1, 0, slow ? 2000 : 30000, 0};
        if (!slow && R.prepare(s2)) R.check_all(trial, false);
        const poly_form w[1] = {linear_form(1, 0)};
        const poly_sieve_spec s3{w, 1, 1000000000000000ull, 1000000000000000ull + 5000, 60000};
        if (R.prepare(s3)) R.check_all(trial, false);
    }

    // ranges of one and two terms (chunks of one or two: 2 must stay a small prime), even and odd values
    for (uint64_t k : {uint64_t(1), uint64_t(6), uint64_t(1000), uint64_t(65536)})
        for (uint64_t len : {uint64_t(1), uint64_t(2)}) {
            const poly_sieve_spec s{chud, 4, k, k + len, 0};
            if (R.prepare(s)) R.check_all(trial, false);
        }

    // cursors shorter than a chunk where big primes ride the buckets (a hit past the range's end in its last chunk
    // was applied to a record the chunk does not hold: on zeroed storage a value 0 that never stops dividing), each on
    // zeroed storage, against the whole range
    {
        const poly_form f[2] = {linear_form(1000, 7), linear_form(999, 1000)};
        const poly_sieve_spec s{f, 2, 1000000000, 1000000000 + (slow ? 5000 : 20000), 0};
        if (R.prepare(s)) {
            const auto all = R.check_all(trial, true);
            bool same = R.plan.prime_bound > R.plan.small_max;   // the buckets in use
            std::vector<uint8_t> cs;
            uint8_t *mem = storage::exact(cs, R.plan.cursor_bytes);
            for (int t = 0; t < 16 && same; ++t) {
                const uint64_t a = s.k0 + g.below(s.k1 - s.k0 - 1), b = std::min(s.k1, a + 1 + g.below(3000));
                std::memset(mem, 0, R.plan.cursor_bytes);
                poly_cursor *c = poly_cursor_open(R.plan, R.roots, a, b, mem);
                poly_chunk ch;
                uint64_t next = a;
                while (same && poly_cursor_next(c, ch)) {
                    same = ch.k == next;
                    for (uint32_t j = 0; j < ch.terms && same; ++j)
                        for (uint32_t i = 0; i < ch.forms && same; ++i)
                            same = sorted_record(ch, j, i) == all[(ch.k + j - s.k0) * 2 + i];
                    next += ch.terms;
                }
                same = same && next == b;
            }
            CHECK(same);
        }
    }

    // cursors on random subranges against the whole range (as sorted factorizations), and the team against one rank
    {
        const poly_sieve_spec s{chud, 4, 7, 7 + (slow ? 20000 : 100000), 0};
        if (R.prepare(s, 4)) {
            const auto all = R.check_all(trial, true);
            bool same = true;
            std::vector<uint8_t> cs;
            uint8_t *mem = storage::exact(cs, R.plan.cursor_bytes);
            for (int t = 0; t < 12 && same; ++t) {
                uint64_t a = s.k0 + g.below(s.k1 - s.k0), b = s.k0 + g.below(s.k1 - s.k0);
                if (a > b) std::swap(a, b);
                b = std::min(b, a + 40000);
                poly_cursor *c = poly_cursor_open(R.plan, R.roots, a, b, mem);
                poly_chunk ch;
                while (same && poly_cursor_next(c, ch))
                    for (uint32_t j = 0; j < ch.terms && same; ++j)
                        for (uint32_t i = 0; i < ch.forms && same; ++i)
                            same = sorted_record(ch, j, i) == all[(ch.k + j - s.k0) * 4 + i];
            }
            CHECK(same);
            // the run: one rank, then the team
            uint64_t want = 0;
            for (uint64_t k = s.k0; k < s.k1; ++k)
                for (unsigned i = 0; i < 4; ++i) want += record_hash(all[(k - s.k0) * 4 + i], k, i);
            for (unsigned w : {1u, 4u}) {
                if (w > 1 && !R.t) continue;
                run_sum sum;
                uint8_t *fb = storage::exact(R.st.run, R.plan.frame_bytes);
                frame f(fb, R.plan.frame_bytes);
                const exec e{f, w > 1 ? team_view{R.t, 0, std::min(R.width, w)} : team_view{}};
                allocation_watch_start();
                poly_sieve_run(R.plan, R.roots, e, run_fn, &sum);
                CHECK(allocation_watch_stop() == 0);
                uint64_t got = 0, records = 0;
                for (unsigned r = 0; r < 64; ++r) got += sum.sum[r], records += sum.records[r];
                CHECK(got == want && records == (s.k1 - s.k0) * 4);
            }
        }
    }
    if (R.t) team_destroy(R.t);
    std::printf("polysieve_gate: linear (random, Chudnovsky's factors, a window at 1e15), quadratics, a cubic, partial "
                "bounds, subrange cursors, the team; %.2f s\n",
                gate::seconds() - t0);
    return gate::finish("polysieve_gate");
}
