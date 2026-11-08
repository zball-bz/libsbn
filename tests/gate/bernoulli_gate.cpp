// SPDX-License-Identifier: LGPL-3.0-or-later
// Bernoulli numbers (special/bernoulli.hpp) against FLINT 3.7's digests (tests/support/bernoulli_digests.hpp, written by
// tools/refs/bernoulli_digests.py): every even n to 400 (numerator and denominator), ranges to 4000; sub-ranges agree with
// the full table; the table on a team of 4 equal to one rank's; every run in a frame of exactly its quote with a guard
// page after it (the meter's high-water mark); the query's limits. `extended` (config/extended.json bernoulli_extended):
// [0, 20000] on the team against the digests.
#include "special/bernoulli.hpp"
#include "support/bernoulli_digests.hpp"
#include "support/gate.hpp"
#include "team/team.hpp"
#include <cstring>
#include <sched.h>
#include <sys/mman.h>
#include <vector>

using namespace sbn4;
using namespace sbn4::special;

namespace {

team *crew = nullptr;
unsigned crew_width = 0;

uint64_t fnv(uint64_t h, const limb *d, size_t n) {
    for (size_t i = 0; i < n; ++i) h = (h ^ d[i]) * 1099511628211ull;
    return h;
}
constexpr uint64_t fnv0 = 1469598103934665603ull;

struct built {
    std::vector<uint64_t> storage;
    bernoulli_table t;
};

// the table of [lo, hi] on `width` ranks, in a frame of exactly the quote ending at a guard page
bool build(uint64_t lo, uint64_t hi, unsigned width, built &b) {
    bernoulli_limits lim;
    lim.threads = width;
    bernoulli_plan p;
    const status q = bernoulli_query(lo, hi, lim, p);
    CHECK_MSG(q.ok(), "bernoulli [%llu, %llu]: query", (unsigned long long)lo, (unsigned long long)hi);
    if (!q.ok()) return false;
    b.storage.assign(size_t(p.table_bytes / 8) + 1, 0x5555555555555555ull);
    const size_t page = 4096, room = (size_t(p.frame_bytes) + page - 1) / page * page;
    uint8_t *mem = static_cast<uint8_t *>(mmap(nullptr, room + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    CHECK(mem != MAP_FAILED && mprotect(mem + room, page, PROT_NONE) == 0);
    frame f(mem + room - p.frame_bytes, size_t(p.frame_bytes));
    const status s = bernoulli_execute(p, exec{f, team_view{width > 1 ? crew : nullptr, 0, width}}, b.storage.data(), b.t);
    CHECK_MSG(s.ok(), "bernoulli [%llu, %llu] on %u: execute (code %d)", (unsigned long long)lo, (unsigned long long)hi, width, int(s.c));
    CHECK_MSG(f.peak() <= p.frame_bytes && f.used() == 0, "bernoulli [%llu, %llu]: frame %zu over the quote %llu",
              (unsigned long long)lo, (unsigned long long)hi, f.peak(), (unsigned long long)p.frame_bytes);
    munmap(mem, room + page);
    return s.ok();
}

const bernoulli_entry *entry_of(const bernoulli_table &t, uint64_t n) { return &t.entry[(n - t.lo) / 2]; }
uint64_t range_hash(const bernoulli_table &t, uint64_t a, uint64_t b) {
    uint64_t h = fnv0;
    for (uint64_t n = a; n <= b; n += 2) {
        const bernoulli_entry *e = entry_of(t, n);
        h = fnv(h, t.limbs + e->num_off, e->num_len);
        h = fnv(h, t.limbs + e->num_off + e->num_len, e->den_len);
    }
    return h;
}
bool same(const bernoulli_table &x, const bernoulli_table &y, uint64_t n) {
    const bernoulli_entry *a = entry_of(x, n), *b = entry_of(y, n);
    return a->num_len == b->num_len && a->den_len == b->den_len &&
           !std::memcmp(x.limbs + a->num_off, y.limbs + b->num_off, (a->num_len + a->den_len) * 8);
}

void against_digests(const bernoulli_table &t) {
    unsigned checked = 0;
    for (const auto &r : bernoulli_refs::small)
        if (r.n >= t.lo && r.n <= t.hi) {
            const bernoulli_entry *e = entry_of(t, r.n);
            CHECK_MSG(fnv(fnv0, t.limbs + e->num_off, e->num_len) == r.num && fnv(fnv0, t.limbs + e->num_off + e->num_len, e->den_len) == r.den,
                      "B_%llu against FLINT", (unsigned long long)r.n);
            ++checked;
        }
    for (const auto &r : bernoulli_refs::ranges)
        if (r.a >= t.lo && r.b <= t.hi) {
            CHECK_MSG(range_hash(t, r.a, r.b) == r.h, "B_%llu .. B_%llu against FLINT", (unsigned long long)r.a, (unsigned long long)r.b);
            ++checked;
        }
    std::printf("bernoulli [%llu, %llu]: %u digests\n", (unsigned long long)t.lo, (unsigned long long)t.hi, checked);
}

}  // namespace

int main(int argc, char **argv) {
    const bool extended = argc > 1 && !std::strcmp(argv[1], "extended");
    const double t0 = gate::seconds();
    {   // a team of 4 on the gate's CPUs (the caller pinned to the first)
        cpu_set_t set;
        CPU_ZERO(&set);
        std::vector<int> cpus;
        if (sched_getaffinity(0, sizeof set, &set) == 0)
            for (int c = 0; c < CPU_SETSIZE && cpus.size() < 4; ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        static std::vector<uint8_t> ts;
        if (cpus.size() >= 2) {
            cpu_set_t self;
            CPU_ZERO(&self);
            CPU_SET(cpus[0], &self);
            CHECK(sched_setaffinity(0, sizeof self, &self) == 0);
            team_options o;
            o.cpus = cpus.data();
            o.width = unsigned(cpus.size());
            ts.resize(team_storage_bytes(o));
            CHECK(team_prepare(&crew, o, ts.data(), ts.size()).ok());
            crew_width = o.width;
        }
    }
    if (extended) {
        built b;
        if (build(0, 20000, crew ? crew_width : 1, b)) against_digests(b.t);
        if (crew) team_destroy(crew);
        std::printf("bernoulli_extended: %.2f s\n", gate::seconds() - t0);
        return gate::finish("bernoulli_extended");
    }
    const uint64_t top = gate::asan || gate::tsan ? 1600 : 4000;
    built full;
    if (build(0, top, 1, full)) {
        against_digests(full.t);
        // sub-ranges (odd bounds round inward) agree with the full table
        const uint64_t subs[][2] = {{36, 36}, {1000, 1600}, {0, 0}, {2, 34}, {1, 7}, {35, 39}, {top - 2, top}, {34, 38}};
        for (const auto &r : subs) {
            built s;
            if (!build(r[0], r[1], 1, s)) continue;
            for (uint64_t n = s.t.lo; n <= s.t.hi; n += 2)
                CHECK_MSG(same(s.t, full.t, n), "B_%llu in [%llu, %llu] differs from the full table", (unsigned long long)n,
                          (unsigned long long)r[0], (unsigned long long)r[1]);
        }
        if (crew) {   // the team's blocks give the same table
            built w;
            if (build(0, top, crew_width, w))
                for (uint64_t n = 0; n <= top; n += 2)
                    CHECK_MSG(same(w.t, full.t, n), "B_%llu on %u ranks differs from one rank's", (unsigned long long)n, crew_width);
        }
    }
    {   // the limits
        bernoulli_plan p;
        const status s = bernoulli_query(0, bernoulli_max_n + 2, bernoulli_limits{}, p);
        CHECK(s.c == code::unsupported && s.about == subject::size_limit && s.value == bernoulli_limit_n);
        CHECK(bernoulli_query(10, 8, bernoulli_limits{}, p).c == code::unsupported);
        bernoulli_plan q;
        CHECK(bernoulli_query(0, 3000, bernoulli_limits{}, q).ok());
        bernoulli_limits tight;
        tight.memory_bytes = q.frame_bytes - 1;
        const status t = bernoulli_query(0, 3000, tight, p);
        CHECK(t.c == code::insufficient && t.needed == q.frame_bytes);
    }
    if (crew) team_destroy(crew);
    std::printf("bernoulli_gate: %.2f s\n", gate::seconds() - t0);
    return gate::finish("bernoulli_gate");
}
