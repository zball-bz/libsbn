// SPDX-License-Identifier: LGPL-3.0-or-later
// The team runtime (src/team/team.hpp): creation and failure without leftovers, regions of every width on every
// barrier kind (each phase sees every rank's writes of the previous one), ranks beyond the width stay out, the
// controller's MXCSR reaches the workers, and the park handshake loses no wakeup under random idle gaps.
#include "support/gate.hpp"
#include "team/team.hpp"
#include <atomic>
#include <cstring>
#include <sched.h>
#include <unistd.h>
#include <vector>
#include <xmmintrin.h>

namespace {

using namespace sbn4;

std::vector<int> allowed_cpus() {
    cpu_set_t s;
    std::vector<int> out;
    if (sched_getaffinity(0, sizeof s, &s) == 0)
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &s)) out.push_back(c);
    return out;
}

// Threads of this process; a joined thread can stay in /proc a moment longer, so wait (<= 0.5 s) for at most `limit`.
unsigned thread_count(unsigned limit = ~0u);
unsigned thread_count_now() {
    FILE *f = std::fopen("/proc/self/status", "r");
    char line[256];
    unsigned n = 0;
    while (f && std::fgets(line, sizeof line, f))
        if (!std::strncmp(line, "Threads:", 8)) n = unsigned(std::atoi(line + 8));
    if (f) std::fclose(f);
    return n;
}
unsigned thread_count(unsigned limit) {
    unsigned n = thread_count_now();
    for (int i = 0; i < 500 && n > limit; ++i) {
        usleep(1000);
        n = thread_count_now();
    }
    return n;
}

struct holder {
    std::vector<uint8_t> bytes;
    team *t = nullptr;
    explicit holder(const team_options &o) : bytes(team_storage_bytes(o)) {
        CHECK(team_prepare(&t, o, bytes.data(), bytes.size()).ok());
    }
    ~holder() { team_destroy(t); }
};

// Each phase: every rank writes its slot, barrier, every rank checks all slots of the phase.
struct phases {
    team *t;
    unsigned rounds;
    std::atomic<uint64_t> slot[team_max_width];
    std::atomic<uint64_t> bad{0}, calls[team_max_width];
};
void phase_body(void *p, unsigned rank, unsigned width) {
    auto &c = *static_cast<phases *>(p);
    c.calls[rank].fetch_add(1, std::memory_order_relaxed);
    for (unsigned k = 1; k <= c.rounds; ++k) {
        c.slot[rank].store(k, std::memory_order_relaxed);
        team_barrier(c.t, rank);
        for (unsigned q = 0; q < width; ++q)
            if (c.slot[q].load(std::memory_order_relaxed) < k) c.bad.fetch_add(1);
        team_barrier(c.t, rank);
    }
}

void regions(const std::vector<int> &cpus, team_barrier_kind kind) {
    const unsigned w = unsigned(cpus.size());
    team_options o;
    o.cpus = cpus.data();
    o.width = w;
    o.barrier = kind;
    holder h(o);
    if (!h.t) return;
    CHECK(team_width(h.t) == w);
    phases c{};
    c.t = h.t;
    c.rounds = 20;
    const unsigned reps = gate::asan ? 30 : 300;
    for (unsigned rep = 0; rep < reps; ++rep)
        for (unsigned width = 1; width <= w; ++width) {
            for (auto &s : c.slot) s.store(0);
            team_run(h.t, width, phase_body, &c);
        }
    CHECK(c.bad.load() == 0);
    // rank r takes part in the widths r+1 .. w: (w - r) regions per repetition
    for (unsigned r = 0; r < w; ++r) CHECK(c.calls[r].load() == uint64_t(reps) * (w - r));
}

uint32_t csr_seen[team_max_width];
void csr_body(void *, unsigned rank, unsigned) { csr_seen[rank] = _mm_getcsr(); }

void mxcsr(const std::vector<int> &cpus) {
    team_options o;
    o.cpus = cpus.data();
    o.width = unsigned(cpus.size());
    holder h(o);
    if (!h.t) return;
    const uint32_t old = _mm_getcsr();
    _mm_setcsr(old | 0x8040);  // FTZ and DAZ
    team_run(h.t, o.width, csr_body, nullptr);
    _mm_setcsr(old);
    for (unsigned r = 0; r < o.width; ++r) CHECK(csr_seen[r] == (old | 0x8040));
    team_run(h.t, o.width, csr_body, nullptr);
    for (unsigned r = 0; r < o.width; ++r) CHECK(csr_seen[r] == old);
}

std::atomic<uint64_t> park_count{0};
void park_body(void *, unsigned, unsigned) { park_count.fetch_add(1, std::memory_order_relaxed); }

// Short spin and park times so the workers cross spin -> MWAITX -> park between regions; regions of random width
// (ranks beyond it stay parked) and random early wakes (team_wake) of another width between them.
void park(const std::vector<int> &cpus) {
    team_options o;
    o.cpus = cpus.data();
    o.width = unsigned(cpus.size());
    o.spin_ns = 0;
    o.park_us = 20;
    holder h(o);
    if (!h.t) return;
    gate::rng g(7);
    const unsigned n = 600;
    uint64_t want = 0;
    for (unsigned i = 0; i < n; ++i) {
        const unsigned gap = unsigned(g.below(4)), w = 1 + unsigned(g.below(o.width));
        if (gap == 1) usleep(10);
        if (gap == 2) usleep(40);
        if (gap == 3) usleep(300);
        if (g.below(3) == 0) {
            team_wake(h.t, 1 + unsigned(g.below(o.width)));
            if (g.below(2)) usleep(unsigned(g.below(60)));
        }
        team_run(h.t, w, park_body, nullptr);
        want += w;
    }
    CHECK(park_count.load() == want);
}

void failures(const std::vector<int> &cpus) {
    const unsigned before = thread_count(1);  // the gate's own thread once earlier teams are gone
    team_options o;
    o.cpus = cpus.data();
    o.width = 0;
    team *t = reinterpret_cast<team *>(1);
    std::vector<uint8_t> big(1 << 20);
    CHECK(team_prepare(&t, o, big.data(), big.size()).c == code::unsupported && !t);
    o.width = team_max_width + 1;
    CHECK(team_prepare(&t, o, big.data(), big.size()).c == code::unsupported);
    o.width = unsigned(cpus.size());
    const size_t need = team_storage_bytes(o);
    std::vector<uint8_t> small(need - 1);
    status s = team_prepare(&t, o, small.data(), small.size());
    CHECK(s.c == code::insufficient && s.about == subject::memory_bytes && s.needed == need && !t);
    // A CPU outside the allowed set: the last worker cannot start; the earlier ones are stopped and joined.
    std::vector<int> bad = cpus;
    bad.push_back(1023);
    o.cpus = bad.data();
    o.width = unsigned(bad.size());
    std::vector<uint8_t> room(team_storage_bytes(o));
    s = team_prepare(&t, o, room.data(), room.size());
    CHECK(s.c == code::insufficient && s.about == subject::threads && s.value == o.width - 1 && !t);
    CHECK(thread_count(before) == before);
    // Width 1: no thread, the region runs inline.
    o.width = 1;
    holder one(o);
    std::atomic<uint64_t> n{0};
    team_run(one.t, 1, [](void *p, unsigned, unsigned) { static_cast<std::atomic<uint64_t> *>(p)->fetch_add(1); }, &n);
    CHECK(n.load() == 1 && thread_count(before) == before);
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    std::vector<int> cpus = allowed_cpus();
    if (cpus.size() > 4) cpus.resize(4);
    CHECK(cpus.size() >= 2);
    cpu_set_t self;  // the caller runs on cpus[0] (team.hpp)
    CPU_ZERO(&self);
    CPU_SET(cpus[0], &self);
    CHECK(sched_setaffinity(0, sizeof self, &self) == 0);
    for (auto kind : {team_barrier_kind::central, team_barrier_kind::gather, team_barrier_kind::dissemination})
        regions(cpus, kind);
    mxcsr(cpus);
    park(cpus);
    failures(cpus);
    std::printf("team_gate: %u cpus, %.2f s\n", unsigned(cpus.size()), gate::seconds() - t0);
    return gate::finish("team_gate");
}
