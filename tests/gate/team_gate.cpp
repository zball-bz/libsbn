// SPDX-License-Identifier: LGPL-3.0-or-later
// The team runtime (src/team/team.hpp): creation and failure without leftovers, regions on every view (each phase
// sees every rank's writes of the previous one, each rank runs on its CPU, ranks outside the view stay out), forks
// nested at random splits whose parts run at once and run regions and barriers side by side, the leader's MXCSR
// reaching workers and fork parts, and the park handshake losing no wakeup under random idle gaps, wakes and forks.
#include "support/gate.hpp"
#include "team/team.hpp"
#include <atomic>
#include <cstring>
#include <sched.h>
#include <unistd.h>
#include <vector>
#include <xmmintrin.h>

#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define TEAM_GATE_TSAN 1
#endif
#endif
#ifndef TEAM_GATE_TSAN
#define TEAM_GATE_TSAN 0
#endif

namespace {

using namespace sbn4;

constexpr bool sanitized = gate::asan || TEAM_GATE_TSAN;  // fewer repetitions (every barrier is far slower)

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

std::vector<int> team_cpus;
std::atomic<uint64_t> calls[team_max_width], wrong_cpu{0};

// Each phase: every rank writes its slot, barrier, every rank checks all slots of the phase.
struct phases {
    team_view v;
    unsigned rounds = 20;
    std::atomic<uint64_t> slot[team_max_width];
    std::atomic<uint64_t> bad{0};
};
void phase_body(void *p, unsigned rank, unsigned width) {
    auto &c = *static_cast<phases *>(p);
    if (width != c.v.width || rank >= width) c.bad.fetch_add(1);
    calls[c.v.base + rank].fetch_add(1, std::memory_order_relaxed);
    if (sched_getcpu() != team_cpus[c.v.base + rank]) wrong_cpu.fetch_add(1);
    for (unsigned k = 1; k <= c.rounds; ++k) {
        c.slot[rank].store(k, std::memory_order_relaxed);
        team_barrier(c.v, rank);
        for (unsigned q = 0; q < width; ++q)
            if (c.slot[q].load(std::memory_order_relaxed) < k) c.bad.fetch_add(1);
        team_barrier(c.v, rank);
    }
}
// watch: the allocation watch around the region (the tree's nodes run inside forked parts on several threads at once:
// there the caller watches the whole tree, since the watch and the gate's CHECK counters are process-wide)
void run_phases(phases &c, team_view v, bool watch = true) {
    c.v = v;
    for (auto &x : c.slot) x.store(0);
    if (watch) gate::watched([&] { team_run(v, phase_body, &c); }, "team_run");
    else team_run(v, phase_body, &c);
}

team_options options(const std::vector<int> &cpus) {
    team_options o;
    o.cpus = cpus.data();
    o.width = unsigned(cpus.size());
    return o;
}

// Every view (base, width) of the team, in turn; the whole-team overloads too.
void regions(const std::vector<int> &cpus) {
    const unsigned w = unsigned(cpus.size());
    holder h(options(cpus));
    if (!h.t) return;
    CHECK(team_width(h.t) == w);
    for (auto &c : calls) c.store(0);
    phases c;
    uint64_t want[team_max_width] = {};
    const unsigned reps = sanitized ? 20 : 200;
    for (unsigned rep = 0; rep < reps; ++rep)
        for (unsigned base = 0; base < w; ++base)
            for (unsigned width = 1; base + width <= w; ++width) {
                if (base) {  // a view led by a worker: a fork hands it over
                    struct arg { phases *c; unsigned width; } a{&c, width};
                    team_fork(team_view{h.t, 0, w}, base, [](void *p, unsigned part, team_view v) {
                        auto &x = *static_cast<arg *>(p);
                        if (part == 1) run_phases(*x.c, team_part(v, 0, x.width));
                    }, &a);
                } else if (rep & 1) {
                    run_phases(c, team_view{h.t, 0, width});
                } else {
                    for (auto &x : c.slot) x.store(0);
                    c.v = team_view{h.t, 0, width};
                    team_run(h.t, width, phase_body, &c);
                }
                for (unsigned r = base; r < base + width; ++r) ++want[r];
            }
    CHECK(c.bad.load() == 0 && wrong_cpu.load() == 0);
    for (unsigned r = 0; r < w; ++r) CHECK(calls[r].load() == want[r]);
}

// Forks nested at random splits: every node runs a region on its view, forks it, then runs another; each part waits
// (<= 1 s) for the other to start, so the parts run at once (in either order a serial fork times out).
struct tree_ctx {
    unsigned rep = 0;
    phases node[64];
    std::atomic<unsigned> started[64];
    std::atomic<uint64_t> want[team_max_width], serial{0}, depth_max{0}, led0{0}, deep{0};
};
struct node_arg {
    tree_ctx *c;
    unsigned id, depth;
};
unsigned split_of(unsigned rep, unsigned id, unsigned width) {
    uint64_t x = (uint64_t(rep) << 8 | id) * 0x9e3779b97f4a7c15ull;
    x ^= x >> 29;
    return 1 + unsigned(x % (width - 1));
}
void tree(tree_ctx &c, unsigned id, unsigned depth, team_view v);
void tree_part(void *p, unsigned part, team_view v) {
    const node_arg &a = *static_cast<const node_arg *>(p);
    tree_ctx &c = *a.c;
    const unsigned child = 2 * a.id + 1 + part;
    const unsigned sibling = part ? child - 1 : child + 1;
    c.started[child].store(c.rep, std::memory_order_release);
    const double t0 = gate::seconds();
    while (c.started[sibling].load(std::memory_order_acquire) != c.rep && gate::seconds() - t0 < 1.0) {}
    if (c.started[sibling].load(std::memory_order_acquire) != c.rep) c.serial.fetch_add(1);
    tree(c, child, a.depth + 1, v);
}
void tree(tree_ctx &c, unsigned id, unsigned depth, team_view v) {
    if (id >= 63) {  // the gate's CHECK counters are not atomic: parts only count, the caller checks
        c.deep.fetch_add(1);
        return;
    }
    uint64_t d = c.depth_max.load();
    while (d < depth && !c.depth_max.compare_exchange_weak(d, depth)) {}
    for (unsigned r = v.base; r < v.base + v.width; ++r) c.want[r].fetch_add(2, std::memory_order_relaxed);
    run_phases(c.node[id], v, false);
    if (v.width >= 2) {
        node_arg a{&c, id, depth};
        team_fork(v, split_of(c.rep, id, v.width), tree_part, &a);
        if (v.base == 0) c.led0 += 3;  // two regions and the fork (a region of one rank runs inline, uncounted)
    }
    run_phases(c.node[id], v, false);
}
void forks(const std::vector<int> &cpus) {
    const unsigned w = unsigned(cpus.size());
    holder h(options(cpus));
    if (!h.t) return;
    for (auto &c : calls) c.store(0);
    static tree_ctx c;
    for (auto &x : c.started) x.store(~0u);
    const unsigned reps = sanitized ? 30 : 300;
    const uint64_t regions0 = team_regions(h.t);
    gate::watched([&] { for (c.rep = 0; c.rep < reps; ++c.rep) tree(c, 0, 0, team_all(h.t)); }, "the fork tree");
    for (auto &n : c.node) CHECK(n.bad.load() == 0);
    CHECK(wrong_cpu.load() == 0 && c.serial.load() == 0 && c.deep.load() == 0);
    CHECK(c.depth_max.load() == w - 1);  // some tree split one rank off at every level
    for (unsigned r = 0; r < w; ++r) CHECK(calls[r].load() == c.want[r].load());
    CHECK(team_regions(h.t) == regions0 + c.led0.load());
    // Without a team the parts run one after the other on the caller, each a view of the caller alone.
    unsigned seen = 0;
    team_fork(team_view{}, 1, [](void *p, unsigned part, team_view v) {
        CHECK(!v.t && v.width == 1);
        *static_cast<unsigned *>(p) = *static_cast<unsigned *>(p) * 2 + part + 1;
    }, &seen);
    CHECK(seen == 4);
}

uint32_t csr_seen[team_max_width];
void csr_body(void *, unsigned rank, unsigned) { csr_seen[rank] = _mm_getcsr(); }
void csr_part(void *, unsigned part, team_view v) {
    if (part == 1) csr_seen[v.base] = _mm_getcsr();
}

void mxcsr(const std::vector<int> &cpus) {
    const team_options o = options(cpus);
    holder h(o);
    if (!h.t) return;
    const uint32_t old = _mm_getcsr();
    for (const uint32_t csr : {old | 0x8040, old}) {  // FTZ and DAZ, then back
        _mm_setcsr(csr);
        team_run(h.t, o.width, csr_body, nullptr);
        for (unsigned r = 0; r < o.width; ++r) CHECK(csr_seen[r] == csr);
        csr_seen[o.width - 1] = 0;
        team_fork(team_all(h.t), o.width - 1, csr_part, nullptr);
        CHECK(csr_seen[o.width - 1] == csr);
        _mm_setcsr(old);
    }
}

std::atomic<uint64_t> park_count{0};
void park_body(void *, unsigned, unsigned) { park_count.fetch_add(1, std::memory_order_relaxed); }
void park_part(void *, unsigned, team_view v) { team_run(v, park_body, nullptr); }

// Short spin and park times so the workers cross spin -> MWAITX -> park between regions; regions of random width
// (ranks beyond it stay parked), random early wakes (team_wake) of another view between them, and forks.
void park(const std::vector<int> &cpus) {
    team_options o = options(cpus);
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
            const unsigned base = unsigned(g.below(o.width));
            team_wake(team_view{h.t, base, 1 + unsigned(g.below(o.width - base))});
            if (g.below(2)) usleep(unsigned(g.below(60)));
        }
        if (g.below(4) == 0) {
            team_fork(team_all(h.t), 1 + unsigned(g.below(o.width - 1)), park_part, nullptr);
            want += o.width;
        } else {
            team_run(h.t, w, park_body, nullptr);
            want += w;
        }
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
    team_cpus = cpus;
    double t[6] = {t0};
    regions(cpus);
    t[1] = gate::seconds();
    forks(cpus);
    t[2] = gate::seconds();
    mxcsr(cpus);
    park(cpus);
    t[3] = gate::seconds();
    failures(cpus);
    t[4] = gate::seconds();
    std::printf("team_gate: %u cpus, %.2f s (regions %.2f, forks %.2f, mxcsr+park %.2f, failures %.2f)\n",
                unsigned(cpus.size()), t[4] - t0, t[1] - t[0], t[2] - t[1], t[3] - t[2], t[4] - t[3]);
    return gate::finish("team_gate");
}
