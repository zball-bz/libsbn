// SPDX-License-Identifier: LGPL-3.0-or-later
// The team runtime (team.hpp): creation in caller storage, the dispatch and join of a region and of a fork, the
// workers' wait.
#include "team/team.hpp"
#include "common/check.hpp"
#include <cpuid.h>
#include <ctime>
#include <linux/futex.h>
#include <new>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <x86intrin.h>

namespace sbn4 {
namespace {

constexpr uint64_t stop_token = ~uint64_t(0);
constexpr uint64_t id_mask = (uint64_t(1) << 48) - 1;
constexpr uint64_t guard_word = 0x5b4e3474656d6d21ull;  // the low end of every worker stack
constexpr unsigned guard_words = 64;
constexpr uint64_t paint_word = 0x6b63617473344e53ull;  // team_options::paint_stacks
constexpr size_t page = 4096;

size_t round_up(size_t n, size_t a) { return (n + a - 1) / a * a; }
size_t stack_size(const team_options &o) {
    return round_up(o.stack_bytes < (64u << 10) ? (64u << 10) : o.stack_bytes, page);
}

// The parked workers share one futex word; each waits with its rank's bit (r mod 32), so one bitset wake reaches
// exactly the ranks of a region (two ranks 32 apart share a bit: the other one wakes, finds no region, waits again).
void futex_wait(std::atomic<uint32_t> *word, uint32_t value, uint32_t bits) {
    syscall(SYS_futex, reinterpret_cast<uint32_t *>(word), FUTEX_WAIT_BITSET_PRIVATE, value, nullptr, nullptr, bits);
}
void futex_wake(std::atomic<uint32_t> *word, uint32_t bits) {
    syscall(SYS_futex, reinterpret_cast<uint32_t *>(word), FUTEX_WAKE_BITSET_PRIVATE, 0x7fffffff, nullptr, nullptr, bits);
}
uint32_t rank_bits(uint64_t ranks) { return uint32_t(ranks) | uint32_t(ranks >> 32); }

bool has_mwaitx() {
    unsigned a, b, c, d;
    if (__get_cpuid_max(0x80000000u, nullptr) < 0x80000001u) return false;
    __cpuid(0x80000001u, a, b, c, d);
    return (c >> 29) & 1;  // MONITORX / MWAITX (user mode on AMD)
}

double tsc_per_ns() {
    timespec a, b;
    clock_gettime(CLOCK_MONOTONIC_RAW, &a);
    const uint64_t c0 = __rdtsc();
    do clock_gettime(CLOCK_MONOTONIC_RAW, &b);
    while ((b.tv_sec - a.tv_sec) * 1000000000ll + (b.tv_nsec - a.tv_nsec) < 1000000);
    const uint64_t c1 = __rdtsc();
    return double(c1 - c0) / double((b.tv_sec - a.tv_sec) * 1000000000ll + (b.tv_nsec - a.tv_nsec));
}

// An idle worker's wait for its next region: spin, then MWAITX on the mailbox line (pause loops without it), then
// park on the team's futex word. The parked handshake: the worker sets its bit of `parked` (a full barrier), reads
// the word, then rereads the token; the leader stores the token, fences, then reads `parked` (team::run), so one of
// them sees the other; a wake bumps the word before the call, so a worker that read the old word and has not slept
// yet returns at once.
[[gnu::target("mwaitx")]] uint64_t wait_region(team &t, unsigned r, uint64_t seen) {
    detail::team_mailbox &m = t.mail[r];
    uint64_t e = m.token.load(std::memory_order_acquire);
    if (e != seen) return e;
    const uint64_t t0 = __rdtsc();
    while (__rdtsc() - t0 < t.spin_ticks) {
        _mm_pause();
        if ((e = m.token.load(std::memory_order_acquire)) != seen) return e;
    }
    uint64_t idle0 = __rdtsc();
    for (;;) {
        if (t.mwaitx) {
            _mm_monitorx(&m.token, 0, 0);
            if ((e = m.token.load(std::memory_order_acquire)) != seen) return e;
            _mm_mwaitx(2, 0, 200000);  // C1 hint, timer on: rechecks the park clock every ~67 us
        } else {
            for (int i = 0; i < 64; ++i) _mm_pause();
        }
        if ((e = m.token.load(std::memory_order_acquire)) != seen) return e;
        if (t.park_ticks && __rdtsc() - idle0 > t.park_ticks) {
            const uint64_t bit = uint64_t(1) << r;
            t.parked.fetch_or(bit, std::memory_order_seq_cst);
            const uint32_t word = t.park_word.load(std::memory_order_seq_cst);
            if (m.token.load(std::memory_order_seq_cst) == seen) futex_wait(&t.park_word, word, rank_bits(bit));
            t.parked.fetch_and(~bit, std::memory_order_relaxed);
            if ((e = m.token.load(std::memory_order_acquire)) != seen) return e;
            idle0 = __rdtsc();
        }
    }
}

void *worker_main(void *arg) {
    detail::team_rank *self = static_cast<detail::team_rank *>(arg);
    team &t = *self->owner;
    const unsigned r = self->self;
    uint32_t csr = _mm_getcsr();
    uint64_t seen = 0;
    for (;;) {
        const uint64_t token = wait_region(t, r, seen);
        if (token == stop_token) return nullptr;
        seen = token;
        detail::team_mailbox &m = t.mail[r];
        if (m.mxcsr != csr) _mm_setcsr(csr = m.mxcsr);
        self->id = token & id_mask;
        self->index = 0;
        self->base = m.base;
        self->width = m.width;
        m.fn(m.ctx, r - m.base, m.width);
        t.ack[r].v.store(token, std::memory_order_release);
    }
}

// A fork's second part, run on the part's leader as a region of that rank alone.
struct fork_job {
    team_fork_fn fn;
    void *ctx;
    team_view part;
};
void fork_part(void *ctx, unsigned, unsigned) {
    const fork_job &j = *static_cast<const fork_job *>(ctx);
    j.fn(j.ctx, 1, j.part);
}

void stop(team *t, unsigned created) {
    for (unsigned r = 1; r <= created; ++r) t->mail[r].token.store(stop_token, std::memory_order_seq_cst);
    t->park_word.store(t->park_word.load(std::memory_order_relaxed) + 1, std::memory_order_seq_cst);
    futex_wake(&t->park_word, ~uint32_t(0));
    for (unsigned r = 1; r <= created; ++r) pthread_join(pthread_t(t->threads[r]), nullptr);
}

}  // namespace

void team::yield() noexcept { sched_yield(); }

void team::wake(uint64_t ranks) noexcept {
    const uint64_t asleep = parked.load(std::memory_order_relaxed) & ranks;
    if (!asleep) return;
    park_word.store(park_word.load(std::memory_order_relaxed) + 1, std::memory_order_seq_cst);
    futex_wake(&park_word, rank_bits(asleep));
}

namespace {

uint64_t view_ranks(team_view v) {  // the view's ranks but its leader
    const uint64_t m = v.width >= 64 ? ~uint64_t(0) : (uint64_t(1) << v.width) - 1;
    return (m << v.base) & ~(uint64_t(1) << v.base);
}

// Checked builds: the view lies in the team, the caller is its leader's thread (rank 0's: any thread that is not a
// worker) and every other rank of it is idle (acknowledged the last region given to it): a region or fork from
// inside a region of the same ranks, or two leaders sharing a rank, stops here.
void check_view(const team &t, team_view v) {
    SBN4_REQUIRE(v.width >= 1 && v.base < t.width && v.width <= t.width - v.base, "team view within the team");
#if SBN4_CHECKED
    const pthread_t self = pthread_self();
    if (v.base) {
        SBN4_REQUIRE(pthread_equal(self, pthread_t(t.threads[v.base])), "team view led by its first rank's thread");
    } else {
        for (unsigned r = 1; r < t.width; ++r)
            SBN4_REQUIRE(!pthread_equal(self, pthread_t(t.threads[r])), "team view led by its first rank's thread");
    }
    for (unsigned r = v.base + 1; r < v.base + v.width; ++r)
        SBN4_REQUIRE(t.ack[r].v.load(std::memory_order_acquire) == t.mail[r].token.load(std::memory_order_relaxed),
                     "team view's ranks idle");
#endif
}

}  // namespace

void team::run(team_view v, team_fn fn, void *ctx) noexcept {
    check_view(*this, v);
    const unsigned lo = v.base, hi = v.base + v.width;
    const uint64_t id = ++rank[lo].count;
    const uint64_t token = (uint64_t(lo) << 48) + id;
    const uint32_t csr = _mm_getcsr();
    for (unsigned r = lo + 1; r < hi; ++r) {
        detail::team_mailbox &m = mail[r];
        m.fn = fn;
        m.ctx = ctx;
        m.base = lo;
        m.width = v.width;
        m.mxcsr = csr;
        m.token.store(token, std::memory_order_release);
    }
    if (park_ticks) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (parked.load(std::memory_order_relaxed)) wake(view_ranks(v));
    }
    detail::team_rank &me = rank[lo];
    me.id = id;
    me.index = 0;
    me.base = lo;
    me.width = v.width;
    fn(ctx, 0, v.width);
    wait_all(ack, lo + 1, hi, token);
}

void team::fork(team_view v, unsigned split, team_fork_fn fn, void *ctx) noexcept {
    check_view(*this, v);
    SBN4_REQUIRE(split >= 1 && split < v.width, "team fork split inside the view");
    const unsigned leader = v.base + split;
    fork_job job{fn, ctx, team_view{this, leader, v.width - split}};
    const uint64_t token = (uint64_t(v.base) << 48) + ++rank[v.base].count;
    detail::team_mailbox &m = mail[leader];
    m.fn = fork_part;
    m.ctx = &job;
    m.base = leader;
    m.width = 1;
    m.mxcsr = _mm_getcsr();
    m.token.store(token, std::memory_order_release);
    if (park_ticks) {  // both parts are about to use their ranks: one wake for all of them
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (parked.load(std::memory_order_relaxed)) wake(view_ranks(v));
    }
    fn(ctx, 0, team_view{this, v.base, split});
    wait_all(ack, leader, leader + 1, token);
}

size_t team_storage_bytes(const team_options &o) noexcept {
    if (o.width < 1 || o.width > team_max_width) return 0;
    return round_up(sizeof(team), page) + page + size_t(o.width - 1) * stack_size(o);
}

status team_prepare(team **out, const team_options &o, void *storage, size_t bytes) noexcept {
    *out = nullptr;
    if (o.width < 1 || o.width > team_max_width || (o.width > 1 && !o.cpus))
        return {code::unsupported, subject::threads, o.width, 0, team_max_width};
    const size_t need = team_storage_bytes(o);
    if (!storage || bytes < need) return {code::insufficient, subject::memory_bytes, 0, need, bytes};
    uint8_t *base = reinterpret_cast<uint8_t *>(round_up(reinterpret_cast<uintptr_t>(storage), page));
    team *t = new (base) team();
    t->width = o.width;
    const double f = tsc_per_ns();
    t->spin_ticks = uint64_t(double(o.spin_ns) * f);
    t->park_ticks = uint64_t(double(o.park_us) * 1000.0 * f);
    t->mwaitx = has_mwaitx();
    t->stack_bytes = stack_size(o);
    t->stacks = base + round_up(sizeof(team), page);
    t->painted = o.paint_stacks;
    t->threads[0] = uint64_t(pthread_self());
    for (unsigned r = 0; r < o.width; ++r) {
        t->rank[r].owner = t;
        t->rank[r].self = r;
    }
    for (unsigned r = 1; r < o.width; ++r) {
        uint8_t *stack = static_cast<uint8_t *>(t->stacks) + size_t(r - 1) * t->stack_bytes;
        for (unsigned i = 0; i < guard_words; ++i) reinterpret_cast<uint64_t *>(stack)[i] = guard_word;
        if (o.paint_stacks)
            for (size_t i = guard_words; i < t->stack_bytes / 8; ++i) reinterpret_cast<uint64_t *>(stack)[i] = paint_word;
        pthread_attr_t attr;
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(o.cpus[r], &set);
        bool ok = pthread_attr_init(&attr) == 0;
        ok = ok && pthread_attr_setstack(&attr, stack, t->stack_bytes) == 0;
        ok = ok && pthread_attr_setaffinity_np(&attr, sizeof set, &set) == 0;
        pthread_t th{};
        ok = ok && pthread_create(&th, &attr, worker_main, &t->rank[r]) == 0;
        pthread_attr_destroy(&attr);
        if (!ok) {
            stop(t, r - 1);
            t->~team();
            return {code::insufficient, subject::threads, r, uint64_t(o.cpus[r]), 0};
        }
        t->threads[r] = uint64_t(th);
    }
    *out = t;
    return ok_status();
}

size_t team_stack_used(const team *t, unsigned r) noexcept {
    if (!t || !t->painted || r < 1 || r >= t->width) return 0;
    const uint64_t *s = reinterpret_cast<const uint64_t *>(static_cast<const uint8_t *>(t->stacks) +
                                                           size_t(r - 1) * t->stack_bytes);
    size_t i = guard_words;
    while (i < t->stack_bytes / 8 && s[i] == paint_word) ++i;
    return t->stack_bytes - 8 * i;
}

void team_destroy(team *t) noexcept {
    if (!t) return;
    stop(t, t->width - 1);
    for (unsigned r = 1; r < t->width; ++r) {
        const uint64_t *g = reinterpret_cast<const uint64_t *>(static_cast<uint8_t *>(t->stacks) +
                                                               size_t(r - 1) * t->stack_bytes);
        for (unsigned i = 0; i < guard_words; ++i)
            SBN4_REQUIRE(g[i] == guard_word, "team worker stack within its bytes");
    }
    t->~team();
}

}  // namespace sbn4
