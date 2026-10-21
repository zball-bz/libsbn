// SPDX-License-Identifier: LGPL-3.0-or-later
// The team runtime (team.hpp): creation in caller storage, the dispatch and join of a region, the workers' wait.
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

constexpr uint64_t stop_epoch = ~uint64_t(0);
constexpr uint64_t guard_word = 0x5b4e3474656d6d21ull;  // the low end of every worker stack
constexpr unsigned guard_words = 64;
constexpr size_t page = 4096;

size_t round_up(size_t n, size_t a) { return (n + a - 1) / a * a; }
size_t stack_size(const team_options &o) {
    return round_up(o.stack_bytes < (64u << 10) ? (64u << 10) : o.stack_bytes, page);
}

long futex(std::atomic<uint32_t> *word, int op, uint32_t value) {
    return syscall(SYS_futex, reinterpret_cast<uint32_t *>(word), op, value, nullptr, nullptr, 0);
}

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
// park on the mailbox futex. The parked handshake: the worker raises `parked` (a full barrier) before rereading the
// epoch; the controller stores the epoch, fences, then reads `parked` (team::run), so one of them sees the other.
[[gnu::target("mwaitx")]] uint64_t wait_region(team &t, unsigned r, uint64_t seen) {
    detail::team_mailbox &m = t.mail[r];
    uint64_t e = m.epoch.load(std::memory_order_acquire);
    if (e != seen) return e;
    const uint64_t t0 = __rdtsc();
    while (__rdtsc() - t0 < t.spin_ticks) {
        _mm_pause();
        if ((e = m.epoch.load(std::memory_order_acquire)) != seen) return e;
    }
    uint64_t idle0 = __rdtsc();
    for (;;) {
        if (t.mwaitx) {
            _mm_monitorx(&m.epoch, 0, 0);
            if ((e = m.epoch.load(std::memory_order_acquire)) != seen) return e;
            _mm_mwaitx(2, 0, 200000);  // C1 hint, timer on: rechecks the park clock every ~67 us
        } else {
            for (int i = 0; i < 64; ++i) _mm_pause();
        }
        if ((e = m.epoch.load(std::memory_order_acquire)) != seen) return e;
        if (t.park_ticks && __rdtsc() - idle0 > t.park_ticks) {
            t.parked.fetch_add(1, std::memory_order_seq_cst);
            if (m.epoch.load(std::memory_order_seq_cst) == seen)
                futex(&m.futex, FUTEX_WAIT_PRIVATE, uint32_t(seen));
            t.parked.fetch_sub(1, std::memory_order_relaxed);
            if ((e = m.epoch.load(std::memory_order_acquire)) != seen) return e;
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
        const uint64_t e = wait_region(t, r, seen);
        if (e == stop_epoch) return nullptr;
        seen = e;
        detail::team_mailbox &m = t.mail[r];
        if (m.mxcsr != csr) _mm_setcsr(csr = m.mxcsr);
        self->epoch = e;
        self->index = 0;
        m.fn(m.ctx, r, m.width);
        t.ack[r].v.store(e, std::memory_order_release);
    }
}

void stop(team *t, unsigned created) {
    for (unsigned r = 1; r <= created; ++r) {
        t->mail[r].futex.store(uint32_t(stop_epoch), std::memory_order_relaxed);
        t->mail[r].epoch.store(stop_epoch, std::memory_order_seq_cst);
        futex(&t->mail[r].futex, FUTEX_WAKE_PRIVATE, 1);
    }
    for (unsigned r = 1; r <= created; ++r) pthread_join(pthread_t(t->threads[r]), nullptr);
}

}  // namespace

void team::yield() noexcept { sched_yield(); }

void team::run(unsigned w, team_fn fn, void *ctx) noexcept {
    SBN4_REQUIRE(w >= 1 && w <= width, "team region width within the team");
    const uint64_t e = ++epoch;
    const uint32_t csr = _mm_getcsr();
    for (unsigned r = 1; r < w; ++r) {
        detail::team_mailbox &m = mail[r];
        m.fn = fn;
        m.ctx = ctx;
        m.width = w;
        m.mxcsr = csr;
        m.futex.store(uint32_t(e), std::memory_order_relaxed);
        m.epoch.store(e, std::memory_order_release);
    }
    if (park_ticks) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (parked.load(std::memory_order_relaxed))
            for (unsigned r = 1; r < w; ++r) futex(&mail[r].futex, FUTEX_WAKE_PRIVATE, 1);
    }
    mail[0].width = w;
    rank[0].epoch = e;
    rank[0].index = 0;
    fn(ctx, 0, w);
    for (unsigned r = 1; r < w; ++r) wait_at_least(ack[r].v, e);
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
    t->barrier_kind = o.barrier;
    const double f = tsc_per_ns();
    t->spin_ticks = uint64_t(double(o.spin_ns) * f);
    t->park_ticks = uint64_t(double(o.park_us) * 1000.0 * f);
    t->mwaitx = has_mwaitx();
    t->stack_bytes = stack_size(o);
    t->stacks = base + round_up(sizeof(team), page);
    for (unsigned r = 0; r < o.width; ++r) {
        t->rank[r].owner = t;
        t->rank[r].self = r;
    }
    for (unsigned r = 1; r < o.width; ++r) {
        uint8_t *stack = static_cast<uint8_t *>(t->stacks) + size_t(r - 1) * t->stack_bytes;
        for (unsigned i = 0; i < guard_words; ++i) reinterpret_cast<uint64_t *>(stack)[i] = guard_word;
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

void team_destroy(team *t) noexcept {
    if (!t) return;
    stop(t, t->width - 1);
    for (unsigned r = 1; r < t->width; ++r) {
        const uint64_t *g = reinterpret_cast<const uint64_t *>(static_cast<uint8_t *>(t->stacks) +
                                                               size_t(r - 1) * t->stack_bytes);
        for (unsigned i = 0; i < guard_words; ++i) SBN4_REQUIRE(g[i] == guard_word, "team worker stack within its bytes");
    }
    t->~team();
}

}  // namespace sbn4
