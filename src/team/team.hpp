// SPDX-License-Identifier: LGPL-3.0-or-later
// The team (contract 02: threads are a prepared resource; bench/runs/2026-10-22_mt/PLAN.md P0): worker threads
// pinned to the caller's CPUs, created once by team_prepare inside caller storage (stacks included, no allocation
// later) and reused by every operation. Rank 0 is the calling thread, which owns the team; one region at a time.
//
// A region runs fn(ctx, rank, width) on ranks 0 .. width-1 (width <= the team's width) and returns when all of
// them have returned. Inside, team_barrier(t, rank) waits for the region's width ranks. Ranks beyond the width
// are not woken.
//
// Costs this layout is built for (measured, bench/runs/2026-10-22_mt BRIEF §7): one cache line between cores of a
// CCD 96-116 ns there and back, 417 ns across CCDs; a futex wake after 2 ms idle 12-14 us, a MONITORX/MWAITX wake
// 0.25-0.32 us at ~21 W idle (spinning: 53-55 W). So:
//  - every line has one writer: rank r's mailbox (the controller writes it, r reads it), r's ack and barrier lines
//    (r writes them); a dispatch is width-1 stores, a join width-1 loads, nobody shares a written line;
//  - an idle worker spins for spin_ns, then waits in MWAITX on its mailbox line (woken by the controller's store,
//    no system call), then after park_us of idle parks on the team's futex word with its rank's bit; the controller
//    reads the parked ranks' mask once per region and makes one futex call (a bitset wake) only when a rank of the
//    region is among them (ranks beyond the width stay parked: no call for them);
//  - team_wake starts that wake ahead of a region (an operation calls it before its planning and tables, so parked
//    workers come up while the caller works); a no-op when none of the ranks is parked;
//  - barrier ids are (region epoch << 16) + index, monotonic across regions, so no barrier state is reset.
#pragma once
#include "common/status.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

namespace sbn4 {

inline constexpr unsigned team_max_width = 64;

enum class team_barrier_kind : uint8_t {
    central,        // one arrival counter, the last arriver releases
    gather,         // every rank flags its own line, rank 0 polls them and releases on its line
    dissemination,  // ceil(log2 width) rounds of pairwise flags, no shared counter
};

struct team_options {
    const int *cpus = nullptr;    // width CPUs in rank order; cpus[0] is the controller's: the caller runs there (the
                                  // team does not pin it; a caller sharing a worker's CPU makes every wait a yield)
    unsigned width = 1;           // 1 .. team_max_width
    size_t stack_bytes = 256u << 10;
    uint32_t spin_ns = 50000;     // idle worker: poll this long (a region after the caller computed 5-20 us: 200 ns at
                                  // width 8 with 50 us, 450 ns with 2 us; teambench results-v3.txt) ...
    uint32_t park_us = 50000;     // ... then MWAITX (pause without it) for this long, then park (0: never park)
    team_barrier_kind barrier = team_barrier_kind::central;  // teambench v0: the steadiest at w2-w8 (36-47, 98-113,
                                                              // 177-180 ns)
};

class team;
using team_fn = void (*)(void *ctx, unsigned rank, unsigned width);

// Caller storage for a team of these options: the control block and width-1 stacks (4 KiB aligned).
size_t team_storage_bytes(const team_options &o) noexcept;
// Creates width-1 workers pinned to cpus[1..]. Fails (insufficient, nothing left behind) when the storage is too
// small, a CPU cannot be used or a thread cannot be created; unsupported for a width outside 1 .. 64.
status team_prepare(team **out, const team_options &o, void *storage, size_t bytes) noexcept;
// Stops and joins the workers; in checked builds also verifies every stack's guard words.
void team_destroy(team *t) noexcept;

namespace detail {

struct alignas(64) team_mailbox {  // written by the controller only
    std::atomic<uint64_t> epoch{0};
    team_fn fn = nullptr;
    void *ctx = nullptr;
    uint32_t width = 0;
    uint32_t mxcsr = 0;
};
struct alignas(64) team_flag {      // written by one rank only
    std::atomic<uint64_t> v{0};
};
struct alignas(64) team_rank {      // private to one rank: its barrier index in the current region
    uint64_t epoch = 0;
    uint32_t index = 0;
    uint32_t self = 0;              // its rank (set once by team_prepare)
    class sbn4::team *owner = nullptr;
};
inline constexpr unsigned team_rounds = 6;  // dissemination rounds for 64 ranks

}  // namespace detail

class team {
public:
    // Read by every rank (the waits and barriers) and written only when a worker parks or is woken from it.
    unsigned width = 0;
    team_barrier_kind barrier_kind = team_barrier_kind::central;
    bool mwaitx = false;
    std::atomic<uint32_t> park_word{0};           // the parked workers' futex word (the controller bumps it to wake)
    uint64_t spin_ticks = 0, park_ticks = 0;
    std::atomic<uint64_t> parked{0};              // bit r: worker r parked (it sets and clears its bit)
    void *stacks = nullptr;
    size_t stack_bytes = 0;
    // The controller's region counter, on a line of its own: on the line above it cost an empty region w8 ~95 ns
    // (the workers' waits reread that line after each write). The flags below keep their offsets: one more line ahead
    // of them moved central_arrive's 128-byte pair and the central barrier w8 went 180 -> 240 ns (teambench
    // results-v3.txt).
    alignas(64) uint64_t epoch = 0;
    alignas(64) detail::team_flag central_arrive;
    detail::team_mailbox mail[team_max_width];
    detail::team_flag ack[team_max_width];        // worker r: the last region epoch it finished
    detail::team_flag arrive[team_max_width];     // gather barrier: rank r's last barrier id
    detail::team_flag release;                    // gather / central barrier: the last released id
    detail::team_flag diss[team_max_width][detail::team_rounds];  // dissemination: [receiver][round]
    detail::team_rank rank[team_max_width];
    uint64_t threads[team_max_width] = {};        // pthread_t of each worker

    void run(unsigned w, team_fn fn, void *ctx) noexcept;
    // Wakes the parked ones among ranks 1 .. w-1 (one system call when there are any).
    void wake(unsigned w) noexcept;

    // The barrier of the current region (rank r of the region's width).
    void sync(unsigned r) noexcept {
        detail::team_rank &me = rank[r];
        const uint64_t id = (me.epoch << 16) + ++me.index;
        const unsigned w = mail[r].width;
        if (w <= 1) return;
        switch (barrier_kind) {
        case team_barrier_kind::central:
            if (central_arrive.v.fetch_add(1, std::memory_order_acq_rel) == w - 1) {
                central_arrive.v.store(0, std::memory_order_relaxed);
                release.v.store(id, std::memory_order_release);
            } else {
                wait_at_least(release.v, id);
            }
            return;
        case team_barrier_kind::gather:
            if (r == 0) {
                for (unsigned q = 1; q < w; ++q) wait_at_least(arrive[q].v, id);
                release.v.store(id, std::memory_order_release);
            } else {
                arrive[r].v.store(id, std::memory_order_release);
                wait_at_least(release.v, id);
            }
            return;
        case team_barrier_kind::dissemination:
            for (unsigned k = 0, d = 1; d < w; ++k, d <<= 1) {
                diss[(r + d) % w][k].v.store(id, std::memory_order_release);
                wait_at_least(diss[r][k].v, id);
            }
            return;
        }
    }

    // Wait until flags[lo .. hi) all reach v, polling them together (independent loads: one poll costs about one line
    // transfer however many there are; the join of a region). The same backoff as wait_at_least. (A barrier where
    // every rank polls every rank's line this way costs 387 ns at width 8 against 173-183 for central: eight readers
    // of eight lines; teambench results-v1.txt.)
    static void wait_all(const detail::team_flag *flags, unsigned lo, unsigned hi, uint64_t v) noexcept {
        for (unsigned i = 0;; ++i) {
            uint64_t least = ~uint64_t(0);
            for (unsigned q = lo; q < hi; ++q) {
                const uint64_t x = flags[q].v.load(std::memory_order_acquire);
                least = x < least ? x : least;
            }
            if (least >= v) return;
            if (i >= 4096) _mm_pause();
            if (i >= (1u << 20)) yield();
        }
    }

    // Spin (pause after the first 4096 polls); past ~2^20 polls (around a millisecond) yield the CPU each poll, so a
    // rank that shares its CPU with another (a caller off cpus[0], an oversubscribed machine) still gets to run.
    static void wait_at_least(const std::atomic<uint64_t> &x, uint64_t v) noexcept {
        for (unsigned i = 0; x.load(std::memory_order_acquire) < v; ++i) {
            if (i >= 4096) _mm_pause();
            if (i >= (1u << 20)) yield();
        }
    }
    static void yield() noexcept;
};

inline unsigned team_width(const team *t) noexcept { return t ? t->width : 1; }
// One region on ranks 0 .. width-1; width <= team_width(t); t == nullptr or width 1 runs fn(ctx, 0, 1) inline.
inline void team_run(team *t, unsigned width, team_fn fn, void *ctx) noexcept {
    if (!t || width <= 1) {
        if (t) {
            t->rank[0].epoch = t->epoch;
            t->rank[0].index = 0;
            t->mail[0].width = 1;
        }
        fn(ctx, 0, 1);
        return;
    }
    t->run(width, fn, ctx);
}
inline void team_barrier(team *t, unsigned rank) noexcept {
    if (t) t->sync(rank);
}
// A hint that a region of this width follows soon: parked workers among its ranks start waking now (a futex wake
// takes ~5.5 us at width 8 after the worker's CPU has idled), so the caller's work until the region hides it. No
// effect on a spinning or MWAITX worker, nor on correctness: team_run wakes whoever is still parked.
inline void team_wake(team *t, unsigned width) noexcept {
    if (t && width > 1 && t->parked.load(std::memory_order_relaxed)) t->wake(width);
}

}  // namespace sbn4
