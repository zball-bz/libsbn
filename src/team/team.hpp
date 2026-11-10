// SPDX-License-Identifier: LGPL-3.0-or-later
// The team (contract 02: threads are a prepared resource; bench/runs/2026-10-22_mt/PLAN.md P0): worker threads
// pinned to the caller's CPUs, created once by team_prepare inside caller storage (stacks included, no allocation
// later) and reused by every operation. Rank 0 is the calling thread, which owns the team. Below every worker stack lies
// a guard with no access (refactor R2, docs/design/team-api.md 12): a worker that runs past its stack faults there.
//
// Work runs on views: ranks base .. base+width-1 of the team, led by the thread of rank base. team_run(view, fn,
// ctx) runs fn(ctx, rank, width) on the view's ranks (rank counted from base) and returns when all of them have
// returned; inside, team_barrier(view, rank) waits for them. team_fork(view, split, fn, ctx) runs two parts at once:
// fn(ctx, 0, ranks [0, split)) on the calling thread and fn(ctx, 1, ranks [split, width)) on the thread of rank
// base + split, each the leader of its part, and returns when both have; parts fork again the same way (owner
// 2026-10-22: binary splitting runs subtrees on disjoint ranks, 0-3 and 4-7, decided before the API sets). Ranks
// outside a region are not woken. A leader starts a region or fork only while the view's other ranks are idle (not
// inside a region or fork part that holds them); checked builds verify that and the leader's thread.
//
// Costs this layout is built for (measured, bench/runs/2026-10-22_mt BRIEF §7): one cache line between cores of a
// CCD 96-116 ns there and back, 417 ns across CCDs; a futex wake after 2 ms idle 12-14 us, a MONITORX/MWAITX wake
// 0.25-0.32 us at ~21 W idle (spinning: 53-55 W). So:
//  - every line has one writer at a time: rank r's mailbox (the leader of the region or fork that holds r writes it,
//    r reads it) and r's ack (r writes it); each rank owns a slot it uses while it leads (its regions' barrier: an
//    arrival count and a release line; the slot's region counter is on the rank's own line), so parts running at
//    once share no written line;
//  - an idle worker spins for spin_ns, then waits in MWAITX on its mailbox line (woken by the leader's store, no
//    system call), then after park_us of idle parks on the team's futex word with its rank's bit; the leader reads
//    the parked ranks' mask once per region and makes one futex call (a bitset wake) only when a rank of the region
//    is among them;
//  - team_wake starts that wake ahead of a region (an operation calls it before its planning and tables, so parked
//    workers come up while the caller works); a no-op when none of the ranks is parked;
//  - a region is (slot, id) with ids counted per slot, its token (slot << 48) + id unique in the team: a worker waits
//    for its mailbox's token to change and acknowledges with it, whoever leads; barrier ids are (id << 16) + index,
//    monotonic per slot, so no barrier state is reset.
#pragma once
#include "common/machine.hpp"
#include "common/status.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace sbn4 {

inline constexpr unsigned team_max_width = 64;

struct team_options {
    const int *cpus = nullptr;    // width CPUs in rank order; cpus[0] is the controller's: the caller runs there (the
                                  // team does not pin it; a caller sharing a worker's CPU makes every wait a yield)
    unsigned width = 1;           // 1 .. team_max_width
    size_t stack_bytes = 256u << 10;  // per worker (a worker that leads a part runs the part's leader code on it), with
                                      // 256 KiB of no access below it (team_storage_bytes)
    uint32_t spin_ns = 50000;     // idle worker: poll this long (a region after the caller computed 5-20 us: 200 ns at
                                  // width 8 with 50 us, 450 ns with 2 us; teambench results-v3.txt) ...
    uint32_t park_us = 50000;     // ... then MWAITX (pause without it) for this long, then park (0: never park)
    bool paint_stacks = false;    // fill every worker stack with a pattern first, for team_stack_used (gates)
};

class team;
using team_fn = void (*)(void *ctx, unsigned rank, unsigned width);

// Ranks base .. base+width-1 of a team (team == nullptr: the calling thread alone). Its leader is rank base.
struct team_view {
    team *t = nullptr;
    unsigned base = 0, width = 1;
};
using team_fork_fn = void (*)(void *ctx, unsigned part, team_view part_view);

// Caller storage for a team of these options: the control block and width-1 stacks, each above a 256 KiB guard
// (4 KiB aligned).
size_t team_storage_bytes(const team_options &o) noexcept;
// Creates width-1 workers pinned to cpus[1..]. Fails (insufficient, nothing left behind) when the storage is too
// small, a CPU cannot be used or a thread cannot be created; unsupported for a width outside 1 .. 64. Every worker's
// guard gets no access (mprotect inside the storage: a worker that runs past its stack faults), unless the storage
// takes no 4 KiB protection (a caller's hugetlb page): then none does, and team::guarded is false.
status team_prepare(team **out, const team_options &o, void *storage, size_t bytes) noexcept;
// Stops and joins the workers and gives the guards back their access (read and write); in checked builds also
// verifies every stack's guard words.
void team_destroy(team *t) noexcept;
// The bytes of worker r's stack written since team_prepare (its thread descriptor at the top included), for a team
// prepared with paint_stacks (else 0): what a quote of the workers' stack must cover.
size_t team_stack_used(const team *t, unsigned r) noexcept;

namespace detail {

struct alignas(64) team_mailbox {  // written by the leader that holds the rank (one at a time)
    std::atomic<uint64_t> token{0};   // the last region given to the rank: (slot << 48) + its id in the slot
    team_fn fn = nullptr;
    void *ctx = nullptr;
    uint32_t base = 0, width = 0;     // the region's view
    uint32_t mxcsr = 0;
};
struct alignas(64) team_flag {      // written by one rank only
    std::atomic<uint64_t> v{0};
};
struct alignas(64) team_rank {      // private to one rank: the region it runs now
    uint64_t count = 0;             // the regions and forks it led (its slot's ids: a slot's leader is always it)
    uint64_t id = 0;                // the region's id in its slot
    uint32_t index = 0;             // the barriers it passed in the region
    uint32_t base = 0, width = 1;   // the region's view
    uint32_t self = 0;              // its rank (set once by team_prepare)
    class sbn4::team *owner = nullptr;
};
}  // namespace detail

class team {
public:
    // Read by every rank (the waits and barriers) and written only when a worker parks or is woken from it.
    unsigned width = 0;
    bool mwaitx = false, painted = false;
    bool guarded = false;                         // the workers' guards are protected (team_prepare)
    std::atomic<uint32_t> park_word{0};           // the parked workers' futex word (a leader bumps it to wake)
    uint64_t spin_ticks = 0, park_ticks = 0;
    std::atomic<uint64_t> parked{0};              // bit r: worker r parked (it sets and clears its bit)
    void *stacks = nullptr;
    size_t stack_bytes = 0;
    // Slot s (the regions rank s leads): its central barrier's arrival count and last released id. Every line below
    // sits at the offset (mod 4096) and in the half of its 128-byte pair that the layout before the split had: central
    // w8 168-184 ns and an empty region 124-132 as before it; slot 0's arrive and release in one 256-byte slot instead
    // 204-262 ns, and with the halves of their pairs swapped 233-244 (teambench results-v3.txt, results-v4.txt). The
    // unused lines keep those offsets.
    detail::team_flag unused1;
    detail::team_flag arrive[team_max_width];
    detail::team_flag unused66;
    detail::team_mailbox mail[team_max_width];
    detail::team_flag ack[team_max_width];        // worker r: the token of the last region it finished
    detail::team_flag release[team_max_width];
    detail::team_flag unused259;
    detail::team_rank rank[team_max_width];
    uint64_t threads[team_max_width] = {};        // pthread_t of each worker (0: the thread that prepared the team)

    void run(team_view v, team_fn fn, void *ctx) noexcept;
    void fork(team_view v, unsigned split, team_fork_fn fn, void *ctx) noexcept;
    // Wakes the parked ones among the ranks in `ranks` (one system call when there are any).
    void wake(uint64_t ranks) noexcept;

    // The barrier of the region rank r (absolute) runs now.
    void sync(unsigned r) noexcept {
        detail::team_rank &me = rank[r];
        if (me.width <= 1) return;
        const uint64_t id = (me.id << 16) + ++me.index;
        if (arrive[me.base].v.fetch_add(1, std::memory_order_acq_rel) == me.width - 1) {
            arrive[me.base].v.store(0, std::memory_order_relaxed);
            release[me.base].v.store(id, std::memory_order_release);
        } else {
            wait_at_least(release[me.base].v, id);
        }
    }

    // Wait until flags[lo .. hi) all hold v, polling them together (independent loads: one poll costs about one line
    // transfer however many there are; the join of a region). The same backoff as wait_at_least. (A barrier where
    // every rank polls every rank's line this way costs 387 ns at width 8 against 173-183 for central: eight readers
    // of eight lines; teambench results-v1.txt.)
    static void wait_all(const detail::team_flag *flags, unsigned lo, unsigned hi, uint64_t v) noexcept {
        for (unsigned i = 0;; ++i) {
            bool all = true;
            for (unsigned q = lo; q < hi; ++q) all &= flags[q].v.load(std::memory_order_acquire) == v;
            if (all) return;
            if (i >= 4096) machine::pause();
            if (i >= (1u << 20)) yield();
        }
    }

    // Spin (pause after the first 4096 polls); past ~2^20 polls (around a millisecond) yield the CPU each poll, so a
    // rank that shares its CPU with another (a caller off cpus[0], an oversubscribed machine) still gets to run.
    static void wait_at_least(const std::atomic<uint64_t> &x, uint64_t v) noexcept {
        for (unsigned i = 0; x.load(std::memory_order_acquire) < v; ++i) {
            if (i >= 4096) machine::pause();
            if (i >= (1u << 20)) yield();
        }
    }
    static void yield() noexcept;
};

inline unsigned team_width(const team *t) noexcept { return t ? t->width : 1; }
inline team_view team_all(team *t) noexcept { return {t, 0, team_width(t)}; }
// Ranks [first, first + width) of a view.
inline team_view team_part(team_view v, unsigned first, unsigned width) noexcept { return {v.t, v.base + first, width}; }
// Regions and forks rank 0 has led (a diagnostic: gates and drivers count a call's regions with it).
inline uint64_t team_regions(const team *t) noexcept { return t ? t->rank[0].count : 0; }

// One region on the view; called by the view's leader (rank base). No team or width 1 runs fn(ctx, 0, 1) inline.
inline void team_run(team_view v, team_fn fn, void *ctx) noexcept {
    if (!v.t || v.width <= 1) {
        if (v.t) {
            detail::team_rank &me = v.t->rank[v.base];
            me.base = v.base;
            me.width = 1;
            me.index = 0;
        }
        fn(ctx, 0, 1);
        return;
    }
    v.t->run(v, fn, ctx);
}
inline void team_run(team *t, unsigned width, team_fn fn, void *ctx) noexcept {   // ranks 0 .. width-1
    team_run(team_view{t, 0, width}, fn, ctx);
}
inline void team_barrier(team_view v, unsigned rank) noexcept {
    if (v.t) v.t->sync(v.base + rank);
}
inline void team_barrier(team *t, unsigned rank) noexcept {   // in a region on ranks 0 .. width-1
    if (t) t->sync(rank);
}
// Two parts at once (see the top); called by the view's leader. split in 1 .. width-1; without a team (or a view of
// one rank) the parts run one after the other on the caller, each a view of the caller alone.
inline void team_fork(team_view v, unsigned split, team_fork_fn fn, void *ctx) noexcept {
    if (!v.t || v.width <= 1) {
        fn(ctx, 0, team_view{v.t, v.base, 1});
        fn(ctx, 1, team_view{v.t, v.base, 1});
        return;
    }
    v.t->fork(v, split, fn, ctx);
}
// A hint that a region of this view follows soon: parked workers among its ranks start waking now (a futex wake
// takes ~5.5 us at width 8 after the worker's CPU has idled), so the caller's work until the region hides it. No
// effect on a spinning or MWAITX worker, nor on correctness: team_run wakes whoever is still parked.
inline void team_wake(team_view v) noexcept {
    if (!v.t || v.width <= 1 || !v.t->parked.load(std::memory_order_relaxed)) return;
    const uint64_t mask = v.width >= 64 ? ~uint64_t(0) : (uint64_t(1) << v.width) - 1;
    v.t->wake((mask << v.base) & ~(uint64_t(1) << v.base));
}
inline void team_wake(team *t, unsigned width) noexcept { team_wake(team_view{t, 0, width}); }

}  // namespace sbn4
