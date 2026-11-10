// SPDX-License-Identifier: LGPL-3.0-or-later
// The execution context of a plan-layer call (docs/design/team-api.md §4, owner 2026-10-22): the value-stack frame
// its temporaries come from and the team ranks it may use, passed explicitly (contract 01: the core and plan layers
// read no hidden or thread-local state). One object instead of two parameters, so a nested call cannot drop the
// team (a defaulted team parameter compiled and ran serially: the fold's mullo, W8 2.1x against 4.3x on the team at
// 71468 limbs) and a fork splits the threads and the memory together (exec_fork).
#pragma once
#include "common/frame.hpp"
#include "team/team.hpp"
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace sbn4 {

struct exec {
    frame &stack;
    team_view team{};   // ranks team.base .. team.base + team.width - 1, led by the calling thread; {}: the caller alone
};
// (contract 01 "结构布局": passed by reference into every planned call; a frame is four words)
static_assert(sizeof(frame) == 32 && sizeof(team_view) == 16 && sizeof(exec) == 24 && std::is_trivially_copyable_v<team_view>);

// Two parts at once (team_fork) with the frame split as well: part 0 runs on the calling thread on ranks
// [0, split) of e.team with a frame of the first bytes0 of e.stack's room, part 1 on rank e.team.base + split with
// ranks [split, width) and the next bytes1 (a LIFO frame cannot serve two parts at once); returns when both have,
// e.stack rewound. Without a team, or a team of one rank, the parts run one after the other on the caller, each with
// its own frame. Part 1 runs on that worker's stack (team_options::stack_bytes): its call chain must fit there.
using exec_fork_fn = void (*)(void *ctx, unsigned part, const exec &part_exec);

namespace detail {
struct exec_fork_job {
    frame part[2];
    exec_fork_fn fn;
    void *ctx;
};
inline void exec_fork_part(void *p, unsigned part, team_view v) {
    auto &j = *static_cast<exec_fork_job *>(p);
    j.fn(j.ctx, part, exec{j.part[part], v});
}
}  // namespace detail

inline void exec_fork(const exec &e, unsigned split, size_t bytes0, size_t bytes1, exec_fork_fn fn, void *ctx) noexcept {
    frame_scope scope(e.stack);
    detail::exec_fork_job job{{e.stack.sub(bytes0), e.stack.sub(bytes1)}, fn, ctx};
    team_fork(e.team, split, detail::exec_fork_part, &job);
    SBN4_FRAME_RETIRED(job.part[0]);   // part 0's overrun would sit in part 1's frame, part 1's in the caller's next take
    SBN4_FRAME_RETIRED(job.part[1]);
}

// dst[0 .. n) = src[0 .. n) (64-bit words, not overlapping), and dst[0 .. n) = 0: from exec_copy_min words on the
// first exec_copy_width ranks of e's team, each a contiguous part, else on the caller. A copy is memory-bound and one
// core streams a fraction of the chip's bandwidth: the fp division's copies took about a quarter of the caller's time
// on 16 ranks at 1M limbs. More ranks reach into the other CCD (the bh sets' ranks 8-15), whose cores pull the data
// across the fabric and leave it there for the caller: 16 ranks cost fp inv 6-20 % against 8 at 262K-1M limbs
// (bench/runs/2026-10-30_divmt/copycap1.tsv); 8 and 4 measured the same. 8192 words: 4096-16384 within 1 %
// (copymin2.tsv), 65536 left 2-5 % of fp div at 32K-98K limbs (copymin1.tsv).
inline constexpr size_t exec_copy_min = 8192;
inline constexpr unsigned exec_copy_width = 8;

namespace detail {
struct copy_job {
    unsigned char *dst;
    const unsigned char *src;   // nullptr: zero
    size_t bytes;
};
inline void copy_part(void *p, unsigned rank, unsigned width) {
    const auto &j = *static_cast<const copy_job *>(p);
    const size_t chunk = (j.bytes / width + 63) & ~size_t(63), begin = rank * chunk;
    if (begin >= j.bytes) return;
    const size_t n = j.bytes - begin < chunk ? j.bytes - begin : chunk;
    if (j.src) std::memcpy(j.dst + begin, j.src + begin, n);
    else std::memset(j.dst + begin, 0, n);
}
inline void copy_on(const exec &e, uint64_t *dst, const uint64_t *src, size_t n) noexcept {
    const unsigned w = e.team.width < exec_copy_width ? e.team.width : exec_copy_width;
    if (n < exec_copy_min || !e.team.t || w < 2) {
        if (n && src) std::memcpy(dst, src, n * sizeof(uint64_t));
        else if (n) std::memset(dst, 0, n * sizeof(uint64_t));
        return;
    }
    copy_job j{reinterpret_cast<unsigned char *>(dst), reinterpret_cast<const unsigned char *>(src), n * sizeof(uint64_t)};
    team_run(team_part(e.team, 0, w), copy_part, &j);
}
}  // namespace detail

inline void exec_copy(const exec &e, uint64_t *dst, const uint64_t *src, size_t n) noexcept { detail::copy_on(e, dst, src, n); }
inline void exec_zero(const exec &e, uint64_t *dst, size_t n) noexcept { detail::copy_on(e, dst, nullptr, n); }

}  // namespace sbn4
