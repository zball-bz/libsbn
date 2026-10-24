// SPDX-License-Identifier: LGPL-3.0-or-later
// The execution context of a plan-layer call (docs/design/team-api.md §4, owner 2026-10-22): the value-stack frame
// its temporaries come from and the team ranks it may use, passed explicitly (contract 01: the core and plan layers
// read no hidden or thread-local state). One object instead of two parameters, so a nested call cannot drop the
// team (a defaulted team parameter compiled and ran serially: the fold's mullo, W8 2.1x against 4.3x on the team at
// 71468 limbs) and a fork splits the threads and the memory together (exec_fork).
#pragma once
#include "common/frame.hpp"
#include "team/team.hpp"

namespace sbn4 {

struct exec {
    frame &stack;
    team_view team{};   // ranks team.base .. team.base + team.width - 1, led by the calling thread; {}: the caller alone
};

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
}

}  // namespace sbn4
