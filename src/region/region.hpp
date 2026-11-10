// SPDX-License-Identifier: LGPL-3.0-or-later
// The memory region (docs/design/allocation-needs.md §8): one explicit object that the
// caller creates up front. It holds the global tables segment, the value stack that
// all library work runs on, and optionally the team that work may use (docs/design/team-api.md
// §4: the region owns the team; its storage and worker stacks come from the region). The core
// and planned layers never touch it: they only see the exec it hands out. Pilot version: no
// general allocator for user values yet. After the value stack 64 MiB of address space with no access (refactor R2): take
// checks its bound only in checked builds, so a take or a write past the stack's end faults there in every build; every
// worker stack of its team has its own guard (team.hpp; a hugetlb region gives the team 4 KiB pages for them).
#pragma once
#include "common/check.hpp"
#include "common/status.hpp"
#include <cstddef>
#include <cstdint>

#include "common/frame.hpp"
#include "team/exec.hpp"
#include "team/team.hpp"

namespace sbn4 {

struct region_options {
    // Total bytes. 0 reserves address space the size of physical memory and commits on
    // demand (the default when the user creates no region).
    uint64_t bytes = 0;
    // The tables segment, sized by tables_query.
    uint64_t table_bytes = 0;
    // Hard requests (contract 02): failing either returns insufficient, never degrades.
    bool lock_stack = false;  // prefault and mlock the value stack pages
    bool hugetlb = false;     // back the region with 2 MiB hugetlb pages
    // A team of team.width > 1 ranks (team.cpus, its stacks and waits as team.hpp), made in the region after the
    // tables (team_storage_bytes) and destroyed with it; creating it fails as team_prepare does.
    team_options team;
};

class region {
    uint8_t *base_ = nullptr;
    uint64_t bytes_ = 0;
    uint64_t table_bytes_ = 0;
    bool hugetlb_ = false;
    frame stack_;
    sbn4::team *team_ = nullptr;
    sbn4::exec exec_{stack_, {}};   // kept, so a call passes a reference (built per call it cost 1-2 ns at 1-8 limbs)

public:
    region() = default;
    region(const region &) = delete;
    region &operator=(const region &) = delete;
    ~region() { destroy(); }

    status create(const region_options &) noexcept;
    void destroy() noexcept;

    uint8_t *tables() const noexcept { return base_; }
    uint64_t table_bytes() const noexcept { return table_bytes_; }
    frame &stack() noexcept { return stack_; }
    sbn4::team *team() const noexcept { return team_; }
    // The context of library calls on this region: its value stack and every rank of its team.
    const sbn4::exec &exec() const noexcept { return exec_; }
    uint64_t bytes() const noexcept { return bytes_; }
    bool hugetlb() const noexcept { return hugetlb_; }
};

}  // namespace sbn4
