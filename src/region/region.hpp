// SPDX-License-Identifier: LGPL-3.0-or-later
// The memory region (docs/design/allocation-needs.md §8): one explicit object that the
// caller creates up front. It holds the global tables segment and the value stack that
// all library work runs on. The core and planned layers never touch it: they only see
// the pointers it hands out. Pilot version: no general allocator for user values yet.
#pragma once
#include "common/check.hpp"
#include "common/status.hpp"
#include <cstddef>
#include <cstdint>

#include "common/frame.hpp"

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
};

class region {
    uint8_t *base_ = nullptr;
    uint64_t bytes_ = 0;
    uint64_t table_bytes_ = 0;
    bool hugetlb_ = false;
    frame stack_;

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
    uint64_t bytes() const noexcept { return bytes_; }
    bool hugetlb() const noexcept { return hugetlb_; }
};

}  // namespace sbn4
