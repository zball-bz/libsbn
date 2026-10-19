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

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#include <sanitizer/asan_interface.h>
#define SBN4_POISON(p, n) __asan_poison_memory_region((p), (n))
#define SBN4_UNPOISON(p, n) __asan_unpoison_memory_region((p), (n))
#endif
#endif
#ifndef SBN4_POISON
#define SBN4_POISON(p, n) ((void)(p), (void)(n))
#define SBN4_UNPOISON(p, n) ((void)(p), (void)(n))
#endif

namespace sbn4 {

// A bump range of the value stack. Library work takes and rewinds in LIFO order; team
// workers get subframes. A frame never grows: the caller claims what a query reported
// before execution starts, so taking inside a claimed frame cannot fail.
class frame {
    uint8_t *base_ = nullptr;
    size_t bytes_ = 0, cursor_ = 0, peak_ = 0;

public:
    struct mark {
        size_t offset;
    };
    frame() = default;
    frame(void *base, size_t bytes) noexcept : base_(static_cast<uint8_t *>(base)), bytes_(bytes) {}

    static size_t aligned(size_t offset, uintptr_t base, size_t alignment) noexcept {
        return size_t(((base + offset + alignment - 1) & ~uintptr_t(alignment - 1)) - base);
    }
    // Bytes left after aligning the cursor.
    size_t room(size_t alignment = 64) const noexcept {
        const size_t at = aligned(cursor_, uintptr_t(base_), alignment);
        return at <= bytes_ ? bytes_ - at : 0;
    }
    void *take(size_t n, size_t alignment = 64) noexcept {
        const size_t at = aligned(cursor_, uintptr_t(base_), alignment);
        SBN4_REQUIRE(at <= bytes_ && n <= bytes_ - at, "frame take within the claimed bytes");
        cursor_ = at + n;
        if (cursor_ > peak_) peak_ = cursor_;
        SBN4_UNPOISON(base_ + at, n);
        return base_ + at;
    }
    template <class T> T *take(size_t count) noexcept {
        constexpr size_t a = alignof(T) > 64 ? alignof(T) : 64;
        return static_cast<T *>(take(count * sizeof(T), a));
    }
    // A child range for a team worker or a nested claim. The child is independent:
    // the parent must not rewind below it while the child is in use.
    frame sub(size_t n, size_t alignment = 64) noexcept { return frame(take(n, alignment), n); }
    mark save() const noexcept { return {cursor_}; }
    void rewind(mark m) noexcept {
        SBN4_REQUIRE(m.offset <= cursor_, "frame rewind to an earlier mark");
        SBN4_POISON(base_ + m.offset, cursor_ - m.offset);
        cursor_ = m.offset;
    }
    uint8_t *base() const noexcept { return base_; }
    size_t bytes() const noexcept { return bytes_; }
    size_t used() const noexcept { return cursor_; }
    size_t peak() const noexcept { return peak_; }
};

// RAII rewind for library-internal LIFO use.
class frame_scope {
    frame &f_;
    frame::mark m_;

public:
    explicit frame_scope(frame &f) noexcept : f_(f), m_(f.save()) {}
    frame_scope(const frame_scope &) = delete;
    frame_scope &operator=(const frame_scope &) = delete;
    ~frame_scope() { f_.rewind(m_); }
};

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
