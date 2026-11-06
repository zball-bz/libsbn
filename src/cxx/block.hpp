// SPDX-License-Identifier: LGPL-3.0-or-later
// The C++ value types' storage (contract 08 "表示", docs/design/result-memory.md 8-9): a block {ns; cap | kind} of 16 B
// with the limbs right after it. ns: bit 63 the sign, the low 63 bits the limb count (fp's and the integer kernels'
// convention), the top limb nonzero (zero: length 0). ck: the capacity in limbs (low 62 bits) and the kind (top 2 bits):
// fixed (the shared zero: never written, never freed), heap (mimalloc, third_party/mimalloc), stack (a value stack's:
// step 2). A new block holds exactly the limbs its result needs (contract 08: allocated once by the need, never
// reallocated, never copied); allocation failure throws std::bad_alloc (contract 08 "失败").
#pragma once
#include "common/status.hpp"
#include "core/word.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace sbn4::cxx {

using core::limb;

enum class kind : uint8_t { fixed = 0, heap = 1, stack = 2 };

struct block {
    uint64_t ns;
    uint64_t ck;
    limb *d() noexcept { return reinterpret_cast<limb *>(this + 1); }
    const limb *d() const noexcept { return reinterpret_cast<const limb *>(this + 1); }
};
static_assert(sizeof(block) == 16);

inline constexpr uint64_t sign_bit = uint64_t(1) << 63;
inline constexpr uint64_t cap_mask = (uint64_t(1) << 62) - 1;
inline uint64_t len(const block *b) noexcept { return b->ns & ~sign_bit; }
inline bool neg(const block *b) noexcept { return b->ns >> 63; }
inline uint64_t cap(const block *b) noexcept { return b->ck & cap_mask; }
inline cxx::kind kind_of(const block *b) noexcept { return cxx::kind(b->ck >> 62); }

// The shared zero (length 0, capacity 0, fixed)
block *zero_block() noexcept;
// A heap block of `limbs` capacity (its ns 0); throws std::bad_alloc
block *block_new(uint64_t limbs);
// Frees a heap block (fixed: nothing)
void block_free(block *b) noexcept;
// Scratch bytes for a library call that needs a frame (heap, 64-byte aligned); throws std::bad_alloc
void *scratch_new(uint64_t bytes);
void scratch_free(void *p) noexcept;
// Throws std::bad_alloc (a library call's resource failure: memory, or beyond the products' limits)
[[noreturn]] void resource_failed(const status &s);

// Counters for the allocation gates (contract 08 "检查": the track_malloc idea): blocks and scratch taken from the heap
struct alloc_counters {
    std::atomic<uint64_t> blocks{0}, scratch{0};
};
alloc_counters &counters() noexcept;

}  // namespace sbn4::cxx
