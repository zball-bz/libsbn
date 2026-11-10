// SPDX-License-Identifier: LGPL-3.0-or-later
// The C++ value types' storage (contract 08 "表示", docs/design/result-memory.md 8-9): a block {ns; cap | kind} of 16 B
// with the limbs right after it. ns: bit 63 the sign, the low 63 bits the limb count (fp's and the integer kernels'
// convention), the top limb nonzero (zero: length 0). ck: the capacity in limbs (low 62 bits) and the kind (top 2 bits):
// fixed (the shared zero: never written, never freed) and heap (mimalloc, third_party/mimalloc; contract 08 v5: values
// never on the value stack). A new block holds exactly the limbs its result needs (contract 08: allocated once by the need, never
// reallocated, never copied); allocation failure throws std::bad_alloc (contract 08 "失败").
#pragma once
#include "common/check.hpp"
#include "common/status.hpp"
#include "core/word.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace sbn4::cxx {

using core::limb;

enum class kind : uint8_t { fixed = 0, heap = 1 };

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
inline constinit block g_zero_block{0, uint64_t(kind::fixed) << 62};
inline block *zero_block() noexcept { return &g_zero_block; }
// The least capacity of a heap block (48 bytes, mimalloc's smallest class anyway): every block holds the result of the
// two-limb fast paths (add, sub: 3 limbs, mul: 4), so a value of any size can take them as a target
inline constexpr uint64_t min_block_limbs = 4;
// A heap block of at least `limbs` capacity (its ns 0); throws std::bad_alloc
block *block_new(uint64_t limbs);
// Frees a block (fixed: nothing)
void block_free_heap(block *b) noexcept;
inline void block_free(block *b) noexcept {
    if (kind_of(b) != kind::fixed) block_free_heap(b);
}
// Scratch bytes for a library call that needs a frame (heap, 64-byte aligned); throws std::bad_alloc
void *scratch_new(uint64_t bytes);
void scratch_free(void *p) noexcept;
// Throws std::bad_alloc (a library call's resource failure: memory, or beyond the products' limits)
[[noreturn]] void resource_failed(const status &s);

// Counters for the allocation gates (contract 08 "检查": the track_malloc idea; each increment a relaxed load and store,
// no locked instruction on the allocation path: exact within one thread, refactor R3b): blocks and scratch taken from
// the heap, the scratch's bytes; blocks freed (checked builds, the sanitizers' included, only: 0 in native, whose free
// path takes no count; a gate compares blocks - freed around a call: a block that outlives a throw is a leak).
// fail_after (checked builds only, the sanitizers' included: test machinery, no member and no read in native; gates, the
// throw paths; refactor R3, R3b): n > 0 makes the n-th block or scratch allocation from now throw std::bad_alloc, taking
// nothing (then 0 again).
struct alloc_counters {
    std::atomic<uint64_t> blocks{0}, scratch{0}, scratch_bytes{0}, freed{0};
#if SBN4_CHECKED
    std::atomic<uint64_t> fail_after{0};
#endif
};
alloc_counters &counters() noexcept;

}  // namespace sbn4::cxx
