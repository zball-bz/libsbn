// SPDX-License-Identifier: LGPL-3.0-or-later
// The sieves' bucket lists (docs/design/sieve.md section 2): an entry waits in the list of the segment its next hit
// falls in (Oliveira e Silva's bucket sieve, primesieve's EratBig and Bucket). Lists are chains of blocks aligned to
// their size, the first entry's room their link to the block filled before (or the free list's next); a list head
// holds its newest block's next free entry, so an empty list (nullptr) and a full block (the pointer at the block's
// end) are both a multiple of the block size (primesieve's Bucket test by alignment).
// bucket_ring: the lists of the segments ahead on a ring (a slot per segment, power-of-two many), plus a sink: entries
// whose next hit lies past the last segment go there without a branch on it, into one block rewritten from its start.
#pragma once
#include "common/check.hpp"
#include "common/frame.hpp"
#include "common/algo.hpp"
#include <cstdint>

namespace sbn4::nt::detail {

struct block_link {
    block_link *next;
};

// A list's next block from the free list, the block filled before linked behind it.
template <uint64_t B, class E>
E *take_block(block_link *&free, E *head) noexcept {
    block_link *b = free;
    SBN4_INVARIANT(b, "sieve: a bucket block within the quoted pool");
    free = b->next;
    b->next = head ? reinterpret_cast<block_link *>(reinterpret_cast<uint8_t *>(head) - B) : nullptr;
    return reinterpret_cast<E *>(b) + 1;
}

// Every entry of the list whose head is c (the newest block first), each block returned to the free list after its
// entries (fn may push into other lists, and into a new list of the same head).
template <uint64_t B, class E, class F>
[[gnu::always_inline]] inline void drain_list(E *c, block_link *&free, F &&fn) noexcept {
    while (c) {
        auto *b = reinterpret_cast<block_link *>((uintptr_t(c) - 1) & ~uintptr_t(B - 1));
        for (const E *e = reinterpret_cast<E *>(b) + 1; e != c; ++e) fn(*e);
        block_link *prev = b->next;   // a full block: its next free entry is its end
        b->next = free, free = b;
        c = prev ? reinterpret_cast<E *>(reinterpret_cast<uint8_t *>(prev) + B) : nullptr;
    }
}

template <class E, uint64_t B = 8192>
struct bucket_ring {
    static_assert(sizeof(E) == sizeof(block_link), "an entry is a block link's size");
    static constexpr uint64_t block_bytes = B;
    static constexpr uint64_t block_entries = B / sizeof(E) - 1;

    E **slot = nullptr;           // mask + 1 slots of segments ahead, then the sink
    uint64_t mask = 0, base = 0;  // base: the current segment's (absolute) index
    uint64_t sink = 0, last = 0;  // the sink's index; the last segment's (absolute) index
    E *sink_first = nullptr;
    block_link *free = nullptr;

    // The frame bytes of a ring of `slots` (a power of two) and `blocks` pool blocks, alignment included.
    static constexpr uint64_t frame_bytes(uint64_t slots, uint64_t blocks) noexcept {
        return ((slots + 1) * sizeof(void *) + 63) / 64 * 64 + (blocks + 2) * B;
    }
    void init(frame &f, uint64_t slots, uint64_t blocks, uint64_t last_segment) noexcept {
        slot = static_cast<E **>(f.take(((slots + 1) * sizeof(void *) + 63) / 64 * 64, 64));
        sbn4::algo::fill(slot, slot + slots, nullptr);
        mask = slots - 1, base = 0, sink = slots, last = last_segment;
        auto *pool = static_cast<uint8_t *>(f.take((blocks + 1) * B, B));
        sink_first = reinterpret_cast<E *>(pool) + 1;   // the sink's block: never linked, rewritten
        slot[sink] = sink_first;
        pool += B;
        free = nullptr;
        for (uint64_t k = blocks; k-- > 0;) {
            auto *b = reinterpret_cast<block_link *>(pool + k * B);
            b->next = free, free = b;
        }
    }
    [[gnu::noinline]] E *refill(uint64_t k, E *c) noexcept { return k == sink ? sink_first : take_block<B>(free, c); }
    // slot[k] (a slot index, or the sink)
    void push_at(uint64_t k, E e) noexcept {
        E *&c = slot[k];
        if ((uintptr_t(c) & (B - 1)) == 0) [[unlikely]]   // empty, or its block full
            c = refill(k, c);
        *c++ = e;
    }
    // the slot of absolute segment s (s >= base), or the sink past the last segment
    uint64_t slot_or_sink(uint64_t s) const noexcept {
        return __builtin_unpredictable(s <= last) ? s & mask : sink;
    }
    // The current segment's entries, fn(entry) each; entries pushed into the current segment again (fn's own pushes)
    // start a new list and are drained too.
    template <class F>
    [[gnu::always_inline]] void drain(F &&fn) noexcept {
        E *&head = slot[base & mask];
        while (E *c = head) {
            head = nullptr;
            drain_list<B>(c, free, fn);
        }
    }
    void advance() noexcept { ++base; }
};

}  // namespace sbn4::nt::detail
