// SPDX-License-Identifier: LGPL-3.0-or-later
// The C++ value types' exec and value stack (contract 08 "结果内存"; docs/design/result-memory.md 8-9): the one exception
// to "no hidden state" (contract 01) is the current thread's scope pointer, installed by a scope object and restored when
// it ends; only the C++ layer reads it. A scope gives library calls its region's exec (value stack and team) and places
// the small values of the objects it owns on that value stack:
//   - ownership follows the value: an object constructed inside a scope belongs to it (default construction takes a
//     header there: stack_header_limbs of room), outside every scope to the heap;
//   - a result goes to the value stack only when its target belongs to the innermost scope and needs at most
//     stack_max_limbs; else to the heap: an outer value never takes an inner scope's storage;
//   - freeing the top block rewinds at once, together with the holes right below it (a scope remembers scope_holes dead
//     blocks; more stay until it ends); a result placed right above its target's old block moves down over it, and a move
//     assignment into a block with room copies (one memmove, small values only: an accumulator stays compact);
//   - a value constructed in a scope must not outlive it (checked builds count each scope's live blocks and abort at its
//     end when any is left).
// Without a scope a call runs first on an empty frame (every S-tier and frame-free route) and, when that is
// insufficient, on heap scratch of exactly the quote the status carries.
#pragma once
#include "cxx/block.hpp"
#include "region/region.hpp"

namespace sbn4::cxx {

class scope;
// The current thread's innermost scope (initial-exec: two instructions to read, no __tls_get_addr)
extern constinit thread_local scope *current_scope [[gnu::tls_model("initial-exec")]];

inline constexpr uint64_t stack_max_limbs = 64;     // the largest block a scope places on its value stack (pilot: step 2)
inline constexpr uint64_t stack_header_limbs = 2;   // a default-constructed value's room inside a scope

inline constexpr int scope_holes = 32;   // the dead blocks below the top a scope remembers (more: kept until it ends)

class scope {
    frame &f_;
    const sbn4::exec &e_;
    frame::mark start_;
    scope *prev_;
    int nholes_ = 0;
    struct hole {
        size_t lo, hi;   // byte offsets in the frame
    } holes_[scope_holes];
#if SBN4_CHECKED
    uint64_t live_ = 0;
#endif
    size_t off(const void *p) const noexcept { return size_t(static_cast<const uint8_t *>(p) - f_.base()); }
    // the top went down to `top`: take back the holes that now end there, repeatedly
    void settle(size_t top) noexcept;

public:
    explicit scope(region &r) noexcept : f_(r.stack()), e_(r.exec()), start_(f_.save()), prev_(current_scope) {
        current_scope = this;
    }
    scope(const scope &) = delete;
    scope &operator=(const scope &) = delete;
    ~scope();
    const sbn4::exec &exec() const noexcept { return e_; }
    scope *outer() const noexcept { return prev_; }
    // b lies in this scope's part of the value stack
    bool holds(const block *b) const noexcept {
        const uint8_t *p = reinterpret_cast<const uint8_t *>(b), *base = f_.base();
        return p >= base + start_.offset && p < base + f_.used();
    }
    // A stack block of `limbs` room rounded up to even (its bytes a multiple of 16: blocks abut, so a freed top meets the
    // holes below it), ns 0; null when the value stack has no room left
    block *take(uint64_t limbs) noexcept {
        limbs = (limbs + 1) & ~uint64_t(1);
        const size_t bytes = sizeof(block) + size_t(limbs) * 8;
        if (f_.room(16) < bytes) return nullptr;
        block *b = static_cast<block *>(f_.take(bytes, 16));
        b->ns = 0;
        b->ck = limbs | (uint64_t(kind::stack) << 62);
#if SBN4_CHECKED
        ++live_;
#endif
        return b;
    }
    // b's bytes end at the stack's top
    bool is_top(const block *b) const noexcept {
        return reinterpret_cast<const uint8_t *>(b) + sizeof(block) + cap(b) * 8 == f_.base() + f_.used();
    }
    // Free b (held): the top rewinds (with the holes right below it), any other becomes a hole
    void release(block *b) noexcept {
#if SBN4_CHECKED
        --live_;
#endif
        const size_t lo = off(b), hi = lo + sizeof(block) + size_t(cap(b)) * 8;
        if (hi == f_.used()) return settle(lo);
        if (nholes_ < scope_holes) holes_[nholes_++] = hole{lo, hi};
    }
    // dst (just taken, the top) moved down over old (held, dead, ending right where dst starts): dst's limbs n
    block *move_down(block *old, block *dst, uint64_t n) noexcept;
};

// f(const exec &) -> status: on the current scope's exec, else on an empty frame; insufficient there: once more on heap
// scratch of the quote. Any other failure, or none quoted: std::bad_alloc (resource_failed).
template <class F> void run(F &&f) {
    status st{};
    if (scope *s = current_scope) {
        st = f(s->exec());
    } else {
        frame none;
        const sbn4::exec e0{none, {}};
        st = f(e0);
    }
    if (st.ok()) return;
    if (st.c != code::insufficient || !st.needed) resource_failed(st);
    const uint64_t bytes = st.needed;
    void *p = scratch_new(bytes);
    frame fr(p, size_t(bytes));
    const sbn4::exec e{fr, {}};
    st = f(e);
    SBN4_UNPOISON(p, size_t(bytes));   // (the frame's rewinds poison what they release; the heap writes its free list there)
    scratch_free(p);
    if (!st.ok()) resource_failed(st);
}

}  // namespace sbn4::cxx
