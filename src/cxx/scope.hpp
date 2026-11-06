// SPDX-License-Identifier: LGPL-3.0-or-later
// The C++ value types' exec (contract 08 "结果内存"): the one exception to "no hidden state" (contract 01) is the current
// thread's scope pointer, installed by a scope object and restored when it ends; only the C++ layer reads it. A scope
// gives library calls its region's exec (value stack and team). Without one, a call runs first on an empty frame (every
// S-tier and frame-free route) and, when that is insufficient, on heap scratch of exactly the quote the status carries.
// Step 1 (2026-11-06): the scope provides the exec only; values on the value stack (and its escape rules) are step 2.
#pragma once
#include "cxx/block.hpp"
#include "region/region.hpp"

namespace sbn4::cxx {

class scope;
// The current thread's innermost scope (initial-exec: two instructions to read, no __tls_get_addr)
extern constinit thread_local scope *current_scope [[gnu::tls_model("initial-exec")]];

class scope {
    const sbn4::exec &e_;
    scope *prev_;

public:
    explicit scope(region &r) noexcept : e_(r.exec()), prev_(current_scope) { current_scope = this; }
    scope(const scope &) = delete;
    scope &operator=(const scope &) = delete;
    ~scope() { current_scope = prev_; }
    const sbn4::exec &exec() const noexcept { return e_; }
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
