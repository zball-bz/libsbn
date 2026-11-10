// SPDX-License-Identifier: LGPL-3.0-or-later
// The C++ value types' exec (contract 08 "结果内存", v5): the one exception to "no hidden state" (contract 01) is the
// current thread's scope pointer, installed by a scope object and restored when it ends; only the C++ layer reads it. A
// scope gives library calls its region's exec (the value stack as their temporaries, the team). Values never live on the
// value stack (owner 2026-11-06, after the pilot bench/runs/2026-11-06_cxx: "不用了"): their blocks come from mimalloc.
// Without a scope an Integer operation (refactor R3, bench/runs/2026-11-11_cxx_boundary) runs its one call on an empty
// frame where its shape takes none (the operation's own test), else the plan its query gives with no memory limit (the
// first choice: the plan a scope with ample room runs), its frame allocated once from the heap (run_planned). The other
// calls (the ball layer's) run first on an empty frame and, when that is insufficient, on heap scratch of exactly the
// quote the status carries (run).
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

// f(const exec &) -> status: on the current scope's exec, else on an empty frame; insufficient there: again on heap scratch
// of the largest quote so far, while the quotes grow (f of several library calls, e.g. a ball function's two runs, may
// quote a later call only once the earlier ones fit; at most four tries). Any other failure, a quote that does not grow,
// or none quoted: std::bad_alloc (resource_failed).
// The first call is one call site whose status initializes st (refactor R3b): with st declared first and assigned in
// each branch, the inlined call was emitted twice and its status copied into st through 8-, 4-, 2- and 1-byte moves at
// odd offsets, and in one stack alignment of four (64-byte lines, 16-byte steps) an 8-byte load of that copy crossed a
// cache line right after the stores it reads (Ball t; mul(t, a, b, p) with radii at k = 2: +15 % in such processes,
// bench/runs/2026-11-11_cxx_boundary §12).
template <class F> void run(F &&f) {
    frame none;
    const sbn4::exec e0{none, {}};
    const scope *s = current_scope;
    status st = f(s ? s->exec() : e0);
    uint64_t bytes = 0;
    for (int attempt = 0; attempt < 4; ++attempt) {
        if (st.ok()) return;
        if (st.c != code::insufficient || st.needed <= bytes) resource_failed(st);
        bytes = st.needed;
        void *p = scratch_new(bytes);
        frame fr(p, size_t(bytes));
        const sbn4::exec e{fr, {}};
        st = f(e);
        SBN4_FRAME_RETIRED(fr);   // past its bytes is the heap's next block
        SBN4_UNPOISON(p, size_t(bytes));   // (the frame's rewinds poison what they release; the heap writes its free list there)
        scratch_free(p);
    }
    if (!st.ok()) resource_failed(st);
}

// f(const exec &) on a frame of `bytes` from the heap (0: an empty frame, nothing allocated); f never fails (a plan's
// execution), so the scratch is always freed.
template <class F> void on_heap_frame(uint64_t bytes, F &&f) {
    if (!bytes) {
        frame none;
        f(sbn4::exec{none, {}});
        return;
    }
    void *p = scratch_new(bytes);
    frame fr(p, size_t(bytes));
    f(sbn4::exec{fr, {}});
    SBN4_FRAME_RETIRED(fr);   // past its bytes is the heap's next block
    SBN4_UNPOISON(p, size_t(bytes));
    scratch_free(p);
}

// An operation that may need a frame (refactor R3): in a scope, or without one where frameless() (the operation's own
// test, asked only without a scope: its one call takes no frame at this shape), run(call); else the plan query(Plan &)
// gives with no memory limit and the caller alone (resource failure: std::bad_alloc), its frame_bytes allocated once
// (none when it quotes none), and execute(const Plan &, const exec &) on it. No call on an empty frame that fails first,
// no plan made twice.
template <class Plan, class Frameless, class Call, class Query, class Execute>
void run_planned(Frameless &&frameless, Call &&call, Query &&query, Execute &&execute) {
    if (current_scope || frameless()) return run(call);
    Plan p;
    const status st = query(p);
    if (!st.ok()) resource_failed(st);
    on_heap_frame(p.frame_bytes, [&](const sbn4::exec &e) { execute(p, e); });
}

}  // namespace sbn4::cxx
