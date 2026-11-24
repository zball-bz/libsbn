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
#include <type_traits>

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

// Out-of-line cold heap fallback shared by Integer and Ball (refactor R3b + R1): keeps the hot path
// of run() a single inlined call site. Preserves s->exec().team on scope overflow, tries the optional
// preferred-plan quote (degrading to the minimum quote on real OOM), then retries up to 4 times.
[[gnu::noinline, gnu::cold]] void run_cold_fallback(
    status st, const scope *s, void *ctx,
    status (*call)(void *, const sbn4::exec &),
    uint64_t (*pref_fn)(void *, uint32_t));

// f(const exec &) -> status: on the current scope's exec, else on an empty frame; insufficient there:
// enters run_cold_fallback on heap scratch (preserving any scope team).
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
    if (st.ok()) [[likely]] return;
    auto call_thunk = [](void *p, const sbn4::exec &e) -> status {
        return (*static_cast<std::remove_reference_t<F> *>(p))(e);
    };
    run_cold_fallback(st, s, const_cast<void *>(static_cast<const void *>(&f)), call_thunk, nullptr);
}

// Same single-call-site hot path as run(f), with an optional cold preferred-plan frame sizer
// pref_fn(uint32_t threads) -> uint64_t used when the first attempt fails with insufficient.
template <class Pref, class F> void run(Pref &&pref_fn, F &&f) {
    frame none;
    const sbn4::exec e0{none, {}};
    const scope *s = current_scope;
    status st = f(s ? s->exec() : e0);
    if (st.ok()) [[likely]] return;
    struct pair {
        std::remove_reference_t<F> *f;
        std::remove_reference_t<Pref> *pref;
    } ctx{&f, &pref_fn};
    auto call_thunk = [](void *p, const sbn4::exec &e) -> status { return (*static_cast<pair *>(p)->f)(e); };
    auto pref_thunk = [](void *p, uint32_t th) -> uint64_t { return (*static_cast<pair *>(p)->pref)(th); };
    run_cold_fallback(st, s, &ctx, call_thunk, pref_thunk);
}

// f(const exec &) on a frame of `bytes` from the heap (0: an empty frame, nothing allocated); f never fails (a plan's
// execution), so the scratch is always freed. Preserves `tv` when called as a scope's heap fallback.
template <class F> void on_heap_frame(uint64_t bytes, F &&f, team_view tv = {}) {
    if (!bytes) {
        frame none;
        f(sbn4::exec{none, tv});
        return;
    }
    void *p = scratch_new(bytes);
    frame fr(p, size_t(bytes));
    f(sbn4::exec{fr, tv});
    SBN4_UNPOISON(p, size_t(bytes));
    scratch_free(p);
}

// An operation that may need a frame (refactor R3):
// - in a scope: run(pref, call) so the hot path uses the scope's stack directly, and scope overflow
//   upgrades to the preferred (unbounded memory) plan on heap scratch while preserving the scope's team;
// - without a scope where frameless(): run(call) directly without a query;
// - without a scope otherwise: query(Plan &, 1u) once, allocate its frame_bytes once, execute(p, e).
template <class Plan, class Frameless, class Call, class Query, class Execute>
void run_planned(Frameless &&frameless, Call &&call, Query &&query, Execute &&execute) {
    if (current_scope) {
        auto pref = [&](uint32_t threads) -> uint64_t {
            Plan p;
            return query(p, threads).ok() ? p.frame_bytes : 0;
        };
        return run(pref, call);
    }
    if (frameless()) return run(call);
    Plan p;
    const status st = query(p, 1u);
    if (!st.ok()) resource_failed(st);
    on_heap_frame(p.frame_bytes, [&](const sbn4::exec &e) { execute(p, e); });
}

}  // namespace sbn4::cxx
