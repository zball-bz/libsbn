// SPDX-License-Identifier: LGPL-3.0-or-later
// sbn4::Integer (cxx/integer.hpp): blocks, signed arithmetic on the natural-number kernels (core/word.hpp, api/mul.hpp,
// api/div.hpp, api/sqrt.hpp, api/gcd.hpp).
#include "cxx/integer.hpp"
#include "api/div.hpp"
#include "api/gcd.hpp"
#include "api/mod.hpp"
#include "api/mul.hpp"
#include "api/radix.hpp"
#include "api/sqrt.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mimalloc.h>
#include <new>

namespace sbn4::cxx {

// ---- blocks ----
constinit thread_local scope *current_scope [[gnu::tls_model("initial-exec")]] = nullptr;

#if SBN4_CHECKED
namespace {
alloc_counters g_counters;
inline void count(std::atomic<uint64_t> &c, uint64_t v) noexcept {
    c.store(c.load(std::memory_order_relaxed) + v, std::memory_order_relaxed);
}
inline void injected_failure() {
    if (const uint64_t n = g_counters.fail_after.load(std::memory_order_relaxed)) [[unlikely]] {
        g_counters.fail_after.store(n - 1, std::memory_order_relaxed);
        if (n == 1) throw std::bad_alloc();
    }
}
}  // namespace
alloc_counters &counters() noexcept { return g_counters; }
#else
namespace {
inline void injected_failure() noexcept {}
}  // namespace
#endif

block *block_new(uint64_t limbs) {
    if (limbs > cap_mask) throw std::bad_alloc();
    injected_failure();
    if (limbs < min_block_limbs) limbs = min_block_limbs;   // (every block holds a two-limb fast path's result)
    void *p = mi_malloc(sizeof(block) + size_t(limbs) * 8);
    if (!p) throw std::bad_alloc();
#if SBN4_CHECKED
    count(g_counters.blocks, 1);
#endif
    block *b = static_cast<block *>(p);
    b->ns = 0;
    b->ck = limbs | (uint64_t(kind::heap) << 62);
    return b;
}
void block_free_heap(block *b) noexcept {
#if SBN4_CHECKED
    count(g_counters.freed, 1);
#endif
    mi_free(b);
}
// A new value's block: `limbs` on the heap (none: the shared zero)
block *fresh_block(uint64_t limbs) { return limbs ? block_new(limbs) : zero_block(); }
// Under AddressSanitizer the scratch carries 64 bytes after its own, poisoned: mimalloc's ASan tracking (the asan
// variant builds it so, config/sources.json) poisons freed blocks and free neighbours but leaves a block's size-class
// slack and its padding addressable (a 100-byte block: bytes 100 .. 119), so a frame run one byte past its bytes would
// pass unseen (refactor R2, bench/runs/2026-11-11_backstops).
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define SBN4_SCRATCH_REDZONE 64
#endif
#endif
#ifndef SBN4_SCRATCH_REDZONE
#define SBN4_SCRATCH_REDZONE 0
#endif
// Out of line (refactor R3b): the heap frame is the cold path of each operation that can need one. R3's injector read
// had kept it out of line; without the read it was inlined at its 14 callers, and the 4-limb products (c = a * b,
// mul(c, a, b), with and without a scope) took 12.0 -> 12.4 ns (bench/runs/2026-11-11_cxx_boundary §12).
[[gnu::noinline]] void *scratch_new(uint64_t bytes) {
    injected_failure();
    void *p = mi_malloc_aligned(size_t(bytes ? bytes : 1) + SBN4_SCRATCH_REDZONE, 64);
    if (!p) throw std::bad_alloc();
#if SBN4_CHECKED
    count(g_counters.scratch, 1);
    count(g_counters.scratch_bytes, bytes);
#endif
    SBN4_POISON(static_cast<uint8_t *>(p) + bytes, SBN4_SCRATCH_REDZONE);
    return p;
}
[[gnu::noinline]] void *scratch_try_new(uint64_t bytes) {
    injected_failure();
    void *p = mi_malloc_aligned(size_t(bytes ? bytes : 1) + SBN4_SCRATCH_REDZONE, 64);
    if (!p) return nullptr;
#if SBN4_CHECKED
    count(g_counters.scratch, 1);
    count(g_counters.scratch_bytes, bytes);
#endif
    SBN4_POISON(static_cast<uint8_t *>(p) + bytes, SBN4_SCRATCH_REDZONE);
    return p;
}
void scratch_free(void *p) noexcept {
    SBN4_UNPOISON(p, SBN4_SCRATCH_REDZONE ? mi_usable_size(p) : 0);
    mi_free(p);
}
void resource_failed(const status &) { throw std::bad_alloc(); }

[[gnu::noinline, gnu::cold]] void run_cold_fallback(
    status st, const scope *s, void *ctx,
    status (*call)(void *, const sbn4::exec &),
    uint64_t (*pref_fn)(void *, uint32_t)) {
    const team_view tv = s ? s->exec().team : team_view{};
    const uint32_t threads = tv.t ? tv.width : 1u;
    auto exec_on = [&](void *p, uint64_t bytes) -> status {
        frame fr(p, size_t(bytes));
        const status r = call(ctx, sbn4::exec{fr, tv});
        SBN4_UNPOISON(p, size_t(bytes));   // (frame rewinds poison released bytes; heap writes free list there)
        scratch_free(p);
        return r;
    };
    uint64_t bytes = 0;
    if (pref_fn && st.c == code::insufficient) {
        const uint64_t pref = pref_fn(ctx, threads);
        if (pref > st.needed) {
            if (void *p = scratch_try_new(pref)) {
                bytes = pref;
                st = exec_on(p, bytes);
                if (st.ok()) return;
            }
        }
    }
    if (st.c == code::insufficient && st.needed == 0 && bytes == 0) {
        frame none;
        st = call(ctx, sbn4::exec{none, tv});
        if (st.ok()) return;
    }
    for (int attempt = 0; attempt < 4; ++attempt) {
        if (st.c != code::insufficient || st.needed <= bytes) resource_failed(st);
        bytes = st.needed;
        void *p = scratch_new(bytes);
        st = exec_on(p, bytes);
        if (st.ok()) return;
    }
    resource_failed(st);
}

// ---- the handle's internals ----
struct integer_access {
    static block *&b(Integer &x) noexcept { return x.b_; }
    static const block *b(const Integer &x) noexcept { return x.b_; }
    static Integer make(block *b) noexcept { return Integer(b); }
};
using A = integer_access;

namespace {

[[noreturn]] void domain_abort(const char *what) noexcept {
    std::fprintf(stderr, "sbn4::Integer: %s (contract 08: the operator's precondition)\n", what);
    std::abort();   // abort: precondition, every build (contract 08): an operator's divisor is not zero
}
status domain() noexcept { return status{code::unsupported, subject::domain, 0, 0, 0}; }

// the length after stripping top zeros
uint64_t strip(const limb *d, uint64_t n) noexcept {
    while (n && !d[n - 1]) --n;
    return n;
}
int cmp_mag(const limb *x, uint64_t nx, const limb *y, uint64_t ny) noexcept {
    if (nx != ny) return nx < ny ? -1 : 1;
    for (uint64_t i = nx; i-- > 0;)
        if (x[i] != y[i]) return x[i] < y[i] ? -1 : 1;
    return 0;
}
// The block a result of `need` limbs goes to: r's own when it holds them and (alias_ok, or it is none of the inputs);
// else a new one
block *target(Integer &r, uint64_t need, bool alias_ok, const block *x, const block *y) {
    block *b = A::b(r);
    if (kind_of(b) != kind::fixed && cap(b) >= need && (alias_ok || (b != x && b != y))) return b;
    return block_new(need ? need : 1);
}
// A result's new block (target's, not r's own) until commit takes it: freed when the library call between them throws
// (resource_failed, scratch_new; refactor R3: it leaked)
class fresh_guard {
    block *b_;

public:
    fresh_guard(const Integer &r, block *dst) noexcept : b_(dst != A::b(r) ? dst : nullptr) {}
    fresh_guard(const fresh_guard &) = delete;
    fresh_guard &operator=(const fresh_guard &) = delete;
    ~fresh_guard() {
        if (b_) block_free(b_);
    }
    void keep() noexcept { b_ = nullptr; }
};
// r takes dst (its old block freed when replaced), length n stripped, the sign
void commit(Integer &r, block *dst, uint64_t n, bool negative) noexcept {
    n = strip(dst->d(), n);
    dst->ns = n ? n | (negative ? sign_bit : 0) : 0;
    block *&rb = A::b(r);
    if (dst != rb) {
        block_free(rb);
        rb = dst;
    }
}
void set_zero(Integer &r) noexcept {
    block *b = A::b(r);
    if (kind_of(b) != kind::fixed) b->ns = 0;
}
void assign(Integer &r, const block *x, bool negate) {
    if (A::b(r) == x) {
        if (negate && len(x)) A::b(r)->ns ^= sign_bit;
        return;
    }
    const uint64_t n = len(x);
    if (!n) return set_zero(r);
    block *dst = target(r, n, false, x, nullptr);
    std::memcpy(dst->d(), x->d(), size_t(n) * 8);
    commit(r, dst, n, neg(x) != negate);
}
// d = x + y (nx >= ny >= 1; d has nx + 1 limbs; d may be x or y): its length
uint64_t add_mag(limb *d, const limb *x, uint64_t nx, const limb *y, uint64_t ny) noexcept {
    limb c = core::add_n(d, x, y, size_t(ny));
    if (d != x)
        for (uint64_t i = ny; i < nx; ++i) d[i] = x[i];
    c = core::add_1(d + ny, size_t(nx - ny), c);
    d[nx] = c;
    return nx + c;
}
// d = x - y (x >= y as magnitudes, nx >= ny >= 1; d may be x or y): its length before stripping
uint64_t sub_mag(limb *d, const limb *x, uint64_t nx, const limb *y, uint64_t ny) noexcept {
    limb c = core::sub_n(d, x, y, size_t(ny));
    if (d != x)
        for (uint64_t i = ny; i < nx; ++i) d[i] = x[i];
    (void)core::sub_1(d + ny, size_t(nx - ny), c);
    return nx;
}
// r = a + (-1)^s b
void add_signed(Integer &r, const Integer &a, const Integer &b, bool s) {
    const block *x = A::b(a), *y = A::b(b);
    const uint64_t nx = len(x), ny = len(y);
    // both of at most two limbs, r's block of three: the values read first (any aliasing), the result written there
    if ((nx | ny) <= 2 && cap(A::b(r)) >= 3) {
        using u128 = unsigned __int128;
        const u128 mx = nx ? (nx == 2 ? u128(x->d()[1]) << 64 : 0) | x->d()[0] : 0;
        const u128 my = ny ? (ny == 2 ? u128(y->d()[1]) << 64 : 0) | y->d()[0] : 0;
        const bool sx = nx && neg(x), sy = ny && (neg(y) != s);
        block *rb = A::b(r);
        limb *d = rb->d();
        u128 m;
        bool sg;
        uint64_t n;
        if (sx == sy || !mx || !my) {
            sg = mx ? sx : sy;
            m = mx + my;
            d[2] = m < mx;
            n = d[2] ? 3 : 0;
        } else {
            const bool big = mx >= my;
            m = big ? mx - my : my - mx;
            sg = big ? sx : sy;
            n = 0;
        }
        d[0] = limb(m), d[1] = limb(m >> 64);
        if (!n) n = d[1] ? 2 : d[0] ? 1 : 0;
        rb->ns = n ? n | (sg ? sign_bit : 0) : 0;
        return;
    }
    if (!ny) return assign(r, x, false);
    if (!nx) return assign(r, y, s);
    const bool sx = neg(x), sy = neg(y) != s;
    if (sx == sy) {
        const bool xl = nx >= ny;
        const block *L = xl ? x : y, *S = xl ? y : x;
        const uint64_t nl = len(L), nsm = len(S);
        block *dst = target(r, nl + 1, true, x, y);
        const uint64_t n = add_mag(dst->d(), L->d(), nl, S->d(), nsm);
        return commit(r, dst, n, sx);
    }
    const int c = cmp_mag(x->d(), nx, y->d(), ny);
    if (!c) return set_zero(r);
    const block *L = c > 0 ? x : y, *S = c > 0 ? y : x;
    block *dst = target(r, len(L), true, x, y);
    const uint64_t n = sub_mag(dst->d(), L->d(), len(L), S->d(), len(S));
    commit(r, dst, n, c > 0 ? sx : sy);
}

}  // namespace

// ---- construction ----
Integer::Integer(long long v) : b_(fresh_block(v ? 1 : 0)) {
    if (!v) return;
    const unsigned long long m = v < 0 ? 0ull - (unsigned long long)v : (unsigned long long)v;
    b_->d()[0] = m;
    b_->ns = 1 | (v < 0 ? sign_bit : 0);
}
Integer::Integer(unsigned long long v) : b_(fresh_block(v ? 1 : 0)) {
    if (!v) return;
    b_->d()[0] = v;
    b_->ns = 1;
}
Integer::Integer(const Integer &o) : b_(fresh_block(len(o.b_))) {
    const uint64_t n = len(o.b_);
    if (!n) return;
    std::memcpy(b_->d(), o.b_->d(), size_t(n) * 8);
    b_->ns = o.b_->ns;
}
Integer &Integer::operator=(const Integer &o) {
    assign(*this, o.b_, false);
    return *this;
}
Integer Integer::from_limbs(const limb *d, size_t n, bool negative) {
    n = size_t(strip(d, n));
    Integer r(fresh_block(n));
    if (!n) return r;
    std::memcpy(A::b(r)->d(), d, n * 8);
    A::b(r)->ns = n | (negative ? sign_bit : 0);
    return r;
}
bool Integer::fits_int64() const noexcept {
    const uint64_t n = len(b_);
    if (n > 1) return false;
    if (!n) return true;
    const limb m = b_->d()[0];
    return neg(b_) ? m <= (uint64_t(1) << 63) : m < (uint64_t(1) << 63);
}
int64_t Integer::to_int64() const noexcept {
    if (!len(b_)) return 0;
    const limb m = b_->d()[0];
    return neg(b_) ? int64_t(0 - m) : int64_t(m);
}

// ---- comparison ----
int cmpabs(const Integer &a, const Integer &b) noexcept {
    const block *x = A::b(a), *y = A::b(b);
    return cmp_mag(x->d(), len(x), y->d(), len(y));
}
int cmp(const Integer &a, const Integer &b) noexcept {
    const block *x = A::b(a), *y = A::b(b);
    const int sx = len(x) ? (neg(x) ? -1 : 1) : 0, sy = len(y) ? (neg(y) ? -1 : 1) : 0;
    if (sx != sy) return sx < sy ? -1 : 1;
    const int c = cmp_mag(x->d(), len(x), y->d(), len(y));
    return sx < 0 ? -c : c;
}

// ---- arithmetic ----
void add(Integer &r, const Integer &a, const Integer &b) { add_signed(r, a, b, false); }
void sub(Integer &r, const Integer &a, const Integer &b) { add_signed(r, a, b, true); }
void mul(Integer &r, const Integer &a, const Integer &b) {
    const block *x = A::b(a), *y = A::b(b);
    const uint64_t nx = len(x), ny = len(y);
    if (!nx || !ny) return set_zero(r);
    if ((nx | ny) <= 2 && cap(A::b(r)) >= 4) {   // at most two limbs each: the values read first (any aliasing)
        using u128 = unsigned __int128;
        const limb a0 = x->d()[0], a1 = nx == 2 ? x->d()[1] : 0, b0 = y->d()[0], b1 = ny == 2 ? y->d()[1] : 0;
        const u128 p00 = u128(a0) * b0, p01 = u128(a0) * b1, p10 = u128(a1) * b0, p11 = u128(a1) * b1;
        const u128 mid = (p00 >> 64) + limb(p01) + limb(p10);
        const u128 hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
        block *rb = A::b(r);
        limb *d = rb->d();
        d[0] = limb(p00), d[1] = limb(mid), d[2] = limb(hi), d[3] = limb(hi >> 64);
        const uint64_t n = d[3] ? 4 : d[2] ? 3 : d[1] ? 2 : 1;
        rb->ns = n | (neg(x) != neg(y) ? sign_bit : 0);
        return;
    }
    block *dst = target(r, nx + ny, false, x, y);
    fresh_guard g(r, dst);
    limb *d = dst->d();
    const limb *xd = x->d(), *yd = y->d();
    const size_t an = size_t(nx), bn = size_t(ny);
    // without a scope: the S tier (sbn4::mul's and sqr's inline and tail-call shapes: no team, the default tables)
    // without a frame, above it mul_query's first choice
    if (x == y)
        run_planned<plan::mul_plan>(
            [&] { return an <= gen::route_sqr_u52_max; }, [&](const exec &e) { return sbn4::sqr(e, d, xd, an); },
            [&](plan::mul_plan &p, uint32_t th) { return plan::mul_query(an, an, true, mul_limits{0, th}, p); },
            [&](const plan::mul_plan &p, const exec &e) { plan::mul_execute(p, e, d, xd, xd); });
    else
        run_planned<plan::mul_plan>(
            [&] { return (an <= 8 && bn <= 8) || plan::mul_inline_s(an, bn, true); },
            [&](const exec &e) { return sbn4::mul(e, d, xd, an, yd, bn); },
            [&](plan::mul_plan &p, uint32_t th) { return plan::mul_query(an, bn, false, mul_limits{0, th}, p); },
            [&](const plan::mul_plan &p, const exec &e) { plan::mul_execute(p, e, d, xd, yd); });
    g.keep();
    commit(r, dst, nx + ny, neg(x) != neg(y));
}
void sqr(Integer &r, const Integer &a) { mul(r, a, a); }

namespace {
// q[0 .. na - nb + 1) = floor(a / b) and, for the remainder, r[0 .. nb) = a - q b (a >= b, top limbs nonzero; q, r apart
// from a, b): without a scope the methods without a frame (word, school, hensel: div_method_for) by the one call, the
// others by div_query's plan
void div_call(plan::residue_want want, limb *q, limb *r, const limb *a, uint64_t na, const limb *b, uint64_t nb) {
    const size_t an = size_t(na), bn = size_t(nb);
    run_planned<plan::div_plan>(
        [&] {
            if (bn <= 2) return true;   // (word)
            const plan::div_method m = plan::div_method_for(an, bn, want);
            return m == plan::div_method::school || m == plan::div_method::hensel;
        },
        [&](const exec &e) { return plan::fdiv_residue(e, q, r, a, an, b, bn, want); },
        [&](plan::div_plan &p, uint32_t th) { return plan::div_query(an, bn, want, mul_limits{0, th}, p); },
        [&](const plan::div_plan &p, const exec &e) { plan::div_execute(p, e, q, r, a, b); });
}
}  // namespace

status divrem(Integer &q, Integer &r, const Integer &a, const Integer &b) {
    SBN4_REQUIRE(&q != &r, "Integer divrem: q and r distinct");
    const block *x = A::b(a), *y = A::b(b);
    const uint64_t nx = len(x), ny = len(y);
    if (!ny) return domain();
    if (cmp_mag(x->d(), nx, y->d(), ny) < 0) {   // |a| < |b|: q = 0, r = a
        assign(r, x, false);
        set_zero(q);
        return ok_status();
    }
    const bool sq = neg(x) != neg(y), sr = neg(x);
    const uint64_t qn = nx - ny + 1;
    block *qd = target(q, qn, false, x, y);
    fresh_guard gq(q, qd);
    block *rd = target(r, ny, false, x, y);
    if (rd == qd) rd = block_new(ny);   // (q's and r's blocks the same: never, they are distinct objects; kept for safety)
    fresh_guard gr(r, rd);
    div_call(plan::residue_want::remainder, qd->d(), rd->d(), x->d(), nx, y->d(), ny);
    gq.keep(), gr.keep();
    commit(q, qd, qn, sq);
    commit(r, rd, ny, sr);
    return ok_status();
}
status div(Integer &q, const Integer &a, const Integer &b) {
    const block *x = A::b(a), *y = A::b(b);
    const uint64_t nx = len(x), ny = len(y);
    if (!ny) return domain();
    if (cmp_mag(x->d(), nx, y->d(), ny) < 0) return set_zero(q), ok_status();
    const uint64_t qn = nx - ny + 1;
    block *qd = target(q, qn, false, x, y);
    fresh_guard g(q, qd);
    div_call(plan::residue_want::quotient, qd->d(), nullptr, x->d(), nx, y->d(), ny);
    g.keep();
    commit(q, qd, qn, neg(x) != neg(y));
    return ok_status();
}
status rem(Integer &r, const Integer &a, const Integer &b) {
    const block *x = A::b(a), *y = A::b(b);
    const uint64_t nx = len(x), ny = len(y);
    if (!ny) return domain();
    if (cmp_mag(x->d(), nx, y->d(), ny) < 0) return assign(r, x, false), ok_status();
    const uint64_t qn = nx - ny + 1;
    if (qn > 64) {   // (a long quotient: a block of its own)
        Integer q;
        return divrem(q, r, a, b);
    }
    limb qd[64];   // (the quotient on the machine stack)
    block *rd = target(r, ny, false, x, y);
    fresh_guard g(r, rd);
    div_call(plan::residue_want::remainder, qd, rd->d(), x->d(), nx, y->d(), ny);
    g.keep();
    commit(r, rd, ny, neg(x));
    return ok_status();
}
status sqrt(Integer &s, const Integer &a) {
    const block *x = A::b(a);
    const uint64_t nx = len(x);
    if (nx && neg(x)) return domain();
    if (!nx) return set_zero(s), ok_status();
    const uint64_t sn = (nx + 1) / 2;
    block *sd = target(s, sn, false, x, nullptr);
    fresh_guard g(s, sd);
    limb *d = sd->d();
    const limb *xd = x->d();
    const size_t an = size_t(nx);
    run_planned<plan::sqrt_plan>(   // (to sqrt_small_max limbs the one call takes no frame)
        [&] { return an <= plan::sqrt_small_max; }, [&](const exec &e) { return sbn4::sqrt(e, d, xd, an); },
        [&](plan::sqrt_plan &p, uint32_t th) { return plan::sqrt_query(an, plan::root_want::root, mul_limits{0, th}, p); },
        [&](const plan::sqrt_plan &p, const exec &e) { plan::sqrt_execute(p, e, d, nullptr, xd); });
    g.keep();
    commit(s, sd, sn, false);
    return ok_status();
}
void gcd(Integer &g, const Integer &a, const Integer &b) {
    const block *x = A::b(a), *y = A::b(b);
    const uint64_t nx = len(x), ny = len(y);
    if (!nx) return assign(g, y, neg(y));   // (|b|)
    if (!ny) return assign(g, x, neg(x));
    const uint64_t gn0 = nx < ny ? nx : ny;
    block *gd = target(g, gn0, false, x, y);
    fresh_guard guard(g, gd);
    size_t gn = 0;
    limb *d = gd->d();
    const limb *xd = x->d(), *yd = y->d();
    const size_t an = size_t(nx), bn = size_t(ny);
    run_planned<plan::gcd_plan>(   // (the small GCD without a frame: both below gcd_hgcd_min, or one of at most two limbs)
        [&] { return (an > bn ? an : bn) < plan::gcd_hgcd_min || gn0 <= 2; },
        [&](const exec &e) { return sbn4::gcd(e, d, gn, xd, an, yd, bn); },
        [&](plan::gcd_plan &p, uint32_t th) { return plan::gcd_query(an, bn, mul_limits{0, th}, p); },
        [&](const plan::gcd_plan &p, const exec &e) { gn = plan::gcd_execute(p, e, d, xd, yd); });
    guard.keep();
    commit(g, gd, gn, false);
}

namespace {
template <class F>
status run_status(F &&call) {
    status out_st = ok_status();
    run([&](const exec &e) -> status {
        const status st = call(e);
        if (st.c == code::insufficient) return st;
        out_st = st;
        return ok_status();
    });
    return out_st;
}

status mod_nonneg(Integer &out, const Integer &a, const Integer &p) {
    if (!a.negative()) {
        out = a;
        return ok_status();
    }
    const status st = rem(out, a, p);
    if (!st.ok()) return st;
    if (out.negative()) add(out, out, p);
    return ok_status();
}

template <class Fn>
status prime_root_op(Integer &r, bool &exists, const Integer &a, const Integer &p, bool invalid_arg, Fn &&fn) {
    const block *bp = A::b(p);
    const uint64_t np = len(bp);
    if (invalid_arg || !np || neg(bp) || (np == 1 && bp->d()[0] < 2) ||
        ((np > 1 || bp->d()[0] > 2) && !(bp->d()[0] & 1ull))) {
        return domain();
    }
    Integer a_pos;
    if (const status ms = mod_nonneg(a_pos, a, p); !ms.ok()) return ms;
    const block *ba = A::b(a_pos);
    block *dst = target(r, np, false, ba, bp);
    fresh_guard g(r, dst);
    size_t rn = 0;
    bool ex = false;
    const status st = run_status([&](const exec &e) {
        return fn(e, dst->d(), rn, ex, ba->d(), size_t(len(ba)), bp->d(), size_t(np));
    });
    if (!st.ok()) return st;
    exists = ex;
    if (!ex) return ok_status();
    g.keep();
    commit(r, dst, rn, false);
    return ok_status();
}
}  // namespace

void gcdext(Integer &g, Integer *x, Integer *y, const Integer &a, const Integer &b) {
    SBN4_REQUIRE(!x || (&g != x), "Integer gcdext: g and x distinct");
    SBN4_REQUIRE(!y || (&g != y), "Integer gcdext: g and y distinct");
    SBN4_REQUIRE(!x || !y || x != y, "Integer gcdext: x and y distinct");
    const block *xa = A::b(a), *yb = A::b(b);
    const uint64_t nx = len(xa), ny = len(yb);
    const bool sa = nx && neg(xa), sb = ny && neg(yb);
    if (!nx && !ny) {
        set_zero(g);
        if (x) set_zero(*x);
        if (y) set_zero(*y);
        return;
    }
    const uint64_t gn0 = (nx && ny) ? (nx < ny ? nx : ny) : (nx | ny);
    const uint64_t xcap = ny ? ny : 1, ycap = nx ? nx : 1;
    block *gd = target(g, gn0, false, xa, yb);
    fresh_guard gg(g, gd);
    block *xd = x ? target(*x, xcap, false, xa, yb) : nullptr;
    if (xd == gd) xd = block_new(xcap);
    Integer x_holder;
    fresh_guard gx(x ? *x : x_holder, xd);
    block *yd = y ? target(*y, ycap, false, xa, yb) : nullptr;
    if (yd == gd || (xd && yd == xd)) yd = block_new(ycap);
    Integer y_holder;
    fresh_guard gy(y ? *y : y_holder, yd);

    size_t gn = 0;
    signed_limbs sx{xd ? xd->d() : nullptr, 0, false};
    signed_limbs sy{yd ? yd->d() : nullptr, 0, false};
    const limb *ap = xa->d(), *bp = yb->d();
    const size_t an = size_t(nx), bn = size_t(ny);
    run([&](const exec &e) {
        return sbn4::gcdext(e, gd->d(), gn, x ? &sx : nullptr, y ? &sy : nullptr, ap, an, bp, bn);
    });
    gg.keep();
    if (x) gx.keep();
    if (y) gy.keep();
    commit(g, gd, gn, false);
    if (x) commit(*x, xd, sx.n, sx.n && (sx.negative != sa));
    if (y) commit(*y, yd, sy.n, sy.n && (sy.negative != sb));
}

int kronecker(const Integer &a, const Integer &b) {
    const block *xa = A::b(a), *xb = A::b(b);
    int sym = 0;
    run([&](const exec &e) {
        return sbn4::kronecker(e, sym, xa->d(), size_t(len(xa)), neg(xa), xb->d(), size_t(len(xb)), neg(xb));
    });
    return sym;
}

status powmod(Integer &r, const Integer &base, const Integer &exp, const Integer &mod) {
    const block *bm = A::b(mod);
    const uint64_t nm = len(bm);
    if (!nm || neg(bm)) return domain();
    if (nm == 1 && bm->d()[0] == 1) {
        set_zero(r);
        return ok_status();
    }
    const block *be = A::b(exp);
    Integer base_adj, exp_adj;
    const Integer *base_p = &base;
    const Integer *exp_p = &exp;
    if (neg(be)) {
        bool inv = false;
        const status ist = invmod(base_adj, inv, base, mod);
        if (!ist.ok()) return ist;
        if (!inv) return domain();
        exp_adj = exp;
        exp_adj.negate();
        base_p = &base_adj;
        exp_p = &exp_adj;
    }
    const block *bx = A::b(*base_p), *ex = A::b(*exp_p);
    const bool flip = neg(bx) && len(ex) && (ex->d()[0] & 1ull);
    block *dst = target(r, nm, false, bx, bm);
    if (dst == A::b(*exp_p)) dst = block_new(nm);
    fresh_guard g(r, dst);
    size_t rn = 0;
    const status st = run_status([&](const exec &e) {
        return sbn4::powmod(e, dst->d(), rn, bx->d(), size_t(len(bx)), ex->d(), size_t(len(ex)), bm->d(), size_t(nm));
    });
    if (!st.ok()) return st;
    if (flip && rn) {
        if (rn < nm) std::memset(dst->d() + rn, 0, size_t(nm - rn) * sizeof(limb));
        core::sub_n(dst->d(), bm->d(), dst->d(), size_t(nm));
        rn = size_t(strip(dst->d(), nm));
    }
    g.keep();
    commit(r, dst, rn, false);
    return ok_status();
}

status invmod(Integer &r, bool &invertible, const Integer &a, const Integer &mod) {
    const block *bm = A::b(mod), *ba = A::b(a);
    const uint64_t nm = len(bm);
    if (!nm || neg(bm)) return domain();
    if (nm == 1 && bm->d()[0] == 1) {
        invertible = true;
        set_zero(r);
        return ok_status();
    }
    block *dst = target(r, nm, false, ba, bm);
    fresh_guard g(r, dst);
    size_t rn = 0;
    bool inv = false;
    const status st = run_status([&](const exec &e) {
        return sbn4::invmod(e, dst->d(), rn, inv, ba->d(), size_t(len(ba)), bm->d(), size_t(nm));
    });
    if (!st.ok()) return st;
    invertible = inv;
    if (!inv) return ok_status();
    if (neg(ba) && rn) {
        if (rn < nm) std::memset(dst->d() + rn, 0, size_t(nm - rn) * sizeof(limb));
        core::sub_n(dst->d(), bm->d(), dst->d(), size_t(nm));
        rn = size_t(strip(dst->d(), nm));
    }
    g.keep();
    commit(r, dst, rn, false);
    return ok_status();
}

status crt(Integer &r, Integer *M_out, bool &solvable, const Integer &a, const Integer &m, const Integer &b,
           const Integer &n) {
    SBN4_REQUIRE(!M_out || M_out != &r, "Integer crt: r and M_out distinct");
    const block *ba = A::b(a), *bm = A::b(m), *bb = A::b(b), *bn = A::b(n);
    const uint64_t nm = len(bm), nn = len(bn);
    if (!nm || neg(bm) || !nn || neg(bn)) return domain();
    const uint64_t need = nm + nn;
    block *dst = target(r, need, false, ba, bm);
    if (dst == bb || dst == bn) dst = block_new(need);
    fresh_guard gr(r, dst);
    block *mdst = M_out ? target(*M_out, need, false, ba, bm) : nullptr;
    if (mdst && (mdst == bb || mdst == bn || mdst == dst)) mdst = block_new(need);
    Integer m_holder;
    fresh_guard gm(M_out ? *M_out : m_holder, mdst);

    size_t rn = 0, Mn = 0;
    bool sol = false;
    const status st = run_status([&](const exec &e) {
        return sbn4::crt(e, dst->d(), rn, mdst ? mdst->d() : nullptr, M_out ? &Mn : nullptr, sol, ba->d(),
                         size_t(len(ba)), neg(ba), bm->d(), size_t(nm), bb->d(), size_t(len(bb)), neg(bb), bn->d(),
                         size_t(nn));
    });
    if (!st.ok()) return st;
    solvable = sol;
    if (!sol) return ok_status();
    gr.keep();
    commit(r, dst, rn, false);
    if (M_out) {
        gm.keep();
        commit(*M_out, mdst, Mn, false);
    }
    return ok_status();
}

bool is_prime(const Integer &n, nt::proof *how) {
    const block *bn = A::b(n);
    const uint64_t nn = len(bn);
    if (!nn || neg(bn)) {
        if (how) *how = nt::proof::proven;
        return false;
    }
    bool res = false;
    run([&](const exec &e) { return sbn4::is_prime(e, res, how, bn->d(), size_t(nn)); });
    return res;
}

bool is_perfect_power(const Integer &n, Integer *base, uint64_t *exp) {
    const block *bn = A::b(n);
    const uint64_t nn = len(bn);
    if (!nn || (nn == 1 && bn->d()[0] <= 1)) return false;
    const bool is_neg = neg(bn);
    const uint64_t bcap = (nn + 1) / 2;
    const bool need_base = base != nullptr || is_neg;
    Integer b_tmp;
    block *bdst = need_base ? block_new(bcap) : nullptr;
    fresh_guard gb(b_tmp, bdst);
    size_t blen = 0;
    uint64_t k0 = 0;
    bool pp = false;
    run([&](const exec &e) {
        return sbn4::is_perfect_power(e, pp, bdst ? bdst->d() : nullptr, bdst ? &blen : nullptr, &k0, bn->d(),
                                      size_t(nn));
    });
    if (!pp) return false;
    if (is_neg) {
        const unsigned tz = unsigned(__builtin_ctzll(k0));
        const uint64_t k_odd = k0 >> tz;
        if (k_odd < 2) return false;
        gb.keep();
        commit(b_tmp, bdst, blen, false);
        for (unsigned s = 0; s < tz; ++s) sqr(b_tmp, b_tmp);
        b_tmp.negate();
        if (base) *base = std::move(b_tmp);
        if (exp) *exp = k_odd;
        return true;
    }
    if (base) {
        gb.keep();
        commit(b_tmp, bdst, blen, false);
        *base = std::move(b_tmp);
    }
    if (exp) *exp = k0;
    return true;
}

status sqrtmod(Integer &r, bool &exists, const Integer &a, const Integer &p) {
    return prime_root_op(r, exists, a, p, false, [&](const exec &e, limb *d, size_t &rn, bool &ex, const limb *ad,
                                                      size_t an, const limb *pd, size_t np) {
        return sbn4::sqrtmod(e, d, rn, ex, ad, an, pd, np);
    });
}

status cbrtmod(Integer &r, bool &exists, const Integer &a, const Integer &p) {
    return prime_root_op(r, exists, a, p, false, [&](const exec &e, limb *d, size_t &rn, bool &ex, const limb *ad,
                                                      size_t an, const limb *pd, size_t np) {
        return sbn4::cbrtmod(e, d, rn, ex, ad, an, pd, np);
    });
}

status rootmod(Integer &r, bool &exists, const Integer &a, uint64_t k, const Integer &p) {
    return prime_root_op(r, exists, a, p, !k, [&](const exec &e, limb *d, size_t &rn, bool &ex, const limb *ad,
                                                   size_t an, const limb *pd, size_t np) {
        return sbn4::rootmod(e, d, rn, ex, ad, an, k, pd, np);
    });
}

// The text conversions' one calls take no frame (refactor R3; without a scope the C++ layer then calls them directly, as
// a query costs more than such a call: 1 limb to_string 43 -> 71 ns) for powers of two (api/radix.hpp), for integers of
// at most these limbs (format: plan/radix.cpp's decimal and words methods, int_words_limbs_decimal 11 and
// int_words_limbs 20) and digits (parse: plan/radix_parse.cpp's one block, leaf_digits 128). The plan layer keeps those
// private; cxx_boundary_gate checks these values against it (each shape's own query made exactly where a frame is
// needed).
constexpr uint64_t text_frameless_limbs_decimal = 11, text_frameless_limbs = 20, text_frameless_digits = 128;

std::string to_string(const Integer &x, unsigned base) {
    SBN4_REQUIRE(base >= 2 && base <= 64, "Integer to_string: base 2..64");
    const block *b = A::b(x);
    const uint64_t n = len(b);
    if (!n) return "0";
    format_shape sh;
    sh.base = base, sh.limbs = n;
    const format_layout lay = format_layout_of(sh);
    std::string out(size_t(lay.bytes), '\0');
    uint8_t alpha[64];
    radix_alphabet(base, alpha);
    format_result res;
    uint8_t *o = reinterpret_cast<uint8_t *>(out.data());
    run_planned<plan::format_plan>(   // (frameless: text_frameless_limbs)
        [&] { return !(base & (base - 1)) || n <= (base == 10 ? text_frameless_limbs_decimal : text_frameless_limbs); },
        [&](const exec &e) { return sbn4::format(e, o, res, b->d(), sh, alpha); },
        [&](plan::format_plan &p, uint32_t th) { return plan::format_query(sh, alpha, mul_limits{0, th}, p); },
        [&](const plan::format_plan &p, const exec &e) { res = plan::format_execute(p, e, o, b->d()); });
    std::string s = neg(b) ? "-" : "";
    s.append(out, size_t(res.integer_first), size_t(lay.integer_digits - res.integer_first));
    return s;
}
status from_string(Integer &r, std::string_view s, unsigned base) {
    SBN4_REQUIRE(base >= 2 && base <= 64, "Integer from_string: base 2..64");
    auto bad = [](size_t at) { return status{code::unsupported, subject::domain, 0, uint64_t(at), 0}; };
    size_t i = 0;
    bool negative = false;
    if (i < s.size() && (s[i] == '-' || s[i] == '+')) negative = s[i++] == '-';
    if (i == s.size()) return bad(i);
    const size_t nd = s.size() - i;
    uint8_t small_digits[256];
    struct mi_buf {
        uint8_t *p = nullptr;
        ~mi_buf() {
            if (p) mi_free(p);
        }
    } heap_digits;
    uint8_t *digits = small_digits;
    if (nd > sizeof(small_digits)) {
        injected_failure();
        heap_digits.p = static_cast<uint8_t *>(mi_malloc(nd));
        if (!heap_digits.p) throw std::bad_alloc();
        digits = heap_digits.p;
    }
    for (size_t j = i; j < s.size(); ++j) {
        const unsigned char c = (unsigned char)s[j];
        unsigned d = 64;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (base <= 36 && c >= 'a' && c <= 'z') d = c - 'a' + 10;
        else if (base <= 36 && c >= 'A' && c <= 'Z') d = c - 'A' + 10;
        else if (base > 36 && c >= 'A' && c <= 'Z') d = c - 'A' + 10;
        else if (base > 36 && c >= 'a' && c <= 'z') d = c - 'a' + 36;
        else if (base > 36 && c == '+') d = 62;
        else if (base > 36 && c == '/') d = 63;
        if (d >= base) return bad(j);
        digits[j - i] = uint8_t(d);
    }
    parse_shape sh;
    sh.base = base, sh.integer_digits = nd;
    const uint64_t n = parse_limbs_of(sh);
    block *dst = target(r, n, true, nullptr, nullptr);
    fresh_guard g(r, dst);
    uint64_t first_invalid = 0;
    limb *d = dst->d();
    run_planned<plan::parse_plan>(   // (frameless: text_frameless_digits)
        [&] { return !(base & (base - 1)) || nd <= text_frameless_digits; },
        [&](const exec &e) { return sbn4::parse(e, d, first_invalid, digits, sh); },
        [&](plan::parse_plan &p, uint32_t th) { return plan::parse_query(sh, nullptr, mul_limits{0, th}, p); },
        [&](const plan::parse_plan &p, const exec &e) { first_invalid = plan::parse_execute(p, e, d, digits); });
    g.keep();
    commit(r, dst, n, negative);
    return ok_status();
}

void eval(Integer &r, op o, const Integer &a, const Integer &b) {
    switch (o) {
    case op::add: return add(r, a, b);
    case op::sub: return sub(r, a, b);
    case op::mul: return mul(r, a, b);
    case op::div:
        if (b.is_zero()) domain_abort("division by zero");
        (void)div(r, a, b);
        return;
    default:
        if (b.is_zero()) domain_abort("remainder by zero");
        (void)rem(r, a, b);
    }
}
Integer make(op o, const Integer &a, const Integer &b) {
    const uint64_t na = len(A::b(a)), nb = len(A::b(b));
    uint64_t need = 0;
    switch (o) {
    case op::add: case op::sub: need = (na > nb ? na : nb) + 1; break;
    case op::mul: need = na && nb ? na + nb : 0; break;
    case op::div: need = na >= nb ? na - nb + 1 : 0; break;
    default: need = nb; break;
    }
    Integer r = A::make(fresh_block(need));
    eval(r, o, a, b);
    return r;
}

}  // namespace sbn4::cxx
