// SPDX-License-Identifier: LGPL-3.0-or-later
// sbn4::Integer (cxx/integer.hpp): blocks, signed arithmetic on the natural-number kernels (core/word.hpp, api/mul.hpp,
// api/div.hpp, api/sqrt.hpp, api/gcd.hpp).
#include "cxx/integer.hpp"
#include "api/div.hpp"
#include "api/gcd.hpp"
#include "api/mul.hpp"
#include "api/sqrt.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mimalloc.h>
#include <new>

namespace sbn4::cxx {

// ---- blocks ----
namespace {
alloc_counters g_counters;
}  // namespace

constinit thread_local scope *current_scope [[gnu::tls_model("initial-exec")]] = nullptr;

alloc_counters &counters() noexcept { return g_counters; }

scope::~scope() {
#if SBN4_CHECKED
    SBN4_REQUIRE(live_ == 0, "sbn4 scope: a value constructed in the scope outlives it (contract 08)");
    SBN4_UNPOISON(f_.base() + start_.offset, f_.used() - start_.offset);
    std::memset(f_.base() + start_.offset, 0xeb, f_.used() - start_.offset);   // (poison the released values)
#endif
    f_.rewind(start_);
    current_scope = prev_;
}
void scope::settle(size_t top) noexcept {
    for (;;) {
        int i = 0;
        while (i < nholes_ && holes_[i].hi != top) ++i;
        if (i == nholes_) break;
        top = holes_[i].lo;
        holes_[i] = holes_[--nholes_];
    }
    // (holes above the new top are stale: drop them)
    for (int i = 0; i < nholes_;)
        if (holes_[i].hi > top) holes_[i] = holes_[--nholes_];
        else ++i;
    f_.rewind(frame::mark{top});
}
block *scope::move_down(block *old, block *dst, uint64_t n) noexcept {
    const uint64_t c = cap(dst);
    std::memmove(old, dst, sizeof(block) + size_t(n) * 8);
    old->ck = c | (uint64_t(kind::stack) << 62);
#if SBN4_CHECKED
    --live_;
#endif
    f_.rewind(frame::mark{size_t(reinterpret_cast<uint8_t *>(old) - f_.base()) + sizeof(block) + size_t(c) * 8});
    return old;
}
// the scope that holds b (innermost first), or null
scope *holder(const block *b) noexcept {
    for (scope *s = current_scope; s; s = s->outer())
        if (s->holds(b)) return s;
    return nullptr;
}
// how many scopes out from the innermost holds b (-1: none)
int depth_of(const block *b) noexcept {
    int d = 0;
    for (scope *s = current_scope; s; s = s->outer(), ++d)
        if (s->holds(b)) return d;
    return -1;
}

block *block_new(uint64_t limbs) {
    if (limbs > cap_mask) throw std::bad_alloc();
    void *p = mi_malloc(sizeof(block) + size_t(limbs) * 8);
    if (!p) throw std::bad_alloc();
    g_counters.blocks.fetch_add(1, std::memory_order_relaxed);
    block *b = static_cast<block *>(p);
    b->ns = 0;
    b->ck = limbs | (uint64_t(kind::heap) << 62);
    return b;
}
void block_free_slow(block *b) noexcept {
    if (kind_of(b) == kind::heap) return mi_free(b);
    scope *s = holder(b);
    SBN4_REQUIRE(s, "sbn4 Integer: a stack block outlived its scope (contract 08)");
    if (s) s->release(b);
}
block *fresh_block(uint64_t limbs) {
    if (scope *s = current_scope)
        if (limbs <= stack_max_limbs)
            if (block *b = s->take(limbs > stack_header_limbs ? limbs : stack_header_limbs)) return b;
    return limbs ? block_new(limbs) : zero_block();
}
void *scratch_new(uint64_t bytes) {
    void *p = mi_malloc_aligned(size_t(bytes ? bytes : 1), 64);
    if (!p) throw std::bad_alloc();
    g_counters.scratch.fetch_add(1, std::memory_order_relaxed);
    return p;
}
void scratch_free(void *p) noexcept { mi_free(p); }
void resource_failed(const status &) { throw std::bad_alloc(); }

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
    std::abort();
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
// else a new one: on the innermost scope's value stack when r belongs to that scope and need <= stack_max_limbs, else
// the heap
block *target(Integer &r, uint64_t need, bool alias_ok, const block *x, const block *y) {
    block *b = A::b(r);
    if (kind_of(b) != kind::fixed && cap(b) >= need && (alias_ok || (b != x && b != y))) return b;
    if (need <= stack_max_limbs && kind_of(b) == kind::stack)
        if (scope *s = current_scope; s && s->holds(b))
            if (block *nb = s->take(need ? need : 1)) return nb;
    return block_new(need ? need : 1);
}
// r takes dst (its old block freed when replaced), length n stripped, the sign; a stack result right above r's old
// block (the top, adjacent) moves down over it
void commit(Integer &r, block *dst, uint64_t n, bool negative) noexcept {
    n = strip(dst->d(), n);
    dst->ns = n ? n | (negative ? sign_bit : 0) : 0;
    block *&rb = A::b(r);
    if (dst == rb) return;
    if (kind_of(dst) == kind::stack && kind_of(rb) == kind::stack) {
        scope *s = current_scope;
        if (s && s->holds(rb) && s->is_top(dst) &&
            reinterpret_cast<uint8_t *>(rb) + sizeof(block) + cap(rb) * 8 == reinterpret_cast<uint8_t *>(dst)) {
            rb = s->move_down(rb, dst, n);
            return;
        }
    }
    block_free(rb);
    rb = dst;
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
Integer &Integer::operator=(Integer &&o) {
    if (this == &o) return *this;
    block *src = o.b_;
    // take src where it outlives this object: src not on a value stack, or this object's block held by a scope at least
    // as deep as src's (an inner scope's object may hold an outer scope's block, never the reverse); else copy
    bool take = kind_of(src) != kind::stack;
    if (!take) {
        const int ds = depth_of(src), dt = kind_of(b_) == kind::stack ? depth_of(b_) : -1;
        take = dt >= 0 && dt <= ds;
    }
    if (!take) {
        assign(*this, src, false);
        return *this;
    }
    // both on the innermost scope's stack: keep the stack compact (this block with room: copy into it; src the top right
    // above it: move src down over it)
    if (kind_of(src) == kind::stack && kind_of(b_) == kind::stack) {
        scope *s = current_scope;
        const uint64_t n = len(src);
        if (s && s->holds(b_) && s->holds(src)) {
            if (cap(b_) >= n) {
                std::memcpy(b_->d(), src->d(), size_t(n) * 8);
                b_->ns = src->ns;
                return *this;
            }
            if (s->is_top(src) &&
                reinterpret_cast<uint8_t *>(b_) + sizeof(block) + cap(b_) * 8 == reinterpret_cast<uint8_t *>(src)) {
                b_ = s->move_down(b_, src, n);
                o.b_ = zero_block();
                return *this;
            }
        }
    }
    std::swap(b_, o.b_);   // (o frees the old block when it ends)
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
Integer sum_of(const Integer &a, const Integer &b) {
    const uint64_t na = len(A::b(a)), nb = len(A::b(b));
    Integer r = A::make(fresh_block((na > nb ? na : nb) + 1));
    add_signed(r, a, b, false);
    return r;
}
Integer difference_of(const Integer &a, const Integer &b) {
    const uint64_t na = len(A::b(a)), nb = len(A::b(b));
    Integer r = A::make(fresh_block((na > nb ? na : nb) + 1));
    add_signed(r, a, b, true);
    return r;
}
Integer product_of(const Integer &a, const Integer &b) {
    const uint64_t na = len(A::b(a)), nb = len(A::b(b));
    Integer r = A::make(fresh_block(na && nb ? na + nb : 0));
    mul(r, a, b);
    return r;
}

void mul(Integer &r, const Integer &a, const Integer &b) {
    const block *x = A::b(a), *y = A::b(b);
    const uint64_t nx = len(x), ny = len(y);
    if (!nx || !ny) return set_zero(r);
    block *dst = target(r, nx + ny, false, x, y);
    limb *d = dst->d();
    if (x == y) run([&](const exec &e) { return sbn4::sqr(e, d, x->d(), size_t(nx)); });
    else run([&](const exec &e) { return sbn4::mul(e, d, x->d(), size_t(nx), y->d(), size_t(ny)); });
    commit(r, dst, nx + ny, neg(x) != neg(y));
}
void sqr(Integer &r, const Integer &a) { mul(r, a, a); }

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
    block *qd = target(q, qn, false, x, y), *rd = target(r, ny, false, x, y);
    if (rd == qd) rd = block_new(ny);   // (q's and r's blocks the same: never, they are distinct objects; kept for safety)
    run([&](const exec &e) { return sbn4::divrem(e, qd->d(), rd->d(), x->d(), size_t(nx), y->d(), size_t(ny)); });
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
    run([&](const exec &e) { return sbn4::div(e, qd->d(), x->d(), size_t(nx), y->d(), size_t(ny)); });
    commit(q, qd, qn, neg(x) != neg(y));
    return ok_status();
}
status rem(Integer &r, const Integer &a, const Integer &b) {
    Integer q;
    return divrem(q, r, a, b);
}
status sqrt(Integer &s, const Integer &a) {
    const block *x = A::b(a);
    const uint64_t nx = len(x);
    if (nx && neg(x)) return domain();
    if (!nx) return set_zero(s), ok_status();
    const uint64_t sn = (nx + 1) / 2;
    block *sd = target(s, sn, false, x, nullptr);
    run([&](const exec &e) { return sbn4::sqrt(e, sd->d(), x->d(), size_t(nx)); });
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
    size_t gn = 0;
    run([&](const exec &e) { return sbn4::gcd(e, gd->d(), gn, x->d(), size_t(nx), y->d(), size_t(ny)); });
    commit(g, gd, gn, false);
}

Integer operator/(const Integer &a, const Integer &b) {
    if (b.is_zero()) domain_abort("division by zero");
    Integer q;
    (void)div(q, a, b);
    return q;
}
Integer operator%(const Integer &a, const Integer &b) {
    if (b.is_zero()) domain_abort("remainder by zero");
    Integer q, r;
    (void)divrem(q, r, a, b);
    return r;
}
Integer &Integer::operator/=(const Integer &o) {
    if (o.is_zero()) domain_abort("division by zero");
    (void)div(*this, *this, o);
    return *this;
}
Integer &Integer::operator%=(const Integer &o) {
    if (o.is_zero()) domain_abort("remainder by zero");
    Integer q;
    (void)divrem(q, *this, *this, o);
    return *this;
}

}  // namespace sbn4::cxx
