// SPDX-License-Identifier: LGPL-3.0-or-later
// sbn4::Integer (contract 08; docs/design/cpp-wrappers.md 9, 11; result-memory.md 8-9): an 8-byte handle to a block
// (cxx/block.hpp). Zero is the shared fixed block; default construction and move never allocate, a moved-from value is
// zero. Results are written in place where the target's block holds them and no aliasing forbids it, else into one new
// block of exactly the need (never reallocated or copied). Operators evaluate at once, with rvalue overloads that reuse
// an expiring operand's block (both expiring: the larger); the procedural forms (add, sub, mul, sqr, divrem, div, rem,
// sqrt, gcd) stand beside them. Library calls run on the current scope's exec (cxx/scope.hpp) or on heap scratch.
// Failures (contract 08 "失败"): allocation and resource failures throw std::bad_alloc; mathematical ones (a zero divisor,
// the square root of a negative) return a status (code::unsupported, subject::domain, the targets untouched) from the
// procedural forms and abort (every build) from the operators. Division truncates toward zero (C++'s int): q = trunc(a /
// b), r = a - q b with r's sign a's.
// Storage (step 2, 2026-11-06): small values of objects a scope owns on its value stack, the rest on the heap
// (cxx/scope.hpp's rules).
#pragma once
#include "cxx/block.hpp"
#include "cxx/scope.hpp"
#include <compare>
#include <cstdint>
#include <utility>

namespace sbn4::cxx {

// A new object's block: inside a scope a stack block of `limbs` room (at least the header's) up to stack_max_limbs, else
// (or no room) the heap; outside every scope the heap (none: the shared zero)
block *fresh_block(uint64_t limbs);
inline block *default_block() noexcept {
    if (scope *s = current_scope)
        if (block *b = s->take(stack_header_limbs)) return b;
    return zero_block();
}

class Integer {
    block *b_;

    explicit Integer(block *b) noexcept : b_(b) {}
    friend struct integer_access;

public:
    Integer() noexcept : b_(default_block()) {}
    Integer(long long v);
    Integer(unsigned long long v);
    Integer(long v) : Integer((long long)v) {}
    Integer(unsigned long v) : Integer((unsigned long long)v) {}
    Integer(int v) : Integer((long long)v) {}
    Integer(unsigned v) : Integer((unsigned long long)v) {}
    Integer(const Integer &o);
    // Move construction takes o's block (the new object lives in the innermost scope, inside every scope o's block can
    // belong to); move assignment takes it only where it outlives this object's scope (else a copy: an outer value never
    // takes an inner scope's storage)
    Integer(Integer &&o) noexcept : b_(o.b_) { o.b_ = zero_block(); }
    Integer &operator=(const Integer &o);
    Integer &operator=(Integer &&o);
    ~Integer() { block_free(b_); }

    // |x| as n limbs (the top one nonzero; none for zero) and the sign
    static Integer from_limbs(const limb *d, size_t n, bool negative);
    size_t size() const noexcept { return size_t(len(b_)); }
    const limb *limbs() const noexcept { return b_->d(); }
    bool negative() const noexcept { return neg(b_); }
    bool is_zero() const noexcept { return !len(b_); }
    int sign() const noexcept { return is_zero() ? 0 : negative() ? -1 : 1; }
    size_t capacity() const noexcept { return size_t(cap(b_)); }
    bool fits_int64() const noexcept;
    int64_t to_int64() const noexcept;   // (fits_int64: else the low 64 bits, signed)
    void swap(Integer &o) {   // (by the move rules)
        Integer t(std::move(o));
        o = std::move(*this);
        *this = std::move(t);
    }
    void negate() noexcept {
        if (len(b_)) b_->ns ^= sign_bit;
    }

    Integer &operator+=(const Integer &o);
    Integer &operator-=(const Integer &o);
    Integer &operator*=(const Integer &o);
    Integer &operator/=(const Integer &o);
    Integer &operator%=(const Integer &o);
};

// -1, 0, 1 for a <, =, > b; |a| against |b|
int cmp(const Integer &a, const Integer &b) noexcept;
int cmpabs(const Integer &a, const Integer &b) noexcept;
inline bool operator==(const Integer &a, const Integer &b) noexcept { return cmp(a, b) == 0; }
inline std::strong_ordering operator<=>(const Integer &a, const Integer &b) noexcept { return cmp(a, b) <=> 0; }

// r = a + b, a - b, a b, a^2 (r may be a or b)
void add(Integer &r, const Integer &a, const Integer &b);
void sub(Integer &r, const Integer &a, const Integer &b);
void mul(Integer &r, const Integer &a, const Integer &b);
void sqr(Integer &r, const Integer &a);
// q = trunc(a / b), r = a - q b (q, r distinct; either may be a or b); b = 0: subject::domain, q and r untouched
[[nodiscard]] status divrem(Integer &q, Integer &r, const Integer &a, const Integer &b);
[[nodiscard]] status div(Integer &q, const Integer &a, const Integer &b);
[[nodiscard]] status rem(Integer &r, const Integer &a, const Integer &b);
// s = floor(sqrt(a)); a < 0: subject::domain, s untouched
[[nodiscard]] status sqrt(Integer &s, const Integer &a);
// g = gcd(|a|, |b|) >= 0 (gcd(0, 0) = 0)
void gcd(Integer &g, const Integer &a, const Integer &b);

inline Integer operator-(const Integer &a) {
    Integer r(a);
    r.negate();
    return r;
}
inline Integer operator-(Integer &&a) noexcept {
    a.negate();
    return std::move(a);
}
inline Integer abs(Integer a) noexcept {
    if (a.negative()) a.negate();
    return a;
}

// A fresh result of exactly its need (no header first): a + b, a - b, a b
Integer sum_of(const Integer &a, const Integer &b);
Integer difference_of(const Integer &a, const Integer &b);
Integer product_of(const Integer &a, const Integer &b);

// The binary operators: a fresh result, or an expiring operand's block reused (add, sub: the larger capacity of two)
inline Integer operator+(const Integer &a, const Integer &b) { return sum_of(a, b); }
inline Integer operator+(Integer &&a, const Integer &b) {
    add(a, a, b);
    return std::move(a);
}
inline Integer operator+(const Integer &a, Integer &&b) {
    add(b, a, b);
    return std::move(b);
}
inline Integer operator+(Integer &&a, Integer &&b) {
    if (b.capacity() > a.capacity()) return add(b, a, b), std::move(b);
    add(a, a, b);
    return std::move(a);
}
inline Integer operator-(const Integer &a, const Integer &b) { return difference_of(a, b); }
inline Integer operator-(Integer &&a, const Integer &b) {
    sub(a, a, b);
    return std::move(a);
}
inline Integer operator-(const Integer &a, Integer &&b) {
    sub(b, a, b);
    return std::move(b);
}
inline Integer operator-(Integer &&a, Integer &&b) {
    if (b.capacity() > a.capacity()) return sub(b, a, b), std::move(b);
    sub(a, a, b);
    return std::move(a);
}
inline Integer operator*(const Integer &a, const Integer &b) { return product_of(a, b); }
// a zero divisor aborts (contract 08: the operators' precondition, checked in every build)
Integer operator/(const Integer &a, const Integer &b);
Integer operator%(const Integer &a, const Integer &b);

inline Integer &Integer::operator+=(const Integer &o) {
    add(*this, *this, o);
    return *this;
}
inline Integer &Integer::operator-=(const Integer &o) {
    sub(*this, *this, o);
    return *this;
}
inline Integer &Integer::operator*=(const Integer &o) {
    mul(*this, *this, o);
    return *this;
}

}  // namespace sbn4::cxx

namespace sbn4 {
using cxx::Integer;
}
