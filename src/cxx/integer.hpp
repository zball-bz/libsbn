// SPDX-License-Identifier: LGPL-3.0-or-later
// sbn4::Integer (contract 08 v5; docs/design/cpp-wrappers.md 9, 11): an 8-byte handle to a block (cxx/block.hpp) on
// mimalloc. Zero is the shared fixed block; default construction and move never allocate, a moved-from value is zero.
// Results are written in place where the target's block holds them and no aliasing forbids it, else into one new block
// of exactly the need (never reallocated or copied). Operators evaluate at once: on two lvalues they return a one-level
// proxy (owner 2026-11-06: "可以"), so c = a op b is the procedural op(c, a, b) (no allocation when c's block holds the
// result) and a construction allocates once; with an expiring operand they reuse its block (both expiring: the larger).
// A proxy does not nest: as an operand it first becomes a value (then an rvalue). As with mpz_class, auto x = a + b is a
// proxy: a and b must outlive its use. The procedural forms (add, sub, mul, sqr, divrem, div, rem, sqrt, gcd) stand
// beside the operators. Library calls run on the current scope's exec (cxx/scope.hpp) or on heap scratch.
// Failures (contract 08 "失败"): allocation and resource failures throw std::bad_alloc; mathematical ones (a zero divisor,
// the square root of a negative) return a status (code::unsupported, subject::domain, the targets untouched) from the
// procedural forms and abort (every build) from the operators. Division truncates toward zero (C++'s int): q = trunc(a /
// b), r = a - q b with r's sign a's.
#pragma once
#include "cxx/block.hpp"
#include "cxx/scope.hpp"
#include "nt/factor.hpp"
#include <compare>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

namespace sbn4::cxx {

class Integer;
enum class op : uint8_t { add, sub, mul, div, rem };
// The one-level proxy of a op b on two lvalues
template <op O> struct expr {
    const Integer &a, &b;
};
// r = a op b (r may be a or b; div, rem: a zero divisor aborts)
void eval(Integer &r, op o, const Integer &a, const Integer &b);
// a op b as a new value of exactly its need (div, rem: a zero divisor aborts)
Integer make(op o, const Integer &a, const Integer &b);

class Integer {
    block *b_;

    explicit Integer(block *b) noexcept : b_(b) {}
    friend struct integer_access;

public:
    Integer() noexcept : b_(zero_block()) {}
    Integer(long long v);
    Integer(unsigned long long v);
    Integer(long v) : Integer((long long)v) {}
    Integer(unsigned long v) : Integer((unsigned long long)v) {}
    Integer(int v) : Integer((long long)v) {}
    Integer(unsigned v) : Integer((unsigned long long)v) {}
    Integer(const Integer &o);
    Integer(Integer &&o) noexcept : b_(o.b_) { o.b_ = zero_block(); }
    template <op O> Integer(const expr<O> &e) : Integer(make(O, e.a, e.b)) {}
    Integer &operator=(const Integer &o);
    Integer &operator=(Integer &&o) noexcept {
        std::swap(b_, o.b_);   // (o frees the old block when it ends)
        return *this;
    }
    template <op O> Integer &operator=(const expr<O> &e);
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
    void swap(Integer &o) noexcept { std::swap(b_, o.b_); }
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
// g = gcd(|a|, |b|) = x a + y b (x, y nullable; signed cofactors matching GMP mpz_gcdext conventions)
void gcdext(Integer &g, Integer *x, Integer *y, const Integer &a, const Integer &b);
// Jacobi/Kronecker symbol (a / b)
int kronecker(const Integer &a, const Integer &b);

// r = base^exp mod mod in [0, mod); mod <= 0: subject::domain; negative exp uses invmod (non-invertible: domain)
[[nodiscard]] status powmod(Integer &r, const Integer &base, const Integer &exp, const Integer &mod);
// r = a^-1 mod mod in [1, mod - 1] (0 for mod == 1); mod <= 0: subject::domain; non-coprime: invertible = false
[[nodiscard]] status invmod(Integer &r, bool &invertible, const Integer &a, const Integer &mod);
// General CRT: x == a (mod m), x == b (mod n) for m, n >= 1; r in [0, lcm(m, n)), optional M_out = lcm(m, n)
[[nodiscard]] status crt(Integer &r, Integer *M_out, bool &solvable, const Integer &a, const Integer &m, const Integer &b,
                         const Integer &n);
// Baillie-PSW primality test (returns false for n <= 1)
bool is_prime(const Integer &n, nt::proof *how = nullptr);
// Exact perfect-power test: n == b^k for integer |b| >= 2, k >= 2 (writes smallest-|b| base and largest k)
bool is_perfect_power(const Integer &n, Integer *base = nullptr, uint64_t *exp = nullptr);
// Modular square, cube, and k-th roots modulo prime p >= 2
[[nodiscard]] status sqrtmod(Integer &r, bool &exists, const Integer &a, const Integer &p);
[[nodiscard]] status cbrtmod(Integer &r, bool &exists, const Integer &a, const Integer &p);
[[nodiscard]] status rootmod(Integer &r, bool &exists, const Integer &a, uint64_t k, const Integer &p);

// Text (api/radix.hpp): bases 2..64, a leading '-' for negatives; to 36 digits 0-9 a-z (parsing also A-Z), above the
// alphabet 0-9 A-Z a-z + /. from_string takes an optional sign then at least one digit; anything else: subject::domain
// (needed = the offending byte's offset), r untouched.
std::string to_string(const Integer &x, unsigned base = 10);
[[nodiscard]] status from_string(Integer &r, std::string_view s, unsigned base = 10);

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

// Two lvalues: the proxy
inline expr<op::add> operator+(const Integer &a, const Integer &b) noexcept { return {a, b}; }
inline expr<op::sub> operator-(const Integer &a, const Integer &b) noexcept { return {a, b}; }
inline expr<op::mul> operator*(const Integer &a, const Integer &b) noexcept { return {a, b}; }
inline expr<op::div> operator/(const Integer &a, const Integer &b) noexcept { return {a, b}; }
inline expr<op::rem> operator%(const Integer &a, const Integer &b) noexcept { return {a, b}; }
// An expiring operand: its block reused (add, sub; both expiring: the larger capacity); mul, div, rem: into it after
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
inline Integer operator*(Integer &&a, const Integer &b) {
    eval(a, op::mul, a, b);
    return std::move(a);
}
inline Integer operator*(const Integer &a, Integer &&b) {
    eval(b, op::mul, a, b);
    return std::move(b);
}
inline Integer operator*(Integer &&a, Integer &&b) {
    eval(a, op::mul, a, b);
    return std::move(a);
}
inline Integer operator/(Integer &&a, const Integer &b) {
    eval(a, op::div, a, b);
    return std::move(a);
}
inline Integer operator%(Integer &&a, const Integer &b) {
    eval(a, op::rem, a, b);
    return std::move(a);
}

template <op O> inline Integer &Integer::operator=(const expr<O> &e) {
    if constexpr (O == op::add) add(*this, e.a, e.b);
    else if constexpr (O == op::sub) sub(*this, e.a, e.b);
    else if constexpr (O == op::mul) mul(*this, e.a, e.b);
    else eval(*this, O, e.a, e.b);
    return *this;
}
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
inline Integer &Integer::operator/=(const Integer &o) {
    eval(*this, op::div, *this, o);
    return *this;
}
inline Integer &Integer::operator%=(const Integer &o) {
    eval(*this, op::rem, *this, o);
    return *this;
}

}  // namespace sbn4::cxx

namespace sbn4 {
using cxx::Integer;
}
