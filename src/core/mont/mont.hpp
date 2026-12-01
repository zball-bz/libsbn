// SPDX-License-Identifier: LGPL-3.0-or-later
// S-tier fixed-width scalar Montgomery arithmetic for odd moduli up to max_limbs (1024 bits), zero heap allocation.
#pragma once
#include "core/mont/backend.hpp"
#include <cstddef>

namespace sbn4::core::mont {

inline constexpr size_t max_limbs = 16;

struct ctx {
    size_t n;
    limb m[max_limbs];     // odd modulus M > 1, m[n - 1] != 0
    limb inv;              // -M[0]^-1 mod 2^64
    limb one[max_limbs];   // 2^(64*n) mod M
    limb r2[max_limbs];    // 2^(128*n) mod M
};

// Initialize Montgomery context C for odd modulus m[0..n) > 1 (1 <= n <= max_limbs, m[n-1] != 0, m[0] & 1).
void init(ctx &C, const limb *m, size_t n, bool need_r2 = true) noexcept;

int cmp(const limb *a, const limb *b, size_t n) noexcept;
bool is_zero(const limb *a, size_t n) noexcept;

// Canonical operations in [0, M) (Montgomery or plain residues; r may alias a or b; a may equal b).
void add(const ctx &C, limb *r, const limb *a, const limb *b) noexcept;
void sub(const ctx &C, limb *r, const limb *a, const limb *b) noexcept;
void neg(const ctx &C, limb *r, const limb *a) noexcept;
void halve(const ctx &C, limb *r, const limb *a) noexcept;

// Montgomery multiply / square: r = a * b * R^-1 mod M, r = a^2 * R^-1 mod M.
void mul(const ctx &C, limb *r, const limb *a, const limb *b) noexcept;
void sqr(const ctx &C, limb *r, const limb *a) noexcept;

// Montgomery reduction of t[0..2*C.n) < M * R into r[0..C.n) in [0, M), overwriting t.
void redc(const ctx &C, limb *r, limb *t) noexcept;

// Enter / leave Montgomery form (for canonical a in [0, M)).
void to(const ctx &C, limb *r, const limb *a) noexcept;
void from(const ctx &C, limb *r, const limb *a) noexcept;

// Modular exponentiation in Montgomery form: r = a_mont^e mod M (in Montgomery form).
// Handles arbitrary e[0..en) (including en = 0 or leading zero limbs -> C.one); r may alias a_mont.
void pow(const ctx &C, limb *r, const limb *a_mont, const limb *e, size_t en) noexcept;

// Direct register-resident 2-limb (128-bit) modular exponentiation: r[0..rn) = a0^e mod m (plain residue, stripped).
// Preconditions: m[1] != 0, m[0] & 1, a0 < m (a0n in [0, 2]), e[0..en) arbitrary; r may alias a0/e/m.
inline void powmod_2(limb *r, size_t &rn, const limb *a0, size_t a0n, const limb *e, size_t en,
                     const limb *m) noexcept {
    kernel::powmod_2(r, rn, a0, a0n, e, en, m);
}

}  // namespace sbn4::core::mont
