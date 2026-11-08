// SPDX-License-Identifier: LGPL-3.0-or-later
// A_k(n) of the Hardy-Ramanujan-Rademacher series for p(n) as a product of cosines (docs/design/partitions.md 2, 4.6).
//
// t_k = sqrt(3 / k) 4 / (24 n - 1) A_k(n) U(C / k); this header gives the algebraic part sqrt(3 / k) A_k(n) for one k
// from its factorization and n (any n < 2^128), by Whiteman's factorization (1956; Johansson 2012, eqs. 2.2-2.9):
//   A_k(n) = A_{k1}(n1) A_{k2}(n2) for coprime k1 k2 = k, and each prime power part q = p^l is
//     p = 2:  (-1)^l (-1 / m) q^(1/2) sin(pi m / 2q),       (3 m)^2 = v (mod 8 q)      (l >= 2; q = 2: (-1)^n1)
//     p = 3:  2 (-1)^(l+1) (m / 3) (q / 3)^(1/2) sin(4 pi m / 3q),  (8 m)^2 = v (mod 3 q)
//     p > 3:  2 (3 / q) q^(1/2) cos(4 pi m / q),            (24 m)^2 = v (mod q); (3 / q) q^(1/2) when p | v and
//             l = 1, 0 when p | v and l > 1 or v is not a square mod q
//   with v = 1 - 24 n1 of the part's n1. The 2-part is split off first (k1 = 2, 4 by eqs. 2.7, 2.8; 8 | k1 by 2.9;
//   the split k1 = 4 takes one more factor -1 than eq. 2.8 as printed: Selberg's sum decides, every k = 4 (mod 8)),
//   then the 3-part (2.9); for the rest (k'' prime to 6, its n'') every part has v_q = v'' (k'' / q)^-2 (mod q)
//   (2.9 times d1: (1 - 24 n1) k2^2 = 1 - 24 n (mod k1)), so m_q = sqrt(v'') (24 k'' / q)^-1 (mod q) needs no further
//   recursion. The square roots q^(1/2) and sqrt(3 / k) combine to sqrt(3^r3 / 2^r2): r3 = [3 does not divide k],
//   r2 = [2 divides k exactly once] (a 2-part with l = 1 has no root).
// Any square root m works (the formulas are even in it, also across the four roots mod 2^j); the gate checks every
// value against Selberg's sum (tests/gate/hrr_gate.cpp).
#pragma once
#include "nt/word.hpp"
#include <cstdint>

namespace sbn4::nt {

inline constexpr unsigned hrr_max_parts = 15;   // distinct primes of a k < 2^64
inline constexpr uint64_t hrr_max_k = uint64_t(1) << 58;   // denominators 12 q stay below 2^62

// k's factorization: distinct primes ascending, their exponents (k = 1: count 0)
struct hrr_factors {
    unsigned count = 0;
    uint64_t p[hrr_max_parts];
    uint8_t e[hrr_max_parts];
};

// cos(pi num / den) with 0 < num / den < 1/2 and gcd(num, den) = 1 (so in (0, 1))
struct hrr_angle {
    uint64_t num, den;
};

// sqrt(3 / k) A_k(n) = sign 2^twos sqrt(3^r3 / 2^r2) prod_{i < count} cos(pi angle[i].num / angle[i].den)
struct hrr_value {
    int32_t sign = 0;    // -1, 1; 0: A_k(n) = 0 (count 0)
    uint32_t twos = 0;
    uint32_t r3 = 0, r2 = 0;
    uint32_t count = 0;
    hrr_angle angle[hrr_max_parts];
};

// sqrt(1 - 24 n) modulo the odd primes p <= pmax, one per prime (docs/design/partitions.md 4.6, docs/proofs/partitions.md
// 2): the rest's part q = p^l then has m_q = sqrt(1 - 24 n) (24 k / q)^-1 (mod q) whatever the 2- and 3-parts did to n,
// so a term takes the root from the table instead of sqrtmod. root[p / 2]: either root; hrr_root_none: not a square,
// hrr_root_div: p divides 1 - 24 n. Entries of composites and of 1, 3 are unused. pmax < 2^32.
inline constexpr uint32_t hrr_root_none = 0xFFFFFFFFu, hrr_root_div = 0xFFFFFFFEu;
struct hrr_roots {
    const uint32_t *root = nullptr;
    uint64_t pmax = 0;
};
// root[lo .. hi) (the odd numbers 2 i + 1 of the indices): their primes' roots for n; slices fill independently
void hrr_roots_fill(uint32_t *root, uint64_t lo, uint64_t hi, u128 n) noexcept;

// k in [1, hrr_max_k], f its factorization; R: the table where p <= R.pmax (the same value either way)
hrr_value hrr_eval(uint64_t k, const hrr_factors &f, u128 n, const hrr_roots &R = {}) noexcept;

// Square roots of v (an odd residue class) modulo prime powers: x^2 = v (mod 2^j) for v = 1 (mod 8), j >= 3; x^2 = v
// (mod p^l) from a root r modulo the odd prime p (p not dividing v), by Hensel's lifting. q = p^l < 2^62.
uint64_t hrr_sqrt_2exp(uint64_t v, unsigned j) noexcept;
uint64_t hrr_sqrt_lift(uint64_t r, uint64_t v, uint64_t p, unsigned l, uint64_t q) noexcept;

}  // namespace sbn4::nt
