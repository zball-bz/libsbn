// SPDX-License-Identifier: LGPL-3.0-or-later
// Brent-McMillan's A and B by the harmonic binary splitting (docs/design/gamma.md 2-4): for t_k = (n^k / k!)^2 and
// H_k = sum_{j <= k} 1 / j, the node [a, b) holds
//     U = n^(2 (b - a))   D = prod j   T = sum_k [prod_{a..k} n^2] [prod_{k+1..b-1} j^2]   C = D sum_j 1 / j
//     E = D sum_k [prod_{a..k} n^2] [prod_{k+1..b-1} j^2] H(a, k)
// (Q = D^2 not kept; U an exponent and the powers of n's odd part), the leaf (n^2, k, n^2, 1, n^2) and the merge
//     D = D_L D_R   T = T_L D_R^2 + U_L T_R   C = C_L D_R + D_L C_R   E = E_L D_R^3 + U_L (C_L D_R T_R + D_L E_R);
// for [1, N): B = 1 + T / D^2 and A = E / D^3 (k = 0: t_0 = 1, H_0 = 0). The terms [1, N) run as a chain of exact
// blocks from the tail (gamma.md 3.4, 4.3): a block's tail is the right operand, so the tail keeps D, T and E only,
// each truncated to the limbs its share of B needs (all terms positive: an error relative to the share).
#pragma once
#include "common/plan_shape.hpp"
#include "gen/entries.hpp"
#include "series/merge.hpp"
#include "series/plan.hpp"

namespace sbn4::series {

inline constexpr unsigned harmonic_max_blocks = 512;
inline constexpr unsigned harmonic_max_groups = 128;

// A node of the blocks' tree over the team (gamma.md 14): the blocks [i, j) on `width` ranks; a leaf runs them as a chain
// from j - 1 (a single block on more ranks: its exact tree forked there); a fork runs [i, k) and [k, j) at once on its
// first child's width and the rest, then merges them truncated to keep[i]. need_c: its output carries C (a left
// operand, or a right one of a parent that needs it). bytes: the frame it takes beyond its output's rooms; part: a
// fork's children's (exec_fork).
struct harmonic_group {
    uint32_t i, j, k;
    uint16_t width;
    uint8_t leaf, need_c;
    int16_t child[2];
    uint32_t depth;
    uint64_t bytes, part[2];
};

struct harmonic_plan {
    uint64_t n, odd;               // Brent-McMillan's n = odd 2^m
    uint32_t m, threads;
    uint64_t terms;                // N: the terms [0, N) (Brent-Johansson's condition)
    f64 bits;                      // the root's relative precision
    uint32_t blocks, leaf;         // the chain's blocks, a leaf batch's terms
    uint32_t balance, lcm;         // series_switches::harmonic_balance: forks cut by the ranks' measured speeds;
                                   // harmonic_lcm: P0 (0: C, E normalized by D)
    uint32_t shared, tree;         // harmonic_shared: pairs of products on one operand's spectrum; harmonic_tree:
                                   // the blocks merged by a tree over the team (gamma.md 14)
    uint32_t groups, reserved;     // the tree's nodes (group[0] the root)
    harmonic_group group[harmonic_max_groups];
    uint64_t cut[harmonic_max_blocks + 1];   // 1 = cut[0] < ... < cut[blocks] = N
    uint64_t keep[harmonic_max_blocks];      // limbs each of D, T, E of the suffix [cut[i], N) keeps
    uint64_t room[4];                        // the root's D, T, E, M (limbs; M with the lcm)
    uint64_t frame_bytes, worker_stack_bytes;
};
SBN4_JOB_PLAN_SHAPE(harmonic_plan, 14464);   // a job plan (contract 05, 07)
// the root's values: B = 1 + T / D^2, A = E / D^3 (with the lcm A = E / (M D^2)), each within a relative 2^-bits
struct harmonic_value {
    value d, t, e, m;
};

// The least N >= 4n with 2 n^(2N) H_N / (N!)^2 < e^-6n / (sqrt(4 pi n) (1 + H_N)) (Brent and Johansson, 2015,
// Theorem 1: then |A / B - C / B^2 - ln n - gamma| < 24 e^-8n with C to 2n - 1), by bounds rounded the safe way.
uint64_t harmonic_terms(uint64_t n) noexcept;
// The least M <= harmonic_terms(n) with |A_N / B_N - A_M / B_M| < 2^-bits for N = harmonic_terms(n): n rounded up (to a
// power of two) leaves Brent-McMillan's bound below the precision, and the terms past the precision's need are dropped.
uint64_t harmonic_terms(uint64_t n, double bits) noexcept;

// Limit ids reported with subject::size_limit (spec/entries.json "limits").
enum : uint32_t {
    harmonic_limit_n = 321,       // n outside [1, 2^31)
    harmonic_limit_odd = 322,     // n's odd part at or above 2^16
    harmonic_limit_terms = 323,   // terms outside [2, 2^32)
    harmonic_limit_bits = 324,    // bits below 64
};
static_assert(harmonic_limit_n == spec::limit_harmonic_n.id && harmonic_limit_odd == spec::limit_harmonic_odd.id &&
              harmonic_limit_terms == spec::limit_harmonic_terms.id && harmonic_limit_bits == spec::limit_harmonic_bits.id &&
              spec::limit_harmonic_n.bound == uint64_t(1) << 31 && spec::limit_harmonic_odd.bound == 1u << 16 &&
              spec::limit_harmonic_terms.bound == uint64_t(1) << 32 && spec::limit_harmonic_bits.bound == 64);

// The plan (pure, no allocation): n >= 1, N > 1, bits >= 64; limits.threads the team's width the products take.
// insufficient (memory_bytes) when the quote exceeds limits.memory_bytes; unsupported: the limits above, or a product
// past the L tier (101).
status harmonic_query(uint64_t n, uint64_t terms, double bits, const series_limits &, const series_switches &,
                      harmonic_plan &) noexcept;

// The root's D, T, E into out (rooms plan.room); e.stack plan.frame_bytes (rewound), e.team plan.threads ranks.
void harmonic_execute(const harmonic_plan &, const exec &e, harmonic_value &out) noexcept;

}  // namespace sbn4::series
