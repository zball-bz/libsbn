// SPDX-License-Identifier: LGPL-3.0-or-later
// The binary-splitting library's exact engine (docs/design/bsplit.md sections 3.3, 3.4, 3.6; step 2): the values T, D,
// U of a node [a, b), every merge by the recipe's merge program (series/merge.hpp), leaves included (a leaf batch is
// the same merges with one-term right children), products by sbn4::mul on the exec (its team included), sums aligned
// by the exponents of two. The tree halves down to leaves of at most `leaf` terms; the plan (step 3) will choose
// splits, leaf batches, lifetimes, shared spectra and dot products on top of the same programs.
// Storage: out's values point at caller rooms of at least series_exact_room limbs; temporaries from e.stack, at most
// series_exact_bytes (an exact account of the same takes, products by their mul_query quotes).
#pragma once
#include "plan/exec.hpp"
#include "series/facts.hpp"
#include "series/merge.hpp"

namespace sbn4::series {

// How a merge runs its products (bsplit.md section 4.3):
//   products: each product by sbn4::mul (8 forwards and 4 inverses for common in transform terms);
//   pq16, ntt48: on one transform for the whole merge: every operand two of the needed products read stored once (the
//     shared spectra: common's D_R and U_L, hyper's D_R, binary's D_R and D_L), the other products' fresh sides
//     transformed in their applications, an output that sums two products (common's and binary's T) one two-term dot
//     with one inverse (6 forwards and 3 inverses for common). Opposite signs by the complement of one fresh side
//     (a' = B^m - 1 - a, then a linear correction), unequal exponents of two by shifting the higher product's fresh
//     side (the stored sides never change, so they stay shared). PQ16: spectrum_dot and spectrum_apply on one shape;
//     NTT48: one Flat two-term plan (ntt48_mac, ntt48_apply on its spectra). A merge the route cannot run (sizes outside
//     the transform's range, a zero operand) runs its products.
//   automatic: products. Measured 2026-11-02 (bench/runs/2026-11-02_series): on Chudnovsky's 10^5 and 3 10^5 terms the
//     fused merges ran slower than v4's tuned products, PQ16 by 3-6 %, NTT48 by 15-25 % (the merges they ran,
//     the top seven levels, 10-27 % slower), with or without the powers of two stripped: one shape for four products of
//     different sizes, PQ16's dot shape from the kernel's cost model instead of the measured routes, NTT48's two-term
//     CRT range and its tables per merge outweigh the one inverse a dot saves. A forced pq16 or ntt48 route runs the
//     transform it names for the merges from series_pq16_min (pq16: to series_pq16_max, the rings its dots are run to);
//     smaller merges run products. They stay as switches (the gates check them bit for bit) for a better pick.
enum class merge_route : uint8_t { automatic = 0, products = 1, pq16 = 2, ntt48 = 3 };
inline constexpr uint64_t series_pq16_min = 1536, series_pq16_max = 98304;

// The limbs a value of part x of [a, b) can need (series_bits plus the alignment slack of a sum).
uint64_t series_exact_room(const series_facts &, part x, uint64_t a, uint64_t b) noexcept;
// The frame series_exact takes from e.stack at most (the parts in need of [a, b), products on up to width ranks).
uint64_t series_exact_bytes(const series_facts &, uint64_t a, uint64_t b, unsigned need, uint64_t leaf,
                            unsigned width = 1, merge_route route = merge_route::automatic) noexcept;
// out.t / .d / .u (as need says; their p with room, the rest untouched) = the node [a, b) (begin <= a < b).
void series_exact(const series_facts &, uint64_t a, uint64_t b, unsigned need, uint64_t leaf, const exec &e,
                  node_value &out, merge_route route = merge_route::automatic) noexcept;

// v truncated to its top w limbs: the window and the exponent change, no data moves (bsplit.md 3.4).
void series_truncate(value &v, uint64_t w) noexcept;
// The resident engine's value operations, for other backends (series/ops.hpp): r = x y (r's room x.n + y.n, r apart,
// temporaries from e.stack), r = x + y aligned by the exponents (room: the larger operand shifted onto the other's
// exponent + 2), v without its limbs wholly below bit cut, the position past v's top bit (0 for zero).
void series_value_mul(const exec &e, value &r, const value &x, const value &y) noexcept;
void series_value_add(value &r, const value &x, const value &y) noexcept;
void series_window(value &v, int64_t cut) noexcept;
int64_t series_top(const value &v) noexcept;

// The precision-limited chain (bsplit.md 3.4, 3.5; libsbn v3's PSR) over the blocks [cut[i], cut[i + 1]), i < m
// (cut increasing): each block exact, merged from the tail with its recipe's program (common: N = T_b D_t + U_b N_t,
// D = D_b D_t), the two products cut to a common window and N and D truncated to series_kept_words(bits, cut[i], m)
// words. out.t, out.d (rooms of series_limited_room limbs each) = N, D with N / D within 2^-bits of the exact sum of
// [cut[0], cut[m]). Temporaries from e.stack, at most series_limited_bytes.
uint64_t series_limited_room(const series_facts &, const uint64_t *cut, unsigned m, double bits) noexcept;
uint64_t series_limited_bytes(const series_facts &, const uint64_t *cut, unsigned m, double bits, uint64_t leaf,
                              unsigned width = 1) noexcept;
void series_limited(const series_facts &, const uint64_t *cut, unsigned m, double bits, uint64_t leaf, const exec &e,
                    node_value &out) noexcept;

}  // namespace sbn4::series
