// SPDX-License-Identifier: LGPL-3.0-or-later
// The binary-splitting library's exact engine (docs/design/bsplit.md sections 3.3-3.6): the values T, D, U of a node
// [a, b), every merge by the recipe's merge program (series/merge.hpp), leaves included (a leaf batch is the same
// merges with one-term right children), products by the product rule (plan::mul_by_rule on the exec's team) at product
// slots (plan/slot.hpp: a site's shape bound and its enveloped need, a product of a larger need run at the bound on its
// operands padded in their rooms), sums aligned by the exponents of two on the team.
// Storage: out's values point at caller rooms of at least series_exact_room limbs; temporaries from e.stack, at most
// series_exact_bytes (an account of the same takes at the bounds' sizes, products by their slots' needs).
#pragma once
#include "team/exec.hpp"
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

// The cut of a fork (bsplit.md 3.5): the terms, or the node's mass (the bounds of its parts' bits), in the ratio of the
// parts' team widths (libsbn v3's smooth cut). Measured 2026-11-02 (W8 pinned, Chudnovsky, e, zeta(3), log 2, 10^3 ..
// 10^6 terms): the mass cut was never faster, 2-20 % slower below 10^4 terms (its bisection of bounds) and about 5 %
// at 10^5 (Chudnovsky 6.84 against 6.46 ms, log 2 1.71 against 1.59 ms); the default cuts the terms.
enum class tree_split : uint8_t { midpoint = 0, mass = 1 };

// An exact tree's plan parameters (bsplit.md 3.5; defaults by measurement). The tree has two kinds of nodes:
//   - top nodes, each decided by itself (its own bounds, its products' slots): a fork runs its two children at once on
//     disjoint parts of the team (exec_fork), each part's frame its quote; a top node that does not fork is
//   - a serial subtree: halved at the term midpoint down to leaf batches, every level's nodes sharing one set of rooms
//     and product slots (libsbn v3's stage shape per depth: one bound computation per level instead of per node, which
//     took 30 % of a 10^4-term Chudnovsky node), its products on the whole of its part's team by the product rule.
// A node forks where the cost estimate (series_tree_ns: the tuning's measured product costs) of its parts at once is
// below the serial subtree's on the whole width.
struct series_tree {
    uint32_t leaf = 16;                           // leaf batch terms (>= 1)
    merge_route route = merge_route::automatic;
    tree_split split = tree_split::midpoint;      // the forks' cut
    uint8_t forks = 1;                            // 0: never fork (serial subtrees only); 1: auto (defers forks on
                                                  // huge top nodes D >= 16M limbs so top NTT48 saturates W without
                                                  // summing parallel subframes); 2: eager fork from root; 10..30:
                                                  // defer forks while node D >= 2^forks limbs (budget ladder / gates)
    uint8_t words = 2;                            // the leaf batches (bsplit.md 4.4): 2 exact_batch (the merge program on
                                                  // exact integers, any recipe; positive hyper on words), 3 the same
                                                  // with word groups for every recipe but binary (e 13 % slower than
                                                  // 2's, acot(5) -2.7 %: a switch), 1 on words where every leaf part
                                                  // is one, else merges; 0 merges
    uint8_t loaded = 1;                           // fork parts' products by the loaded rule (bsplit.md 3.10); 0: unloaded
    uint8_t gcd = 8;                              // common factors cancelled in the nodes of up to 2^gcd terms
                                                  // (series/cancel.hpp; the leaf chains and the merges there); 0: none
    uint8_t gcd_rule = 1;                         // 1: in the trees series/cancel.hpp's measured rule takes (D of
                                                  // cancel_min_limbs); 0: in every tree that can (gates)
    uint8_t gcd_vectors = 4;                      // the cancellation's vectors at most (64 bytes each: 32 primes of
                                                  // uint16 or 64 of uint8; 1 .. cancel_max_vectors)
    uint8_t shared = 1;                           // a hyper merge's two products on D_R's spectrum stored once where
                                                  // the route runs both on one transform (PQ16 directly, NTT48 Flat)
    uint8_t diffs = 2;                            // exact_batch's leaf parts (bsplit.md 4.4): 2 by finite differences
                                                  // on eight lanes (AVX-512, a step eight terms), 1 by differences
                                                  // on one table, 0 each directly; in a serial subtree long enough
                                                  // for its tables (diff_min_terms), parts of at most 8 limbs and
                                                  // degree 32. Measured 2026-11-03 (bench/runs/2026-11-03_fd), 2
                                                  // over 0: 3e7 one rank zeta(3) 0.929, Catalan 0.961, pi 0.965,
                                                  // log 2 0.967; 1e9 W16 zeta(3) 0.974, Catalan 0.983, log 2 0.992
    uint8_t gcd_factored = 1;                     // upper-tree prime-factor cancellation (series/cancel/factored.hpp):
                                                  // 0: off; 1: automatic (uncancelled D >= fac_auto_min_limbs);
                                                  // 10..31: forced on nodes up to 2^k terms in serial_root (gates/bench);
                                                  // automatically disabled when effective gcd >= 13
    uint8_t ntt_lean = 0;                         // NTT48 Bailey prime group size (0: full 2*np planes; 4, 2, 1:
                                                  // np + g planes via ntt48_query_lean; budget ladder)
};

// A one-block series' run decisions (bsplit.md 9.2 D): the query's account records them, the run reads them instead of
// recomputing the bounds behind them (the chain's room and truncation, the cancellation rule, the root subtree's level
// rooms, batch integers and word flags). Only where the block's tree is one serial subtree (no fork) of at most
// series_small_levels levels with rooms below 2^32 limbs; on 0: none (the run recomputes everything).
inline constexpr unsigned series_small_levels = 16;
struct series_small {
    uint8_t on, levels, cancel, reserved;
    uint32_t words;                          // bit l: level l's batches on words
    uint64_t chain_room, chain_words;        // the chain's N and D rooms, the block's truncation of N
    uint64_t chain_words_d;                  // and of D (by D's own room: series_chain's words_d)
    uint32_t room[series_small_levels][3];   // levels_of's rooms
    uint32_t work[series_small_levels][3];   // and its exact batches' integers
};

// The limbs a value of part x of [a, b) can need (series_bits plus the alignment slack of a sum).
uint64_t series_exact_room(const series_facts &, part x, uint64_t a, uint64_t b) noexcept;
uint64_t series_exact_room(const series_facts &, part x, uint64_t a, uint64_t b, bounds_memo *) noexcept;
// The frame series_exact takes from e.stack at most (the parts in need of [a, b), products on up to `threads` ranks:
// the exec's team width at the run), and the stack every team worker needs (worker_stack, when given).
uint64_t series_exact_bytes(const series_facts &, uint64_t a, uint64_t b, unsigned need, const series_tree &,
                            unsigned threads, uint64_t *worker_stack = nullptr) noexcept;
// out.t / .d / .u (as need says; their p with rooms of series_exact_room, the rest untouched) = the node [a, b)
// (begin <= a < b); with series_tree::gcd its three values over a common factor G of the exact node's (the leaf chains'
// cancellation, series/cancel.hpp: every ratio of them the exact node's). G follows from the leaves and the merges of
// nodes of at most 2^(gcd + 1) terms: the same wherever those are the serial subtree's (forks cut at the term midpoint
// on teams of even width split as the serial subtree does, and with parts of more than 2^gcd terms they cut no such
// merge: the rule's trees, of cancel_min_limbs of D, have parts of thousands of terms on 16 ranks).
void series_exact(const series_facts &, uint64_t a, uint64_t b, unsigned need, const series_tree &, const exec &e,
                  node_value &out) noexcept;
// The predicted time of series_exact (ns, on `threads` ranks): the tuning's measured product costs (plan/tuning.hpp
// tuning::bcost, bcost_w: the route by the total at each width) over the tree's products, the sums' and leaves' passes
// at a fixed rate. For the plan's choices only (forks, blocks), never for a bound.
double series_tree_ns(const series_facts &, uint64_t a, uint64_t b, unsigned need, const series_tree &,
                      unsigned threads) noexcept;
// One merge of given children (L = [a, mid), R = [mid, b), out: rooms of series_exact_room) by a route: the routes'
// measurement (bench/runs/2026-11-02_plan) and the gates. Temporaries from e.stack, at most series_merge_bytes.
uint64_t series_merge_bytes(const series_facts &, uint64_t a, uint64_t mid, uint64_t b, unsigned need, merge_route,
                            unsigned threads) noexcept;
void series_merge(const series_facts &, const node_value &L, const node_value &R, uint64_t a, uint64_t mid, uint64_t b,
                  unsigned need, merge_route, const exec &e, node_value &out) noexcept;
// Whether every leaf part of the terms below b is one word (its powers of two folded in): the leaf batches of such a
// series run on words (series_tree::words) and take longer leaves (series/plan.hpp's automatic leaf).
bool series_words_fit(const series_facts &, uint64_t b) noexcept;
// The automatic leaf of a tree ending at b (series/plan.hpp; series_tree::leaf 0): a positive hyper series on words
// 64 (word_batch's combined terms); words 2 (exact_batch): clamp(2^floor(log2(64 / w)), 8, 32) with w the longest leaf
// part's limbs at b - 1 (2026-11-03, bench/runs/2026-11-03_leaf: the best of 8, 16, 32 at 3e7 digits were pi 16-32
// (3 limbs), log 2 32 (1), Catalan 16-32 (2), Zuniga's zeta(3) 8 (6)); words 1: on words 32, else 8.
// rule 1 (series_switches::leaf_rule, bsplit.md 9.2 E, 2026-11-04 bench/runs/2026-11-04_series_core): the batch's
// accumulators by the precision p (bits / 64 limbs): clamp(2^floor(log2(K / w)), 8, 128) with K 192 to 128 limbs of p,
// 128 to 1024, then 64 (small trees' merges are quadratic products, which batches beat); a positive hyper series on
// words 128. Pinned W1 leaf sweeps: pi best 64 (3 limbs) at 500-2000 digits (-12..-24 % against 16), 32 at
// 5000-30000, 16 from 1e5; e 128 everywhere (-3..-21 % against 64); zeta(3) 32 to 2000 digits (-9..-13 %), 16 to 3e4,
// 8 from 1e5; log 2 and Catalan 64 to 1e4 (-3..-13 %), 32 above.
uint32_t series_auto_leaf(const series_facts &, uint64_t b, uint8_t words, double bits = 0, uint8_t rule = 0) noexcept;
// A hyper series of positive terms (P and Q unsigned, a(k) a positive constant): its word batches combine consecutive
// terms into one pass over T and D (series/leaf/words.cpp word_batch) and take longer leaves (series/plan.hpp).
bool series_positive_hyper(const series_facts &) noexcept;
// A product's predicted time (ns) on up to `threads` ranks, the estimate's (for the chain's merges).
double series_product_ns(uint64_t an, uint64_t bn, unsigned threads) noexcept;
// The same with the leaf and route alone (no forks, no cancellation: the exact node; the step-2 interface the gates and
// probes use).
inline uint64_t series_exact_bytes(const series_facts &F, uint64_t a, uint64_t b, unsigned need, uint64_t leaf,
                                   unsigned width = 1, merge_route route = merge_route::automatic) noexcept {
    series_tree t;
    t.leaf = uint32_t(leaf), t.route = route, t.forks = 0, t.gcd = 0, t.gcd_factored = 0;
    return series_exact_bytes(F, a, b, need, t, width);
}
inline void series_exact(const series_facts &F, uint64_t a, uint64_t b, unsigned need, uint64_t leaf, const exec &e,
                         node_value &out, merge_route route = merge_route::automatic) noexcept {
    series_tree t;
    t.leaf = uint32_t(leaf), t.route = route, t.forks = 0, t.gcd = 0, t.gcd_factored = 0;
    series_exact(F, a, b, need, t, e, out);
}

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
// [cut[0], cut[m]). Temporaries from e.stack, at most series_limited_bytes (and *ns: the estimate of its trees and the
// chain's products, series_tree_ns's).
uint64_t series_limited_room(const series_facts &, const uint64_t *cut, unsigned m, double bits,
                             bounds_memo * = nullptr) noexcept;
// beyond (a query's): where a product of the account is past the L tier, its status (plan::mul_rule::beyond).
uint64_t series_limited_bytes(const series_facts &, const uint64_t *cut, unsigned m, double bits, const series_tree &,
                              unsigned threads, uint64_t *worker_stack = nullptr, double *ns = nullptr,
                              bounds_memo * = nullptr, series_small *record = nullptr,
                              status *beyond = nullptr) noexcept;
void series_limited(const series_facts &, const uint64_t *cut, unsigned m, double bits, const series_tree &,
                    const exec &e, node_value &out, const series_small *use = nullptr) noexcept;
inline uint64_t series_limited_bytes(const series_facts &F, const uint64_t *cut, unsigned m, double bits, uint64_t leaf,
                                     unsigned width = 1) noexcept {
    series_tree t;
    t.leaf = uint32_t(leaf), t.forks = 0, t.gcd = 0;
    return series_limited_bytes(F, cut, m, bits, t, width);
}
inline void series_limited(const series_facts &F, const uint64_t *cut, unsigned m, double bits, uint64_t leaf,
                           const exec &e, node_value &out) noexcept {
    series_tree t;
    t.leaf = uint32_t(leaf), t.forks = 0, t.gcd = 0;
    series_limited(F, cut, m, bits, t, e, out);
}

}  // namespace sbn4::series
