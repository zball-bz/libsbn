// SPDX-License-Identifier: LGPL-3.0-or-later
// The binary-splitting library's plan (docs/design/bsplit.md 3.5): a series to `bits` bits as one value of the
// decisions' inputs, its quote exact (the account of the same takes) and its execution recomputing every decision by
// the same pure rules (as v4's other plans: radix, division). The decisions:
//   - the terms [begin, end): the tail below 2^-(bits + 1) (series_terms);
//   - the blocks (libsbn v3's PSR): from begin, a block ends once its exact values reach `block_fraction` of the words
//     the chain keeps at its end and at least `block_min_limbs` per rank of the team; where the exact values of the
//     whole rest fit the words kept at its start, the rest is one exact block (the exact suffix: no truncation could
//     save anything there). A hyper series stopped by its tail is then one exact tree;
//   - each block an exact tree (series/engine.hpp: forks onto parts of the team, serial subtrees with one bound per
//     level), merged from the tail with N and D truncated to series_kept_words (the chain: 2^-(bits + 1));
//   - residency: everything resident (bsplit.md 3.9; an out-of-core backend plans its staged nodes later).
// The quote covers the cut table, the chain and every block; a limit below it retries with half blocks, without forks,
// then both, then refuses.
#pragma once
#include "common/plan_shape.hpp"
#include "common/f64.hpp"
#include "common/status.hpp"
#include "series/engine.hpp"
#include <new>
#include <type_traits>

namespace sbn4::series {

// x as T{} gives it, in place: a plan's `p = T{}` builds the value-initialized temporary and then copies it over p
// (a constant_plan of 62 KB: a memset and a memmove, 93 % of a table query, bsplit.md 9.3)
template <class T> inline void reset_value(T &x) noexcept {
    static_assert(std::is_trivially_destructible_v<T>, "reset_value: a plan value");
    ::new (static_cast<void *>(&x)) T{};
}

struct series_limits {
    uint64_t memory_bytes = 0;   // value-stack bytes execution may take (0: no limit)
    unsigned threads = 1;        // the team width execution runs on (the products' and the forks' ranks)
};

// The plan's switches (bsplit.md 4.2; their defaults by measurement). 2026-11-02, pinned, 10^7 digits of Chudnovsky,
// acoth(26), zeta(3), e (bench/runs/2026-11-02_plan): on one rank every rule within 2 % (half blocks 16-33 % less
// memory); on 8 ranks the defaults fastest, a floor of 1024 limbs 1-2 % and half blocks 2-8 % slower (30-37 % less
// memory), the floor and the exact suffix off (blocks of the kept words alone) 3 % slower.
// The leaf (tree.leaf 0: automatic): 32 terms where the leaves are words (their batches on words), else 8 (2026-11-02,
// 10^6 and 10^7 digits, one rank: words e 32 -2 % against 16, log 2 -1.4 % (48 worse, 64 off words); else pi 8 -1.5 %,
// Catalan -4 % at 10^6, zeta(3) 4 and 8 within 1.2 %); 64 for a positive hyper series, whose batches combine terms
// (2026-11-03, e: 10^8 digits one rank -1.7 %, 10^9 on 16 ranks -1 % against 32; 128 no better). Since the exact leaf
// batches (series_tree::words 2, 2026-11-03, bench/runs/2026-11-03_leaf) series_auto_leaf: 32 / 16 / 8 by the longest
// leaf part's limbs (the batch's accumulators about 64 limbs).
struct series_switches {
    series_tree tree = {0};
    f64 block_fraction = 1.0;          // libsbn v3's candidates p and p / 2: 1 and 0.5
    uint64_t block_min_limbs = 16384;  // per rank (libsbn v3: 5B digits of pi 51 -> 27 blocks, 9-73 % faster)
    uint8_t exact_suffix = 1;
    uint8_t leaf_rule = 1;             // the automatic leaf (tree.leaf 0): 1 by the precision (bsplit.md 9.2 E), 0 the
                                       // 3e7-digit rule (series_auto_leaf)
    uint8_t tables = 1;                // the catalog's pi, e, log 2, zeta(3), Catalan, gamma from their tables to 8192
                                       // fraction bits (series/gen/constant_tables.hpp, bsplit.md 9.3); 0: the series
    uint8_t reserved[5] = {};
    uint64_t gamma_n = 0;              // Euler's constant: Brent-McMillan's n (0: by the cost model, gamma.md 8; else
                                       // at least the error bound's, odd part below 2^16)
    uint8_t harmonic_balance = 0;      // its harmonic sums on a team: the forks cut by the ranks' measured speeds
                                       // (gamma.md 13.5: no gain where the speeds differ by a power cap; 0: by the
                                       // cost bounds at equal speeds)
    uint8_t reserved2[3] = {};
    uint32_t harmonic_lcm = 0;         // its C and E normalized by M: D with the odd primes up to this at their lcm
                                       // exponents (gamma.md 13.4 item 5; 0: by D; at most 65535)
    uint8_t harmonic_shared = 0;       // its merges' pairs of products on one operand's spectrum (13.4 item 4)
    uint8_t harmonic_tree = 2;         // its blocks merged by a tree over the team (gamma.md 14): 0 a chain from the tail,
                                       // 1 the tree, 2 the tree from 8 ranks for 6000 .. 32768 limbs (measured)
    uint8_t reserved3[6] = {};
};

// The largest chain the plan cuts: past it the rule's floor doubles until the chain fits (the cut table is a bounded
// part of the query's machine stack; libsbn v3's largest, 5B digits of log 2, had 279 blocks).
inline constexpr uint32_t series_max_blocks = 2048;

struct series_plan {
    series_facts F;
    series_switches sw;
    f64 bits;                     // N / D within 2^-bits of the series' sum (series_execute)
    uint64_t end;                 // the terms [F.term.begin, end)
    uint64_t block_floor;         // the rule's floor (limbs): block_min_limbs * threads, doubled past series_max_blocks
    uint32_t blocks;              // the chain's
    uint32_t threads;
    uint64_t n_room, d_room;      // N's and D's rooms (limbs)
    uint64_t frame_bytes;         // value-stack bytes execution takes at most, alignment included
    uint64_t worker_stack_bytes;  // the stack every team worker needs (fork parts' leaders, team products)
    f64 ns;                       // the predicted time (the tuning's measured product costs; choices only)
    series_small small;           // one block's run decisions, where they fit (series/engine.hpp; bsplit.md 9.2 D)
};
SBN4_JOB_PLAN_SHAPE(series_plan, 2992);   // a job plan (contract 05, 07)

// The query (contracts 02, 05): pure, no allocation. ok; insufficient (subject::memory_bytes, needed = the least quote
// of the ladder) when limits.memory_bytes is below every quote; unsupported (subject::size_limit, series_limit_terms)
// when no number of terms below 2^62 carries the sum to 2^-bits.
status series_query(const series_facts &, double bits, const series_limits &, const series_switches &,
                    series_plan &) noexcept;
// The blocks: cut[0 .. plan.blocks] (cut[0] = begin, cut[blocks] = end), the query's rule.
void series_blocks(const series_plan &, uint64_t *cut) noexcept;
// n, d (rooms of plan.n_room and plan.d_room limbs) = N, D with |N / D - S| <= 2^-bits for the sum S of the series
// (binary: of S 2^(stride (end - 1) - shift), the recipe's scale); e.stack has plan.frame_bytes of room (rewound),
// e.team plan.threads ranks (or none for 1), their stacks plan.worker_stack_bytes. Never fails.
void series_execute(const series_plan &, const exec &e, value &n, value &d) noexcept;

}  // namespace sbn4::series
