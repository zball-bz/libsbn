// SPDX-License-Identifier: LGPL-3.0-or-later
// The binary-splitting library's analysis (docs/design/bsplit.md section 3.2): pure facts of a term, at plan time.
//   - Normalization: equal factors and primes merged, factors and constant parts common to P, Q, R (common) or to
//     P, Q (binary) cancelled at definition (bsplit.md section 4.1; a hyper series has none to cancel).
//   - Capacity: an upper bound of the bit length of T, D, U of any node [a, b), from exact sums of the factors' bit
//     lengths (they step at powers of two; D and U from the interval log sums, the bit lengths where those fail): for
//     allocation.
//   - Contribution: a root-anchored lower bound of -log2 |U(begin, a) / D(begin, a)|, the weight of an error at a node
//     starting at a, and a lower bound of -log2 |sum_{k >= n} term_k|, from interval bounds of sum log2 (alpha k + beta)
//     (the log-Gamma difference with one Stirling correction, libsbn v3's LogProductEstimator): for the number of
//     terms, the words each node keeps and the tail. Lower bounds for certificates, upper bounds for capacity; never a
//     midpoint.
//   - Convergence from the structure alone: the terms must decay geometrically (deg R < deg Q, or equal degrees with
//     lim |R(k)/Q(k)| < 1; a binary series always does): otherwise the term is refused (libsbn v3's review found a
//     divergent series taken for convergent).
// Costs in nanoseconds belong to the plan (bsplit.md section 3.5): they need measured product costs, not a model.
#pragma once
#include "gen/entries.hpp"
#include "common/f64.hpp"
#include "common/status.hpp"
#include "series/term.hpp"
#include <cstdint>

namespace sbn4::series {

enum class part : uint32_t { t = 0, d = 1, u = 2 };

// status{unsupported, size_limit, value}: the term is outside these limits
enum : uint32_t {
    series_limit_shape = 301,       // a count, power, alpha, sign, degree or first leaf outside the representation;
                                  // binary with R != 1 or with a first leaf; a constant above 2^4096
    series_limit_positive = 302,    // a linear factor below 1 at the first factored index
    series_limit_prime = 303,       // a constant's p is not a prime
    series_limit_divergent = 304,   // the terms do not decay geometrically
    series_limit_terms = 305,     // (series_query) no number of terms below 2^62 carries the sum to 2^-bits, or bits
                                  // outside (0, 2^50]
};
static_assert(series_limit_shape == spec::limit_series_shape.id && series_limit_positive == spec::limit_series_positive.id &&
              series_limit_prime == spec::limit_series_prime.id && series_limit_divergent == spec::limit_series_divergent.id &&
              series_limit_terms == spec::limit_series_terms.id);

// The facts (a fixed-size value).
struct series_facts {
    series_term term;               // normalized
    recipe kind;
    uint32_t deg_p, deg_q, deg_r;   // polynomial degrees (sums of the powers; deg_p with a(k))
    uint64_t factored;              // the first factored index: begin + first.present
    uint32_t bits_cp, bits_cq, bits_cr;   // bit lengths of the constants
    uint32_t twos_cp, twos_cq, twos_cr;   // their exponents of 2
    f64 log2_cp, log2_cq, log2_cr;        // log2 of the constants (f64: a binary64 by its bits, common/f64.hpp)
    f64 log2_rho;                // log2 lim |R(k) / Q(k)|: < 0; -1e300 when deg R < deg Q (superexponential decay)
};

status series_analyze(const series_term &, series_facts &) noexcept;

// An upper bound of the bit length of part x of the node [a, b), begin <= a < b < 2^62 (exact integer arithmetic).
uint64_t series_bits(const series_facts &, part x, uint64_t a, uint64_t b) noexcept;

// The exponent of two of part x of the node [a, b): exact for D and U (sums of 2-adic valuations of their leaves:
// per linear factor a closed form over the residue classes mod 2^t); a lower bound (0) for T, whose sums can cancel
// any number of low bits. A value's mantissa then has at most series_bits - series_twos bits.
uint64_t series_twos(const series_facts &, part x, uint64_t a, uint64_t b) noexcept;
// A lower bound of series_twos(x, a, a + len) over every a at or past the first factored index (len factored terms):
// per linear factor at least floor(len / 2^t) of any len consecutive values are divisible by 2^t (one residue class of
// k), the constants' twos every term. For the rooms one bound serves for every node of a tree level (series/engine/serial.cpp).
uint64_t series_twos_min(const series_facts &, part x, uint64_t len) noexcept;

// A lower bound of -log2 |U(begin, a) / D(begin, a)| for a >= begin (common, hyper; 0 at begin): an error e at a node
// starting at a moves the sum by at most e 2^-attenuation(a) / D of the node. Binary: stride a - shift (its terms'
// scale from a on).
double series_attenuation(const series_facts &, uint64_t a) noexcept;

// A lower bound of -log2 |sum_{k >= n} term_k| for n >= the first factored index; -1e300 when n is too small for the
// geometric bound.
double series_tail_bits(const series_facts &, uint64_t n) noexcept;

// An upper bound of log2 sum_{k >= a} |term_k| for a >= begin (the first leaf's term included at begin; where the
// geometric bound starts later, the terms' own bounds up to there, past 4096 terms series_range_log2's; a finite
// sum: its range bound); 1e300 when no geometric bound is found below 2^62.
double series_abs_tail_log2(const series_facts &, uint64_t a) noexcept;

// An upper bound of log2 sum_{k in [a, b)} |term_k| for a >= the first factored index, with no geometric tail
// (growing terms, a finite sum): chunks of relative width 1/64, each bounded by its ends' factor values.
double series_range_log2(const series_facts &, uint64_t a, uint64_t b) noexcept;

// The precision rule (bsplit.md 3.4: the one place it is decided): a block-tail chain of `blocks` blocks keeps, at a
// block starting at a, this many words of N and D, so that the chain's N / D is within 2^-bits of the exact sum of its
// terms. A merge there truncates N and D to w words and its two products to a common window of w + 2 words below the
// larger one's top: each moves N / D by a relative 2^(-64 (w - 1)) at most of the quantity it truncates, every one of
// them at most the absolute tail from a over the weight at a (the block's terms and the tail's), so it weighs on the
// sum as at most tail(a) 2^(-64 (w - 1)) with tail(a) = sum_{k >= a} |term_k|. With
// w = ceil((bits + log2 tail(a) + log2(16 blocks)) / 64) + 1 the four truncations of each block contribute at most
// 2^-bits / (4 blocks), and the merges' (1 + delta) factors stay below 2 in all.
uint64_t series_kept_words(const series_facts &, double bits, uint64_t a, unsigned blocks) noexcept;

// The smallest n found with series_tail_bits(n) >= bits: the terms [begin, n) carry the sum to within 2^-bits; 0 when
// there is none below 2^62.
uint64_t series_terms(const series_facts &, double bits) noexcept;

// A memo of node bounds for one query or one run (bsplit.md 9.2 D): series_bits and series_twos of (part, a, b) and
// series_abs_tail_log2 of a and series_tail_bits of n, the same values the pure functions give, each computed once where a plan's rules ask for
// the same node again (the chain's rooms, the block rule, the cancellation rule, a level's rooms and batches, the
// merges' transform sizes). One per caller and thread (never shared: a fork part takes its own). nullptr: none.
struct bounds_memo {
    static constexpr unsigned size = 256;   // (a W16 tree's fork search asks for some 1000 ranges, half of them twice)
    struct entry {
        uint64_t a, b, bits, twos;
        uint32_t key;     // 0: empty; part + 1 (1 .. 3); 4: the absolute tail at a, 5: the tail bound at a (bits holds
                          // the double)
        uint32_t valid;   // bit 0: bits, bit 1: twos
    } e[size];
    bounds_memo() noexcept {
        for (entry &x : e) x.key = 0;
    }
};
uint64_t series_bits(const series_facts &, part x, uint64_t a, uint64_t b, bounds_memo *) noexcept;
uint64_t series_twos(const series_facts &, part x, uint64_t a, uint64_t b, bounds_memo *) noexcept;
double series_abs_tail_log2(const series_facts &, uint64_t a, bounds_memo *) noexcept;
double series_tail_bits(const series_facts &, uint64_t n, bounds_memo *) noexcept;
uint64_t series_terms(const series_facts &, double bits, bounds_memo *) noexcept;
uint64_t series_kept_words(const series_facts &, double bits, uint64_t a, unsigned blocks, bounds_memo *) noexcept;

// sum_{k in [a, b)} log2(alpha k + beta) within [lo, hi] (alpha >= 1, alpha a + beta >= 1, b < 2^62).
struct log_interval {
    double lo, hi;
};
log_interval log2_linear_sum(uint64_t alpha, int64_t beta, uint64_t a, uint64_t b) noexcept;

}  // namespace sbn4::series
