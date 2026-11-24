// SPDX-License-Identifier: LGPL-3.0-or-later
// Upper-tree prime-factor cancellation (SieveDivExact):
// tracks odd prime-power exponents up to a dynamically scaled cap (<= fac_prog_pmax) via a cofactor-free arithmetic
// progression table shared read-only across workers, extracts common factors g = gcd(L.fu, R.fd) above cancel_plan's
// leaves, expands only g, and divides (L.u, R.d) by g via interleaved Hensel/IFMA (gn <= 32) or shared-inverse
// plan::divexact_pair_execute (gn > 32) while preserving merge_shared. Contract 01 (zero heap, no TLS) & Contract 05
// (exact pure frame accounting).
#pragma once
#include "common/frame.hpp"
#include "core/word.hpp"
#include "plan/mul.hpp"
#include "series/cancel/cancel.hpp"
#include "series/facts.hpp"
#include "series/merge.hpp"
#include <cstdint>

namespace sbn4::series {

struct fac_pe {
    uint32_t p;   // odd prime >= 3, strictly increasing in a list
    uint32_t e;   // exponent >= 1
};

struct fac_list {
    fac_pe *data;
    uint32_t n;
};

// Extracted primitive linear forms and constant primes for a common series.
struct fac_forms {
    static constexpr unsigned max_f = 2 * max_factors;
    uint32_t nforms;
    uint64_t alpha[max_f];
    int64_t beta[max_f];
    uint8_t pq[max_f];
    uint8_t pr[max_f];
    uint8_t q_idx[max_f];
    uint8_t r_idx[max_f];
    uint32_t nq, nr;
    // Factored odd constant primes (sorted by p)
    fac_pe qconst[max_constant_primes];
    fac_pe rconst[max_constant_primes];
    uint32_t nqc, nrc;
};

// Small-modulus progressions (m <= fac_small_prime_max) are counted in O(1) per leaf; medium-modulus progressions
// (m > fac_small_prime_max, p <= fac_prog_pmax) are scattered once per superblock into 512-term slots.
inline constexpr uint32_t fac_small_prime_max = 1500;       // covers all 224 cancel_plan primes (<= 1427)
inline constexpr uint32_t fac_prog_pmax = 262144;           // prime cap for SieveDivExact (scaled dynamically by block size)
inline constexpr uint64_t fac_auto_min_limbs = 22000000;    // automatic activation threshold (largest block's uncancelled D limbs)
inline constexpr uint64_t fac_auto_min_terms = 16384;       // minimum block length under automatic rule
inline constexpr uint64_t fac_forced_min_terms = 4096;      // minimum block length when explicitly forced

struct fac_med_hit {
    uint32_t p;
    uint16_t j;           // term offset within superblock [0, sb_len)
    uint8_t eq, er;
};

struct fac_prog_table {
    uint32_t p_lim;
    uint32_t nforms;
    uint32_t nprimes;
    uint32_t nsmall_primes;
    uint32_t nsmall_progs;
    uint32_t nmed_progs;
    uint32_t *small_prime;  // [nsmall_primes]
    uint16_t *sp_pidx;      // [nsmall_progs] -> index in [0, nsmall_primes)
    uint32_t *sp_m;         // [nsmall_progs] -> m = p^t <= fac_small_prime_max
    uint32_t *sp_recip;     // [nsmall_progs] -> ceil(2^32 / m) for exact division-free counting
    uint32_t *sp_roots;     // [nsmall_progs * nforms]
    uint32_t *med_p;        // [nmed_progs] (non-decreasing)
    uint32_t *med_m;        // [nmed_progs] -> m = p^t > fac_small_prime_max
    uint32_t *med_roots;    // [nmed_progs * nforms]
    uint16_t *p2small;      // [fac_small_prime_max / 2 + 1]
};

struct fac_prog_counts {
    uint32_t p_lim, nprimes, nsmall_primes, nsmall_progs, nmed_progs;
};

struct fac_prog_cursor {
    static constexpr uint32_t slot_shift = 9;              // 512 terms per slot
    static constexpr uint32_t max_slots = 32;              // up to 16384 terms per superblock
    uint32_t sb_cap;
    uint32_t nslots;
    uint64_t sb_a, sb_b;
    uint64_t small_pos, med_pos;
    uint32_t *small_next;                                  // [nsmall_progs * nforms]
    uint32_t *med_next;                                    // [nmed_progs * nforms]
    uint32_t slot_hit_cap;
    fac_med_hit *slot_hits;                                // [nslots * slot_hit_cap]
    uint32_t slot_count[max_slots];
};

// Plan & prepare helpers (pure query, exact frame accounting)
bool fac_forms_query(const series_facts &F, uint64_t k0, uint64_t k1, uint64_t &max_val,
                     uint64_t &max_cancel_p, fac_forms &ff) noexcept;
uint64_t fac_block_cancel_bound(const series_facts &F, const fac_forms &ff, uint64_t block_A, uint64_t block_B) noexcept;

uint64_t fac_prog_table_bytes(const fac_forms &ff, uint64_t max_val, uint64_t max_cancel_p, uint32_t p_cap,
                              fac_prog_counts &out) noexcept;
void fac_prog_table_build(const fac_forms &ff, uint64_t max_val, uint64_t max_cancel_p, uint32_t p_cap,
                          frame &fr, fac_prog_table &pt) noexcept;
uint32_t fac_prog_sb_cap(uint32_t nforms) noexcept;
uint64_t fac_prog_cursor_bytes(const fac_forms &ff, const fac_prog_counts &pc) noexcept;
void fac_prog_cursor_init(const fac_prog_table &pt, uint64_t from, frame &fr, fac_prog_cursor &cur) noexcept;

uint64_t fac_prog_leaf_scratch_bytes(const fac_forms &ff, uint32_t nsmall_primes, uint64_t leaf_len) noexcept;
void fac_sieve_leaf_prog(const series_facts &F, const fac_forms &ff, const fac_prog_table &pt, fac_prog_cursor &cur,
                         uint64_t block_B, uint64_t max_cancel_p,
                         uint64_t l0, uint64_t l1, bool want_u, bool want_d,
                         const cancel_plan *cp, const uint32_t *g_lane, const exec &e,
                         fac_pe *fu_buf, uint32_t fu_cap, fac_list &out_fu,
                         fac_pe *fd_buf, uint32_t fd_cap, fac_list &out_fd) noexcept;
uint32_t fac_prog_list_cap(const fac_forms &ff, uint32_t nprimes, uint64_t max_cancel_p, bool is_q) noexcept;

// Factor-list algebra
uint64_t fac_cancel_extract(const fac_list &u, const fac_list &d, fac_pe *g_out, uint32_t &ng_out) noexcept;
void fac_subtract(fac_list &a, const fac_list &g) noexcept;
fac_list fac_merge_add(fac_pe *dst, const fac_list &a, const fac_list &b) noexcept;

// Expansion & exact division pair (return 0 / false if e.stack lacks room, leaving operands untouched).
// fac_divexact_bytes samples representative g ratios rather than every (u, d, g) shape; if an extreme shape needs
// more scratch than the frame holds, fac_divexact_pair skips that optional cancellation cleanly (preserving T/D).
uint64_t fac_expand_scratch_bytes(uint32_t list_cap, uint64_t dst_room, const plan::mul_rule &rule) noexcept;
uint64_t fac_expand(const exec &e, core::limb *dst, uint64_t dst_room, const fac_list &fl,
                    const plan::mul_rule &rule) noexcept;
uint64_t fac_divexact_bytes(uint64_t max_n, uint64_t max_g, const plan::mul_rule &rule) noexcept;
bool fac_divexact_pair(const exec &e, value &u, value &d, const core::limb *g, uint64_t gn,
                       const plan::mul_rule &rule) noexcept;

}  // namespace sbn4::series
