// SPDX-License-Identifier: LGPL-3.0-or-later
// Canonical index-calculus relation pool (zero heap allocation, zero TLS; contract 01).
// Shared by SIQS (0LP / 1LP / 2LP / 3LP) and designed so future GNFS frontends plug straight into
// src/factor/filter.* and src/factor/gf2.* via the same canonical ideal representation.
#pragma once
#include "common/frame.hpp"
#include "core/word.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace sbn4::factor {

// Maximum number of large primes per relation (supports Full, 1LP, 2LP/DLP, 3LP/TLP).
inline constexpr unsigned max_relation_lps = 3;

// One raw relation stored in a flat zero-heap arena.
// `fb_offset .. fb_offset + fb_count` indexes `relation_pool::fb_ids`, storing FB prime indices
// (0-based into the factor base) WITH multiplicity.
// Sign (-1) is stored in `neg`; `a_poly_id` / `b_idx` / `x` let SIQS reconstruct (a*x + b) or (2*a*x + b)
// during square root extraction without storing a multi-limb `u` per relation.
struct relation_rec {
    uint64_t lp[max_relation_lps];   // sorted ascending large primes (> FB max), unused entries = 0
    uint32_t fb_offset;              // offset into pool.fb_ids
    uint32_t a_poly_id;              // index into SIQS A-polynomial table (0 for non-SIQS)
    int32_t x;                       // signed sieve coordinate x in [-M, M)
    uint16_t b_idx;                  // Gray-code B-polynomial index within A-polynomial
    uint16_t fb_count;               // number of FB prime entries (with multiplicity) in pool.fb_ids
    uint8_t num_lp;                  // 0 = full, 1 = 1LP, 2 = 2LP, 3 = 3LP
    uint8_t neg;                     // 1 if Q(x) < 0, else 0
    uint16_t flags;                  // bit 0: Q2(x) polynomial (factor of 4 in (2ax+b)^2 = 4a Q2(x))
};

// Pre-allocated flat arena holding raw relations & their FB prime factor lists.
// Multiple sbn4::team workers reserve batches via lock-free atomic bump pointers.
struct relation_pool {
    relation_rec *rels = nullptr;
    uint32_t *fb_ids = nullptr;
    size_t rel_cap = 0;
    size_t fb_id_cap = 0;
    std::atomic<size_t> rel_count{0};
    std::atomic<size_t> fb_id_count{0};

    void init(frame &f, size_t max_rels, size_t max_fb_ids) noexcept {
        rels = f.take<relation_rec>(max_rels);
        fb_ids = f.take<uint32_t>(max_fb_ids);
        rel_cap = max_rels;
        fb_id_cap = max_fb_ids;
        rel_count.store(0, std::memory_order_relaxed);
        fb_id_count.store(0, std::memory_order_relaxed);
    }

    // Reserve `n_rels` relation slots and `n_fb` fb_id slots lock-free.
    // Reserve `fb_id_count` first so a full `rel_count` never exposes uninitialized `rels[]` slots.
    bool reserve(size_t n_rels, size_t n_fb, size_t &rel_base, size_t &fb_base) noexcept {
        size_t fi = fb_id_count.load(std::memory_order_relaxed);
        for (;;) {
            if (fi + n_fb > fb_id_cap) return false;
            if (fb_id_count.compare_exchange_weak(fi, fi + n_fb, std::memory_order_acq_rel, std::memory_order_relaxed))
                break;
        }
        size_t r = rel_count.load(std::memory_order_relaxed);
        for (;;) {
            if (r + n_rels > rel_cap) return false;
            if (rel_count.compare_exchange_weak(r, r + n_rels, std::memory_order_acq_rel, std::memory_order_relaxed))
                break;
        }
        rel_base = r;
        fb_base = fi;
        return true;
    }

    size_t size() const noexcept { return rel_count.load(std::memory_order_acquire); }
};

// Lightweight canonical view over any relation source (SIQS or future GNFS) consumed by filter::filter_run.
// Column ID convention in `filter`:
//   col 0              = sign (-1)
//   col 1 .. fb_size   = FB prime index (1 + fb_idx)
//   col > fb_size      = compacted Large Prime columns (assigned inside filter_run)
// Optional `extra_cols_cb` appends algorithm-specific odd-parity columns (for SIQS: the `s` prime factors of A).
struct relation_source_view {
    const relation_rec *rels = nullptr;
    const uint32_t *fb_ids = nullptr;
    size_t num_rels = 0;
    uint32_t fb_size = 0;

    // Optional callback appending the extra FB indices of relation `rel_idx` (e.g. A's factors q_0..q_{s-1})
    // into `out[0..cap)`. Returns number of indices appended.
    size_t (*extra_fb_cb)(void *ctx, size_t rel_idx, uint32_t *out, size_t cap) noexcept = nullptr;
    void *extra_fb_ctx = nullptr;
};

}  // namespace sbn4::factor
