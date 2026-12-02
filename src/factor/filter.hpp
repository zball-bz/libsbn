// SPDX-License-Identifier: LGPL-3.0-or-later
// Unified index-calculus relation filter (shared by SIQS 0LP/1LP/2LP/3LP and GNFS 0LP..4LP).
// Zero heap allocation, zero TLS (contract 01).
// Pipeline:
//   1. Canonicalization & deduplication of relations by odd-parity ideal vector (parallelized via sbn4::team)
//   2. Pass-1 Large-Prime / ideal singleton elimination + compact column assignment (parallel radix-partitioned sort)
//   3. Full-graph iterative singleton peeling (O(nnz) via XOR-trick, zero CSC needed)
//   4. Excess clique pruning (drop heaviest non-singleton-creating relations when excess >> target)
//   5. Cavallar/Bouvier Markowitz k-way merge (k = 2 .. max_merge_deg) recording linear `merge_history` DAG
//      and carrying fixed dense rows (e.g. GNFS quadratic characters) via O(1) XOR
//   6. Matrix packing: fixed dense rows + top heaviest rows (total <= 64) bit-packed in dense_cols + sparse CSR & CSC
#pragma once
#include "common/frame.hpp"
#include "common/status.hpp"
#include "factor/gf2.hpp"
#include "factor/relations.hpp"
#include "team/exec.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::factor {

struct filter_params {
    uint32_t target_excess = 96;      // desired ncols - nrows (>= 64 so Block Lanczos finds rich nullspace)
    uint32_t min_excess = 1;          // skip Step 4/5/6 (purge-only fast exit) if excess < min_excess
    uint32_t max_merge_deg = 8;       // max k-way merge degree for sparse columns (k >= 2)
    uint32_t target_avg_weight = 56;  // stop merging once avg column weight exceeds this (SIQS ~56, GNFS ~96..120)
    uint32_t max_dense_rows = 64;     // <= 64 total rows packed into gf2_matrix::dense_cols
};

// One linear merge step: active slot `dst_slot` absorbed `src_slot` (row[dst] ^= row[src]).
// Replaying backwards expands 64 dependency bitvectors back to original relation parities in O(history_len).
struct merge_op {
    uint32_t dst_slot;
    uint32_t src_slot;
};

struct filter_result {
    bool enough_relations = false;    // true iff ncols > nrows after purge
    uint32_t unique_rels = 0;         // after dedup
    uint32_t purged_rels = 0;         // surviving relations after singleton + clique pruning (slots S)
    uint32_t purged_cols = 0;         // surviving columns after purge (incl. fixed dense rows)
    uint32_t merged_rows = 0;         // final matrix.nrows
    uint32_t merged_cols = 0;         // final matrix.ncols
    size_t merged_nnz = 0;            // total nonzeros (dense + sparse)

    gf2_matrix matrix;                // allocated in `persist`

    // Replay metadata (allocated in `persist`) to map matrix column dependencies back to original relation indices:
    uint32_t num_slots = 0;              // S = purged_rels
    uint32_t *slot_orig_rel = nullptr;   // [num_slots]: original relation index
    uint32_t *col_slot = nullptr;        // [matrix.ncols]: surviving slot ID for each matrix column
    merge_op *history = nullptr;         // [history_len]
    size_t history_len = 0;
};

// General canonical 64-bit ideal stream consumed by `filter_run_ideals` (GNFS: rational primes, algebraic ideals,
// projective ideals, sign bits, count-parity, bad-ideal cols, arbitrary LP count, plus optional fixed dense QC mask).
struct ideal_source_view {
    const uint64_t *col_ids = nullptr;     // flat sorted odd-parity 64-bit ideal IDs across all relations
    const uint64_t *rel_off = nullptr;     // [num_rels]: offset into col_ids for relation r
    const uint16_t *rel_len = nullptr;     // [num_rels]: count of ideal IDs for relation r
    const uint64_t *rel_dense = nullptr;   // optional [num_rels]: fixed dense rows (e.g. 40 GNFS quadratic chars)
    size_t num_rels = 0;
    size_t total_entries = 0;
    uint32_t num_fixed_dense = 0;          // low bits used in rel_dense[] (0..64)
};

// Fixed-size 32 B per-relation streaming metadata record for disk-spooled filtering (`filter_run_ideals_stream`).
struct ideal_stream_meta {
    uint64_t h0;      // 128-bit content hash low (over sorted ideal IDs + masked dense bits + col_cnt)
    uint64_t h1;      // 128-bit content hash high
    uint64_t dense;   // fixed dense row bitmask (low num_fixed_dense bits)
    uint16_t col_cnt; // count of odd-parity 64-bit ideal IDs in fd_cols for this relation
    uint16_t pad;
    uint32_t flags;
};

// Disk-spooled canonical 64-bit ideal stream descriptor (POSIX FDs, zero heap).
struct ideal_stream_source {
    int fd_meta = -1;             // packed `ideal_stream_meta[num_rels]` in exact relation order
    int fd_cols = -1;             // flat packed `uint64_t` ideal IDs in exact relation order
    size_t num_rels = 0;
    size_t total_entries = 0;
    uint32_t num_fixed_dense = 0; // low bits used in meta.dense (0..64)
};

// Conservative persistent & temporary byte quotes for SIQS `filter_run`.
void filter_bytes(size_t num_rels, uint32_t fb_size, size_t raw_entries, size_t &persist_bytes,
                  size_t &scratch_bytes) noexcept;

// Run full Purge + Merge + Matrix Packing from SIQS `relation_source_view`.
status filter_run(const relation_source_view &src, const filter_params &params, frame &persist, frame &scratch,
                  filter_result &out) noexcept;

// Parallel-capable overload for SIQS `relation_source_view` (uses `team` for hash/LP sorting when width > 1).
status filter_run_mt(const relation_source_view &src, const filter_params &params, const team_view &tv, frame &persist,
                     frame &scratch, filter_result &out) noexcept;

// Conservative persistent & temporary byte quotes for GNFS / canonical `filter_run_ideals`.
void filter_ideals_bytes(size_t num_rels, size_t total_entries, size_t est_surv_slots, size_t &persist_bytes,
                         size_t &scratch_bytes) noexcept;

// Run parallel Purge + Cavallar/Bouvier Markowitz Merge + Dense QC Matrix Packing on `ideal_source_view`.
status filter_run_ideals(const ideal_source_view &src, const filter_params &params, const team_view &tv, frame &persist,
                         frame &scratch, filter_result &out) noexcept;

// Conservative persistent & temporary byte quotes for disk-spooled `filter_run_ideals_stream`.
void filter_ideals_stream_bytes(size_t num_rels, size_t total_entries, size_t est_surv_slots, size_t &persist_bytes,
                                size_t &scratch_bytes) noexcept;

// Disk-spooled streaming Purge (128-bit hash dedup + fused multi-round 2-bit Bloom peel + exact hash compaction)
// + Cavallar/Bouvier Markowitz Merge + Dense QC Matrix Packing. Zero heap allocation, zero TLS.
status filter_run_ideals_stream(const ideal_stream_source &src, const filter_params &params, const team_view &tv,
                                frame &persist, frame &scratch, filter_result &out) noexcept;

// Expand up to 64 matrix-column dependency bitvectors `col_deps[0 .. filt.matrix.ncols)` back into
// `orig_rel_parity[0 .. num_orig_rels)` (bit d = 1 iff original relation r appears an odd number of times in dep d).
// Uses `filt.num_slots * sizeof(uint64_t)` bytes of scratch.
void filter_expand_deps(const filter_result &filt, const uint64_t *col_deps, size_t num_orig_rels,
                        uint64_t *orig_rel_parity, frame &scratch) noexcept;

}  // namespace sbn4::factor
