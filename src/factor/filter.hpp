// SPDX-License-Identifier: LGPL-3.0-or-later
// Unified index-calculus relation filter (shared by SIQS 0LP/1LP/2LP/3LP and future GNFS).
// Zero heap allocation, zero TLS (contract 01).
// Pipeline:
//   1. Canonicalization & deduplication of relations by odd-parity ideal vector
//   2. Pass-1 Large-Prime singleton elimination + compact LP column assignment
//   3. Full-graph iterative singleton peeling (O(nnz) via XOR-trick, zero CSC needed)
//   4. Excess clique pruning (drop heaviest non-singleton-creating relations when excess >> target)
//   5. Cavallar Markowitz k-way merge (k = 2 .. max_merge_deg) recording linear `merge_history` DAG
//   6. Matrix packing: top <= 64 heaviest rows bit-packed in dense_cols + sparse CSR & CSC
#pragma once
#include "common/frame.hpp"
#include "common/status.hpp"
#include "factor/gf2.hpp"
#include "factor/relations.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::factor {

struct filter_params {
    uint32_t target_excess = 96;      // desired ncols - nrows (>= 64 so Block Lanczos finds rich nullspace)
    uint32_t max_merge_deg = 8;       // max k-way merge degree for FB/LP columns (k >= 2)
    uint32_t target_avg_weight = 56;  // stop merging non-LP columns once avg column weight exceeds this
    uint32_t max_dense_rows = 64;     // <= 64 heaviest rows packed into gf2_matrix::dense_cols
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
    uint32_t purged_cols = 0;         // surviving columns after purge
    uint32_t merged_rows = 0;         // final matrix.nrows
    uint32_t merged_cols = 0;         // final matrix.ncols
    size_t merged_nnz = 0;            // total nonzeros (dense + sparse)

    gf2_matrix matrix;                // allocated in `persist`

    // Replay metadata (allocated in `persist`) to map matrix column dependencies back to original relation indices:
    uint32_t num_slots = 0;           // S = purged_rels
    uint32_t *slot_orig_rel = nullptr;  // [num_slots]: original relation index in relation_source_view
    uint32_t *col_slot = nullptr;       // [matrix.ncols]: surviving slot ID for each matrix column
    merge_op *history = nullptr;        // [history_len]
    size_t history_len = 0;
};

// Conservative persistent & temporary byte quotes for filtering `num_rels` relations with `fb_size` FB primes
// and approximate total raw ideal entries `raw_entries`.
void filter_bytes(size_t num_rels, uint32_t fb_size, size_t raw_entries, size_t &persist_bytes,
                  size_t &scratch_bytes) noexcept;

// Run full Purge + Merge + Matrix Packing from `src`, allocating outputs into `persist` and temporaries in `scratch`.
// If surviving relations <= surviving columns, sets `out.enough_relations = false` and returns status::ok().
status filter_run(const relation_source_view &src, const filter_params &params, frame &persist, frame &scratch,
                  filter_result &out) noexcept;

// Expand up to 64 matrix-column dependency bitvectors `col_deps[0 .. filt.matrix.ncols)` back into
// `orig_rel_parity[0 .. num_orig_rels)` (bit d = 1 iff original relation r appears an odd number of times in dep d).
// Uses `filt.num_slots * sizeof(uint64_t)` bytes of scratch.
void filter_expand_deps(const filter_result &filt, const uint64_t *col_deps, size_t num_orig_rels,
                        uint64_t *orig_rel_parity, frame &scratch) noexcept;

}  // namespace sbn4::factor
