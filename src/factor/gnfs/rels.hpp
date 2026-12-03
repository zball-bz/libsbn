// SPDX-License-Identifier: LGPL-3.0-or-later
// Canonical zero-heap GNFS relation pool with lock-free multi-thread reservation,
// arbitrary large-prime count (0LP..4LP), free relations, quadratic character masks,
// and binary checkpoint save/load for resume & multi-machine special-q sharing.
// Zero heap allocation, zero TLS (contract 01).
#pragma once
#include "common/frame.hpp"
#include "common/status.hpp"
#include "factor/gnfs/fb.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace sbn4::factor::gnfs {

// One canonical GNFS relation (normal (a, b) with b > 0, OR free relation (p, 0)):
//   col_ids[col_offset .. col_offset + col_count) holds odd-parity canonical 64-bit ideal IDs
//   (rational primes, algebraic affine/projective ideals, sign bits, count-parity bit, bad-ideal cols).
//   qc_mask holds the kNumQC (= 40) quadratic character parity bits (packed directly into dense_cols!).
struct gnfs_rel_rec {
    int64_t a;            // normal: signed a (b > 0); free relation: prime p > 0
    uint64_t b;           // normal: b > 0; free relation: b == 0
    uint64_t qc_mask;     // low kNumQC bits = quadratic characters
    uint64_t col_offset;  // offset into pool.col_ids
    uint16_t col_count;   // number of odd-parity canonical 64-bit columns
    uint8_t nlp0;         // number of rational large primes > lim0 (telemetry)
    uint8_t nlp1;         // number of algebraic large primes > lim1 (telemetry)
    uint32_t flags;       // bit 0 = is_free_relation, bit 1 = rat_neg, bit 2 = alg_neg
};

inline constexpr uint32_t kRelFlagFree = 1u << 0;
inline constexpr uint32_t kRelFlagRatNeg = 1u << 1;
inline constexpr uint32_t kRelFlagAlgNeg = 1u << 2;

struct gnfs_rel_pool {
    gnfs_rel_rec *rels = nullptr;
    uint64_t *col_ids = nullptr;
    size_t rel_cap = 0;
    size_t col_cap = 0;
    std::atomic<size_t> rel_count{0};
    std::atomic<size_t> col_count{0};

    void init(frame &f, size_t max_rels, size_t max_cols) noexcept {
        rels = f.take<gnfs_rel_rec>(max_rels);
        col_ids = f.take<uint64_t>(max_cols);
        rel_cap = max_rels;
        col_cap = max_cols;
        rel_count.store(0, std::memory_order_relaxed);
        col_count.store(0, std::memory_order_relaxed);
    }

    // Lock-free batch reservation (reserves col_ids first so rel_count never exposes uninitialized slots).
    bool reserve(size_t n_rels, size_t n_cols, size_t &rel_base, size_t &col_base) noexcept {
        size_t c = col_count.load(std::memory_order_relaxed);
        for (;;) {
            if (c + n_cols > col_cap) return false;
            if (col_count.compare_exchange_weak(c, c + n_cols, std::memory_order_acq_rel, std::memory_order_relaxed))
                break;
        }
        size_t r = rel_count.load(std::memory_order_relaxed);
        for (;;) {
            if (r + n_rels > rel_cap) return false;
            if (rel_count.compare_exchange_weak(r, r + n_rels, std::memory_order_acq_rel, std::memory_order_relaxed))
                break;
        }
        rel_base = r;
        col_base = c;
        return true;
    }

    size_t size() const noexcept { return rel_count.load(std::memory_order_acquire); }
    size_t total_cols() const noexcept { return col_count.load(std::memory_order_acquire); }
};

// Emit all free relations from `fb` into `pool`. Returns number of free relations added.
size_t gnfs_emit_free_relations(const gnfs_fb &fb, uint32_t deg, gnfs_rel_pool &pool) noexcept;

// Deterministic 64-bit identity hashes for composite N and GNFS polynomial pair (f, g).
uint64_t gnfs_n_hash(const core::limb *N, size_t nm) noexcept;
uint64_t gnfs_poly_hash(const gnfs_poly &P) noexcept;

// Small zero-heap POSIX path helpers (keeps driver.cpp free of OS headers).
bool gnfs_workdir_join(char *out, size_t out_cap, const char *work_dir, const char *name) noexcept;
status gnfs_workdir_ensure(const char *work_dir) noexcept;
bool gnfs_file_exists(const char *path) noexcept;
void gnfs_unlink_file(const char *path) noexcept;

// Zero-heap atomic POSIX binary save/load of a selected GNFS polynomial pair (verifies N hash + checksum + gnfs_poly_verify).
status gnfs_poly_save(const char *path, const gnfs_poly &P, const core::limb *N, size_t nm) noexcept;
status gnfs_poly_load(const char *path, const core::limb *N, size_t nm, const exec &e, gnfs_poly &P_out) noexcept;

// Binary checkpoint save/load (POSIX/stdio, zero heap): allows resuming RSA-150 runs or merging
// special-q shards generated concurrently on RTX 4090 and Strix Halo.
status gnfs_rels_save_checkpoint(const char *path, const gnfs_rel_pool &pool, uint64_t q_done_max) noexcept;
status gnfs_rels_load_checkpoint(const char *path, gnfs_rel_pool &pool, uint64_t &q_done_max_out) noexcept;

// Fixed-size 32 B record stored in `<work_dir>/rels_ab.bin` (streamed once during Stage 5 sqrt).
struct gnfs_spool_ab {
    int64_t a;
    uint64_t b;
    uint64_t qc_mask;
    uint32_t flags;
    uint32_t pad;
};

// Zero-heap POSIX NVMe streaming relation spool backed by 3 binary files inside `work_dir`:
//   <work_dir>/rels_meta.bin   (32 B/rel: 128-bit content hash + qc_mask + col_cnt + flags)
//   <work_dir>/rels_cols.bin   (flat packed uint64_t ideal IDs in exact relation order 0..R-1)
//   <work_dir>/rels_ab.bin     (32 B/rel: (a, b, qc_mask, flags) read once during Stage 5 sqrt)
//   <work_dir>/spool_state.bin (atomic crash-safe commit header: n_hash, poly_hash, q_cur, exact byte offsets)
struct gnfs_rel_spool {
    int fd_meta = -1;
    int fd_cols = -1;
    int fd_ab = -1;
    size_t total_rels = 0;
    size_t total_cols = 0;
    uint64_t n_hash = 0;
    uint64_t poly_hash = 0;
    uint64_t committed_q = 0;
    bool auto_cleanup = true;
    char dir_path[512]{};

    gnfs_rel_spool() = default;
    gnfs_rel_spool(const gnfs_rel_spool &) = delete;
    gnfs_rel_spool &operator=(const gnfs_rel_spool &) = delete;
    ~gnfs_rel_spool() { close_and_cleanup(auto_cleanup); }

    status open_fresh(const char *work_dir, uint64_t n_h = 0, uint64_t poly_h = 0) noexcept;
    // Open an existing committed spool in `work_dir` (truncating any uncommitted crash tail to exact committed bytes),
    // or initialize a fresh spool if `spool_state.bin` does not exist yet.
    status open_or_resume(const char *work_dir, uint64_t expected_n_hash, uint64_t expected_poly_hash,
                          bool &resumed_out, uint64_t &q_cur_out) noexcept;
    // Append all relations currently in `pool` sequentially to disk, then reset `pool` counters to 0.
    status flush_pool(gnfs_rel_pool &pool, uint32_t qc_mask_bits, frame &scratch) noexcept;
    // Atomically commit current relation/column byte counts & `q_cur` to `<work_dir>/spool_state.bin`.
    status commit_state(uint64_t q_cur, bool sync_data = true) noexcept;
    // Stream and append all committed relations from another spool directory `src_dir` (e.g. a second machine's
    // disjoint special-q shard) after verifying identical `n_hash` and `poly_hash`.
    status append_from_dir(const char *src_dir, uint64_t expected_n_hash, uint64_t expected_poly_hash, frame &scratch,
                           size_t *rels_added_out = nullptr) noexcept;
    // Advise kernel to release page cache for spool files (e.g. before LA / VRAM allocation).
    void drop_page_cache() noexcept;
    // Stream `rels_ab.bin` once, compacting only relations with `rel_parity[r] != 0` into `rels_out/parity_out`.
    status load_parity_rels(const uint64_t *rel_parity, size_t num_rels, gnfs_rel_rec *rels_out,
                            uint64_t *parity_out, size_t max_out, size_t &n_out, frame &scratch) const noexcept;
    void close_and_cleanup(bool remove_files = true) noexcept;
};

// Standalone helper to merge committed spool `src_work_dir` into `dst_work_dir` (resuming/creating `dst_work_dir`).
status gnfs_spool_merge_dirs(const char *dst_work_dir, const char *src_work_dir, const core::limb *N, size_t nm,
                             const gnfs_poly &P, frame &scratch, size_t *rels_added_out = nullptr) noexcept;

}  // namespace sbn4::factor::gnfs
