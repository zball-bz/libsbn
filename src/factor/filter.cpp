// SPDX-License-Identifier: LGPL-3.0-or-later
// Unified index-calculus relation filter (SIQS + GNFS; Purge + Cavallar/Bouvier Markowitz Merge + Matrix Packing).
// Parallelized hash/ideal sorting via sbn4::team radix-partitioned buckets. Zero heap, zero TLS (contract 01).
#include "factor/filter.hpp"
#include "factor/filter_simd.hpp"
#include "common/algo.hpp"
#include "common/check.hpp"
#include "common/machine.hpp"
#include <atomic>
#include <cstring>
#include <unistd.h>

namespace sbn4::factor {

namespace {

inline constexpr uint32_t kNil = 0xffffffffu;

inline uint64_t hash_mix(uint64_t h, uint64_t x) noexcept {
    h ^= x + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}

struct hash_rel {
    uint64_t h;
    uint32_t rel;
    bool operator<(const hash_rel &o) const noexcept { return h < o.h || (h == o.h && rel < o.rel); }
};

struct hash128_rel {
    uint64_t h0;
    uint64_t h1;
    uint32_t rel;
    uint32_t pad;
    bool operator<(const hash128_rel &o) const noexcept {
        if (h0 != o.h0) return h0 < o.h0;
        if (h1 != o.h1) return h1 < o.h1;
        return rel < o.rel;
    }
};

inline bool fd_read_all(int fd, void *buf, size_t bytes) noexcept {
    uint8_t *p = static_cast<uint8_t *>(buf);
    while (bytes > 0u) {
        const ssize_t got = ::read(fd, p, bytes);
        if (got <= 0) return false;
        p += size_t(got);
        bytes -= size_t(got);
    }
    return true;
}

struct lp_entry {
    uint64_t lp;
    uint32_t rel;
    uint8_t slot;
    bool operator<(const lp_entry &o) const noexcept { return lp < o.lp || (lp == o.lp && rel < o.rel); }
};

struct ideal_pair {
    uint64_t id;
    uint32_t rel;
    bool operator<(const ideal_pair &o) const noexcept { return id < o.id || (id == o.id && rel < o.rel); }
};

struct ideal_ht_slot {
    uint64_t id;
    uint32_t cid;
    uint32_t deg;  // 0 == empty sentinel (valid for all 64-bit ideal IDs)
};

inline uint64_t bloom_h1(uint64_t x) noexcept {
    x ^= x >> 33u;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33u;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33u;
    return x;
}

// Cache-line-blocked interleaved 2-bit Counting Bloom filter (64 B = 256 2-bit counters).
// Both hash probes (b1 in [0..127], b2 in [128..255]) live in the SAME 64-byte cache line with a single hash!
struct alignas(64) bloom_block {
    uint64_t s1[4];
    uint64_t s2[4];
};
static_assert(sizeof(bloom_block) == 64);

inline void bloom_add_block_st(bloom_block &bl, uint64_t h) noexcept {
    const unsigned b1 = unsigned(h & 127u);
    const unsigned b2 = 128u | unsigned((h >> 7u) & 127u);
    const unsigned w1 = b1 >> 6u;
    const unsigned w2 = b2 >> 6u;
    const uint64_t m1 = 1ull << (b1 & 63u);
    const uint64_t m2 = 1ull << (b2 & 63u);
    if ((bl.s2[w1] & m1) == 0ull) {
        if ((bl.s1[w1] & m1) != 0ull)
            bl.s2[w1] |= m1;
        else
            bl.s1[w1] |= m1;
    }
    if ((bl.s2[w2] & m2) == 0ull) {
        if ((bl.s1[w2] & m2) != 0ull)
            bl.s2[w2] |= m2;
        else
            bl.s1[w2] |= m2;
    }
}

inline void bloom_add_block_mt(bloom_block &bl, uint64_t h) noexcept {
    const unsigned b1 = unsigned(h & 127u);
    const unsigned b2 = 128u | unsigned((h >> 7u) & 127u);
    const unsigned w1 = b1 >> 6u;
    const unsigned w2 = b2 >> 6u;
    const uint64_t m1 = 1ull << (b1 & 63u);
    const uint64_t m2 = 1ull << (b2 & 63u);
    const bool has1 = (__atomic_load_n(&bl.s2[w1], __ATOMIC_RELAXED) & m1) != 0ull;
    const bool has2 = (__atomic_load_n(&bl.s2[w2], __ATOMIC_RELAXED) & m2) != 0ull;
    if (has1 && has2) return;
    if (!has1) {
        const uint64_t prev = __atomic_fetch_or(&bl.s1[w1], m1, __ATOMIC_RELAXED);
        if ((prev & m1) != 0ull) __atomic_fetch_or(&bl.s2[w1], m1, __ATOMIC_RELAXED);
    }
    if (!has2) {
        const uint64_t prev = __atomic_fetch_or(&bl.s1[w2], m2, __ATOMIC_RELAXED);
        if ((prev & m2) != 0ull) __atomic_fetch_or(&bl.s2[w2], m2, __ATOMIC_RELAXED);
    }
}

inline bool bloom_has2_block(const bloom_block &bl, uint64_t h) noexcept {
    const unsigned b1 = unsigned(h & 127u);
    const unsigned b2 = 128u | unsigned((h >> 7u) & 127u);
    return ((bl.s2[b1 >> 6u] & (1ull << (b1 & 63u))) != 0ull) && ((bl.s2[b2 >> 6u] & (1ull << (b2 & 63u))) != 0ull);
}

inline void parallel_memset(void *ptr, int val, size_t bytes, const team_view &tv) noexcept {
    if (bytes == 0u) return;
    if (!tv.t || tv.width <= 1u || bytes < (1u << 20)) {
        std::memset(ptr, val, bytes);
        return;
    }
    struct zctx_t {
        uint8_t *p;
        size_t n;
        int v;
    } zctx{static_cast<uint8_t *>(ptr), bytes, val};
    team_run(
        tv,
        [](void *vp, unsigned rank, unsigned width) {
            auto *c = static_cast<zctx_t *>(vp);
            const size_t lo = (c->n * rank) / width;
            const size_t hi = (c->n * (rank + 1u)) / width;
            if (hi > lo) std::memset(c->p + lo, c->v, hi - lo);
        },
        &zctx);
}

struct col_deg_pair {
    uint32_t deg;
    uint32_t col;
    bool operator<(const col_deg_pair &o) const noexcept { return deg > o.deg || (deg == o.deg && col < o.col); }
};

struct edge_pair {
    uint32_t a;
    uint32_t b;
};

struct uf_node {
    uint32_t par;
    uint32_t w;
    uint32_t rep_r;
    uint32_t rep_len;
};

struct slot_span {
    uint32_t off;
    uint32_t len;
};

struct trk_col_meta {
    uint32_t deg;
    uint32_t pq_prev;
    uint32_t pq_next;
    uint16_t pq_bkt;
    uint8_t in_q12;
    uint8_t pad;
};

inline void vec_unlink_slot(uint32_t *v, uint32_t len, uint32_t slot) noexcept {
    for (uint32_t i = 0u; i < len; ++i) {
        if (v[i] == slot) {
            v[i] = v[len - 1u];
            return;
        }
    }
}

// Parallel 256-bucket hash-partitioned grouping sort for any 64-bit-keyed array `arr[0..n)`.
// All elements with identical `key_fn(x)` land in the same uniform bucket and are sorted by `operator<`
// within each bucket (so equal keys are always contiguous; avoids skew when top key bits are sparse/tagged,
// e.g. GNFS 64-bit ideal IDs whose top 2 bits encode side!).
// Falls back to serial `algo::sort` when n < 16384 or width <= 1 or scratch lacks room for tmp[n].
inline unsigned radix_hash_bucket(uint64_t k) noexcept {
    k ^= k >> 33u;
    k *= 0xff51afd7ed558ccdull;
    k ^= k >> 33u;
    return unsigned(k >> 56u);
}

template <class T, class KeyFn>
void parallel_radix_sort(T *arr, size_t n, KeyFn key_fn, const team_view &tv, frame &scratch) noexcept {
    if (n <= 1u) return;
    const unsigned nw = (tv.t != nullptr && tv.width > 1u) ? tv.width : 1u;
    if (nw <= 1u || n < 16384u || scratch.room() < n * sizeof(T) + nw * 256u * sizeof(size_t) + 8192u) {
        algo::sort(arr, arr + n);
        return;
    }

    frame_scope sc(scratch);
    T *tmp = scratch.take<T>(n);
    size_t *hist = scratch.take<size_t>(size_t(nw) * 256u);
    size_t bkt_off[257]{};

    struct ctx_t {
        T *arr;
        T *tmp;
        size_t n;
        size_t *hist;
        size_t *bkt_off;
        KeyFn key_fn;
    } ctx{arr, tmp, n, hist, bkt_off, key_fn};

    // Phase 1: parallel per-rank 256-bin histogram
    team_run(
        tv,
        [](void *vp, unsigned rank, unsigned width) {
            auto *c = static_cast<ctx_t *>(vp);
            const size_t beg = (c->n * rank) / width;
            const size_t end = (c->n * (rank + 1u)) / width;
            size_t *lh = c->hist + size_t(rank) * 256u;
            std::memset(lh, 0, 256u * sizeof(size_t));
            for (size_t i = beg; i < end; ++i) ++lh[radix_hash_bucket(c->key_fn(c->arr[i]))];
        },
        &ctx);

    // Prefix sum across buckets & ranks
    size_t sum = 0;
    for (unsigned b = 0; b < 256u; ++b) {
        bkt_off[b] = sum;
        for (unsigned r = 0; r < nw; ++r) {
            const size_t cnt = hist[size_t(r) * 256u + b];
            hist[size_t(r) * 256u + b] = sum;
            sum += cnt;
        }
    }
    bkt_off[256] = sum;

    // Phase 2: parallel scatter into `tmp`
    team_run(
        tv,
        [](void *vp, unsigned rank, unsigned width) {
            auto *c = static_cast<ctx_t *>(vp);
            const size_t beg = (c->n * rank) / width;
            const size_t end = (c->n * (rank + 1u)) / width;
            size_t *lh = c->hist + size_t(rank) * 256u;
            for (size_t i = beg; i < end; ++i) {
                const unsigned b = radix_hash_bucket(c->key_fn(c->arr[i]));
                c->tmp[lh[b]++] = c->arr[i];
            }
        },
        &ctx);

    // Phase 3: parallel per-bucket sort + copy back to `arr`
    team_run(
        tv,
        [](void *vp, unsigned rank, unsigned width) {
            auto *c = static_cast<ctx_t *>(vp);
            for (unsigned b = rank; b < 256u; b += width) {
                const size_t lo = c->bkt_off[b];
                const size_t hi = c->bkt_off[b + 1u];
                if (hi > lo + 1u) algo::sort(c->tmp + lo, c->tmp + hi);
                if (hi > lo) std::memcpy(c->arr + lo, c->tmp + lo, (hi - lo) * sizeof(T));
            }
        },
        &ctx);
}

// Parallel order-preserving MSB 256-bucket radix sort for ascending uint64_t keys (used by Step-5 arena compaction).
// Falls back cleanly to serial `algo::sort` if n < 32768, single-threaded, or `scratch` has insufficient room.
void parallel_msb_sort_u64(uint64_t *arr, size_t n, uint32_t max_hi32, const team_view &tv, frame &scratch) noexcept {
    if (n <= 1u) return;
    const unsigned nw = (tv.t != nullptr && tv.width > 1u) ? tv.width : 1u;
    if (nw <= 1u || n < 32768u || max_hi32 == 0u ||
        scratch.room() < n * sizeof(uint64_t) + size_t(nw) * 256u * sizeof(size_t) + 8192u) {
        algo::sort(arr, arr + n);
        return;
    }

    const unsigned msb = 31u - unsigned(__builtin_clz(max_hi32));
    const unsigned shift = 32u + ((msb >= 8u) ? (msb - 7u) : 0u);

    frame_scope sc(scratch);
    uint64_t *tmp = scratch.take<uint64_t>(n);
    size_t *hist = scratch.take<size_t>(size_t(nw) * 256u);
    size_t bkt_off[257]{};

    struct mctx_t {
        uint64_t *arr;
        uint64_t *tmp;
        size_t n;
        size_t *hist;
        size_t *bkt_off;
        unsigned shift;
    } ctx{arr, tmp, n, hist, bkt_off, shift};

    team_run(
        tv,
        [](void *vp, unsigned rank, unsigned width) {
            auto *c = static_cast<mctx_t *>(vp);
            const size_t beg = (c->n * rank) / width;
            const size_t end = (c->n * (rank + 1u)) / width;
            size_t *lh = c->hist + size_t(rank) * 256u;
            std::memset(lh, 0, 256u * sizeof(size_t));
            const unsigned sh = c->shift;
            for (size_t i = beg; i < end; ++i) ++lh[(c->arr[i] >> sh) & 255u];
        },
        &ctx);

    size_t sum = 0;
    for (unsigned b = 0; b < 256u; ++b) {
        bkt_off[b] = sum;
        for (unsigned r = 0; r < nw; ++r) {
            const size_t cnt = hist[size_t(r) * 256u + b];
            hist[size_t(r) * 256u + b] = sum;
            sum += cnt;
        }
    }
    bkt_off[256] = sum;

    team_run(
        tv,
        [](void *vp, unsigned rank, unsigned width) {
            auto *c = static_cast<mctx_t *>(vp);
            const size_t beg = (c->n * rank) / width;
            const size_t end = (c->n * (rank + 1u)) / width;
            size_t *lh = c->hist + size_t(rank) * 256u;
            const unsigned sh = c->shift;
            for (size_t i = beg; i < end; ++i) {
                const unsigned b = unsigned((c->arr[i] >> sh) & 255u);
                c->tmp[lh[b]++] = c->arr[i];
            }
        },
        &ctx);

    team_run(
        tv,
        [](void *vp, unsigned rank, unsigned width) {
            auto *c = static_cast<mctx_t *>(vp);
            for (unsigned b = rank; b < 256u; b += width) {
                const size_t lo = c->bkt_off[b];
                const size_t hi = c->bkt_off[b + 1u];
                if (hi > lo + 1u) algo::sort(c->tmp + lo, c->tmp + hi);
                if (hi > lo) std::memcpy(c->arr + lo, c->tmp + lo, (hi - lo) * sizeof(uint64_t));
            }
        },
        &ctx);
}

// Shared Step 4 + Step 5 + Step 6 core: Parallel 2-clique excess pruning -> Exact zero-tombstone
// Cavallar/Bouvier Markowitz k-way merge (AoS tracked metadata + O(1) hierarchical Bucket PQ + AVX-512 symdiff)
// -> Parallel CSC + 0-atomic exact-order CSR matrix packing into `persist`.
// Expects `alive[0..R)`, `rel_ptr[0..R]`, `rel_cols`, `col_deg[0..total_cols)`, and `col_xor[0..total_cols)`
// already peeled of singletons with `col_xor[c]` equal to the XOR of all alive relation IDs containing `c`.
status filter_prune_merge_pack(size_t R, uint32_t total_cols, uint32_t lp_col_start, uint32_t num_fixed_dense,
                               const uint64_t *rel_dense, uint8_t *alive, const uint32_t *rel_ptr,
                               const uint32_t *rel_cols, uint32_t *col_deg, uint32_t *col_xor, size_t alive_rels,
                               uint32_t alive_cols, const filter_params &params, const team_view &tv, frame &persist,
                               frame &scratch, filter_result &out) noexcept {
    out.purged_rels = uint32_t(alive_rels);
    out.purged_cols = alive_cols + num_fixed_dense;
    const uint32_t min_ex = params.min_excess > 0u ? params.min_excess : 1u;
    if (alive_rels < size_t(alive_cols) + size_t(num_fixed_dense) + size_t(min_ex)) {
        out.enough_relations = false;
        return ok_status();
    }

    const unsigned nw_team = (tv.t != nullptr && tv.width > 1u) ? tv.width : 1u;

    // Step 4: Cavallar / CADO-NFS 2-Clique Excess Removal (purge.keep = target_excess + 64, e.g. 160).
    // Reuses exact Step-3 `col_xor`, packed 16B AoS Union-Find nodes, and parallel 2-phase wave-synchronous BFS peeling.
    size_t excess = alive_rels - (size_t(alive_cols) + size_t(num_fixed_dense));
    const size_t keep = size_t(params.target_excess) + 64u;
    if (excess > keep) {
        frame_scope clq_sc(scratch);
        const size_t need_clq = size_t(total_cols) * (2u * sizeof(uint32_t) + sizeof(edge_pair)) +
                                alive_rels * (sizeof(uint32_t) + sizeof(uf_node)) + 8192u;
        if (scratch.room() >= need_clq) {
            uint32_t *col_first = scratch.take<uint32_t>(total_cols);
            uint32_t *queue = scratch.take<uint32_t>(total_cols);
            edge_pair *edges = scratch.take<edge_pair>(total_cols);
            uint32_t *live_r = scratch.take<uint32_t>(alive_rels);
            uf_node *uf = scratch.take<uf_node>(alive_rels);

            size_t n_live = 0;
            for (size_t r = 0; r < R; ++r) {
                if (alive[r]) live_r[n_live++] = uint32_t(r);
            }

            auto uf_find = [&](uint32_t x) noexcept -> uint32_t {
                while (uf[x].par != x) {
                    uf[x].par = uf[uf[x].par].par;
                    x = uf[x].par;
                }
                return x;
            };

            auto apply_del_batch = [&](const uint32_t *rels, size_t n_rels, uint32_t *q_out, size_t &q_out_n) noexcept {
                if (n_rels == 0u) return;
                if (nw_team > 1u && n_rels >= 1024u) {
                    std::atomic<size_t> qcnt{q_out_n};
                    struct dctx_t {
                        const uint32_t *rels, *rel_ptr, *rel_cols;
                        uint32_t *col_xor, *col_deg, *q_out;
                        std::atomic<size_t> *qcnt;
                        size_t n_rels;
                    } dctx{rels, rel_ptr, rel_cols, col_xor, col_deg, q_out, &qcnt, n_rels};
                    team_run(
                        tv,
                        [](void *vp, unsigned rank, unsigned width) {
                            auto *c = static_cast<dctx_t *>(vp);
                            const size_t beg = (c->n_rels * rank) / width;
                            const size_t end = (c->n_rels * (rank + 1u)) / width;
                            // 12 KiB L1-resident hot-column combiner: eliminates 16-core cache-line bouncing on
                            // small primes (`col_deg > 16384u`, flushed at 128 -> max 64*128=8192 deferred, cannot hit 1!).
                            struct wc_t {
                                uint32_t col, deg, x;
                            };
                            wc_t wc[1024];
                            for (unsigned j = 0u; j < 1024u; ++j) wc[j].col = kNil;
                            uint32_t lbuf[256];
                            size_t ln = 0;
                            auto flush_wc = [&](wc_t &e) noexcept {
                                if (e.col == kNil) return;
                                __atomic_fetch_xor(&c->col_xor[e.col], e.x, __ATOMIC_RELAXED);
                                const uint32_t prev = __atomic_fetch_sub(&c->col_deg[e.col], e.deg, __ATOMIC_RELAXED);
                                if (prev > 1u && prev - e.deg == 1u) {
                                    lbuf[ln++] = e.col;
                                    if (ln == 256u) {
                                        const size_t base = c->qcnt->fetch_add(ln, std::memory_order_relaxed);
                                        std::memcpy(c->q_out + base, lbuf, ln * sizeof(uint32_t));
                                        ln = 0;
                                    }
                                }
                                e.col = kNil;
                            };
                            for (size_t i = beg; i < end; ++i) {
                                const uint32_t r = c->rels[i];
                                const uint32_t k0 = c->rel_ptr[r], k1 = c->rel_ptr[r + 1u];
                                for (uint32_t k = k0; k < k1; ++k) {
                                    if (k + 8u < k1) {
                                        const uint32_t cf = c->rel_cols[k + 8u];
                                        __builtin_prefetch(&c->col_deg[cf], 0, 1);
                                        __builtin_prefetch(&c->col_xor[cf], 1, 1);
                                    }
                                    const uint32_t col = c->rel_cols[k];
                                    const unsigned h = (col * 2654435761u) >> 22u;
                                    if (wc[h].col == col) {
                                        ++wc[h].deg;
                                        wc[h].x ^= r;
                                        if (wc[h].deg == 128u) flush_wc(wc[h]);
                                        continue;
                                    }
                                    if (__atomic_load_n(&c->col_deg[col], __ATOMIC_RELAXED) > 16384u) {
                                        flush_wc(wc[h]);
                                        wc[h] = {col, 1u, r};
                                        continue;
                                    }
                                    __atomic_fetch_xor(&c->col_xor[col], r, __ATOMIC_RELAXED);
                                    if (__atomic_sub_fetch(&c->col_deg[col], 1u, __ATOMIC_RELAXED) == 1u) {
                                        lbuf[ln++] = col;
                                        if (ln == 256u) {
                                            const size_t base = c->qcnt->fetch_add(ln, std::memory_order_relaxed);
                                            std::memcpy(c->q_out + base, lbuf, ln * sizeof(uint32_t));
                                            ln = 0;
                                        }
                                    }
                                }
                            }
                            for (unsigned j = 0u; j < 1024u; ++j) flush_wc(wc[j]);
                            if (ln > 0u) {
                                const size_t base = c->qcnt->fetch_add(ln, std::memory_order_relaxed);
                                std::memcpy(c->q_out + base, lbuf, ln * sizeof(uint32_t));
                            }
                        },
                        &dctx);
                    q_out_n = qcnt.load(std::memory_order_relaxed);
                } else {
                    for (size_t i = 0; i < n_rels; ++i) {
                        const uint32_t r = rels[i];
                        const uint32_t k0 = rel_ptr[r], k1 = rel_ptr[r + 1u];
                        for (uint32_t k = k0; k < k1; ++k) {
                            const uint32_t col = rel_cols[k];
                            col_xor[col] ^= r;
                            if (--col_deg[col] == 1u) q_out[q_out_n++] = col;
                        }
                    }
                }
            };

            uint32_t w_hist[4096];
            const size_t wave_cap = size_t(total_cols) * 2u;
            uint32_t *wave_rels = reinterpret_cast<uint32_t *>(edges);
            for (int pass = 0; pass < 24 && excess > keep; ++pass) {
                size_t new_live = 0;
                for (size_t idx = 0; idx < n_live; ++idx) {
                    const uint32_t r = live_r[idx];
                    if (!alive[r]) continue;
                    const uint32_t ci = uint32_t(new_live++);
                    const uint32_t rlen = rel_ptr[r + 1u] - rel_ptr[r];
                    live_r[ci] = r;
                    uf[ci] = {ci, rlen, r, rlen};
                }
                n_live = new_live;
                if (n_live == 0) break;

                parallel_memset(col_first, 0xff, size_t(total_cols) * sizeof(uint32_t), tv);
                size_t n_edges = 0;
                if (nw_team > 1u && n_live >= 4096u) {
                    std::atomic<size_t> edge_cnt{0};
                    struct ectx_t {
                        const uint32_t *live_r;
                        const uint32_t *rel_ptr;
                        const uint32_t *rel_cols;
                        const uint32_t *col_deg;
                        uint32_t *col_first;
                        edge_pair *edges;
                        std::atomic<size_t> *edge_cnt;
                        size_t n_live;
                    } ectx{live_r, rel_ptr, rel_cols, col_deg, col_first, edges, &edge_cnt, n_live};
                    team_run(
                        tv,
                        [](void *vp, unsigned rank, unsigned width) {
                            auto *c = static_cast<ectx_t *>(vp);
                            const size_t beg = (c->n_live * rank) / width;
                            const size_t end = (c->n_live * (rank + 1u)) / width;
                            edge_pair lbuf[256];
                            size_t ln = 0;
                            for (size_t idx = beg; idx < end; ++idx) {
                                const uint32_t r = c->live_r[idx];
                                const uint32_t k0 = c->rel_ptr[r], k1 = c->rel_ptr[r + 1u];
                                for (uint32_t k = k0; k < k1; ++k) {
                                    const uint32_t col = c->rel_cols[k];
                                    if (c->col_deg[col] != 2u) continue;
                                    const uint32_t prev =
                                        __atomic_exchange_n(&c->col_first[col], uint32_t(idx), __ATOMIC_RELAXED);
                                    if (prev != kNil) {
                                        lbuf[ln++] = {prev, uint32_t(idx)};
                                        if (ln == 256u) {
                                            const size_t base = c->edge_cnt->fetch_add(ln, std::memory_order_relaxed);
                                            std::memcpy(c->edges + base, lbuf, ln * sizeof(edge_pair));
                                            ln = 0;
                                        }
                                    }
                                }
                            }
                            if (ln > 0u) {
                                const size_t base = c->edge_cnt->fetch_add(ln, std::memory_order_relaxed);
                                std::memcpy(c->edges + base, lbuf, ln * sizeof(edge_pair));
                            }
                        },
                        &ectx);
                    n_edges = edge_cnt.load(std::memory_order_relaxed);
                } else {
                    for (size_t idx = 0; idx < n_live; ++idx) {
                        const uint32_t r = live_r[idx];
                        for (uint32_t k = rel_ptr[r]; k < rel_ptr[r + 1u]; ++k) {
                            const uint32_t c = rel_cols[k];
                            if (col_deg[c] != 2u) continue;
                            if (col_first[c] == kNil) {
                                col_first[c] = uint32_t(idx);
                            } else {
                                edges[n_edges++] = {col_first[c], uint32_t(idx)};
                            }
                        }
                    }
                }

                // Compact 16B AoS Union-Find over `0..n_live-1` (zero live_r/rel_ptr misses, prefetched!)
                for (size_t ei = 0; ei < n_edges; ++ei) {
                    if (ei + 8u < n_edges) {
                        __builtin_prefetch(&uf[edges[ei + 8u].a], 1, 1);
                        __builtin_prefetch(&uf[edges[ei + 8u].b], 1, 1);
                    }
                    uint32_t a = uf_find(edges[ei].a);
                    uint32_t b = uf_find(edges[ei].b);
                    if (a != b) {
                        uf[b].par = a;
                        const uint32_t wa = uf[a].w + uf[b].w;
                        uf[a].w = (wa >= 2u) ? (wa - 2u) : 0u;
                        if (uf[b].rep_len > uf[a].rep_len ||
                            (uf[b].rep_len == uf[a].rep_len && uf[b].rep_r < uf[a].rep_r)) {
                            uf[a].rep_r = uf[b].rep_r;
                            uf[a].rep_len = uf[b].rep_len;
                        }
                    } else if (uf[a].w >= 2u) {
                        uf[a].w -= 2u;
                    }
                }

                // O(n_live) exact top-k selection by merged clique weight via 4096-bin histogram!
                std::memset(w_hist, 0, sizeof(w_hist));
                size_t n_clq = 0;
                for (size_t idx = 0; idx < n_live; ++idx) {
                    if (uf[idx].par == uint32_t(idx)) {
                        const uint32_t w = uf[idx].w < 4095u ? uf[idx].w : 4095u;
                        ++w_hist[w];
                        ++n_clq;
                    }
                }
                if (n_clq == 0) break;

                const size_t diff = excess - keep;
                const size_t batch =
                    (diff <= 64u) ? diff : (diff <= 512u ? ((diff * 3u) / 4u) : ((diff * 85u) / 100u));
                uint32_t w_cut = 0;
                size_t above_cnt = 0;
                for (uint32_t w = 4096u; w-- > 0u;) {
                    if (above_cnt + w_hist[w] >= batch) {
                        w_cut = w;
                        break;
                    }
                    above_cnt += w_hist[w];
                }
                size_t eq_rem = batch > above_cnt ? (batch - above_cnt) : 0u;

                // Collect deterministic deletion batch into `wave_rels` (reusing `edges`), then update in parallel!
                size_t deleted = 0;
                size_t del_buf_n = 0;
                size_t qt = 0;
                for (size_t idx = 0; idx < n_live && deleted < batch; ++idx) {
                    if (uf[idx].par != uint32_t(idx)) continue;
                    const uint32_t w = uf[idx].w < 4095u ? uf[idx].w : 4095u;
                    if (w < w_cut) continue;
                    if (w == w_cut) {
                        if (eq_rem == 0u) continue;
                        --eq_rem;
                    }
                    const uint32_t r = uf[idx].rep_r;
                    if (!alive[r]) continue;
                    alive[r] = 0u;
                    --alive_rels;
                    ++deleted;
                    wave_rels[del_buf_n++] = r;
                    if (del_buf_n == wave_cap) {
                        const size_t qt0 = qt;
                        apply_del_batch(wave_rels, del_buf_n, queue, qt);
                        alive_cols -= uint32_t(qt - qt0);
                        del_buf_n = 0;
                    }
                }
                if (del_buf_n > 0u) {
                    const size_t qt0 = qt;
                    apply_del_batch(wave_rels, del_buf_n, queue, qt);
                    alive_cols -= uint32_t(qt - qt0);
                }
                if (deleted == 0) break;

                // Parallel 2-phase wave-synchronous singleton peel cascade (confluent exact 2-core, 0 extra bytes!)
                uint32_t *q_cur = queue;
                uint32_t *q_nxt = col_first;  // `col_first` unused after edge extraction!
                size_t cur_n = qt;
                while (cur_n > 0u) {
                    if (nw_team > 1u && cur_n >= 1024u) {
                        std::atomic<size_t> wave_cnt{0};
                        struct wctx_t {
                            const uint32_t *q_cur, *col_deg, *col_xor;
                            uint8_t *alive;
                            uint32_t *wave_rels;
                            std::atomic<size_t> *wave_cnt;
                            size_t cur_n;
                        } wctx{q_cur, col_deg, col_xor, alive, wave_rels, &wave_cnt, cur_n};
                        // Sub-phase A (read-only col_deg/col_xor): claim surviving relations hitting deg-1 cols
                        team_run(
                            tv,
                            [](void *vp, unsigned rank, unsigned width) {
                                auto *c = static_cast<wctx_t *>(vp);
                                const size_t beg = (c->cur_n * rank) / width;
                                const size_t end = (c->cur_n * (rank + 1u)) / width;
                                uint32_t lbuf[256];
                                size_t ln = 0;
                                for (size_t i = beg; i < end; ++i) {
                                    if (i + 8u < end) {
                                        const uint32_t cf = c->q_cur[i + 8u];
                                        __builtin_prefetch(&c->col_deg[cf], 0, 1);
                                        __builtin_prefetch(&c->col_xor[cf], 0, 1);
                                    }
                                    const uint32_t col = c->q_cur[i];
                                    if (c->col_deg[col] != 1u) continue;
                                    const uint32_t r = c->col_xor[col];
                                    if (__atomic_exchange_n(&c->alive[r], uint8_t(0u), __ATOMIC_RELAXED) == 1u) {
                                        lbuf[ln++] = r;
                                        if (ln == 256u) {
                                            const size_t base = c->wave_cnt->fetch_add(ln, std::memory_order_relaxed);
                                            std::memcpy(c->wave_rels + base, lbuf, ln * sizeof(uint32_t));
                                            ln = 0;
                                        }
                                    }
                                }
                                if (ln > 0u) {
                                    const size_t base = c->wave_cnt->fetch_add(ln, std::memory_order_relaxed);
                                    std::memcpy(c->wave_rels + base, lbuf, ln * sizeof(uint32_t));
                                }
                            },
                            &wctx);
                        const size_t n_wave = wave_cnt.load(std::memory_order_relaxed);
                        if (n_wave == 0u) break;
                        alive_rels -= n_wave;
                        // Sub-phase B (write col_xor/col_deg, populate q_nxt)
                        size_t next_n = 0;
                        apply_del_batch(wave_rels, n_wave, q_nxt, next_n);
                        alive_cols -= uint32_t(next_n);
                        uint32_t *tmp_q = q_cur;
                        q_cur = q_nxt;
                        q_nxt = tmp_q;
                        cur_n = next_n;
                    } else {
                        size_t qh = 0, qt_loc = cur_n;
                        while (qh < qt_loc) {
                            const uint32_t c = q_cur[qh++];
                            if (col_deg[c] != 1u) continue;
                            const uint32_t r = col_xor[c];
                            if (!alive[r]) continue;
                            alive[r] = 0u;
                            --alive_rels;
                            for (uint32_t k = rel_ptr[r]; k < rel_ptr[r + 1u]; ++k) {
                                const uint32_t c2 = rel_cols[k];
                                col_xor[c2] ^= r;
                                if (--col_deg[c2] == 1u) {
                                    --alive_cols;
                                    q_cur[qt_loc++] = c2;
                                }
                            }
                        }
                        break;
                    }
                }

                if (alive_rels <= size_t(alive_cols) + size_t(num_fixed_dense)) {
                    excess = 0;
                    break;
                }
                excess = alive_rels - (size_t(alive_cols) + size_t(num_fixed_dense));
            }
            out.purged_rels = uint32_t(alive_rels);
            out.purged_cols = alive_cols + num_fixed_dense;
        }
    }

    // Step 5: Exact Zero-Tombstone Cavallar/Bouvier Markowitz k-way Merge
    //   - Renumbers columns so ALL tracked low-degree cols (`deg <= track_cap`) occupy `[0, n_tracked)`
    //     and ALL heavy untracked cols occupy `[n_tracked, n_active)`.
    //   - Every sorted row in `arena` splits cleanly into a tiny tracked prefix (`c < n_tracked`, ~6-10 cols)
    //     and a heavy tail (`c >= n_tracked`, ~85-90% of entries) that merges via pure streaming symdiff
    //     with ZERO `col_deg` / `col_vec` lookups!
    //   - Each tracked col owns one contiguous 64-byte cache line in `col_vec[c * track_cap]` + O(1) Bucket PQ.
    constexpr uint32_t kUntracked = UINT32_MAX;
    const uint32_t S = uint32_t(alive_rels);
    const uint32_t max_k_lim = params.max_merge_deg <= 32u ? params.max_merge_deg : 32u;
    const uint32_t eff_max_k = (lp_col_start < total_cols && max_k_lim < 12u) ? 12u : max_k_lim;
    const uint32_t track_cap = (eff_max_k <= 16u) ? 16u : 32u;

    // `col_deg[0..total_cols)` is already exact after Step 3 / Step 4; only sum `purged_nnz`!
    size_t purged_nnz = 0;
    for (size_t r = 0; r < R; ++r) {
        if (alive[r]) purged_nnz += (rel_ptr[r + 1u] - rel_ptr[r]);
    }

    uint32_t n_trk_fb = 0, n_trk_lp = 0, n_heavy = 0;
    for (uint32_t c = 0; c < total_cols; ++c) {
        const uint32_t d = col_deg[c];
        if (d == 0u) continue;
        if (d <= track_cap) {
            if (c < lp_col_start)
                ++n_trk_fb;
            else
                ++n_trk_lp;
        } else {
            ++n_heavy;
        }
    }
    const uint32_t n_tracked = n_trk_fb + n_trk_lp;
    const uint32_t n_active = n_tracked + n_heavy;
    const uint32_t new_lp_start = n_trk_fb;

    constexpr uint32_t kMaxBkt = 32768u;
    constexpr uint16_t kNotInPq = 0xffffu;
    const size_t q12_cap = size_t(n_tracked) + 64u;
    const size_t hist_cap = size_t(S) * 8u + 1024u;
    const size_t vec_bytes = (n_tracked ? size_t(n_tracked) : 1u) * size_t(track_cap) * sizeof(uint32_t);
    const size_t fixed_outer =
        size_t(S) * (sizeof(uint32_t) + sizeof(slot_span) + 1u + (num_fixed_dense ? sizeof(uint64_t) : 0u)) +
        hist_cap * sizeof(merge_op) + 8192u;
    const size_t map_inner = (size_t(total_cols ? total_cols : 1u) + size_t(n_tracked ? n_tracked : 1u)) * sizeof(uint32_t);
    const size_t aux_inner =
        vec_bytes + size_t(n_tracked ? n_tracked : 1u) * sizeof(trk_col_meta) + q12_cap * sizeof(uint32_t) +
        size_t(kMaxBkt) * sizeof(uint32_t) + size_t(S ? S : 1u) * sizeof(uint64_t);
    const size_t fixed_inner = (map_inner > aux_inner ? map_inner : aux_inner) + 65536u;
    const size_t min_arena = (purged_nnz > size_t(S) ? purged_nnz : size_t(S)) + 256u;
    if (scratch.room() < fixed_outer + fixed_inner + min_arena * sizeof(uint32_t)) {
        return status{code::insufficient, subject::memory_bytes, 0,
                      fixed_outer + fixed_inner + min_arena * sizeof(uint32_t), scratch.room()};
    }

    const size_t max_arena = (scratch.room() - (fixed_outer + fixed_inner)) / sizeof(uint32_t);
    // Keep `arena_cap` tight (~4x purged_nnz + 16*S) so demand-paged RSS never bloats into unused virtual stack!
    const size_t want_arena = purged_nnz * 4u + size_t(S) * 16u + 4096u;
    const size_t arena_cap = want_arena < max_arena ? want_arena : max_arena;

    uint32_t *slot_orig = scratch.take<uint32_t>(S);
    slot_span *slots = scratch.take<slot_span>(S);
    uint8_t *slot_alive = scratch.take<uint8_t>(S);
    uint64_t *slot_dense = num_fixed_dense ? scratch.take<uint64_t>(S) : nullptr;
    merge_op *hist = scratch.take<merge_op>(hist_cap);
    size_t hist_len = 0;
    uint32_t *arena = scratch.take<uint32_t>(arena_cap);

    // Auxiliary Step-5 structures live in `merge_aux_sc` and are reclaimed immediately before Step 6!
    {
        frame_scope merge_aux_sc(scratch);

        // Compute slot offsets & dense masks, then map + sort each slot's columns in parallel into `arena`.
        // `c_map` and `new_deg` live in `map_sc` and are freed BEFORE allocating `col_vec` + `trk`!
        const uint64_t dense_mask = (num_fixed_dense >= 64u) ? ~uint64_t(0) : ((1ull << num_fixed_dense) - 1ull);
        size_t arena_used = 0;
        {
            frame_scope map_sc(scratch);
            uint32_t *c_map = scratch.take<uint32_t>(total_cols ? total_cols : 1u);
            uint32_t *new_deg = scratch.take<uint32_t>(n_tracked ? n_tracked : 1u);
            uint32_t i_fb = 0u, i_lp = n_trk_fb, i_hv = n_tracked;
            for (uint32_t c = 0; c < total_cols; ++c) {
                const uint32_t d = col_deg[c];
                if (d == 0u) {
                    c_map[c] = kNil;
                } else if (d <= track_cap) {
                    const uint32_t nc = (c < lp_col_start) ? i_fb++ : i_lp++;
                    c_map[c] = nc;
                    new_deg[nc] = d;
                } else {
                    c_map[c] = i_hv++;
                }
            }
            if (n_tracked) std::memcpy(col_deg, new_deg, size_t(n_tracked) * sizeof(uint32_t));

            uint32_t s_idx = 0;
            for (size_t r = 0; r < R; ++r) {
                if (!alive[r]) continue;
                const uint32_t len = rel_ptr[r + 1u] - rel_ptr[r];
                slot_orig[s_idx] = uint32_t(r);
                slots[s_idx] = {uint32_t(arena_used), len};
                slot_alive[s_idx] = 1u;
                if (slot_dense) slot_dense[s_idx] = rel_dense ? (rel_dense[r] & dense_mask) : 0ull;
                arena_used += len;
                ++s_idx;
            }

            if (nw_team > 1u && S >= 4096u) {
                struct pctx_t {
                    uint32_t S;
                    const uint32_t *slot_orig, *rel_ptr, *rel_cols, *c_map;
                    const slot_span *slots;
                    uint32_t *arena;
                } pctx{S, slot_orig, rel_ptr, rel_cols, c_map, slots, arena};
                team_run(
                    tv,
                    [](void *vp, unsigned rank, unsigned width) {
                        auto *c = static_cast<pctx_t *>(vp);
                        const uint32_t beg = uint32_t((size_t(c->S) * rank) / width);
                        const uint32_t end = uint32_t((size_t(c->S) * (rank + 1u)) / width);
                        for (uint32_t s = beg; s < end; ++s) {
                            const uint32_t r = c->slot_orig[s];
                            const uint32_t len = c->slots[s].len;
                            const uint32_t *src_c = c->rel_cols + c->rel_ptr[r];
                            uint32_t *dst_c = c->arena + c->slots[s].off;
                            for (uint32_t k = 0; k < len; ++k) dst_c[k] = c->c_map[src_c[k]];
                            if (len > 1u) algo::sort(dst_c, dst_c + len);
                        }
                    },
                    &pctx);
            } else {
                for (uint32_t s = 0; s < S; ++s) {
                    const uint32_t r = slot_orig[s];
                    const uint32_t len = slots[s].len;
                    const uint32_t *src_c = rel_cols + rel_ptr[r];
                    uint32_t *dst_c = arena + slots[s].off;
                    for (uint32_t k = 0; k < len; ++k) dst_c[k] = c_map[src_c[k]];
                    if (len > 1u) algo::sort(dst_c, dst_c + len);
                }
            }
        }

        // Allocate tracked-only structures (`0..n_tracked-1`): 16B AoS `trk` combines deg + PQ + in_q12 into 1 line!
        uint32_t *col_vec = scratch.take<uint32_t>((n_tracked ? size_t(n_tracked) : 1u) * size_t(track_cap));
        trk_col_meta *trk = scratch.take<trk_col_meta>(n_tracked ? n_tracked : 1u);
        for (uint32_t c = 0; c < n_tracked; ++c) {
            trk[c] = {col_deg[c], 0u, kNil, kNotInPq, 0u, 0u};  // `pq_prev` serves as fill cursor below
        }
        for (uint32_t s = 0; s < S; ++s) {
            const uint32_t *sc = arena + slots[s].off;
            const uint32_t len = slots[s].len;
            for (uint32_t k = 0; k < len; ++k) {
                const uint32_t c = sc[k];
                if (c >= n_tracked) break;  // sorted ascending: all remaining entries are heavy untracked!
                col_vec[size_t(c) * track_cap + trk[c].pq_prev++] = s;
            }
        }

        uint32_t *q12 = scratch.take<uint32_t>(q12_cap);
        size_t q12_h = 0, q12_t = 0;

        uint32_t *bkt_head = scratch.take<uint32_t>(kMaxBkt);
        std::memset(bkt_head, 0xff, size_t(kMaxBkt) * sizeof(uint32_t));
        uint64_t bkt_l1[kMaxBkt / 64u]{};
        uint64_t bkt_l0[kMaxBkt / 4096u]{};
        size_t pq_sz = 0;

        uint64_t *compact_buf = scratch.take<uint64_t>(S ? S : 1u);

        uint32_t active_slots = S;
        size_t active_nnz = purged_nnz;

        auto q12_push = [&](uint32_t c) noexcept {
            if (!trk[c].in_q12) {
                trk[c].in_q12 = 1u;
                q12[q12_t] = c;
                if (++q12_t == q12_cap) q12_t = 0;
            }
        };

        auto pq_remove = [&](uint32_t c) noexcept {
            const uint16_t b = trk[c].pq_bkt;
            if (b == kNotInPq) return;
            const uint32_t pv = trk[c].pq_prev;
            const uint32_t nx = trk[c].pq_next;
            if (pv != kNil) {
                trk[pv].pq_next = nx;
            } else {
                bkt_head[b] = nx;
                if (nx == kNil) {
                    const uint32_t w1 = b >> 6u;
                    bkt_l1[w1] &= ~(1ull << (b & 63u));
                    if (bkt_l1[w1] == 0ull) bkt_l0[w1 >> 6u] &= ~(1ull << (w1 & 63u));
                }
            }
            if (nx != kNil) trk[nx].pq_prev = pv;
            trk[c].pq_bkt = kNotInPq;
            --pq_sz;
        };

        auto pq_set = [&](uint32_t c, uint32_t cost) noexcept {
            const uint16_t b = uint16_t(cost < kMaxBkt ? cost : (kMaxBkt - 1u));
            if (trk[c].pq_bkt == b) return;
            if (trk[c].pq_bkt != kNotInPq) pq_remove(c);
            const uint32_t old = bkt_head[b];
            trk[c].pq_prev = kNil;
            trk[c].pq_next = old;
            if (old != kNil) {
                trk[old].pq_prev = c;
            } else {
                const uint32_t w1 = b >> 6u;
                bkt_l1[w1] |= 1ull << (b & 63u);
                bkt_l0[w1 >> 6u] |= 1ull << (w1 & 63u);
            }
            bkt_head[b] = c;
            trk[c].pq_bkt = b;
            ++pq_sz;
        };

        auto pq_pop_min = [&](uint32_t &cost_out) noexcept -> uint32_t {
            uint32_t w0 = 0u;
            while (bkt_l0[w0] == 0ull) ++w0;
            const uint32_t w1 = (w0 << 6u) + uint32_t(__builtin_ctzll(bkt_l0[w0]));
            const uint32_t b = (w1 << 6u) + uint32_t(__builtin_ctzll(bkt_l1[w1]));
            const uint32_t c = bkt_head[b];
            pq_remove(c);
            cost_out = b;
            return c;
        };

        auto schedule_col = [&](uint32_t c, bool use_pq) noexcept {
            const uint32_t deg = trk[c].deg;
            if (deg == 0u || deg == kUntracked) {
                pq_remove(c);
                return;
            }
            if (deg <= 2u) {
                pq_remove(c);
                q12_push(c);
                return;
            }
            if (!use_pq || deg > max_k_lim) {
                pq_remove(c);
                return;
            }
            const uint32_t *v = col_vec + size_t(c) * track_cap;
            for (uint32_t i = 0u; i < deg; ++i) __builtin_prefetch(&slots[v[i]], 0, 1);
            uint32_t min_w = slots[v[0]].len;
            for (uint32_t i = 1u; i < deg; ++i) {
                const uint32_t w = slots[v[i]].len;
                if (w < min_w) min_w = w;
            }
            pq_set(c, (deg - 2u) * min_w);
        };

        // Fast in-place compaction of `arena` ONLY (4 B/entry, parallel MSB radix sort, zero touch to `col_vec[]`!).
        auto compact_arena = [&]() noexcept {
            size_t n_live = 0;
            uint32_t max_off = 0u;
            for (uint32_t s = 0; s < S; ++s) {
                if (slot_alive[s]) {
                    const uint32_t off = slots[s].off;
                    if (off > max_off) max_off = off;
                    compact_buf[n_live++] = (uint64_t(off) << 32u) | uint64_t(s);
                }
            }
            parallel_msb_sort_u64(compact_buf, n_live, max_off, tv, scratch);
            size_t new_off = 0;
            for (size_t i = 0; i < n_live; ++i) {
                const uint32_t s = uint32_t(compact_buf[i]);
                const uint32_t old_off = uint32_t(compact_buf[i] >> 32u);
                const uint32_t len = slots[s].len;
                if (len > 0u && new_off != size_t(old_off)) {
                    std::memmove(arena + new_off, arena + old_off, size_t(len) * sizeof(uint32_t));
                }
                slots[s].off = uint32_t(new_off);
                new_off += len;
            }
            arena_used = new_off;
        };

        auto execute_merge = [&](uint32_t c, const uint32_t *members, uint32_t k, uint32_t piv_idx, bool is_lp,
                                 bool use_pq) noexcept -> bool {
            if (k == 1u) {
                const uint32_t p = members[0];
                slot_alive[p] = 0u;
                --active_slots;
                const uint32_t wp = slots[p].len;
                active_nnz -= wp;
                const uint32_t *pc = arena + slots[p].off;
                for (uint32_t j = 0; j < wp && pc[j] < n_tracked; ++j) {
                    const uint32_t c2 = pc[j];
                    const uint32_t d = trk[c2].deg;
                    if (d != kUntracked && d > 0u) {
                        vec_unlink_slot(col_vec + size_t(c2) * track_cap, d, p);
                        trk[c2].deg = d - 1u;
                        if (c2 != c) schedule_col(c2, use_pq);
                    }
                }
                pq_remove(c);
                return true;
            }

            const uint32_t p = members[piv_idx];
            const uint32_t wp = slots[p].len;
            if (!is_lp && k >= 3u) {
                if (active_slots <= params.target_excess + num_fixed_dense + 96u) return false;
                const size_t est_nnz = active_nnz + size_t(k - 2u) * wp;
                if (est_nnz > size_t(params.target_avg_weight) * (active_slots - 1u)) return false;
            }
            if (active_slots <= params.target_excess + num_fixed_dense + 16u) return false;
            if (hist_len + (k - 1u) > hist_cap) return false;

            size_t need_arena = 0;
            for (uint32_t m = 0; m < k; ++m) {
                if (m != piv_idx) need_arena += slots[members[m]].len + wp;
            }
            // +16u guard slack guarantees unmasked 32B SIMD stores never touch past `arena + arena_cap`!
            if (arena_used + need_arena + 16u > arena_cap) {
                compact_arena();
                if (arena_used + need_arena + 16u > arena_cap) return false;
            }

            slot_alive[p] = 0u;
            --active_slots;
            active_nnz -= wp;
            const uint32_t *pcols = arena + slots[p].off;
            const uint64_t pdense = slot_dense ? slot_dense[p] : 0ull;

            // Only scan the TINY tracked prefix [0..wp_trk) where pcols[j] < n_tracked (typically ~6-10 entries!)
            uint32_t wp_trk = 0u;
            while (wp_trk < wp && pcols[wp_trk] < n_tracked) ++wp_trk;

            // Prefetch ALL initial pivot columns BEFORE entering unlink loop so DRAM misses overlap in parallel!
            const uint32_t pf_init = wp_trk < 16u ? wp_trk : 16u;
            for (uint32_t j = 0u; j < pf_init; ++j) {
                const uint32_t cf = pcols[j];
                __builtin_prefetch(&trk[cf], 1, 1);
                __builtin_prefetch(col_vec + size_t(cf) * track_cap, 1, 1);
            }
            // Also prefetch first two cache lines of each member row buffer in `arena` while unlinking `p`!
            for (uint32_t m = 0; m < k; ++m) {
                if (m == piv_idx) continue;
                const uint32_t *rb = arena + slots[members[m]].off;
                __builtin_prefetch(rb, 0, 1);
                if (slots[members[m]].len > 16u) __builtin_prefetch(rb + 16u, 0, 1);
            }

            constexpr uint32_t kPStack = 1024u;
            uint32_t p_deg0[kPStack];
            const uint32_t wp_save = wp_trk < kPStack ? wp_trk : kPStack;
            for (uint32_t j = 0; j < wp_trk; ++j) {
                if (j + 16u < wp_trk) {
                    const uint32_t cf = pcols[j + 16u];
                    __builtin_prefetch(&trk[cf], 1, 1);
                    __builtin_prefetch(col_vec + size_t(cf) * track_cap, 1, 1);
                }
                const uint32_t c2 = pcols[j];
                const uint32_t d = trk[c2].deg;
                if (j < wp_save) p_deg0[j] = d;
                if (d != kUntracked && d > 0u) {
                    vec_unlink_slot(col_vec + size_t(c2) * track_cap, d, p);
                    trk[c2].deg = d - 1u;
                }
            }
            pq_remove(c);

            // Split merge: fused AVX-512 Phase A + Phase B 8x8 bitonic symdiff (with exact scalar fallback).
            for (uint32_t m = 0; m < k; ++m) {
                if (m == piv_idx) continue;
                // Stream-prefetch the NEXT member's cache lines (+32..+80) while merging current member `r`!
                uint32_t m_nxt = m + 1u;
                if (m_nxt == piv_idx) ++m_nxt;
                if (m_nxt < k) {
                    const uint32_t rn = members[m_nxt];
                    const uint32_t *nb = arena + slots[rn].off;
                    const uint32_t nl = slots[rn].len;
                    for (uint32_t po = 32u; po < nl && po <= 96u; po += 16u) __builtin_prefetch(nb + po, 0, 1);
                }

                const uint32_t r = members[m];
                const uint32_t wr = slots[r].len;
                const uint32_t *rcols = arena + slots[r].off;
                uint32_t *dst = arena + arena_used;
                if (slot_dense) slot_dense[r] ^= pdense;

                size_t nw = 0;
#if defined(__AVX512F__)
                if (wr >= 32u && wp >= 24u && wp_trk <= kPStack) {
                    uint64_t cancel_bits[kPStack / 64u];
                    const uint32_t n_cbw = (wp_trk + 63u) >> 6u;
                    for (uint32_t w = 0u; w < n_cbw; ++w) cancel_bits[w] = 0ull;
                    nw = filter_merge_row_u32_avx512(rcols, wr, pcols, wp, wp_trk, dst, cancel_bits);
                    for (uint32_t ip = 0u; ip < wp_trk; ++ip) {
                        const uint32_t cp = pcols[ip];
                        const uint32_t d = trk[cp].deg;
                        if (d == kUntracked) continue;
                        if ((cancel_bits[ip >> 6u] >> (ip & 63u)) & 1ull) {
                            if (d > 0u) {
                                vec_unlink_slot(col_vec + size_t(cp) * track_cap, d, r);
                                trk[cp].deg = d - 1u;
                            }
                        } else {
                            if (d < track_cap) {
                                col_vec[size_t(cp) * track_cap + d] = r;
                                trk[cp].deg = d + 1u;
                            } else {
                                trk[cp].deg = kUntracked;
                                pq_remove(cp);
                            }
                        }
                    }
                } else
#endif
                {
                    size_t ir = 0, ip = 0;
                    for (; ip < wp_trk; ++ip) {
                        const uint32_t cp = pcols[ip];
                        while (ir < wr && rcols[ir] < cp) dst[nw++] = rcols[ir++];
                        if (ir < wr && rcols[ir] == cp) {
                            const uint32_t d = trk[cp].deg;
                            if (d != kUntracked && d > 0u) {
                                vec_unlink_slot(col_vec + size_t(cp) * track_cap, d, r);
                                trk[cp].deg = d - 1u;
                            }
                            ++ir;
                        } else {
                            dst[nw++] = cp;
                            const uint32_t d = trk[cp].deg;
                            if (d != kUntracked) {
                                if (d < track_cap) {
                                    col_vec[size_t(cp) * track_cap + d] = r;
                                    trk[cp].deg = d + 1u;
                                } else {
                                    trk[cp].deg = kUntracked;
                                    pq_remove(cp);
                                }
                            }
                        }
                    }
                    while (ir < wr && ip < wp) {
                        const uint32_t cr = rcols[ir];
                        const uint32_t cp = pcols[ip];
                        const size_t take_r = (cr <= cp) ? 1u : 0u;
                        const size_t take_p = (cp <= cr) ? 1u : 0u;
                        const size_t emit = (cr != cp) ? 1u : 0u;
                        dst[nw] = (cr <= cp) ? cr : cp;
                        nw += emit;
                        ir += take_r;
                        ip += take_p;
                    }
                    while (ir < wr) dst[nw++] = rcols[ir++];
                    while (ip < wp) dst[nw++] = pcols[ip++];
                }

                active_nnz = active_nnz - wr + nw;
                slots[r] = {uint32_t(arena_used), uint32_t(nw)};
                arena_used += nw;
                hist[hist_len++] = {r, p};
            }

            // Reschedule ONLY tracked pivot columns [0..wp_trk) that dropped or left PQ!
            for (uint32_t j = 0; j < wp_trk; ++j) {
                const uint32_t c2 = pcols[j];
                if (c2 == c) continue;
                const uint32_t d = trk[c2].deg;
                if (d == kUntracked) continue;
                if (d == 0u) {
                    pq_remove(c2);
                } else if (d <= 2u) {
                    pq_remove(c2);
                    q12_push(c2);
                } else if (d > max_k_lim) {
                    pq_remove(c2);
                } else if (use_pq && (j >= wp_save || d < p_deg0[j])) {
                    schedule_col(c2, true);
                }
            }
            return true;
        };

        auto try_merge_col = [&](uint32_t c, uint32_t max_k, bool is_lp, bool use_pq) noexcept -> bool {
            const uint32_t k = trk[c].deg;
            if (k == 0u || k == kUntracked || k > max_k) return false;
            uint32_t members[34];
            std::memcpy(members, col_vec + size_t(c) * track_cap, size_t(k) * sizeof(uint32_t));
            if (k == 1u) return execute_merge(c, members, 1u, 0u, is_lp, use_pq);
            for (uint32_t m = 0u; m < k; ++m) __builtin_prefetch(&slots[members[m]], 0, 1);
            uint32_t piv_idx = 0;
            uint32_t min_w = slots[members[0]].len;
            for (uint32_t m = 1u; m < k; ++m) {
                if (slots[members[m]].len < min_w) {
                    min_w = slots[members[m]].len;
                    piv_idx = m;
                }
            }
            __builtin_prefetch(arena + slots[members[piv_idx]].off, 0, 1);
            return execute_merge(c, members, k, piv_idx, is_lp, use_pq);
        };

        auto drain_q12 = [&](bool use_pq) noexcept {
            while (q12_h != q12_t) {
                const uint32_t c = q12[q12_h];
                if (++q12_h == q12_cap) q12_h = 0;
                if (q12_h != q12_t) {
                    const uint32_t cn = q12[q12_h];
                    __builtin_prefetch(&trk[cn], 1, 1);
                    __builtin_prefetch(col_vec + size_t(cn) * track_cap, 0, 1);
                }
                trk[c].in_q12 = 0u;
                if (trk[c].deg == 1u || trk[c].deg == 2u) {
                    try_merge_col(c, 2u, c >= new_lp_start, use_pq);
                }
            }
        };

        // Pass 5a: Eliminate LP columns first when separated (SIQS)
        if (new_lp_start < n_tracked) {
            const uint32_t lp_max_k = params.max_merge_deg > 12u ? params.max_merge_deg : 12u;
            for (uint32_t k = 2u; k <= lp_max_k; ++k) {
                for (uint32_t c = new_lp_start; c < n_tracked; ++c) {
                    if (trk[c].deg >= 1u && trk[c].deg <= k) try_merge_col(c, k, true, false);
                }
            }
        }

        // Pass 5b: Collapse ALL degree-1/2 chains unconditionally via priority-0 queue BEFORE any k >= 3 fill-in!
        for (uint32_t c = 0; c < n_tracked; ++c) {
            if (trk[c].deg == 1u || trk[c].deg == 2u) q12_push(c);
        }
        drain_q12(false);

        // Pass 5c: Exact Markowitz min-fill Bucket PQ over all remaining tracked sparse columns (k = 3 .. max_merge_deg)
        if (max_k_lim >= 3u) {
            for (uint32_t c = 0; c < n_tracked; ++c) {
                if (trk[c].deg >= 3u && trk[c].deg <= max_k_lim) schedule_col(c, true);
            }

            while (pq_sz > 0u) {
                drain_q12(true);
                if (pq_sz == 0u) break;
                if (active_slots <= params.target_excess + num_fixed_dense + 96u) break;
                if (active_nnz >= size_t(params.target_avg_weight) * active_slots) break;

                uint32_t old_bkt = 0;
                const uint32_t c = pq_pop_min(old_bkt);
                // Prefetch next column in the same bucket while processing `c`!
                const uint32_t nx_hint = bkt_head[old_bkt];
                if (nx_hint != kNil) {
                    __builtin_prefetch(&trk[nx_hint], 1, 1);
                    __builtin_prefetch(col_vec + size_t(nx_hint) * track_cap, 0, 1);
                }
                const uint32_t mcnt = trk[c].deg;
                if (mcnt == 0u || mcnt == kUntracked || mcnt > max_k_lim) continue;

                uint32_t members[34];
                std::memcpy(members, col_vec + size_t(c) * track_cap, size_t(mcnt) * sizeof(uint32_t));
                if (mcnt <= 2u) {
                    execute_merge(c, members, mcnt, 0u, c >= new_lp_start, true);
                    continue;
                }

                for (uint32_t m = 0u; m < mcnt; ++m) __builtin_prefetch(&slots[members[m]], 0, 1);
                uint32_t piv_idx = 0;
                uint32_t min_w = slots[members[0]].len;
                for (uint32_t m = 1u; m < mcnt; ++m) {
                    if (slots[members[m]].len < min_w) {
                        min_w = slots[members[m]].len;
                        piv_idx = m;
                    }
                }
                const uint32_t cur_cost = (mcnt - 2u) * min_w;
                const uint32_t cur_bkt = cur_cost < kMaxBkt ? cur_cost : (kMaxBkt - 1u);
                if (cur_bkt > old_bkt) {
                    pq_set(c, cur_cost);
                    continue;
                }
                __builtin_prefetch(arena + slots[members[piv_idx]].off, 0, 1);
                if (!execute_merge(c, members, mcnt, piv_idx, c >= new_lp_start, true)) {
                    if (active_nnz + size_t(mcnt - 2u) * min_w > size_t(params.target_avg_weight) * (active_slots - 1u)) {
                        break;
                    }
                }
            }
            drain_q12(false);
        }

        // Write final tracked degrees back to `col_deg[0..n_tracked)` before `merge_aux_sc` rewinds `trk`!
        for (uint32_t c = 0; c < n_tracked; ++c) col_deg[c] = trk[c].deg;
    }  // merge_aux_sc rewinds col_vec, trk, q12, bkt_head, compact_buf BEFORE Step 6!

    // Step 6: Parallel exact recount of untracked columns + parallel CSC & 0-atomic exact-order CSR packing
    // Notice `col_deg[0..n_tracked)` is ALREADY exact for every column that remained tracked (`!= kUntracked`);
    // only heavy cols `[n_tracked..n_active)` and dynamically-untracked cols (`== kUntracked`) need recounting!
    uint32_t final_cols = 0;
    for (uint32_t s = 0; s < S; ++s) {
        if (slot_alive[s]) ++final_cols;
    }
    if (n_active > n_tracked) {
        std::memset(col_deg + n_tracked, 0, size_t(n_active - n_tracked) * sizeof(uint32_t));
    }
    {
        frame_scope rc_sc(scratch);
        uint32_t *u_idx = scratch.take<uint32_t>(n_active ? n_active : 1u);
        uint32_t n_untrk = 0;
        for (uint32_t c = 0; c < n_tracked; ++c) {
            if (col_deg[c] == kUntracked) {
                col_deg[c] = 0u;
                u_idx[c] = n_untrk++;
            } else {
                u_idx[c] = kNil;
            }
        }
        for (uint32_t c = n_tracked; c < n_active; ++c) u_idx[c] = n_untrk++;

        if (n_untrk > 0u) {
            const size_t tcnt_bytes = size_t(nw_team) * size_t(n_untrk) * sizeof(uint32_t);
            if (nw_team > 1u && S >= 4096u && scratch.room() >= tcnt_bytes + 4096u) {
                uint32_t *t_cnt = scratch.take<uint32_t>(size_t(nw_team) * size_t(n_untrk));
                struct rctx_t {
                    uint32_t S, n_untrk;
                    const uint8_t *slot_alive;
                    const slot_span *slots;
                    const uint32_t *arena, *u_idx;
                    uint32_t *t_cnt;
                } rctx{S, n_untrk, slot_alive, slots, arena, u_idx, t_cnt};
                team_run(
                    tv,
                    [](void *vp, unsigned rank, unsigned width) {
                        auto *c = static_cast<rctx_t *>(vp);
                        uint32_t *lc = c->t_cnt + size_t(rank) * size_t(c->n_untrk);
                        std::memset(lc, 0, size_t(c->n_untrk) * sizeof(uint32_t));
                        const uint32_t beg = uint32_t((size_t(c->S) * rank) / width);
                        const uint32_t end = uint32_t((size_t(c->S) * (rank + 1u)) / width);
                        for (uint32_t s = beg; s < end; ++s) {
                            if (!c->slot_alive[s]) continue;
                            const uint32_t *sc = c->arena + c->slots[s].off;
                            const uint32_t len = c->slots[s].len;
                            for (uint32_t j = 0; j < len; ++j) {
                                const uint32_t ui = c->u_idx[sc[j]];
                                if (ui != kNil) ++lc[ui];
                            }
                        }
                    },
                    &rctx);
                for (uint32_t c = 0; c < n_active; ++c) {
                    const uint32_t ui = u_idx[c];
                    if (ui == kNil) continue;
                    uint32_t sum = 0;
                    for (unsigned t = 0; t < nw_team; ++t) sum += t_cnt[size_t(t) * size_t(n_untrk) + ui];
                    col_deg[c] = sum;
                }
            } else {
                for (uint32_t s = 0; s < S; ++s) {
                    if (!slot_alive[s]) continue;
                    const uint32_t *sc = arena + slots[s].off;
                    const uint32_t len = slots[s].len;
                    for (uint32_t j = 0; j < len; ++j) {
                        const uint32_t cc = sc[j];
                        if (u_idx[cc] != kNil) ++col_deg[cc];
                    }
                }
            }
        }
    }

    col_deg_pair *active_row_list = scratch.take<col_deg_pair>(n_active ? n_active : 1u);
    uint32_t active_sparse_rows = 0;
    for (uint32_t c = 0; c < n_active; ++c) {
        if (col_deg[c] > 0u) active_row_list[active_sparse_rows++] = {col_deg[c], c};
    }

    const uint32_t final_rows = num_fixed_dense + active_sparse_rows;
    if (final_cols <= final_rows || final_rows == 0u) {
        out.enough_relations = false;
        return ok_status();
    }

    // Sort active sparse rows by degree DESCENDING so heaviest pack into remaining dense_cols slots above num_fixed_dense!
    algo::sort(active_row_list, active_row_list + active_sparse_rows);
    uint32_t *row_remap = scratch.take<uint32_t>(n_active ? n_active : 1u);
    parallel_memset(row_remap, 0xff, size_t(n_active ? n_active : 1u) * sizeof(uint32_t), tv);
    for (uint32_t i = 0; i < active_sparse_rows; ++i) row_remap[active_row_list[i].col] = num_fixed_dense + i;

    const uint32_t max_dense = params.max_dense_rows <= 64u ? params.max_dense_rows : 64u;
    const uint32_t fixed_d = num_fixed_dense <= max_dense ? num_fixed_dense : max_dense;
    const uint32_t extra_d = algo::min<uint32_t>(active_sparse_rows, max_dense - fixed_d);
    const uint32_t dense_rows = fixed_d + extra_d;
    const uint32_t sparse_rows = final_rows - dense_rows;

    size_t sparse_nnz = 0;
    size_t total_nnz = 0;
    for (uint32_t i = 0; i < active_sparse_rows; ++i) {
        total_nnz += active_row_list[i].deg;
        if (i >= extra_d) sparse_nnz += active_row_list[i].deg;
    }
    if (slot_dense && fixed_d > 0) {
        for (uint32_t s = 0; s < S; ++s) {
            if (slot_alive[s]) total_nnz += size_t(__builtin_popcountll(slot_dense[s]));
        }
    }

    const size_t need_persist =
        size_t(S) * sizeof(uint32_t) + size_t(final_cols) * sizeof(uint32_t) + hist_len * sizeof(merge_op) +
        size_t(final_cols) * sizeof(uint64_t) + size_t(sparse_rows + 1u) * sizeof(uint32_t) +
        size_t(final_cols + 1u) * sizeof(uint32_t) + 2u * sparse_nnz * sizeof(uint32_t) + 4096u;
    if (persist.room() < need_persist)
        return status{code::insufficient, subject::memory_bytes, 0, need_persist, persist.room()};

    out.enough_relations = true;
    out.merged_rows = final_rows;
    out.merged_cols = final_cols;
    out.merged_nnz = total_nnz;
    out.num_slots = S;
    out.slot_orig_rel = persist.take<uint32_t>(S);
    std::memcpy(out.slot_orig_rel, slot_orig, size_t(S) * sizeof(uint32_t));
    out.col_slot = persist.take<uint32_t>(final_cols);
    out.history_len = hist_len;
    out.history = hist_len ? persist.take<merge_op>(hist_len) : nullptr;
    if (hist_len) std::memcpy(out.history, hist, hist_len * sizeof(merge_op));

    gf2_matrix &M = out.matrix;
    M.nrows = final_rows;
    M.ncols = final_cols;
    M.dense_rows = dense_rows;
    M.sparse_rows = sparse_rows;
    M.sparse_nnz = sparse_nnz;
    M.dense_cols = persist.take<uint64_t>(final_cols);
    M.row_ptr = persist.take<uint32_t>(sparse_rows + 1u);
    M.row_cols = sparse_nnz ? persist.take<uint32_t>(sparse_nnz) : nullptr;
    M.col_ptr = persist.take<uint32_t>(final_cols + 1u);
    M.col_rows = sparse_nnz ? persist.take<uint32_t>(sparse_nnz) : nullptr;

    uint32_t col_id = 0;
    for (uint32_t s = 0; s < S; ++s) {
        if (slot_alive[s]) out.col_slot[col_id++] = s;
    }

    // Parallel CSC build (`M.col_ptr`, `M.col_rows`, `M.dense_cols`)
    if (nw_team > 1u && final_cols >= 4096u && scratch.room() >= size_t(final_cols) * sizeof(uint32_t) + 4096u) {
        frame_scope csc_sc(scratch);
        uint32_t *col_cnt = scratch.take<uint32_t>(final_cols);
        struct csc_ctx_t {
            uint32_t final_cols, dense_rows;
            const uint32_t *col_slot, *arena, *row_remap;
            const slot_span *slots;
            const uint64_t *slot_dense;
            uint32_t *col_cnt, *col_ptr, *col_rows;
            uint64_t *dense_cols;
        } cctx{final_cols, dense_rows, out.col_slot, arena, row_remap, slots,
               slot_dense, col_cnt, M.col_ptr, M.col_rows, M.dense_cols};
        team_run(
            tv,
            [](void *vp, unsigned rank, unsigned width) {
                auto *c = static_cast<csc_ctx_t *>(vp);
                const uint32_t beg = uint32_t((size_t(c->final_cols) * rank) / width);
                const uint32_t end = uint32_t((size_t(c->final_cols) * (rank + 1u)) / width);
                for (uint32_t j = beg; j < end; ++j) {
                    const uint32_t s = c->col_slot[j];
                    const uint32_t *scols = c->arena + c->slots[s].off;
                    const uint32_t slen = c->slots[s].len;
                    uint32_t cnt = 0;
                    for (uint32_t k = 0; k < slen; ++k) {
                        if (c->row_remap[scols[k]] >= c->dense_rows) ++cnt;
                    }
                    c->col_cnt[j] = cnt;
                }
            },
            &cctx);
        size_t cp = 0;
        for (uint32_t j = 0; j < final_cols; ++j) {
            M.col_ptr[j] = uint32_t(cp);
            cp += col_cnt[j];
        }
        M.col_ptr[final_cols] = uint32_t(cp);
        SBN4_INVARIANT(cp == sparse_nnz, "filter: CSC sparse_nnz mismatch");
        team_run(
            tv,
            [](void *vp, unsigned rank, unsigned width) {
                auto *c = static_cast<csc_ctx_t *>(vp);
                const uint32_t beg = uint32_t((size_t(c->final_cols) * rank) / width);
                const uint32_t end = uint32_t((size_t(c->final_cols) * (rank + 1u)) / width);
                for (uint32_t j = beg; j < end; ++j) {
                    const uint32_t s = c->col_slot[j];
                    const uint32_t *scols = c->arena + c->slots[s].off;
                    const uint32_t slen = c->slots[s].len;
                    uint64_t dmask = c->slot_dense ? c->slot_dense[s] : 0ull;
                    uint32_t wp = c->col_ptr[j];
                    for (uint32_t k = 0; k < slen; ++k) {
                        const uint32_t nr = c->row_remap[scols[k]];
                        if (nr < c->dense_rows)
                            dmask |= 1ull << nr;
                        else
                            c->col_rows[wp++] = nr - c->dense_rows;
                    }
                    c->dense_cols[j] = dmask;
                }
            },
            &cctx);
    } else {
        size_t cp = 0;
        for (uint32_t j = 0; j < final_cols; ++j) {
            const uint32_t s = out.col_slot[j];
            M.col_ptr[j] = uint32_t(cp);
            uint64_t dmask = slot_dense ? slot_dense[s] : 0ull;
            const uint32_t *scols = arena + slots[s].off;
            const uint32_t slen = slots[s].len;
            for (uint32_t k = 0; k < slen; ++k) {
                const uint32_t nr = row_remap[scols[k]];
                if (nr < dense_rows)
                    dmask |= 1ull << nr;
                else
                    M.col_rows[cp++] = nr - dense_rows;
            }
            M.dense_cols[j] = dmask;
        }
        M.col_ptr[final_cols] = uint32_t(cp);
        SBN4_INVARIANT(cp == sparse_nnz, "filter: CSC sparse_nnz mismatch");
    }

    M.row_ptr[0] = 0;
    for (uint32_t i = 0; i < sparse_rows; ++i) M.row_ptr[i + 1u] = M.row_ptr[i] + active_row_list[extra_d + i].deg;
    SBN4_INVARIANT(M.row_ptr[sparse_rows] == sparse_nnz, "filter: CSR sparse_nnz mismatch");

    // Zero-atomic exact-order parallel CSC -> CSR transpose (preserves ascending column order per row!)
    if (sparse_nnz > 0) {
        const size_t t_off_bytes = size_t(nw_team) * size_t(sparse_rows) * sizeof(uint32_t);
        if (nw_team > 1u && sparse_nnz >= 65536u && scratch.room() >= t_off_bytes + 4096u) {
            frame_scope tr_sc(scratch);
            uint32_t *t_off = scratch.take<uint32_t>(size_t(nw_team) * size_t(sparse_rows));
            struct tr_ctx_t {
                uint32_t final_cols, sparse_rows;
                const uint32_t *col_ptr, *col_rows, *row_ptr;
                uint32_t *t_off, *row_cols;
            } tctx{final_cols, sparse_rows, M.col_ptr, M.col_rows, M.row_ptr, t_off, M.row_cols};
            // Phase 1: per-thread private row counts
            team_run(
                tv,
                [](void *vp, unsigned rank, unsigned width) {
                    auto *c = static_cast<tr_ctx_t *>(vp);
                    uint32_t *cnt = c->t_off + size_t(rank) * size_t(c->sparse_rows);
                    std::memset(cnt, 0, size_t(c->sparse_rows) * sizeof(uint32_t));
                    const uint32_t beg = uint32_t((size_t(c->final_cols) * rank) / width);
                    const uint32_t end = uint32_t((size_t(c->final_cols) * (rank + 1u)) / width);
                    for (uint32_t j = beg; j < end; ++j) {
                        for (uint32_t k = c->col_ptr[j]; k < c->col_ptr[j + 1u]; ++k) ++cnt[c->col_rows[k]];
                    }
                },
                &tctx);
            // Phase 2: parallel exclusive prefix sum per row across threads
            team_run(
                tv,
                [](void *vp, unsigned rank, unsigned width) {
                    auto *c = static_cast<tr_ctx_t *>(vp);
                    const uint32_t r0 = uint32_t((size_t(c->sparse_rows) * rank) / width);
                    const uint32_t r1 = uint32_t((size_t(c->sparse_rows) * (rank + 1u)) / width);
                    for (uint32_t sr = r0; sr < r1; ++sr) {
                        uint32_t acc = c->row_ptr[sr];
                        for (unsigned t = 0; t < width; ++t) {
                            uint32_t &cell = c->t_off[size_t(t) * size_t(c->sparse_rows) + sr];
                            const uint32_t v = cell;
                            cell = acc;
                            acc += v;
                        }
                    }
                },
                &tctx);
            // Phase 3: lock-free exact ascending-column scatter
            team_run(
                tv,
                [](void *vp, unsigned rank, unsigned width) {
                    auto *c = static_cast<tr_ctx_t *>(vp);
                    uint32_t *cur = c->t_off + size_t(rank) * size_t(c->sparse_rows);
                    const uint32_t beg = uint32_t((size_t(c->final_cols) * rank) / width);
                    const uint32_t end = uint32_t((size_t(c->final_cols) * (rank + 1u)) / width);
                    for (uint32_t j = beg; j < end; ++j) {
                        for (uint32_t k = c->col_ptr[j]; k < c->col_ptr[j + 1u]; ++k) {
                            c->row_cols[cur[c->col_rows[k]]++] = j;
                        }
                    }
                },
                &tctx);
        } else {
            uint32_t *row_cur = scratch.take<uint32_t>(sparse_rows);
            std::memcpy(row_cur, M.row_ptr, size_t(sparse_rows) * sizeof(uint32_t));
            for (uint32_t j = 0; j < final_cols; ++j) {
                for (uint32_t k = M.col_ptr[j]; k < M.col_ptr[j + 1u]; ++k) {
                    const uint32_t sr = M.col_rows[k];
                    M.row_cols[row_cur[sr]++] = j;
                }
            }
        }
    }

    return ok_status();
}

}  // namespace

// ============================================================================
// SIQS relation_source_view filter (backward compatible + parallel radix sort)
// ============================================================================

void filter_bytes(size_t num_rels, uint32_t fb_size, size_t raw_entries, size_t &persist_bytes,
                  size_t &scratch_bytes) noexcept {
    const size_t R = num_rels ? num_rels : 1u;
    const size_t F = size_t(fb_size) + 1u;
    const size_t E = raw_entries > R * 16u ? raw_entries : R * 16u;
    const size_t S_est = (R < 4u * F + 4096u) ? R : (4u * F + 4096u);
    const size_t max_lp_cols = R + (R >> 1) + 64u;
    const size_t max_cols = F + max_lp_cols;
    const size_t persist_nnz = S_est * 72u + 65536u;
    const size_t merge_nnz = S_est * 128u + 65536u;
    const size_t max_hist = S_est * 8u + 4096u;

    persist_bytes = S_est * sizeof(uint32_t) * 2u + max_hist * sizeof(merge_op) + S_est * sizeof(uint64_t) +
                    (S_est + F + 1u) * sizeof(uint32_t) + (S_est + 1u) * sizeof(uint32_t) +
                    2u * persist_nnz * sizeof(uint32_t) + 131072u;

    const size_t base_scratch = (E + R * 16u) * sizeof(uint32_t) + E * sizeof(uint32_t) +
                                R * (sizeof(uint32_t) * 5u + sizeof(uint64_t) * 3u + 2u + sizeof(hash_rel)) +
                                max_cols * sizeof(uint32_t) * 3u;
    const size_t step2_peak = R * 6u * sizeof(lp_entry) + 65536u;  // includes parallel radix tmp
    const size_t step5_peak = S_est * (sizeof(uint32_t) * 3u + sizeof(uint64_t) + 1u) +
                              merge_nnz * sizeof(uint32_t) + max_hist * sizeof(merge_op) +
                              max_cols * (sizeof(uint32_t) * 22u + sizeof(uint16_t) + 1u + sizeof(col_deg_pair)) +
                              393216u;
    scratch_bytes = base_scratch + (step2_peak > step5_peak ? step2_peak : step5_peak) + 262144u;
}

status filter_run(const relation_source_view &src, const filter_params &params, frame &persist, frame &scratch,
                  filter_result &out) noexcept {
    return filter_run_mt(src, params, team_view{}, persist, scratch, out);
}

status filter_run_mt(const relation_source_view &src, const filter_params &params, const team_view &tv, frame &persist,
                     frame &scratch, filter_result &out) noexcept {
    out = {};
    if (src.num_rels == 0 || src.fb_size == 0) return ok_status();

    const size_t R = src.num_rels;
    const uint32_t fb_cols = src.fb_size + 1u;  // col 0 = sign (-1), col 1..fb_size = FB primes

    frame_scope sc(scratch);

    size_t raw_fb_total = 0;
    for (size_t r = 0; r < R; ++r) raw_fb_total += src.rels[r].fb_count + 16u;

    uint32_t *odd_fb_ptr = scratch.take<uint32_t>(R + 1u);
    uint32_t *odd_fb_data = scratch.take<uint32_t>(raw_fb_total + 16u);
    uint64_t *odd_lp = scratch.take<uint64_t>(R * max_relation_lps);
    uint8_t *odd_nlp = scratch.take<uint8_t>(R);
    uint8_t *alive = scratch.take<uint8_t>(R);
    hash_rel *hlist = scratch.take<hash_rel>(R);

    uint32_t tmp_cols[512];
    uint32_t extra_fb[64];

    // Step 1: Canonicalize each relation to sorted odd-parity FB columns + odd-parity LPs, and hash.
    size_t odd_fb_used = 0;
    for (size_t r = 0; r < R; ++r) {
        const relation_rec &rel = src.rels[r];
        size_t m = 0;
        if (rel.neg) tmp_cols[m++] = 0u;
        const uint32_t *fsrc = src.fb_ids + rel.fb_offset;
        for (uint16_t k = 0; k < rel.fb_count && m < 512u; ++k) tmp_cols[m++] = 1u + fsrc[k];
        if (src.extra_fb_cb) {
            const size_t ne = src.extra_fb_cb(src.extra_fb_ctx, r, extra_fb, 64u);
            for (size_t k = 0; k < ne && m < 512u; ++k) tmp_cols[m++] = 1u + extra_fb[k];
        }
        algo::sort(tmp_cols, tmp_cols + m);

        odd_fb_ptr[r] = uint32_t(odd_fb_used);
        uint64_t h = 0xcbf29ce484222325ull;
        for (size_t i = 0; i < m;) {
            size_t j = i + 1u;
            while (j < m && tmp_cols[j] == tmp_cols[i]) ++j;
            if ((j - i) & 1u) {
                odd_fb_data[odd_fb_used++] = tmp_cols[i];
                h = hash_mix(h, tmp_cols[i]);
            }
            i = j;
        }

        uint64_t lps[max_relation_lps];
        uint8_t nl = rel.num_lp <= max_relation_lps ? rel.num_lp : uint8_t(max_relation_lps);
        for (uint8_t k = 0; k < nl; ++k) lps[k] = rel.lp[k];
        algo::sort(lps, lps + nl);
        uint8_t ol = 0;
        for (uint8_t i = 0; i < nl;) {
            uint8_t j = uint8_t(i + 1u);
            while (j < nl && lps[j] == lps[i]) ++j;
            if ((j - i) & 1u) {
                odd_lp[r * max_relation_lps + ol] = lps[i];
                h = hash_mix(h, lps[i] ^ 0x5555555555555555ull);
                ++ol;
            }
            i = j;
        }
        odd_nlp[r] = ol;
        alive[r] = 1u;
        hlist[r] = {h, uint32_t(r)};
    }
    odd_fb_ptr[R] = uint32_t(odd_fb_used);

    // Parallel radix-partitioned dedup sort
    parallel_radix_sort(hlist, R, [](const hash_rel &x) noexcept { return x.h; }, tv, scratch);

    uint32_t unique_rels = 0;
    for (size_t i = 0; i < R;) {
        size_t j = i + 1u;
        while (j < R && hlist[j].h == hlist[i].h) ++j;
        for (size_t a = i; a < j; ++a) {
            const uint32_t ra = hlist[a].rel;
            if (!alive[ra]) continue;
            ++unique_rels;
            const uint32_t la = odd_fb_ptr[ra + 1u] - odd_fb_ptr[ra];
            const uint8_t nla = odd_nlp[ra];
            for (size_t b = a + 1u; b < j; ++b) {
                const uint32_t rb = hlist[b].rel;
                if (!alive[rb]) continue;
                const uint32_t lb = odd_fb_ptr[rb + 1u] - odd_fb_ptr[rb];
                if (la != lb || nla != odd_nlp[rb]) continue;
                bool eq = true;
                for (uint8_t k = 0; k < nla; ++k) {
                    if (odd_lp[ra * max_relation_lps + k] != odd_lp[rb * max_relation_lps + k]) {
                        eq = false;
                        break;
                    }
                }
                if (eq && la > 0 &&
                    std::memcmp(odd_fb_data + odd_fb_ptr[ra], odd_fb_data + odd_fb_ptr[rb], la * sizeof(uint32_t)) != 0)
                    eq = false;
                if (eq) alive[rb] = 0u;
            }
        }
        i = j;
    }
    out.unique_rels = unique_rels;

    // Step 2: Pass-1 Large-Prime singleton elimination & dense LP column ID assignment.
    size_t lp_total = 0;
    for (size_t r = 0; r < R; ++r)
        if (alive[r]) lp_total += odd_nlp[r];

    uint32_t *rel_lp_col = scratch.take<uint32_t>(R * max_relation_lps);
    uint32_t num_lp_cols = 0;
    {
        frame_scope lp_sc(scratch);
        lp_entry *lp_list = scratch.take<lp_entry>(lp_total ? lp_total : 1u);
        size_t lp_pos = 0;
        for (size_t r = 0; r < R; ++r) {
            if (!alive[r]) continue;
            for (uint8_t k = 0; k < odd_nlp[r]; ++k) {
                lp_list[lp_pos++] = {odd_lp[r * max_relation_lps + k], uint32_t(r), k};
            }
        }
        parallel_radix_sort(lp_list, lp_pos, [](const lp_entry &x) noexcept { return x.lp; }, tv, scratch);

        for (size_t i = 0; i < lp_pos;) {
            size_t j = i + 1u;
            while (j < lp_pos && lp_list[j].lp == lp_list[i].lp) ++j;
            if (j - i == 1u) {
                alive[lp_list[i].rel] = 0u;
            } else {
                const uint32_t cid = fb_cols + num_lp_cols++;
                for (size_t k = i; k < j; ++k) rel_lp_col[lp_list[k].rel * max_relation_lps + lp_list[k].slot] = cid;
            }
            i = j;
        }
    }

    const uint32_t total_cols = fb_cols + num_lp_cols;

    // Step 3: Build compact CSR of alive relations and peel ALL singletons iteratively via col_xor.
    size_t alive_rels = 0;
    size_t alive_entries = 0;
    for (size_t r = 0; r < R; ++r) {
        if (!alive[r]) continue;
        ++alive_rels;
        alive_entries += (odd_fb_ptr[r + 1u] - odd_fb_ptr[r]) + odd_nlp[r];
    }

    uint32_t *rel_ptr = scratch.take<uint32_t>(R + 1u);
    uint32_t *rel_cols = scratch.take<uint32_t>(alive_entries ? alive_entries : 1u);
    uint32_t *col_deg = scratch.take<uint32_t>(total_cols);
    uint32_t *col_xor = scratch.take<uint32_t>(total_cols);
    std::memset(col_deg, 0, size_t(total_cols) * sizeof(uint32_t));
    std::memset(col_xor, 0, size_t(total_cols) * sizeof(uint32_t));

    size_t rp = 0;
    for (size_t r = 0; r < R; ++r) {
        rel_ptr[r] = uint32_t(rp);
        if (!alive[r]) continue;
        const uint32_t f0 = odd_fb_ptr[r], f1 = odd_fb_ptr[r + 1u];
        for (uint32_t k = f0; k < f1; ++k) {
            const uint32_t c = odd_fb_data[k];
            rel_cols[rp++] = c;
            ++col_deg[c];
            col_xor[c] ^= uint32_t(r);
        }
        for (uint8_t k = 0; k < odd_nlp[r]; ++k) {
            const uint32_t c = rel_lp_col[r * max_relation_lps + k];
            rel_cols[rp++] = c;
            ++col_deg[c];
            col_xor[c] ^= uint32_t(r);
        }
        if (odd_nlp[r] > 1u) {
            uint32_t *lstart = rel_cols + rp - odd_nlp[r];
            algo::sort(lstart, rel_cols + rp);
        }
    }
    rel_ptr[R] = uint32_t(rp);

    uint32_t *queue = scratch.take<uint32_t>(total_cols);
    size_t qh = 0, qt = 0;
    for (uint32_t c = 0; c < total_cols; ++c) {
        if (col_deg[c] == 1u) queue[qt++] = c;
    }

    while (qh < qt) {
        const uint32_t c = queue[qh++];
        if (col_deg[c] != 1u) continue;
        const uint32_t r = col_xor[c];
        if (!alive[r]) continue;
        alive[r] = 0u;
        --alive_rels;
        for (uint32_t k = rel_ptr[r]; k < rel_ptr[r + 1u]; ++k) {
            const uint32_t c2 = rel_cols[k];
            col_xor[c2] ^= r;
            if (--col_deg[c2] == 1u) queue[qt++] = c2;
        }
    }

    uint32_t alive_cols = 0;
    for (uint32_t c = 0; c < total_cols; ++c) {
        if (col_deg[c] >= 2u) ++alive_cols;
    }

    return filter_prune_merge_pack(R, total_cols, fb_cols, 0u, nullptr, alive, rel_ptr, rel_cols, col_deg, col_xor,
                                   alive_rels, alive_cols, params, tv, persist, scratch, out);
}

// ============================================================================
// GNFS / Canonical 64-bit Ideal Stream Filter
//   Step 1:  Parallel 64-bit hash + parallel exact dedup
//   Step 2A: Parallel cache-line-blocked 2-bit Counting Bloom singleton peeling (<= 64/128 MiB, 0 false negatives)
//   Step 2B: Lock-free parallel open-addressing hash table compaction on Bloom-surviving relations only
//   Step 3:  Exact O(nnz) XOR-trick singleton peeling (removes remaining <1% Bloom FPs)
//   Step 4-6: Parallel 2-clique pruning + Zero-tombstone Markowitz merge + Parallel CSC/CSR pack
// ============================================================================

namespace {

status filter_ideals_xor_peel_and_pack(size_t R, uint32_t total_cols, uint32_t num_fixed_dense,
                                       const uint64_t *rel_dense, uint8_t *alive, uint32_t *rel_ptr, uint32_t *rel_cols,
                                       const filter_params &params, const team_view &tv, frame &persist, frame &scratch,
                                       filter_result &out) noexcept {
    if (total_cols == 0u) {
        out.enough_relations = false;
        return ok_status();
    }

    // Step 3: Iterative singleton peeling via O(nnz) XOR-trick (parallel degree/XOR initialization)
    uint32_t *col_deg = scratch.take<uint32_t>(total_cols);
    uint32_t *col_xor = scratch.take<uint32_t>(total_cols);
    parallel_memset(col_deg, 0, size_t(total_cols) * sizeof(uint32_t), tv);
    parallel_memset(col_xor, 0, size_t(total_cols) * sizeof(uint32_t), tv);

    const unsigned nw_s3 = (tv.t != nullptr && tv.width > 1u && R >= 8192u) ? tv.width : 1u;
    size_t alive_rels = 0;
    if (nw_s3 > 1u) {
        size_t rank_alive[team_max_width]{};
        struct s3ctx_t {
            size_t R;
            const uint8_t *alive;
            const uint32_t *rel_ptr, *rel_cols;
            uint32_t *col_deg, *col_xor;
            size_t *rank_alive;
        } s3ctx{R, alive, rel_ptr, rel_cols, col_deg, col_xor, rank_alive};
        team_run(
            tv,
            [](void *vp, unsigned rank, unsigned width) {
                auto *c = static_cast<s3ctx_t *>(vp);
                const size_t beg = (c->R * rank) / width;
                const size_t end = (c->R * (rank + 1u)) / width;
                // 12 KiB L1-resident direct-mapped combiner eliminates 16-core atomic bouncing on small primes!
                struct wc_t {
                    uint32_t col, deg, x;
                };
                wc_t wc[1024];
                for (unsigned j = 0u; j < 1024u; ++j) wc[j].col = kNil;
                size_t la = 0;
                for (size_t r = beg; r < end; ++r) {
                    if (!c->alive[r]) continue;
                    ++la;
                    const uint32_t k0 = c->rel_ptr[r], k1 = c->rel_ptr[r + 1u];
                    for (uint32_t k = k0; k < k1; ++k) {
                        const uint32_t col = c->rel_cols[k];
                        const unsigned h = (col * 2654435761u) >> 22u;
                        if (wc[h].col == col) {
                            ++wc[h].deg;
                            wc[h].x ^= uint32_t(r);
                        } else {
                            if (wc[h].col != kNil) {
                                __atomic_fetch_add(&c->col_deg[wc[h].col], wc[h].deg, __ATOMIC_RELAXED);
                                __atomic_fetch_xor(&c->col_xor[wc[h].col], wc[h].x, __ATOMIC_RELAXED);
                            }
                            wc[h] = {col, 1u, uint32_t(r)};
                        }
                    }
                }
                for (unsigned j = 0u; j < 1024u; ++j) {
                    if (wc[j].col != kNil) {
                        __atomic_fetch_add(&c->col_deg[wc[j].col], wc[j].deg, __ATOMIC_RELAXED);
                        __atomic_fetch_xor(&c->col_xor[wc[j].col], wc[j].x, __ATOMIC_RELAXED);
                    }
                }
                c->rank_alive[rank] = la;
            },
            &s3ctx);
        for (unsigned t = 0; t < nw_s3; ++t) alive_rels += rank_alive[t];
    } else {
        for (size_t r = 0; r < R; ++r) {
            if (!alive[r]) continue;
            ++alive_rels;
            for (uint32_t k = rel_ptr[r]; k < rel_ptr[r + 1u]; ++k) {
                const uint32_t c = rel_cols[k];
                ++col_deg[c];
                col_xor[c] ^= uint32_t(r);
            }
        }
    }

    {
        frame_scope qsc(scratch);
        uint32_t *queue = scratch.take<uint32_t>(total_cols);
        size_t qh = 0, qt = 0;
        for (uint32_t c = 0; c < total_cols; ++c) {
            if (col_deg[c] == 1u) queue[qt++] = c;
        }
        while (qh < qt) {
            const uint32_t c = queue[qh++];
            if (col_deg[c] != 1u) continue;
            const uint32_t r = col_xor[c];
            if (!alive[r]) continue;
            alive[r] = 0u;
            --alive_rels;
            for (uint32_t k = rel_ptr[r]; k < rel_ptr[r + 1u]; ++k) {
                const uint32_t c2 = rel_cols[k];
                col_xor[c2] ^= r;
                if (--col_deg[c2] == 1u) queue[qt++] = c2;
            }
        }
    }

    uint32_t alive_cols = 0;
    for (uint32_t c = 0; c < total_cols; ++c) {
        if (col_deg[c] >= 2u) ++alive_cols;
    }

    // Notice: in GNFS unified ideal space, ALL columns are treated uniformly in Pass 5b (lp_col_start = total_cols),
    // with k = 2 always eliminating degree-2 chains unconditionally and k = 3..max_merge_deg guarded by target_avg_weight!
    return filter_prune_merge_pack(R, total_cols, total_cols, num_fixed_dense, rel_dense, alive, rel_ptr, rel_cols,
                                   col_deg, col_xor, alive_rels, alive_cols, params, tv, persist, scratch, out);
}

inline bool ht_insert_one_st(ideal_ht_slot *ht, size_t ht_mask, size_t max_load, size_t &n_unique, uint64_t id,
                             size_t slot) noexcept {
    for (;;) {
        const uint32_t d = ht[slot].deg;
        if (d == 0u) {
            if (n_unique >= max_load) return false;
            ht[slot].id = id;
            ht[slot].cid = kNil;
            ht[slot].deg = 2u;  // seen once
            ++n_unique;
            return true;
        }
        if (ht[slot].id == id) {
            ht[slot].deg = 3u;  // seen >= 2 (saturated)
            return true;
        }
        slot = (slot + 1u) & ht_mask;
    }
}

inline bool ht_insert_one_mt(ideal_ht_slot *ht, size_t ht_mask, size_t max_load, std::atomic<size_t> &n_unique,
                             std::atomic<bool> &grow_flag, uint64_t id, size_t slot) noexcept {
    for (;;) {
        const uint32_t d = __atomic_load_n(&ht[slot].deg, __ATOMIC_ACQUIRE);
        if (d == 3u) {
            if (ht[slot].id == id) return true;
            slot = (slot + 1u) & ht_mask;
            continue;
        }
        if (d == 2u) {
            if (ht[slot].id == id) {
                __atomic_store_n(&ht[slot].deg, 3u, __ATOMIC_RELAXED);
                return true;
            }
            slot = (slot + 1u) & ht_mask;
            continue;
        }
        if (d == 0u) {
            uint32_t exp = 0u;
            if (__atomic_compare_exchange_n(&ht[slot].deg, &exp, 1u, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                ht[slot].id = id;
                ht[slot].cid = kNil;
                __atomic_store_n(&ht[slot].deg, 2u, __ATOMIC_RELEASE);
                if (n_unique.fetch_add(1u, std::memory_order_relaxed) + 1u >= max_load) {
                    grow_flag.store(true, std::memory_order_relaxed);
                    return false;
                }
                return true;
            }
            continue;
        }
        machine::pause();
    }
}

uint32_t ht_assign_cids(ideal_ht_slot *ht, size_t ht_cap, const team_view &tv) noexcept {
    const unsigned nw = (tv.t != nullptr && tv.width > 1u && ht_cap >= 65536u) ? tv.width : 1u;
    if (nw == 1u) {
        uint32_t total = 0;
        for (size_t i = 0; i < ht_cap; ++i) {
            if (ht[i].deg == 3u) ht[i].cid = total++;
        }
        return total;
    }
    uint32_t counts[team_max_width]{};
    uint32_t offs[team_max_width]{};
    struct cctx_t {
        ideal_ht_slot *ht;
        size_t ht_cap;
        uint32_t *counts;
        const uint32_t *offs;
    } cctx{ht, ht_cap, counts, offs};
    team_run(
        tv,
        [](void *vp, unsigned rank, unsigned width) {
            auto *c = static_cast<cctx_t *>(vp);
            const size_t lo = (c->ht_cap * rank) / width;
            const size_t hi = (c->ht_cap * (rank + 1u)) / width;
            uint32_t cnt = 0;
            for (size_t i = lo; i < hi; ++i) cnt += (c->ht[i].deg == 3u);
            c->counts[rank] = cnt;
        },
        &cctx);
    uint32_t total = 0;
    for (unsigned r = 0; r < nw; ++r) {
        offs[r] = total;
        total += counts[r];
    }
    team_run(
        tv,
        [](void *vp, unsigned rank, unsigned width) {
            auto *c = static_cast<cctx_t *>(vp);
            const size_t lo = (c->ht_cap * rank) / width;
            const size_t hi = (c->ht_cap * (rank + 1u)) / width;
            uint32_t cid = c->offs[rank];
            for (size_t i = lo; i < hi; ++i) {
                if (c->ht[i].deg == 3u) c->ht[i].cid = cid++;
            }
        },
        &cctx);
    return total;
}

}  // namespace

void filter_ideals_bytes(size_t num_rels, size_t total_entries, size_t est_surv_slots, size_t &persist_bytes,
                         size_t &scratch_bytes) noexcept {
    const size_t R = num_rels ? num_rels : 1u;
    const size_t E = total_entries > R * 8u ? total_entries : R * 8u;
    const size_t S_est = est_surv_slots > 0 ? est_surv_slots : R;
    // After 2-bit Counting Bloom singleton peeling, surviving relations <= ~S_est and surviving ideals <= ~2*S_est.
    const size_t surv_E_cap = S_est * 44u + 65536u;
    const size_t surv_E = (E < surv_E_cap) ? E : surv_E_cap;
    const size_t max_cols = S_est * 2u + 8192u;
    const size_t persist_nnz = S_est * 84u + 65536u;
    const size_t merge_nnz = S_est * 72u + 65536u;
    const size_t max_hist = S_est * 8u + 4096u;

    persist_bytes = S_est * sizeof(uint32_t) * 2u + max_hist * sizeof(merge_op) + S_est * sizeof(uint64_t) +
                    (S_est + 65u) * sizeof(uint32_t) + (S_est + 1u) * sizeof(uint32_t) +
                    2u * persist_nnz * sizeof(uint32_t) + 262144u;

    // Step 1 peak: alive[R] + hash_rel[R] + parallel_radix_sort tmp[R]
    const size_t step1_peak = R * (sizeof(hash_rel) * 2u + 1u) + 524288u;
    // Step 2A peak: alive[R] + cache-line-blocked 2-bit Counting Bloom (<= 64 MiB for R <= 32M, <= 128 MiB for R > 32M)
    size_t bloom_bits = 65536u;
    const size_t max_bloom_bits = (R > 32000000u) ? (512ull << 20) : (256ull << 20);
    while (bloom_bits < R * 16u && bloom_bits < max_bloom_bits) bloom_bits <<= 1u;
    const size_t step2a_peak = R + (bloom_bits >> 2u) + 524288u;
    // Step 2B peak: alive[R] + rel_ptr[R+1] + rel_cols[surv_E] + open-addressing hash table
    size_t ht_cap = 4096u;
    const size_t ht_want = (surv_E * 2u < S_est * 8u + 8192u) ? (surv_E * 2u + 64u) : (S_est * 8u + 8192u);
    while (ht_cap < ht_want) ht_cap <<= 1u;
    const size_t step2b_peak = R * (sizeof(uint32_t) + 1u) + surv_E * sizeof(uint32_t) +
                               ht_cap * sizeof(ideal_ht_slot) + 524288u;
    // Step 5 peak: alive + rel_ptr + rel_cols[surv_E] + tight arena + 64B inline tracked vectors + Bucket PQ + hist
    const size_t step5_peak = surv_E * sizeof(uint32_t) + R * (sizeof(uint32_t) + 1u) +
                              S_est * (sizeof(uint32_t) * 3u + sizeof(uint64_t) * 2u + 1u) +
                              merge_nnz * sizeof(uint32_t) + max_hist * sizeof(merge_op) +
                              max_cols * (sizeof(uint32_t) * 22u + sizeof(uint16_t) + 1u + sizeof(col_deg_pair)) +
                              655360u;
    size_t peak = step1_peak;
    if (step2a_peak > peak) peak = step2a_peak;
    if (step2b_peak > peak) peak = step2b_peak;
    if (step5_peak > peak) peak = step5_peak;
    scratch_bytes = peak + 524288u;
}

status filter_run_ideals(const ideal_source_view &src, const filter_params &params, const team_view &tv, frame &persist,
                         frame &scratch, filter_result &out) noexcept {
    out = {};
    if (src.num_rels == 0) return ok_status();
    const size_t R = src.num_rels;
    const uint32_t num_fixed_dense = src.num_fixed_dense <= 64u ? src.num_fixed_dense : 64u;
    const uint64_t dense_mask = (num_fixed_dense >= 64u) ? ~uint64_t(0) : ((1ull << num_fixed_dense) - 1ull);
    const unsigned nw = (tv.t != nullptr && tv.width > 1u && R >= 4096u) ? tv.width : 1u;

    frame_scope sc(scratch);

    uint8_t *alive = scratch.take<uint8_t>(R);

    // Step 1: Parallel hash + parallel radix sort + parallel exact dedup of identical canonical ideal vectors
    size_t alive_cnt = 0;
    {
        frame_scope hsc(scratch);
        hash_rel *hlist = scratch.take<hash_rel>(R);
        if (nw == 1u) {
            for (size_t r = 0; r < R; ++r) {
                alive[r] = 1u;
                uint64_t h = 0xcbf29ce484222325ull;
                const uint64_t *cols = src.col_ids + src.rel_off[r];
                const uint16_t len = src.rel_len[r];
                for (uint16_t k = 0; k < len; ++k) h = hash_mix(h, cols[k]);
                if (src.rel_dense && num_fixed_dense) h = hash_mix(h, src.rel_dense[r] & dense_mask);
                hlist[r] = {h, uint32_t(r)};
            }
        } else {
            struct hctx_t {
                const ideal_source_view *src;
                uint8_t *alive;
                hash_rel *hlist;
                uint64_t dense_mask;
                uint32_t num_fixed_dense;
            } hctx{&src, alive, hlist, dense_mask, num_fixed_dense};
            team_run(
                tv,
                [](void *vp, unsigned rank, unsigned width) {
                    auto *c = static_cast<hctx_t *>(vp);
                    const size_t beg = (c->src->num_rels * rank) / width;
                    const size_t end = (c->src->num_rels * (rank + 1u)) / width;
                    for (size_t r = beg; r < end; ++r) {
                        c->alive[r] = 1u;
                        uint64_t h = 0xcbf29ce484222325ull;
                        const uint64_t *cols = c->src->col_ids + c->src->rel_off[r];
                        const uint16_t len = c->src->rel_len[r];
                        for (uint16_t k = 0; k < len; ++k) h = hash_mix(h, cols[k]);
                        if (c->src->rel_dense && c->num_fixed_dense)
                            h = hash_mix(h, c->src->rel_dense[r] & c->dense_mask);
                        c->hlist[r] = {h, uint32_t(r)};
                    }
                },
                &hctx);
        }

        parallel_radix_sort(hlist, R, [](const hash_rel &x) noexcept { return x.h; }, tv, scratch);

        uint32_t unique_rels = 0;
        if (nw == 1u || R < 16384u) {
            for (size_t i = 0; i < R;) {
                size_t j = i + 1u;
                while (j < R && hlist[j].h == hlist[i].h) ++j;
                for (size_t a = i; a < j; ++a) {
                    const uint32_t ra = hlist[a].rel;
                    if (!alive[ra]) continue;
                    ++unique_rels;
                    const uint16_t la = src.rel_len[ra];
                    const uint64_t qa = (src.rel_dense && num_fixed_dense) ? (src.rel_dense[ra] & dense_mask) : 0ull;
                    for (size_t b = a + 1u; b < j; ++b) {
                        const uint32_t rb = hlist[b].rel;
                        if (!alive[rb]) continue;
                        if (la != src.rel_len[rb]) continue;
                        const uint64_t qb =
                            (src.rel_dense && num_fixed_dense) ? (src.rel_dense[rb] & dense_mask) : 0ull;
                        if (qa != qb) continue;
                        if (la == 0u || std::memcmp(src.col_ids + src.rel_off[ra], src.col_ids + src.rel_off[rb],
                                                    size_t(la) * sizeof(uint64_t)) == 0) {
                            alive[rb] = 0u;
                        }
                    }
                }
                i = j;
            }
        } else {
            uint32_t rank_uniq[team_max_width]{};
            struct dctx_t {
                const ideal_source_view *src;
                const hash_rel *hlist;
                uint8_t *alive;
                uint32_t *rank_uniq;
                uint64_t dense_mask;
                uint32_t num_fixed_dense;
            } dctx{&src, hlist, alive, rank_uniq, dense_mask, num_fixed_dense};
            team_run(
                tv,
                [](void *vp, unsigned rank, unsigned width) {
                    auto *c = static_cast<dctx_t *>(vp);
                    const size_t Rn = c->src->num_rels;
                    size_t beg = (Rn * rank) / width;
                    size_t end = (Rn * (rank + 1u)) / width;
                    if (rank > 0u) {
                        while (beg < Rn && c->hlist[beg].h == c->hlist[beg - 1u].h) ++beg;
                    }
                    if (rank + 1u < width) {
                        while (end < Rn && c->hlist[end].h == c->hlist[end - 1u].h) ++end;
                    }
                    uint32_t lu = 0;
                    for (size_t i = beg; i < end;) {
                        size_t j = i + 1u;
                        while (j < end && c->hlist[j].h == c->hlist[i].h) ++j;
                        if (j - i == 1u) {
                            ++lu;
                            i = j;
                            continue;
                        }
                        for (size_t a = i; a < j; ++a) {
                            const uint32_t ra = c->hlist[a].rel;
                            if (!c->alive[ra]) continue;
                            ++lu;
                            const uint16_t la = c->src->rel_len[ra];
                            const uint64_t qa = (c->src->rel_dense && c->num_fixed_dense)
                                                    ? (c->src->rel_dense[ra] & c->dense_mask)
                                                    : 0ull;
                            for (size_t b = a + 1u; b < j; ++b) {
                                const uint32_t rb = c->hlist[b].rel;
                                if (!c->alive[rb]) continue;
                                if (la != c->src->rel_len[rb]) continue;
                                const uint64_t qb = (c->src->rel_dense && c->num_fixed_dense)
                                                        ? (c->src->rel_dense[rb] & c->dense_mask)
                                                        : 0ull;
                                if (qa != qb) continue;
                                if (la == 0u || std::memcmp(c->src->col_ids + c->src->rel_off[ra],
                                                            c->src->col_ids + c->src->rel_off[rb],
                                                            size_t(la) * sizeof(uint64_t)) == 0) {
                                    c->alive[rb] = 0u;
                                }
                            }
                        }
                        i = j;
                    }
                    c->rank_uniq[rank] = lu;
                },
                &dctx);
            for (unsigned t = 0; t < nw; ++t) unique_rels += rank_uniq[t];
        }
        out.unique_rels = unique_rels;
        alive_cnt = unique_rels;
    }

    if (alive_cnt == 0u) {
        out.enough_relations = false;
        return ok_status();
    }

    // Step 2A: Parallel cache-line-blocked 1-hash 2-bit Counting Bloom singleton peeling (<= 64/128 MiB, 0 FNs).
    // Both 2-bit probes hit the SAME 64-byte cache line; per-relation batch prefetching hides DRAM latency!
    if (alive_cnt >= 64u) {
        frame_scope bsc(scratch);
        size_t bloom_bits = 65536u;
        const size_t max_bloom_bits = (R > 32000000u) ? (512ull << 20) : (256ull << 20);
        while (bloom_bits < alive_cnt * 16u && bloom_bits < max_bloom_bits) bloom_bits <<= 1u;
        while (bloom_bits > 65536u && (bloom_bits >> 2u) + 65536u > scratch.room()) bloom_bits >>= 1u;
        if ((bloom_bits >> 2u) + 4096u <= scratch.room()) {
            const size_t bloom_blocks = bloom_bits >> 8u;
            const size_t blk_mask = bloom_blocks - 1u;
            bloom_block *bloom = scratch.take<bloom_block>(bloom_blocks);
            size_t rank_killed[team_max_width]{};

            for (unsigned round = 0; round < 6u && alive_cnt >= 64u; ++round) {
                parallel_memset(bloom, 0, bloom_blocks * sizeof(bloom_block), tv);
                const uint64_t salt = (uint64_t(round) + 1ull) * 0x9e3779b97f4a7c15ull;

                size_t killed = 0;
                if (nw == 1u) {
                    uint64_t hs[64];
                    for (size_t r = 0; r < R; ++r) {
                        if (!alive[r]) continue;
                        const uint64_t *cols = src.col_ids + src.rel_off[r];
                        const uint16_t len = src.rel_len[r];
                        const uint16_t npf = len <= 64u ? len : 64u;
                        for (uint16_t k = 0; k < npf; ++k) {
                            const uint64_t h = bloom_h1(cols[k] ^ salt);
                            hs[k] = h;
                            __builtin_prefetch(&bloom[size_t(h >> 16u) & blk_mask], 0, 1);
                        }
                        for (uint16_t k = 0; k < npf; ++k)
                            bloom_add_block_st(bloom[size_t(hs[k] >> 16u) & blk_mask], hs[k]);
                        for (uint16_t k = npf; k < len; ++k) {
                            const uint64_t h = bloom_h1(cols[k] ^ salt);
                            bloom_add_block_st(bloom[size_t(h >> 16u) & blk_mask], h);
                        }
                    }
                    for (size_t r = 0; r < R; ++r) {
                        if (!alive[r]) continue;
                        const uint64_t *cols = src.col_ids + src.rel_off[r];
                        const uint16_t len = src.rel_len[r];
                        const uint16_t npf = len <= 64u ? len : 64u;
                        for (uint16_t k = 0; k < npf; ++k) {
                            const uint64_t h = bloom_h1(cols[k] ^ salt);
                            hs[k] = h;
                            __builtin_prefetch(&bloom[size_t(h >> 16u) & blk_mask], 0, 1);
                        }
                        bool dead = false;
                        for (uint16_t k = 0; k < npf; ++k) {
                            if (!bloom_has2_block(bloom[size_t(hs[k] >> 16u) & blk_mask], hs[k])) {
                                dead = true;
                                break;
                            }
                        }
                        if (!dead) {
                            for (uint16_t k = npf; k < len; ++k) {
                                const uint64_t h = bloom_h1(cols[k] ^ salt);
                                if (!bloom_has2_block(bloom[size_t(h >> 16u) & blk_mask], h)) {
                                    dead = true;
                                    break;
                                }
                            }
                        }
                        if (dead) {
                            alive[r] = 0u;
                            ++killed;
                        }
                    }
                } else {
                    struct bctx_t {
                        const ideal_source_view *src;
                        uint8_t *alive;
                        bloom_block *bloom;
                        size_t *rank_killed;
                        size_t blk_mask;
                        uint64_t salt;
                    } bctx{&src, alive, bloom, rank_killed, blk_mask, salt};

                    team_run(
                        tv,
                        [](void *vp, unsigned rank, unsigned width) {
                            auto *c = static_cast<bctx_t *>(vp);
                            const size_t beg = (c->src->num_rels * rank) / width;
                            const size_t end = (c->src->num_rels * (rank + 1u)) / width;
                            uint64_t hs[64];
                            for (size_t r = beg; r < end; ++r) {
                                if (!c->alive[r]) continue;
                                const uint64_t *cols = c->src->col_ids + c->src->rel_off[r];
                                const uint16_t len = c->src->rel_len[r];
                                const uint16_t npf = len <= 64u ? len : 64u;
                                for (uint16_t k = 0; k < npf; ++k) {
                                    const uint64_t h = bloom_h1(cols[k] ^ c->salt);
                                    hs[k] = h;
                                    __builtin_prefetch(&c->bloom[size_t(h >> 16u) & c->blk_mask], 0, 1);
                                }
                                for (uint16_t k = 0; k < npf; ++k)
                                    bloom_add_block_mt(c->bloom[size_t(hs[k] >> 16u) & c->blk_mask], hs[k]);
                                for (uint16_t k = npf; k < len; ++k) {
                                    const uint64_t h = bloom_h1(cols[k] ^ c->salt);
                                    bloom_add_block_mt(c->bloom[size_t(h >> 16u) & c->blk_mask], h);
                                }
                            }
                        },
                        &bctx);

                    team_run(
                        tv,
                        [](void *vp, unsigned rank, unsigned width) {
                            auto *c = static_cast<bctx_t *>(vp);
                            const size_t beg = (c->src->num_rels * rank) / width;
                            const size_t end = (c->src->num_rels * (rank + 1u)) / width;
                            size_t lk = 0;
                            uint64_t hs[64];
                            for (size_t r = beg; r < end; ++r) {
                                if (!c->alive[r]) continue;
                                const uint64_t *cols = c->src->col_ids + c->src->rel_off[r];
                                const uint16_t len = c->src->rel_len[r];
                                const uint16_t npf = len <= 64u ? len : 64u;
                                for (uint16_t k = 0; k < npf; ++k) {
                                    const uint64_t h = bloom_h1(cols[k] ^ c->salt);
                                    hs[k] = h;
                                    __builtin_prefetch(&c->bloom[size_t(h >> 16u) & c->blk_mask], 0, 1);
                                }
                                bool dead = false;
                                for (uint16_t k = 0; k < npf; ++k) {
                                    if (!bloom_has2_block(c->bloom[size_t(hs[k] >> 16u) & c->blk_mask], hs[k])) {
                                        dead = true;
                                        break;
                                    }
                                }
                                if (!dead) {
                                    for (uint16_t k = npf; k < len; ++k) {
                                        const uint64_t h = bloom_h1(cols[k] ^ c->salt);
                                        if (!bloom_has2_block(c->bloom[size_t(h >> 16u) & c->blk_mask], h)) {
                                            dead = true;
                                            break;
                                        }
                                    }
                                }
                                if (dead) {
                                    c->alive[r] = 0u;
                                    ++lk;
                                }
                            }
                            c->rank_killed[rank] = lk;
                        },
                        &bctx);
                    for (unsigned t = 0; t < nw; ++t) killed += rank_killed[t];
                }

                const size_t prev_alive = alive_cnt;
                alive_cnt -= killed;
                if (killed == 0u || (round >= 1u && killed * 100u < prev_alive * 2u)) break;
            }
        }
    }

    // Step 2B: Lock-free parallel open-addressing hash table compaction on Bloom-surviving relations ONLY!
    size_t surv_rels = 0;
    size_t surv_entries = 0;
    for (size_t r = 0; r < R; ++r) {
        if (alive[r]) {
            ++surv_rels;
            surv_entries += src.rel_len[r];
        }
    }
    if (surv_rels == 0u || surv_entries == 0u) {
        out.enough_relations = false;
        return ok_status();
    }

    const size_t ptr_cols_need = (R + 1u + surv_entries) * sizeof(uint32_t) + 4096u;
    if (scratch.room() < ptr_cols_need + 65536u) {
        return status{code::insufficient, subject::memory_bytes, 0, ptr_cols_need + 65536u, scratch.room()};
    }

    uint32_t *rel_ptr = scratch.take<uint32_t>(R + 1u);
    uint32_t *rel_cols = scratch.take<uint32_t>(surv_entries);
    uint32_t total_cols = 0;

    {
        size_t ht_cap = 4096u;
        const size_t ht_init = algo::min<size_t>(surv_entries * 2u + 64u, surv_rels * 4u + 4096u);
        while (ht_cap < ht_init) ht_cap <<= 1u;

        for (;;) {
            if (ht_cap * sizeof(ideal_ht_slot) + 4096u > scratch.room()) {
                return status{code::insufficient, subject::memory_bytes, 0, ht_cap * sizeof(ideal_ht_slot) + 4096u,
                              scratch.room()};
            }
            frame_scope htsc(scratch);
            ideal_ht_slot *ht = scratch.take<ideal_ht_slot>(ht_cap);
            parallel_memset(ht, 0, ht_cap * sizeof(ideal_ht_slot), tv);
            const size_t ht_mask = ht_cap - 1u;
            const size_t max_load = (ht_cap * 7u) / 10u;
            bool need_grow = false;

            // Pass 2B-1: Insert surviving ideals (lock-free saturated-deg=3 parallel 16T with 16-deep prefetch ring)
            if (nw == 1u) {
                size_t n_unique = 0;
                constexpr size_t kPf = 16u;
                uint64_t pf_id[kPf];
                size_t pf_h[kPf];
                size_t pf_cnt = 0;
                for (size_t r = 0; r < R && !need_grow; ++r) {
                    if (!alive[r]) continue;
                    const uint64_t *cols = src.col_ids + src.rel_off[r];
                    const uint16_t len = src.rel_len[r];
                    for (uint16_t k = 0; k < len; ++k) {
                        const uint64_t id = cols[k];
                        const size_t slot = size_t(bloom_h1(id)) & ht_mask;
                        __builtin_prefetch(&ht[slot], 0, 1);
                        if (pf_cnt >= kPf) {
                            const size_t idx = pf_cnt & (kPf - 1u);
                            if (!ht_insert_one_st(ht, ht_mask, max_load, n_unique, pf_id[idx], pf_h[idx])) {
                                need_grow = true;
                                break;
                            }
                        }
                        pf_id[pf_cnt & (kPf - 1u)] = id;
                        pf_h[pf_cnt & (kPf - 1u)] = slot;
                        ++pf_cnt;
                    }
                }
                if (!need_grow) {
                    const size_t drain_beg = (pf_cnt > kPf) ? (pf_cnt - kPf) : 0u;
                    for (size_t q = drain_beg; q < pf_cnt; ++q) {
                        if (!ht_insert_one_st(ht, ht_mask, max_load, n_unique, pf_id[q & (kPf - 1u)],
                                              pf_h[q & (kPf - 1u)])) {
                            need_grow = true;
                            break;
                        }
                    }
                }
            } else {
                std::atomic<size_t> n_unique{0};
                std::atomic<bool> grow_flag{false};
                struct htctx_t {
                    const ideal_source_view *src;
                    const uint8_t *alive;
                    ideal_ht_slot *ht;
                    size_t ht_mask, max_load;
                    std::atomic<size_t> *n_unique;
                    std::atomic<bool> *grow_flag;
                } htctx{&src, alive, ht, ht_mask, max_load, &n_unique, &grow_flag};
                team_run(
                    tv,
                    [](void *vp, unsigned rank, unsigned width) {
                        auto *c = static_cast<htctx_t *>(vp);
                        const size_t beg = (c->src->num_rels * rank) / width;
                        const size_t end = (c->src->num_rels * (rank + 1u)) / width;
                        constexpr size_t kPf = 16u;
                        uint64_t pf_id[kPf];
                        size_t pf_h[kPf];
                        size_t pf_cnt = 0;
                        bool stop = false;
                        for (size_t r = beg; r < end && !stop; ++r) {
                            if (!c->alive[r]) continue;
                            if ((r & 63u) == 0u && c->grow_flag->load(std::memory_order_relaxed)) {
                                stop = true;
                                break;
                            }
                            const uint64_t *cols = c->src->col_ids + c->src->rel_off[r];
                            const uint16_t len = c->src->rel_len[r];
                            for (uint16_t k = 0; k < len; ++k) {
                                const uint64_t id = cols[k];
                                const size_t slot = size_t(bloom_h1(id)) & c->ht_mask;
                                __builtin_prefetch(&c->ht[slot], 0, 1);
                                if (pf_cnt >= kPf) {
                                    const size_t idx = pf_cnt & (kPf - 1u);
                                    if (!ht_insert_one_mt(c->ht, c->ht_mask, c->max_load, *c->n_unique, *c->grow_flag,
                                                          pf_id[idx], pf_h[idx])) {
                                        stop = true;
                                        break;
                                    }
                                }
                                pf_id[pf_cnt & (kPf - 1u)] = id;
                                pf_h[pf_cnt & (kPf - 1u)] = slot;
                                ++pf_cnt;
                            }
                        }
                        if (!stop) {
                            const size_t drain_beg = (pf_cnt > kPf) ? (pf_cnt - kPf) : 0u;
                            for (size_t q = drain_beg; q < pf_cnt; ++q) {
                                if (!ht_insert_one_mt(c->ht, c->ht_mask, c->max_load, *c->n_unique, *c->grow_flag,
                                                      pf_id[q & (kPf - 1u)], pf_h[q & (kPf - 1u)]))
                                    break;
                            }
                        }
                    },
                    &htctx);
                need_grow = grow_flag.load(std::memory_order_relaxed);
            }
            if (need_grow) {
                ht_cap <<= 1u;
                continue;
            }

            // Pass 2B-2: Parallel dense column ID assignment for all ideals with exact deg >= 2 (ht[i].deg == 3u)
            total_cols = ht_assign_cids(ht, ht_cap, tv);

            // Pass 2B-3a: Kill any relation hitting a residual degree-1 Bloom FP (parallel, read-only ht)
            auto ht_find_cid = [&](uint64_t id) noexcept -> uint32_t {
                size_t slot = size_t(bloom_h1(id)) & ht_mask;
                for (;;) {
                    if (ht[slot].deg == 0u) return kNil;
                    if (ht[slot].id == id) return ht[slot].cid;
                    slot = (slot + 1u) & ht_mask;
                }
            };

            if (nw == 1u) {
                for (size_t r = 0; r < R; ++r) {
                    if (!alive[r]) continue;
                    const uint64_t *cols = src.col_ids + src.rel_off[r];
                    const uint16_t len = src.rel_len[r];
                    for (uint16_t k = 0; k < len; ++k) {
                        if (ht_find_cid(cols[k]) == kNil) {
                            alive[r] = 0u;
                            break;
                        }
                    }
                }
            } else {
                struct lctx_t {
                    const ideal_source_view *src;
                    uint8_t *alive;
                    const ideal_ht_slot *ht;
                    size_t ht_mask;
                } lctx{&src, alive, ht, ht_mask};
                team_run(
                    tv,
                    [](void *vp, unsigned rank, unsigned width) {
                        auto *c = static_cast<lctx_t *>(vp);
                        const size_t beg = (c->src->num_rels * rank) / width;
                        const size_t end = (c->src->num_rels * (rank + 1u)) / width;
                        size_t slots[64];
                        for (size_t r = beg; r < end; ++r) {
                            if (!c->alive[r]) continue;
                            const uint64_t *cols = c->src->col_ids + c->src->rel_off[r];
                            const uint16_t len = c->src->rel_len[r];
                            const uint16_t npf = len <= 64u ? len : 64u;
                            for (uint16_t k = 0; k < npf; ++k) {
                                const size_t sl = size_t(bloom_h1(cols[k])) & c->ht_mask;
                                slots[k] = sl;
                                __builtin_prefetch(&c->ht[sl], 0, 1);
                            }
                            bool dead = false;
                            for (uint16_t k = 0; k < len; ++k) {
                                size_t slot = (k < npf) ? slots[k] : (size_t(bloom_h1(cols[k])) & c->ht_mask);
                                uint32_t cid = kNil;
                                for (;;) {
                                    if (c->ht[slot].deg == 0u) break;
                                    if (c->ht[slot].id == cols[k]) {
                                        cid = c->ht[slot].cid;
                                        break;
                                    }
                                    slot = (slot + 1u) & c->ht_mask;
                                }
                                if (cid == kNil) {
                                    dead = true;
                                    break;
                                }
                            }
                            if (dead) c->alive[r] = 0u;
                        }
                    },
                    &lctx);
            }

            // Build rel_ptr prefix sums for still-alive relations
            size_t cur_off = 0;
            for (size_t r = 0; r < R; ++r) {
                rel_ptr[r] = uint32_t(cur_off);
                if (alive[r]) cur_off += src.rel_len[r];
            }
            rel_ptr[R] = uint32_t(cur_off);

            // Pass 2B-3b: Parallel lookup + per-relation sort into rel_cols (ascending cid required by merge_xor)
            if (nw == 1u) {
                for (size_t r = 0; r < R; ++r) {
                    if (!alive[r]) continue;
                    const uint64_t *cols = src.col_ids + src.rel_off[r];
                    const uint16_t len = src.rel_len[r];
                    uint32_t *dst = rel_cols + rel_ptr[r];
                    for (uint16_t k = 0; k < len; ++k) dst[k] = ht_find_cid(cols[k]);
                    if (len > 1u) algo::sort(dst, dst + len);
                }
            } else {
                struct sctx_t {
                    const ideal_source_view *src;
                    const uint8_t *alive;
                    const uint32_t *rel_ptr;
                    uint32_t *rel_cols;
                    const ideal_ht_slot *ht;
                    size_t ht_mask;
                } sctx{&src, alive, rel_ptr, rel_cols, ht, ht_mask};
                team_run(
                    tv,
                    [](void *vp, unsigned rank, unsigned width) {
                        auto *c = static_cast<sctx_t *>(vp);
                        const size_t beg = (c->src->num_rels * rank) / width;
                        const size_t end = (c->src->num_rels * (rank + 1u)) / width;
                        size_t slots[64];
                        for (size_t r = beg; r < end; ++r) {
                            if (!c->alive[r]) continue;
                            const uint64_t *cols = c->src->col_ids + c->src->rel_off[r];
                            const uint16_t len = c->src->rel_len[r];
                            const uint16_t npf = len <= 64u ? len : 64u;
                            for (uint16_t k = 0; k < npf; ++k) {
                                const size_t sl = size_t(bloom_h1(cols[k])) & c->ht_mask;
                                slots[k] = sl;
                                __builtin_prefetch(&c->ht[sl], 0, 1);
                            }
                            uint32_t *dst = c->rel_cols + c->rel_ptr[r];
                            for (uint16_t k = 0; k < len; ++k) {
                                size_t slot = (k < npf) ? slots[k] : (size_t(bloom_h1(cols[k])) & c->ht_mask);
                                for (;;) {
                                    if (c->ht[slot].id == cols[k]) {
                                        dst[k] = c->ht[slot].cid;
                                        break;
                                    }
                                    slot = (slot + 1u) & c->ht_mask;
                                }
                            }
                            if (len > 1u) algo::sort(dst, dst + len);
                        }
                    },
                    &sctx);
            }
            break;
        }
    }

    return filter_ideals_xor_peel_and_pack(R, total_cols, num_fixed_dense, src.rel_dense, alive, rel_ptr, rel_cols,
                                           params, tv, persist, scratch, out);
}

void filter_ideals_stream_bytes(size_t num_rels, size_t total_entries, size_t est_surv_slots, size_t &persist_bytes,
                                size_t &scratch_bytes) noexcept {
    const size_t R = num_rels ? num_rels : 1u;
    const size_t E = total_entries > R * 8u ? total_entries : R * 8u;
    const size_t S_est = est_surv_slots > 0 ? est_surv_slots : R;
    const size_t surv_E_cap = S_est * 44u + 65536u;
    const size_t surv_E = (E < surv_E_cap) ? E : surv_E_cap;
    const size_t max_cols = S_est * 2u + 8192u;
    const size_t persist_nnz = S_est * 84u + 65536u;
    const size_t merge_nnz = S_est * 72u + 65536u;
    const size_t max_hist = S_est * 8u + 4096u;

    persist_bytes = S_est * sizeof(uint32_t) * 2u + max_hist * sizeof(merge_op) + S_est * sizeof(uint64_t) +
                    (S_est + 65u) * sizeof(uint32_t) + (S_est + 1u) * sizeof(uint32_t) +
                    2u * persist_nnz * sizeof(uint32_t) + 262144u;

    // Persistent across Steps 1-5: alive[R] + rel_len[R] + rel_dense[R] = 11 * R
    const size_t base_live = R * (1u + sizeof(uint16_t) + sizeof(uint64_t)) + 4096u;
    // Step 1 peak: base_live + 2 * R * sizeof(hash128_rel) + 512 KiB meta read buf
    const size_t step1_peak = base_live + R * sizeof(hash128_rel) * 2u + (1u << 20);
    // Step 2A peak: base_live + 2 * blocked bloom (double-buffered for fused Check+Insert) + 16 MiB io_cols
    size_t bloom_bits = 65536u;
    const size_t max_bloom_bits = (R > 32000000u) ? (512ull << 20) : (256ull << 20);
    while (bloom_bits < R * 16u && bloom_bits < max_bloom_bits) bloom_bits <<= 1u;
    const size_t io_bytes = (E > 65536u ? (16u << 20) : (512u << 10)) + (512u << 10);
    const size_t step2a_peak = base_live + (bloom_bits >> 1u) + io_bytes + 524288u;
    // Step 2B peak: base_live + rel_ptr[R+1] + rel_cols[surv_E] + open-addressing hash table + io_cols
    size_t ht_cap = 4096u;
    const size_t ht_want = (surv_E * 2u < S_est * 8u + 8192u) ? (surv_E * 2u + 64u) : (S_est * 8u + 8192u);
    while (ht_cap < ht_want) ht_cap <<= 1u;
    const size_t step2b_peak = base_live + (R + 1u) * sizeof(uint32_t) + surv_E * sizeof(uint32_t) +
                               ht_cap * sizeof(ideal_ht_slot) + io_bytes + 524288u;
    // Step 5 peak: base_live + rel_ptr + rel_cols[surv_E] + tight arena + 64B inline tracked vectors + Bucket PQ
    const size_t step5_peak = base_live + (R + 1u) * sizeof(uint32_t) + surv_E * sizeof(uint32_t) +
                              S_est * (sizeof(uint32_t) * 3u + sizeof(uint64_t) * 2u + 1u) +
                              merge_nnz * sizeof(uint32_t) + max_hist * sizeof(merge_op) +
                              max_cols * (sizeof(uint32_t) * 22u + sizeof(uint16_t) + 1u + sizeof(col_deg_pair)) +
                              655360u;
    size_t peak = step1_peak;
    if (step2a_peak > peak) peak = step2a_peak;
    if (step2b_peak > peak) peak = step2b_peak;
    if (step5_peak > peak) peak = step5_peak;
    scratch_bytes = peak + 524288u;
}

status filter_run_ideals_stream(const ideal_stream_source &src, const filter_params &params, const team_view &tv,
                                frame &persist, frame &scratch, filter_result &out) noexcept {
    out = {};
    if (src.num_rels == 0u) return ok_status();
    if (src.fd_meta < 0 || src.fd_cols < 0) return status{code::io, subject::none, 0, 0, 0};

    const size_t R = src.num_rels;
    const uint32_t num_fixed_dense = src.num_fixed_dense <= 64u ? src.num_fixed_dense : 64u;
    const uint64_t dense_mask = (num_fixed_dense >= 64u) ? ~uint64_t(0) : ((1ull << num_fixed_dense) - 1ull);
    const unsigned nw = (tv.t != nullptr && tv.width > 1u && R >= 4096u) ? tv.width : 1u;

    frame_scope sc(scratch);

    const size_t base_need = R * (1u + sizeof(uint16_t) + (num_fixed_dense ? sizeof(uint64_t) : 0u)) + 4096u;
    if (scratch.room() < base_need + 65536u)
        return status{code::insufficient, subject::memory_bytes, 0, base_need + 65536u, scratch.room()};

    uint8_t *alive = scratch.take<uint8_t>(R);
    uint16_t *rel_len = scratch.take<uint16_t>(R);
    uint64_t *rel_dense = num_fixed_dense ? scratch.take<uint64_t>(R) : nullptr;

    // Step 1: Sequentially read `fd_meta` and deduplicate in parallel via exact 128-bit content hash
    size_t alive_cnt = 0;
    {
        frame_scope hsc(scratch);
        constexpr size_t kMetaChunk = 16384u;
        const size_t h_need = R * sizeof(hash128_rel) + kMetaChunk * sizeof(ideal_stream_meta) + 4096u;
        if (scratch.room() < h_need)
            return status{code::insufficient, subject::memory_bytes, 0, h_need, scratch.room()};

        hash128_rel *hlist = scratch.take<hash128_rel>(R);
        ideal_stream_meta *mbuf = scratch.take<ideal_stream_meta>(kMetaChunk);

        if (::lseek(src.fd_meta, 0, SEEK_SET) != 0) return status{code::io, subject::none, 0, 0, 0};
        for (size_t r = 0; r < R;) {
            const size_t take = (R - r < kMetaChunk) ? (R - r) : kMetaChunk;
            if (!fd_read_all(src.fd_meta, mbuf, take * sizeof(ideal_stream_meta)))
                return status{code::io, subject::none, 0, 0, 0};
            for (size_t i = 0; i < take; ++i) {
                const size_t idx = r + i;
                alive[idx] = 1u;
                rel_len[idx] = mbuf[i].col_cnt;
                if (rel_dense) rel_dense[idx] = mbuf[i].dense & dense_mask;
                hlist[idx] = {mbuf[i].h0, mbuf[i].h1, uint32_t(idx), 0u};
            }
            r += take;
        }

        parallel_radix_sort(hlist, R, [](const hash128_rel &x) noexcept { return x.h0; }, tv, scratch);

        uint32_t unique_rels = 0;
        if (nw == 1u || R < 16384u) {
            for (size_t i = 0; i < R;) {
                size_t j = i + 1u;
                while (j < R && hlist[j].h0 == hlist[i].h0 && hlist[j].h1 == hlist[i].h1) ++j;
                for (size_t a = i; a < j; ++a) {
                    const uint32_t ra = hlist[a].rel;
                    if (!alive[ra]) continue;
                    ++unique_rels;
                    const uint16_t la = rel_len[ra];
                    const uint64_t qa = rel_dense ? rel_dense[ra] : 0ull;
                    for (size_t b = a + 1u; b < j; ++b) {
                        const uint32_t rb = hlist[b].rel;
                        if (!alive[rb]) continue;
                        if (la == rel_len[rb] && qa == (rel_dense ? rel_dense[rb] : 0ull)) alive[rb] = 0u;
                    }
                }
                i = j;
            }
        } else {
            uint32_t rank_uniq[team_max_width]{};
            struct sdctx_t {
                size_t R;
                const hash128_rel *hlist;
                const uint16_t *rel_len;
                const uint64_t *rel_dense;
                uint8_t *alive;
                uint32_t *rank_uniq;
            } sdctx{R, hlist, rel_len, rel_dense, alive, rank_uniq};
            team_run(
                tv,
                [](void *vp, unsigned rank, unsigned width) {
                    auto *c = static_cast<sdctx_t *>(vp);
                    const size_t Rn = c->R;
                    size_t beg = (Rn * rank) / width;
                    size_t end = (Rn * (rank + 1u)) / width;
                    if (rank > 0u) {
                        while (beg < Rn && c->hlist[beg].h0 == c->hlist[beg - 1u].h0 &&
                               c->hlist[beg].h1 == c->hlist[beg - 1u].h1)
                            ++beg;
                    }
                    if (rank + 1u < width) {
                        while (end < Rn && c->hlist[end].h0 == c->hlist[end - 1u].h0 &&
                               c->hlist[end].h1 == c->hlist[end - 1u].h1)
                            ++end;
                    }
                    uint32_t lu = 0;
                    for (size_t i = beg; i < end;) {
                        size_t j = i + 1u;
                        while (j < end && c->hlist[j].h0 == c->hlist[i].h0 && c->hlist[j].h1 == c->hlist[i].h1) ++j;
                        for (size_t a = i; a < j; ++a) {
                            const uint32_t ra = c->hlist[a].rel;
                            if (!c->alive[ra]) continue;
                            ++lu;
                            const uint16_t la = c->rel_len[ra];
                            const uint64_t qa = c->rel_dense ? c->rel_dense[ra] : 0ull;
                            for (size_t b = a + 1u; b < j; ++b) {
                                const uint32_t rb = c->hlist[b].rel;
                                if (!c->alive[rb]) continue;
                                if (la == c->rel_len[rb] && qa == (c->rel_dense ? c->rel_dense[rb] : 0ull))
                                    c->alive[rb] = 0u;
                            }
                        }
                        i = j;
                    }
                    c->rank_uniq[rank] = lu;
                },
                &sdctx);
            for (unsigned t = 0; t < nw; ++t) unique_rels += rank_uniq[t];
        }
        out.unique_rels = unique_rels;
        alive_cnt = unique_rels;
    }

    if (alive_cnt == 0u) {
        out.enough_relations = false;
        return ok_status();
    }

    const size_t kChunkWords =
        algo::min<size_t>(2097152u, algo::max<size_t>(65536u, src.total_entries + 1024u));  // <= 16 MiB
    const size_t kMaxChunkRels = algo::min<size_t>(65536u, R + 1u);

    auto stream_scan_cols = [&](uint64_t *io_cols, uint32_t *chunk_off, auto &&fn) noexcept -> status {
        if (::lseek(src.fd_cols, 0, SEEK_SET) != 0) return status{code::io, subject::none, 0, 0, 0};
        for (size_t r_beg = 0; r_beg < R;) {
            size_t r_end = r_beg;
            size_t n_words = 0;
            bool any_alive = false;
            while (r_end < R && (r_end - r_beg) < kMaxChunkRels) {
                const size_t len = rel_len[r_end];
                if (len > kChunkWords) return status{code::integrity, subject::none, 0, len, kChunkWords};
                if (n_words + len > kChunkWords) break;
                chunk_off[r_end - r_beg] = uint32_t(n_words);
                n_words += len;
                if (alive[r_end]) any_alive = true;
                ++r_end;
            }
            if (n_words > 0u) {
                if (!any_alive) {
                    if (::lseek(src.fd_cols, off_t(n_words * sizeof(uint64_t)), SEEK_CUR) < 0)
                        return status{code::io, subject::none, 0, 0, 0};
                } else {
                    if (!fd_read_all(src.fd_cols, io_cols, n_words * sizeof(uint64_t)))
                        return status{code::io, subject::none, 0, 0, 0};
                }
            }
            fn(r_beg, r_end, io_cols, chunk_off, any_alive);
            r_beg = r_end;
        }
        return ok_status();
    };

    // Step 2A: Fused double-buffered cache-line-blocked 2-bit Counting Bloom singleton peeling over `fd_cols`.
    // Round k Check + Round k+1 Insert execute in a single sequential scan (halving disk reads!).
    if (alive_cnt >= 64u) {
        frame_scope bsc(scratch);
        const size_t io_need = kChunkWords * sizeof(uint64_t) + kMaxChunkRels * sizeof(uint32_t) + 65536u;
        size_t bloom_bits = 65536u;
        const size_t max_bloom_bits = (R > 32000000u) ? (512ull << 20) : (256ull << 20);
        while (bloom_bits < alive_cnt * 16u && bloom_bits < max_bloom_bits) bloom_bits <<= 1u;
        // Need TWO Bloom tables = bloom_bits / 2 bytes total
        while (bloom_bits > 65536u && (bloom_bits >> 1u) + io_need > scratch.room()) bloom_bits >>= 1u;

        if ((bloom_bits >> 1u) + io_need <= scratch.room()) {
            const size_t bloom_blocks = bloom_bits >> 8u;
            const size_t blk_mask = bloom_blocks - 1u;
            bloom_block *cur_b = scratch.take<bloom_block>(bloom_blocks);
            bloom_block *nxt_b = scratch.take<bloom_block>(bloom_blocks);
            uint64_t *io_cols = scratch.take<uint64_t>(kChunkWords);
            uint32_t *chunk_off = scratch.take<uint32_t>(kMaxChunkRels);
            size_t rank_killed[team_max_width]{};

            // Scan 0: Insert Round 0 into `cur_b`
            parallel_memset(cur_b, 0, bloom_blocks * sizeof(bloom_block), tv);
            uint64_t salt_cur = 0x9e3779b97f4a7c15ull;

            status st = stream_scan_cols(
                io_cols, chunk_off,
                [&](size_t r_beg, size_t r_end, const uint64_t *cols_buf, const uint32_t *offs, bool any_alive) noexcept {
                    if (!any_alive) return;
                    const size_t cnt = r_end - r_beg;
                    if (nw == 1u || cnt < 512u) {
                        uint64_t hs[64];
                        for (size_t i = 0; i < cnt; ++i) {
                            const size_t r = r_beg + i;
                            if (!alive[r]) continue;
                            const uint64_t *cols = cols_buf + offs[i];
                            const uint16_t len = rel_len[r];
                            const uint16_t npf = len <= 64u ? len : 64u;
                            for (uint16_t k = 0; k < npf; ++k) {
                                const uint64_t h = bloom_h1(cols[k] ^ salt_cur);
                                hs[k] = h;
                                __builtin_prefetch(&cur_b[size_t(h >> 16u) & blk_mask], 0, 1);
                            }
                            for (uint16_t k = 0; k < npf; ++k)
                                bloom_add_block_st(cur_b[size_t(hs[k] >> 16u) & blk_mask], hs[k]);
                            for (uint16_t k = npf; k < len; ++k) {
                                const uint64_t h = bloom_h1(cols[k] ^ salt_cur);
                                bloom_add_block_st(cur_b[size_t(h >> 16u) & blk_mask], h);
                            }
                        }
                    } else {
                        struct ictx_t {
                            size_t r_beg, cnt;
                            const uint8_t *alive;
                            const uint16_t *rel_len;
                            const uint64_t *cols_buf;
                            const uint32_t *offs;
                            bloom_block *bloom;
                            size_t blk_mask;
                            uint64_t salt;
                        } ictx{r_beg, cnt, alive, rel_len, cols_buf, offs, cur_b, blk_mask, salt_cur};
                        team_run(
                            tv,
                            [](void *vp, unsigned rank, unsigned width) {
                                auto *c = static_cast<ictx_t *>(vp);
                                const size_t i0 = (c->cnt * rank) / width;
                                const size_t i1 = (c->cnt * (rank + 1u)) / width;
                                uint64_t hs[64];
                                for (size_t i = i0; i < i1; ++i) {
                                    const size_t r = c->r_beg + i;
                                    if (!c->alive[r]) continue;
                                    const uint64_t *cols = c->cols_buf + c->offs[i];
                                    const uint16_t len = c->rel_len[r];
                                    const uint16_t npf = len <= 64u ? len : 64u;
                                    for (uint16_t k = 0; k < npf; ++k) {
                                        const uint64_t h = bloom_h1(cols[k] ^ c->salt);
                                        hs[k] = h;
                                        __builtin_prefetch(&c->bloom[size_t(h >> 16u) & c->blk_mask], 0, 1);
                                    }
                                    for (uint16_t k = 0; k < npf; ++k)
                                        bloom_add_block_mt(c->bloom[size_t(hs[k] >> 16u) & c->blk_mask], hs[k]);
                                    for (uint16_t k = npf; k < len; ++k) {
                                        const uint64_t h = bloom_h1(cols[k] ^ c->salt);
                                        bloom_add_block_mt(c->bloom[size_t(h >> 16u) & c->blk_mask], h);
                                    }
                                }
                            },
                            &ictx);
                    }
                });
            if (!st.ok()) return st;

            // Fused Check(cur_b) + Insert(nxt_b) rounds (max 5 rounds = at most 6 sequential scans!)
            constexpr unsigned kMaxRounds = 5u;
            for (unsigned round = 0; round < kMaxRounds && alive_cnt >= 64u; ++round) {
                const bool build_next = (round + 1u < kMaxRounds);
                const uint64_t salt_nxt = (uint64_t(round) + 2ull) * 0x9e3779b97f4a7c15ull;
                if (build_next) parallel_memset(nxt_b, 0, bloom_blocks * sizeof(bloom_block), tv);

                size_t killed = 0;
                st = stream_scan_cols(
                    io_cols, chunk_off,
                    [&](size_t r_beg, size_t r_end, const uint64_t *cols_buf, const uint32_t *offs,
                        bool any_alive) noexcept {
                        if (!any_alive) return;
                        const size_t cnt = r_end - r_beg;
                        if (nw == 1u || cnt < 512u) {
                            uint64_t hs[64];
                            for (size_t i = 0; i < cnt; ++i) {
                                const size_t r = r_beg + i;
                                if (!alive[r]) continue;
                                const uint64_t *cols = cols_buf + offs[i];
                                const uint16_t len = rel_len[r];
                                const uint16_t npf = len <= 64u ? len : 64u;
                                for (uint16_t k = 0; k < npf; ++k) {
                                    const uint64_t h = bloom_h1(cols[k] ^ salt_cur);
                                    hs[k] = h;
                                    __builtin_prefetch(&cur_b[size_t(h >> 16u) & blk_mask], 0, 1);
                                }
                                bool dead = false;
                                for (uint16_t k = 0; k < npf; ++k) {
                                    if (!bloom_has2_block(cur_b[size_t(hs[k] >> 16u) & blk_mask], hs[k])) {
                                        dead = true;
                                        break;
                                    }
                                }
                                if (!dead) {
                                    for (uint16_t k = npf; k < len; ++k) {
                                        const uint64_t h = bloom_h1(cols[k] ^ salt_cur);
                                        if (!bloom_has2_block(cur_b[size_t(h >> 16u) & blk_mask], h)) {
                                            dead = true;
                                            break;
                                        }
                                    }
                                }
                                if (dead) {
                                    alive[r] = 0u;
                                    ++killed;
                                } else if (build_next) {
                                    for (uint16_t k = 0; k < npf; ++k) {
                                        const uint64_t h = bloom_h1(cols[k] ^ salt_nxt);
                                        hs[k] = h;
                                        __builtin_prefetch(&nxt_b[size_t(h >> 16u) & blk_mask], 0, 1);
                                    }
                                    for (uint16_t k = 0; k < npf; ++k)
                                        bloom_add_block_st(nxt_b[size_t(hs[k] >> 16u) & blk_mask], hs[k]);
                                    for (uint16_t k = npf; k < len; ++k) {
                                        const uint64_t h = bloom_h1(cols[k] ^ salt_nxt);
                                        bloom_add_block_st(nxt_b[size_t(h >> 16u) & blk_mask], h);
                                    }
                                }
                            }
                        } else {
                            struct fctx_t {
                                size_t r_beg, cnt;
                                uint8_t *alive;
                                const uint16_t *rel_len;
                                const uint64_t *cols_buf;
                                const uint32_t *offs;
                                const bloom_block *cur_b;
                                bloom_block *nxt_b;
                                size_t *rank_killed;
                                size_t blk_mask;
                                uint64_t salt_cur, salt_nxt;
                                bool build_next;
                            } fctx{r_beg, cnt, alive, rel_len, cols_buf, offs, cur_b, nxt_b, rank_killed,
                                   blk_mask, salt_cur, salt_nxt, build_next};
                            team_run(
                                tv,
                                [](void *vp, unsigned rank, unsigned width) {
                                    auto *c = static_cast<fctx_t *>(vp);
                                    const size_t i0 = (c->cnt * rank) / width;
                                    const size_t i1 = (c->cnt * (rank + 1u)) / width;
                                    size_t lk = 0;
                                    uint64_t hs[64];
                                    for (size_t i = i0; i < i1; ++i) {
                                        const size_t r = c->r_beg + i;
                                        if (!c->alive[r]) continue;
                                        const uint64_t *cols = c->cols_buf + c->offs[i];
                                        const uint16_t len = c->rel_len[r];
                                        const uint16_t npf = len <= 64u ? len : 64u;
                                        for (uint16_t k = 0; k < npf; ++k) {
                                            const uint64_t h = bloom_h1(cols[k] ^ c->salt_cur);
                                            hs[k] = h;
                                            __builtin_prefetch(&c->cur_b[size_t(h >> 16u) & c->blk_mask], 0, 1);
                                        }
                                        bool dead = false;
                                        for (uint16_t k = 0; k < npf; ++k) {
                                            if (!bloom_has2_block(c->cur_b[size_t(hs[k] >> 16u) & c->blk_mask],
                                                                  hs[k])) {
                                                dead = true;
                                                break;
                                            }
                                        }
                                        if (!dead) {
                                            for (uint16_t k = npf; k < len; ++k) {
                                                const uint64_t h = bloom_h1(cols[k] ^ c->salt_cur);
                                                if (!bloom_has2_block(c->cur_b[size_t(h >> 16u) & c->blk_mask], h)) {
                                                    dead = true;
                                                    break;
                                                }
                                            }
                                        }
                                        if (dead) {
                                            c->alive[r] = 0u;
                                            ++lk;
                                        } else if (c->build_next) {
                                            for (uint16_t k = 0; k < npf; ++k) {
                                                const uint64_t h = bloom_h1(cols[k] ^ c->salt_nxt);
                                                hs[k] = h;
                                                __builtin_prefetch(&c->nxt_b[size_t(h >> 16u) & c->blk_mask], 0, 1);
                                            }
                                            for (uint16_t k = 0; k < npf; ++k)
                                                bloom_add_block_mt(c->nxt_b[size_t(hs[k] >> 16u) & c->blk_mask], hs[k]);
                                            for (uint16_t k = npf; k < len; ++k) {
                                                const uint64_t h = bloom_h1(cols[k] ^ c->salt_nxt);
                                                bloom_add_block_mt(c->nxt_b[size_t(h >> 16u) & c->blk_mask], h);
                                            }
                                        }
                                    }
                                    c->rank_killed[rank] = lk;
                                },
                                &fctx);
                            for (unsigned t = 0; t < nw; ++t) killed += rank_killed[t];
                        }
                    });
                if (!st.ok()) return st;

                const size_t prev_alive = alive_cnt;
                alive_cnt -= killed;
                if (killed == 0u || (round >= 1u && killed * 100u < prev_alive * 2u)) break;
                algo::swap(cur_b, nxt_b);
                salt_cur = salt_nxt;
            }
        }
    }

    // Step 2B: Exact open-addressing hash table compaction via 2 sequential streaming scans of `fd_cols`.
    size_t surv_rels = 0;
    size_t surv_entries = 0;
    for (size_t r = 0; r < R; ++r) {
        if (alive[r]) {
            ++surv_rels;
            surv_entries += rel_len[r];
        }
    }
    if (surv_rels == 0u || surv_entries == 0u) {
        out.enough_relations = false;
        return ok_status();
    }

    const size_t ptr_cols_need = (R + 1u + surv_entries) * sizeof(uint32_t) + 4096u;
    if (scratch.room() < ptr_cols_need + 65536u) {
        return status{code::insufficient, subject::memory_bytes, 0, ptr_cols_need + 65536u, scratch.room()};
    }

    uint32_t *rel_ptr = scratch.take<uint32_t>(R + 1u);
    uint32_t *rel_cols = scratch.take<uint32_t>(surv_entries);
    uint32_t total_cols = 0;

    {
        size_t ht_cap = 4096u;
        const size_t ht_init = algo::min<size_t>(surv_entries * 2u + 64u, surv_rels * 4u + 4096u);
        while (ht_cap < ht_init) ht_cap <<= 1u;

        for (;;) {
            const size_t ht_need = ht_cap * sizeof(ideal_ht_slot) + kChunkWords * sizeof(uint64_t) +
                                   kMaxChunkRels * sizeof(uint32_t) + 8192u;
            if (ht_need > scratch.room()) {
                return status{code::insufficient, subject::memory_bytes, 0, ht_need, scratch.room()};
            }
            frame_scope htsc(scratch);
            ideal_ht_slot *ht = scratch.take<ideal_ht_slot>(ht_cap);
            uint64_t *io_cols = scratch.take<uint64_t>(kChunkWords);
            uint32_t *chunk_off = scratch.take<uint32_t>(kMaxChunkRels);
            parallel_memset(ht, 0, ht_cap * sizeof(ideal_ht_slot), tv);
            const size_t ht_mask = ht_cap - 1u;
            const size_t max_load = (ht_cap * 7u) / 10u;
            std::atomic<size_t> n_unique_mt{0};
            std::atomic<bool> grow_flag{false};
            size_t n_unique_st = 0;
            bool need_grow = false;

            // Pass 2B-1: Stream surviving ideals into `ht[]` (lock-free parallel per chunk when nw > 1)
            status st = stream_scan_cols(
                io_cols, chunk_off,
                [&](size_t r_beg, size_t r_end, const uint64_t *cols_buf, const uint32_t *offs,
                    bool any_alive) noexcept {
                    if (!any_alive || need_grow) return;
                    const size_t cnt = r_end - r_beg;
                    if (nw == 1u || cnt < 512u) {
                        constexpr size_t kPf = 16u;
                        uint64_t pf_id[kPf];
                        size_t pf_h[kPf];
                        size_t pf_cnt = 0;
                        for (size_t r = r_beg; r < r_end && !need_grow; ++r) {
                            if (!alive[r]) continue;
                            const uint64_t *cols = cols_buf + offs[r - r_beg];
                            const uint16_t len = rel_len[r];
                            for (uint16_t k = 0; k < len; ++k) {
                                const uint64_t id = cols[k];
                                const size_t slot = size_t(bloom_h1(id)) & ht_mask;
                                __builtin_prefetch(&ht[slot], 0, 1);
                                if (pf_cnt >= kPf) {
                                    const size_t idx = pf_cnt & (kPf - 1u);
                                    if (!ht_insert_one_st(ht, ht_mask, max_load, n_unique_st, pf_id[idx], pf_h[idx])) {
                                        need_grow = true;
                                        break;
                                    }
                                }
                                pf_id[pf_cnt & (kPf - 1u)] = id;
                                pf_h[pf_cnt & (kPf - 1u)] = slot;
                                ++pf_cnt;
                            }
                        }
                        if (!need_grow) {
                            const size_t drain_beg = (pf_cnt > kPf) ? (pf_cnt - kPf) : 0u;
                            for (size_t q = drain_beg; q < pf_cnt; ++q) {
                                if (!ht_insert_one_st(ht, ht_mask, max_load, n_unique_st, pf_id[q & (kPf - 1u)],
                                                      pf_h[q & (kPf - 1u)])) {
                                    need_grow = true;
                                    break;
                                }
                            }
                        }
                    } else {
                        n_unique_mt.store(n_unique_st, std::memory_order_relaxed);
                        struct sht_ctx_t {
                            size_t r_beg, cnt;
                            const uint8_t *alive;
                            const uint16_t *rel_len;
                            const uint64_t *cols_buf;
                            const uint32_t *offs;
                            ideal_ht_slot *ht;
                            size_t ht_mask, max_load;
                            std::atomic<size_t> *n_unique;
                            std::atomic<bool> *grow_flag;
                        } sctx{r_beg, cnt, alive, rel_len, cols_buf, offs, ht, ht_mask, max_load, &n_unique_mt,
                               &grow_flag};
                        team_run(
                            tv,
                            [](void *vp, unsigned rank, unsigned width) {
                                auto *c = static_cast<sht_ctx_t *>(vp);
                                const size_t i0 = (c->cnt * rank) / width;
                                const size_t i1 = (c->cnt * (rank + 1u)) / width;
                                constexpr size_t kPf = 16u;
                                uint64_t pf_id[kPf];
                                size_t pf_h[kPf];
                                size_t pf_cnt = 0;
                                bool stop = false;
                                for (size_t i = i0; i < i1 && !stop; ++i) {
                                    const size_t r = c->r_beg + i;
                                    if (!c->alive[r]) continue;
                                    if ((i & 63u) == 0u && c->grow_flag->load(std::memory_order_relaxed)) {
                                        stop = true;
                                        break;
                                    }
                                    const uint64_t *cols = c->cols_buf + c->offs[i];
                                    const uint16_t len = c->rel_len[r];
                                    for (uint16_t k = 0; k < len; ++k) {
                                        const uint64_t id = cols[k];
                                        const size_t slot = size_t(bloom_h1(id)) & c->ht_mask;
                                        __builtin_prefetch(&c->ht[slot], 0, 1);
                                        if (pf_cnt >= kPf) {
                                            const size_t idx = pf_cnt & (kPf - 1u);
                                            if (!ht_insert_one_mt(c->ht, c->ht_mask, c->max_load, *c->n_unique,
                                                                  *c->grow_flag, pf_id[idx], pf_h[idx])) {
                                                stop = true;
                                                break;
                                            }
                                        }
                                        pf_id[pf_cnt & (kPf - 1u)] = id;
                                        pf_h[pf_cnt & (kPf - 1u)] = slot;
                                        ++pf_cnt;
                                    }
                                }
                                if (!stop) {
                                    const size_t drain_beg = (pf_cnt > kPf) ? (pf_cnt - kPf) : 0u;
                                    for (size_t q = drain_beg; q < pf_cnt; ++q) {
                                        if (!ht_insert_one_mt(c->ht, c->ht_mask, c->max_load, *c->n_unique,
                                                              *c->grow_flag, pf_id[q & (kPf - 1u)],
                                                              pf_h[q & (kPf - 1u)]))
                                            break;
                                    }
                                }
                            },
                            &sctx);
                        n_unique_st = n_unique_mt.load(std::memory_order_relaxed);
                        if (grow_flag.load(std::memory_order_relaxed)) need_grow = true;
                    }
                });
            if (!st.ok()) return st;

            if (need_grow) {
                ht_cap <<= 1u;
                continue;
            }

            total_cols = ht_assign_cids(ht, ht_cap, tv);

            auto ht_find_cid = [&](uint64_t id) noexcept -> uint32_t {
                size_t slot = size_t(bloom_h1(id)) & ht_mask;
                for (;;) {
                    if (ht[slot].deg == 0u) return kNil;
                    if (ht[slot].id == id) return ht[slot].cid;
                    slot = (slot + 1u) & ht_mask;
                }
            };

            // Pass 2B-2: Single sequential scatter pass into `rel_ptr` / `rel_cols` (killing residual deg-1 FPs)
            size_t write_pos = 0;
            st = stream_scan_cols(
                io_cols, chunk_off,
                [&](size_t r_beg, size_t r_end, const uint64_t *cols_buf, const uint32_t *offs,
                    bool any_alive) noexcept {
                    if (!any_alive) {
                        for (size_t r = r_beg; r < r_end; ++r) rel_ptr[r] = uint32_t(write_pos);
                        return;
                    }
                    for (size_t r = r_beg; r < r_end; ++r) {
                        rel_ptr[r] = uint32_t(write_pos);
                        if (!alive[r]) continue;
                        const uint64_t *cols = cols_buf + offs[r - r_beg];
                        const uint16_t len = rel_len[r];
                        uint32_t *dst = rel_cols + write_pos;
                        bool ok = true;
                        for (uint16_t k = 0; k < len; ++k) {
                            const uint32_t cid = ht_find_cid(cols[k]);
                            if (cid == kNil) {
                                ok = false;
                                break;
                            }
                            dst[k] = cid;
                        }
                        if (!ok) {
                            alive[r] = 0u;
                        } else {
                            if (len > 1u) algo::sort(dst, dst + len);
                            write_pos += len;
                        }
                    }
                });
            if (!st.ok()) return st;
            rel_ptr[R] = uint32_t(write_pos);
            break;
        }
    }

    return filter_ideals_xor_peel_and_pack(R, total_cols, num_fixed_dense, rel_dense, alive, rel_ptr, rel_cols,
                                           params, tv, persist, scratch, out);
}

void filter_expand_deps(const filter_result &filt, const uint64_t *col_deps, size_t num_orig_rels,
                        uint64_t *orig_rel_parity, frame &scratch) noexcept {
    std::memset(orig_rel_parity, 0, num_orig_rels * sizeof(uint64_t));
    if (!filt.enough_relations || filt.num_slots == 0) return;

    frame_scope sc(scratch);
    uint64_t *slot_mask = scratch.take<uint64_t>(filt.num_slots);
    std::memset(slot_mask, 0, size_t(filt.num_slots) * sizeof(uint64_t));

    for (uint32_t j = 0; j < filt.matrix.ncols; ++j) slot_mask[filt.col_slot[j]] = col_deps[j];

    // Linear backward replay of merge DAG (64 dependencies bit-parallel!)
    for (size_t k = filt.history_len; k-- > 0;) {
        const merge_op &op = filt.history[k];
        slot_mask[op.src_slot] ^= slot_mask[op.dst_slot];
    }

    for (uint32_t s = 0; s < filt.num_slots; ++s) {
        const uint32_t orig = filt.slot_orig_rel[s];
        if (orig < num_orig_rels) orig_rel_parity[orig] = slot_mask[s];
    }
}

}  // namespace sbn4::factor
