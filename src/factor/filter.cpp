// SPDX-License-Identifier: LGPL-3.0-or-later
// Unified index-calculus relation filter (SIQS + GNFS; Purge + Cavallar/Bouvier Markowitz Merge + Matrix Packing).
// Parallelized hash/ideal sorting via sbn4::team radix-partitioned buckets. Zero heap, zero TLS (contract 01).
#include "factor/filter.hpp"
#include "common/algo.hpp"
#include "common/check.hpp"
#include <cstring>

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

struct col_deg_pair {
    uint32_t deg;
    uint32_t col;
    bool operator<(const col_deg_pair &o) const noexcept { return deg > o.deg || (deg == o.deg && col < o.col); }
};

struct col_node {
    uint32_t slot;
    uint32_t next;
};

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

// Sorted symmetric difference of `a[0..na)` and `b[0..nb)` into `out`. Returns output length.
size_t sorted_symdiff(const uint32_t *a, size_t na, const uint32_t *b, size_t nb, uint32_t *out) noexcept {
    size_t i = 0, j = 0, k = 0;
    while (i < na && j < nb) {
        if (a[i] < b[j]) {
            out[k++] = a[i++];
        } else if (b[j] < a[i]) {
            out[k++] = b[j++];
        } else {
            ++i;
            ++j;
        }
    }
    while (i < na) out[k++] = a[i++];
    while (j < nb) out[k++] = b[j++];
    return k;
}

bool sorted_contains(const uint32_t *a, size_t n, uint32_t val) noexcept {
    const uint32_t *it = algo::lower_bound(a, a + n, val);
    return it != a + n && *it == val;
}

// Shared Step 4 + Step 5 + Step 6 core: Excess clique pruning -> Cavallar/Bouvier Markowitz k-way merge
// (with optional fixed dense rows e.g. GNFS quadratic characters) -> gf2_matrix packing into `persist`.
// Expects `alive[0..R)`, `rel_ptr[0..R]`, `rel_cols`, `col_deg[0..total_cols)` already peeled of singletons.
status filter_prune_merge_pack(size_t R, uint32_t total_cols, uint32_t lp_col_start, uint32_t num_fixed_dense,
                               const uint64_t *rel_dense, uint8_t *alive, const uint32_t *rel_ptr,
                               const uint32_t *rel_cols, uint32_t *col_deg, size_t alive_rels, uint32_t alive_cols,
                               const filter_params &params, frame &persist, frame &scratch, filter_result &out) noexcept {
    out.purged_rels = uint32_t(alive_rels);
    out.purged_cols = alive_cols + num_fixed_dense;
    const uint32_t min_ex = params.min_excess > 0u ? params.min_excess : 1u;
    if (alive_rels < size_t(alive_cols) + size_t(num_fixed_dense) + size_t(min_ex)) {
        out.enough_relations = false;
        return ok_status();
    }

    // Step 4: Cavallar / CADO-NFS 2-Clique Excess Removal (purge.keep = target_excess + 64, e.g. 160).
    // Connected components of the degree-2 ideal graph are merged-weight cliques: deleting 1 relation
    // from a heavy tree-clique triggers singleton peeling that removes the ENTIRE clique for only 1 unit
    // of excess (and never overshoots below `keep`)!
    size_t excess = alive_rels - (size_t(alive_cols) + size_t(num_fixed_dense));
    const size_t keep = size_t(params.target_excess) + 64u;
    if (excess > keep) {
        frame_scope clq_sc(scratch);
        const size_t need_clq = size_t(total_cols) * 3u * sizeof(uint32_t) + R * 3u * sizeof(uint32_t) +
                                alive_rels * sizeof(uint32_t) + 4096u;
        if (scratch.room() >= need_clq) {
            uint32_t *col_xor = scratch.take<uint32_t>(total_cols);
            uint32_t *col_first = scratch.take<uint32_t>(total_cols);
            uint32_t *queue = scratch.take<uint32_t>(total_cols);
            uint32_t *uf_par = scratch.take<uint32_t>(R);
            uint32_t *uf_w = scratch.take<uint32_t>(R);
            uint32_t *uf_rep = scratch.take<uint32_t>(R);
            uint32_t *live_r = scratch.take<uint32_t>(alive_rels);

            std::memset(col_xor, 0, size_t(total_cols) * sizeof(uint32_t));
            size_t n_live = 0;
            for (size_t r = 0; r < R; ++r) {
                if (!alive[r]) continue;
                live_r[n_live++] = uint32_t(r);
                for (uint32_t k = rel_ptr[r]; k < rel_ptr[r + 1u]; ++k) col_xor[rel_cols[k]] ^= uint32_t(r);
            }

            auto uf_find = [&](uint32_t x) noexcept -> uint32_t {
                while (uf_par[x] != x) {
                    uf_par[x] = uf_par[uf_par[x]];
                    x = uf_par[x];
                }
                return x;
            };

            uint32_t w_hist[4096];
            for (int pass = 0; pass < 24 && excess > keep; ++pass) {
                size_t new_live = 0;
                for (size_t idx = 0; idx < n_live; ++idx) {
                    const uint32_t r = live_r[idx];
                    if (!alive[r]) continue;
                    live_r[new_live++] = r;
                    uf_par[r] = r;
                    uf_w[r] = rel_ptr[r + 1u] - rel_ptr[r];
                    uf_rep[r] = r;
                }
                n_live = new_live;
                if (n_live == 0) break;

                std::memset(col_first, 0xff, size_t(total_cols) * sizeof(uint32_t));
                for (size_t idx = 0; idx < n_live; ++idx) {
                    const uint32_t r = live_r[idx];
                    for (uint32_t k = rel_ptr[r]; k < rel_ptr[r + 1u]; ++k) {
                        const uint32_t c = rel_cols[k];
                        if (col_deg[c] != 2u) continue;
                        if (col_first[c] == kNil) {
                            col_first[c] = r;
                        } else {
                            uint32_t a = uf_find(col_first[c]);
                            uint32_t b = uf_find(r);
                            if (a != b) {
                                uf_par[b] = a;
                                const uint32_t wa = uf_w[a] + uf_w[b];
                                uf_w[a] = (wa >= 2u) ? (wa - 2u) : 0u;
                                if ((rel_ptr[uf_rep[b] + 1u] - rel_ptr[uf_rep[b]]) >
                                    (rel_ptr[uf_rep[a] + 1u] - rel_ptr[uf_rep[a]])) {
                                    uf_rep[a] = uf_rep[b];
                                }
                            } else if (uf_w[a] >= 2u) {
                                uf_w[a] -= 2u;
                            }
                        }
                    }
                }

                // O(n_live) exact top-k selection by merged clique weight via 4096-bin histogram!
                std::memset(w_hist, 0, sizeof(w_hist));
                size_t n_clq = 0;
                for (size_t idx = 0; idx < n_live; ++idx) {
                    const uint32_t r = live_r[idx];
                    if (uf_par[r] == r) {
                        const uint32_t w = uf_w[r] < 4095u ? uf_w[r] : 4095u;
                        ++w_hist[w];
                        ++n_clq;
                    }
                }
                if (n_clq == 0) break;

                const size_t diff = excess - keep;
                const size_t batch = (diff <= 64u) ? diff : (diff <= 512u ? ((diff + 1u) >> 1) : ((diff * 2u) / 3u));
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

                size_t deleted = 0;
                size_t qt = 0;
                for (size_t idx = 0; idx < n_live && deleted < batch; ++idx) {
                    const uint32_t root = live_r[idx];
                    if (uf_par[root] != root) continue;
                    const uint32_t w = uf_w[root] < 4095u ? uf_w[root] : 4095u;
                    if (w < w_cut) continue;
                    if (w == w_cut) {
                        if (eq_rem == 0u) continue;
                        --eq_rem;
                    }
                    const uint32_t r = uf_rep[root];
                    if (!alive[r]) continue;
                    alive[r] = 0u;
                    --alive_rels;
                    ++deleted;
                    for (uint32_t k = rel_ptr[r]; k < rel_ptr[r + 1u]; ++k) {
                        const uint32_t c = rel_cols[k];
                        col_xor[c] ^= r;
                        if (--col_deg[c] == 1u) queue[qt++] = c;
                    }
                }
                if (deleted == 0) break;

                size_t qh = 0;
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

                alive_cols = 0u;
                for (uint32_t c = 0; c < total_cols; ++c) {
                    if (col_deg[c] >= 2u) ++alive_cols;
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

    // Step 5: Exact Cavallar/Bouvier Markowitz k-way Merge (priority-0 deg-1/2 queue + binary min-fill heap).
    const uint32_t S = uint32_t(alive_rels);
    size_t purged_nnz = 0;
    for (size_t r = 0; r < R; ++r) {
        if (alive[r]) purged_nnz += rel_ptr[r + 1u] - rel_ptr[r];
    }

    const size_t q12_cap = size_t(total_cols) + 64u;
    const size_t heap_cap = size_t(total_cols) * 3u + 1024u;
    const size_t hist_cap = size_t(S) * 8u + 1024u;
    const size_t fixed_56 =
        size_t(S) * (sizeof(uint32_t) * 4u + 1u + (num_fixed_dense ? sizeof(uint64_t) : 0u)) +
        size_t(total_cols) * (sizeof(uint32_t) * 3u + 1u + sizeof(col_deg_pair)) +
        q12_cap * sizeof(uint32_t) + heap_cap * sizeof(uint64_t) + hist_cap * sizeof(merge_op) + 65536u;
    const size_t min_an_units = (purged_nnz > size_t(S) ? purged_nnz : size_t(S)) + 256u;
    const size_t min_an_bytes = min_an_units * (sizeof(uint32_t) + sizeof(col_node));
    if (scratch.room() < fixed_56 + min_an_bytes) {
        return status{code::insufficient, subject::memory_bytes, 0, fixed_56 + min_an_bytes, scratch.room()};
    }
    const size_t max_an_units = (scratch.room() - fixed_56) / (sizeof(uint32_t) + sizeof(col_node));
    const size_t want_cap = purged_nnz * 16u + size_t(S) * 128u + 4096u;
    const size_t arena_cap = want_cap < max_an_units ? want_cap : max_an_units;
    const size_t node_cap = arena_cap;

    uint32_t *slot_orig = scratch.take<uint32_t>(S);
    uint32_t *slot_off = scratch.take<uint32_t>(S);
    uint32_t *slot_len = scratch.take<uint32_t>(S);
    uint8_t *slot_alive = scratch.take<uint8_t>(S);
    uint64_t *slot_dense = num_fixed_dense ? scratch.take<uint64_t>(S) : nullptr;

    uint32_t *arena = scratch.take<uint32_t>(arena_cap);
    size_t arena_used = 0;

    col_node *nodes = scratch.take<col_node>(node_cap);
    size_t node_used = 0;

    uint32_t *col_head = scratch.take<uint32_t>(total_cols);
    for (uint32_t c = 0; c < total_cols; ++c) col_head[c] = kNil;

    uint32_t *q12 = scratch.take<uint32_t>(q12_cap);
    uint8_t *in_q12 = scratch.take<uint8_t>(total_cols);
    std::memset(in_q12, 0, size_t(total_cols));
    size_t q12_h = 0, q12_t = 0;

    uint64_t *heap = scratch.take<uint64_t>(heap_cap);
    uint32_t *col_hcost = scratch.take<uint32_t>(total_cols);
    std::memset(col_hcost, 0xff, size_t(total_cols) * sizeof(uint32_t));
    size_t heap_sz = 0;

    merge_op *hist = scratch.take<merge_op>(hist_cap);
    size_t hist_len = 0;

    // Populate slots and column inverted lists
    std::memset(col_deg, 0, size_t(total_cols) * sizeof(uint32_t));
    const uint64_t dense_mask = (num_fixed_dense >= 64u) ? ~uint64_t(0) : ((1ull << num_fixed_dense) - 1ull);
    uint32_t s_idx = 0;
    for (size_t r = 0; r < R; ++r) {
        if (!alive[r]) continue;
        const uint32_t len = rel_ptr[r + 1u] - rel_ptr[r];
        slot_orig[s_idx] = uint32_t(r);
        slot_off[s_idx] = uint32_t(arena_used);
        slot_len[s_idx] = len;
        slot_alive[s_idx] = 1u;
        if (slot_dense) slot_dense[s_idx] = rel_dense ? (rel_dense[r] & dense_mask) : 0ull;
        for (uint32_t k = 0; k < len; ++k) {
            const uint32_t c = rel_cols[rel_ptr[r] + k];
            arena[arena_used + k] = c;
            ++col_deg[c];
            nodes[node_used] = {s_idx, col_head[c]};
            col_head[c] = uint32_t(node_used++);
        }
        arena_used += len;
        ++s_idx;
    }

    uint32_t active_slots = S;
    size_t active_nnz = purged_nnz;
    const uint32_t max_k_lim = params.max_merge_deg <= 32u ? params.max_merge_deg : 32u;

    auto q12_push = [&](uint32_t c) noexcept {
        if (!in_q12[c]) {
            in_q12[c] = 1u;
            q12[q12_t] = c;
            if (++q12_t == q12_cap) q12_t = 0;
        }
    };

    auto heap_push = [&](uint32_t cost, uint32_t c) noexcept {
        if (cost >= col_hcost[c] || heap_sz >= heap_cap) return;
        col_hcost[c] = cost;
        const uint64_t val = (uint64_t(cost) << 32u) | uint64_t(c);
        size_t i = heap_sz++;
        heap[i] = val;
        while (i > 0u) {
            const size_t p = (i - 1u) >> 1u;
            if (heap[p] <= heap[i]) break;
            algo::swap(heap[p], heap[i]);
            i = p;
        }
    };

    auto heap_pop = [&]() noexcept -> uint64_t {
        const uint64_t top = heap[0];
        const uint64_t last = heap[--heap_sz];
        if (heap_sz > 0u) {
            size_t i = 0u;
            for (;;) {
                const size_t l = (i << 1u) + 1u;
                if (l >= heap_sz) break;
                const size_t r = l + 1u;
                const size_t ch = (r < heap_sz && heap[r] < heap[l]) ? r : l;
                if (last <= heap[ch]) break;
                heap[i] = heap[ch];
                i = ch;
            }
            heap[i] = last;
        }
        return top;
    };

    // Gather live members of column `c` while compacting dead/stale/duplicate nodes in-place!
    auto gather_live_members = [&](uint32_t c, uint32_t *members, uint32_t cap) noexcept -> uint32_t {
        uint32_t cnt = 0;
        uint32_t prev = kNil;
        uint32_t ni = col_head[c];
        while (ni != kNil) {
            const uint32_t nxt = nodes[ni].next;
            const uint32_t sl = nodes[ni].slot;
            if (!slot_alive[sl] || !sorted_contains(arena + slot_off[sl], slot_len[sl], c)) {
                if (prev == kNil)
                    col_head[c] = nxt;
                else
                    nodes[prev].next = nxt;
                ni = nxt;
                continue;
            }
            bool dup = false;
            const uint32_t chk = cnt < cap ? cnt : cap;
            for (uint32_t m = 0; m < chk; ++m) {
                if (members[m] == sl) {
                    dup = true;
                    break;
                }
            }
            if (dup) {
                if (prev == kNil)
                    col_head[c] = nxt;
                else
                    nodes[prev].next = nxt;
                ni = nxt;
                continue;
            }
            if (cnt < cap) members[cnt] = sl;
            ++cnt;
            prev = ni;
            ni = nxt;
        }
        return cnt;
    };

    auto schedule_col = [&](uint32_t c, bool use_heap) noexcept {
        const uint32_t deg = col_deg[c];
        if (deg == 0u) return;
        if (deg <= 2u) {
            q12_push(c);
            return;
        }
        if (!use_heap || deg > max_k_lim) return;
        uint32_t mem[34];
        const uint32_t k = gather_live_members(c, mem, 34u);
        if (k <= 2u) {
            col_deg[c] = k;
            if (k >= 1u) q12_push(c);
            else col_head[c] = kNil;
            return;
        }
        if (k > max_k_lim) return;
        uint32_t min_w = slot_len[mem[0]];
        for (uint32_t m = 1u; m < k; ++m) {
            if (slot_len[mem[m]] < min_w) min_w = slot_len[mem[m]];
        }
        const uint32_t cost = (k - 2u) * min_w;
        heap_push(cost, c);
    };

    // In-place compaction of `arena` + zero-tombstone rebuild of `col_head`/`nodes` whenever bump
    // buffers approach capacity. Reuses `nodes[]` temporarily to sort live slots by ascending `slot_off`,
    // so `memmove` down to offset 0..active_nnz is strictly overlap-safe with zero extra memory!
    auto compact_arena_and_nodes = [&]() noexcept {
        size_t n_live = 0;
        for (uint32_t s = 0; s < S; ++s) {
            if (slot_alive[s]) nodes[n_live++] = {s, slot_off[s]};
        }
        algo::sort(nodes, nodes + n_live,
                   [](const col_node &a, const col_node &b) noexcept { return a.next < b.next; });
        size_t new_off = 0;
        for (size_t i = 0; i < n_live; ++i) {
            const uint32_t s = nodes[i].slot;
            const uint32_t old_off = nodes[i].next;
            const uint32_t len = slot_len[s];
            if (len > 0u && new_off != size_t(old_off)) {
                std::memmove(arena + new_off, arena + old_off, size_t(len) * sizeof(uint32_t));
            }
            slot_off[s] = uint32_t(new_off);
            new_off += len;
        }
        arena_used = new_off;
        for (uint32_t c = 0; c < total_cols; ++c) col_head[c] = kNil;
        node_used = 0;
        for (uint32_t s = 0; s < S; ++s) {
            if (!slot_alive[s]) continue;
            const uint32_t *scols = arena + slot_off[s];
            const uint32_t len = slot_len[s];
            for (uint32_t j = 0; j < len; ++j) {
                const uint32_t cc = scols[j];
                nodes[node_used] = {s, col_head[cc]};
                col_head[cc] = uint32_t(node_used++);
            }
        }
    };

    auto execute_merge = [&](uint32_t c, const uint32_t *members, uint32_t k, uint32_t piv_idx, bool is_lp,
                             bool use_heap) noexcept -> bool {
        if (k == 1u) {
            const uint32_t p = members[0];
            slot_alive[p] = 0u;
            --active_slots;
            active_nnz -= slot_len[p];
            const uint32_t *pc = arena + slot_off[p];
            for (uint32_t j = 0; j < slot_len[p]; ++j) {
                const uint32_t c2 = pc[j];
                if (col_deg[c2] > 0u) {
                    --col_deg[c2];
                    if (c2 != c && col_deg[c2] >= 1u && col_deg[c2] <= max_k_lim) schedule_col(c2, use_heap);
                }
            }
            col_deg[c] = 0u;
            col_head[c] = kNil;
            col_hcost[c] = UINT32_MAX;
            return true;
        }

        const uint32_t p = members[piv_idx];
        const uint32_t wp = slot_len[p];
        if (!is_lp && k >= 3u) {
            if (active_slots <= params.target_excess + num_fixed_dense + 96u) return false;
            const size_t est_nnz = active_nnz + size_t(k - 2u) * wp;
            if (est_nnz > size_t(params.target_avg_weight) * (active_slots - 1u)) return false;
        }
        if (active_slots <= params.target_excess + num_fixed_dense + 16u) return false;
        if (hist_len + (k - 1u) > hist_cap) return false;

        size_t need_arena = 0;
        for (uint32_t m = 0; m < k; ++m) {
            if (m != piv_idx) need_arena += slot_len[members[m]] + wp;
        }
        const size_t need_nodes = size_t(k - 1u) * wp;
        if (arena_used + need_arena > arena_cap || node_used + need_nodes > node_cap) {
            compact_arena_and_nodes();
            if (arena_used + need_arena > arena_cap || node_used + need_nodes > node_cap) return false;
        }

        // Retire pivot p (save old degrees so we only reschedule columns whose net degree strictly dropped)
        uint32_t p_deg0[1024];
        slot_alive[p] = 0u;
        --active_slots;
        active_nnz -= wp;
        const uint32_t *pcols = arena + slot_off[p];
        const uint64_t pdense = slot_dense ? slot_dense[p] : 0ull;
        for (uint32_t j = 0; j < wp; ++j) {
            const uint32_t c2 = pcols[j];
            if (j < 1024u) p_deg0[j] = col_deg[c2];
            if (col_deg[c2] > 0u) --col_deg[c2];
        }

        // Merge p into each remaining member slot r
        for (uint32_t m = 0; m < k; ++m) {
            if (m == piv_idx) continue;
            const uint32_t r = members[m];
            const uint32_t wr = slot_len[r];
            const uint32_t *rcols = arena + slot_off[r];
            uint32_t *dst = arena + arena_used;
            const size_t nw = sorted_symdiff(rcols, wr, pcols, wp, dst);
            if (slot_dense) slot_dense[r] ^= pdense;

            size_t ir = 0, ip = 0;
            while (ir < wr && ip < wp) {
                if (rcols[ir] < pcols[ip]) {
                    ++ir;
                } else if (pcols[ip] < rcols[ir]) {
                    const uint32_t c_add = pcols[ip++];
                    ++col_deg[c_add];
                    nodes[node_used] = {r, col_head[c_add]};
                    col_head[c_add] = uint32_t(node_used++);
                } else {
                    const uint32_t c_rem = rcols[ir];
                    if (col_deg[c_rem] > 0u) --col_deg[c_rem];
                    ++ir;
                    ++ip;
                }
            }
            while (ip < wp) {
                const uint32_t c_add = pcols[ip++];
                ++col_deg[c_add];
                nodes[node_used] = {r, col_head[c_add]};
                col_head[c_add] = uint32_t(node_used++);
            }

            active_nnz = active_nnz - wr + nw;
            slot_off[r] = uint32_t(arena_used);
            slot_len[r] = uint32_t(nw);
            arena_used += nw;
            hist[hist_len++] = {r, p};
        }

        col_deg[c] = 0u;
        col_head[c] = kNil;
        col_hcost[c] = UINT32_MAX;

        // Reschedule only pivot columns that fell into deg <= 2 or strictly decreased in degree!
        for (uint32_t j = 0; j < wp; ++j) {
            const uint32_t c2 = pcols[j];
            if (c2 == c) continue;
            const uint32_t d = col_deg[c2];
            if (d == 0u || d > max_k_lim) continue;
            if (d <= 2u) {
                q12_push(c2);
            } else if (use_heap && (j >= 1024u || d < p_deg0[j])) {
                schedule_col(c2, true);
            }
        }
        return true;
    };

    auto try_merge_col = [&](uint32_t c, uint32_t max_k, bool is_lp, bool use_heap) noexcept -> bool {
        if (col_deg[c] == 0u || col_deg[c] > max_k) return false;
        uint32_t members[34];
        const uint32_t k = gather_live_members(c, members, 34u);
        if (k == 0u) {
            col_deg[c] = 0u;
            col_head[c] = kNil;
            col_hcost[c] = UINT32_MAX;
            return false;
        }
        if (k == 1u) return execute_merge(c, members, 1u, 0u, is_lp, use_heap);
        if (k > max_k) {
            col_deg[c] = k;
            return false;
        }
        uint32_t piv_idx = 0;
        uint32_t min_w = slot_len[members[0]];
        for (uint32_t m = 1u; m < k; ++m) {
            if (slot_len[members[m]] < min_w) {
                min_w = slot_len[members[m]];
                piv_idx = m;
            }
        }
        return execute_merge(c, members, k, piv_idx, is_lp, use_heap);
    };

    auto drain_q12 = [&](bool use_heap) noexcept {
        while (q12_h != q12_t) {
            const uint32_t c = q12[q12_h];
            if (++q12_h == q12_cap) q12_h = 0;
            in_q12[c] = 0u;
            if (col_deg[c] == 1u || col_deg[c] == 2u) {
                try_merge_col(c, 2u, c >= lp_col_start, use_heap);
            }
        }
    };

    // Pass 5a: Eliminate LP columns first when separated (SIQS)
    if (lp_col_start < total_cols) {
        const uint32_t lp_max_k = params.max_merge_deg > 12u ? params.max_merge_deg : 12u;
        for (uint32_t k = 2u; k <= lp_max_k; ++k) {
            for (uint32_t c = lp_col_start; c < total_cols; ++c) {
                if (col_deg[c] >= 1u && col_deg[c] <= k) try_merge_col(c, k, true, false);
            }
        }
    }

    // Pass 5b: Collapse ALL degree-1/2 chains unconditionally via priority-0 queue BEFORE any k >= 3 fill-in!
    for (uint32_t c = 0; c < total_cols; ++c) {
        if (col_deg[c] == 1u || col_deg[c] == 2u) q12_push(c);
    }
    drain_q12(false);

    // Pass 5c: Exact Markowitz min-fill binary heap over all remaining sparse columns (k = 3 .. max_merge_deg)
    if (max_k_lim >= 3u) {
        for (uint32_t c = 0; c < total_cols; ++c) {
            if (col_deg[c] >= 3u && col_deg[c] <= max_k_lim) schedule_col(c, true);
        }

        while (heap_sz > 0u) {
            drain_q12(true);
            if (active_slots <= params.target_excess + num_fixed_dense + 96u) break;
            if (active_nnz >= size_t(params.target_avg_weight) * active_slots) break;

            const uint64_t entry = heap_pop();
            const uint32_t old_cost = uint32_t(entry >> 32u);
            const uint32_t c = uint32_t(entry);
            if (old_cost != col_hcost[c]) continue;  // superseded stale entry
            col_hcost[c] = UINT32_MAX;

            if (col_deg[c] == 0u || col_deg[c] > max_k_lim) continue;
            uint32_t members[34];
            const uint32_t k = gather_live_members(c, members, 34u);
            if (k == 0u) {
                col_deg[c] = 0u;
                col_head[c] = kNil;
                continue;
            }
            if (k <= 2u) {
                execute_merge(c, members, k, 0u, c >= lp_col_start, true);
                continue;
            }
            if (k > max_k_lim) {
                col_deg[c] = k;
                continue;
            }
            uint32_t piv_idx = 0;
            uint32_t min_w = slot_len[members[0]];
            for (uint32_t m = 1u; m < k; ++m) {
                if (slot_len[members[m]] < min_w) {
                    min_w = slot_len[members[m]];
                    piv_idx = m;
                }
            }
            const uint32_t cur_cost = (k - 2u) * min_w;
            if (cur_cost > old_cost && heap_sz < heap_cap) {
                heap_push(cur_cost, c);
                continue;
            }
            if (!execute_merge(c, members, k, piv_idx, c >= lp_col_start, true)) {
                // Stop if global density or arena budget reached
                if (active_nnz + size_t(k - 2u) * min_w > size_t(params.target_avg_weight) * (active_slots - 1u)) {
                    break;
                }
            }
        }
        drain_q12(false);
    }

    // Step 6: Exact recount & final matrix packing into `persist`
    std::memset(col_deg, 0, size_t(total_cols) * sizeof(uint32_t));
    uint32_t final_cols = 0;
    for (uint32_t s = 0; s < S; ++s) {
        if (!slot_alive[s]) continue;
        ++final_cols;
        const uint32_t *scols = arena + slot_off[s];
        for (uint32_t j = 0; j < slot_len[s]; ++j) ++col_deg[scols[j]];
    }

    col_deg_pair *active_row_list = scratch.take<col_deg_pair>(total_cols ? total_cols : 1u);
    uint32_t active_sparse_rows = 0;
    for (uint32_t c = 0; c < total_cols; ++c) {
        if (col_deg[c] > 0u) active_row_list[active_sparse_rows++] = {col_deg[c], c};
    }

    const uint32_t final_rows = num_fixed_dense + active_sparse_rows;
    if (final_cols <= final_rows || final_rows == 0u) {
        out.enough_relations = false;
        return ok_status();
    }

    // Sort active sparse rows by degree DESCENDING so heaviest pack into remaining dense_cols slots above num_fixed_dense!
    algo::sort(active_row_list, active_row_list + active_sparse_rows);
    uint32_t *row_remap = scratch.take<uint32_t>(total_cols ? total_cols : 1u);
    for (uint32_t c = 0; c < total_cols; ++c) row_remap[c] = kNil;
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

    size_t cp = 0;
    uint32_t col_id = 0;
    for (uint32_t s = 0; s < S; ++s) {
        if (!slot_alive[s]) continue;
        out.col_slot[col_id] = s;
        M.col_ptr[col_id] = uint32_t(cp);
        uint64_t dmask = slot_dense ? slot_dense[s] : 0ull;
        const uint32_t *scols = arena + slot_off[s];
        const uint32_t slen = slot_len[s];
        for (uint32_t j = 0; j < slen; ++j) {
            const uint32_t nr = row_remap[scols[j]];
            if (nr < dense_rows) {
                dmask |= 1ull << nr;
            } else {
                M.col_rows[cp++] = nr - dense_rows;
            }
        }
        M.dense_cols[col_id] = dmask;
        ++col_id;
    }
    M.col_ptr[final_cols] = uint32_t(cp);
    SBN4_INVARIANT(cp == sparse_nnz, "filter: CSC sparse_nnz mismatch");

    M.row_ptr[0] = 0;
    for (uint32_t i = 0; i < sparse_rows; ++i) M.row_ptr[i + 1u] = M.row_ptr[i] + active_row_list[extra_d + i].deg;
    SBN4_INVARIANT(M.row_ptr[sparse_rows] == sparse_nnz, "filter: CSR sparse_nnz mismatch");

    if (sparse_nnz > 0) {
        uint32_t *row_cur = scratch.take<uint32_t>(sparse_rows);
        std::memcpy(row_cur, M.row_ptr, size_t(sparse_rows) * sizeof(uint32_t));
        for (uint32_t j = 0; j < final_cols; ++j) {
            for (uint32_t k = M.col_ptr[j]; k < M.col_ptr[j + 1u]; ++k) {
                const uint32_t sr = M.col_rows[k];
                M.row_cols[row_cur[sr]++] = j;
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
    const size_t step5_peak = S_est * (sizeof(uint32_t) * 4u + 1u) +
                              merge_nnz * (sizeof(uint32_t) + sizeof(col_node)) + max_hist * sizeof(merge_op) +
                              max_cols * (sizeof(uint32_t) * 4u + 1u + sizeof(uint64_t) * 3u + sizeof(col_deg_pair)) +
                              262144u;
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

    return filter_prune_merge_pack(R, total_cols, fb_cols, 0u, nullptr, alive, rel_ptr, rel_cols, col_deg, alive_rels,
                                   alive_cols, params, persist, scratch, out);
}

// ============================================================================
// GNFS / Canonical 64-bit Ideal Stream Filter (parallel radix sort + dense QC)
// ============================================================================

void filter_ideals_bytes(size_t num_rels, size_t total_entries, size_t est_surv_slots, size_t &persist_bytes,
                         size_t &scratch_bytes) noexcept {
    const size_t R = num_rels ? num_rels : 1u;
    const size_t E = total_entries > R * 8u ? total_entries : R * 8u;
    const size_t S_est = est_surv_slots > 0 ? est_surv_slots : R;
    const size_t max_cols = (S_est * 2u > R ? S_est * 2u : R) + 4096u;
    const size_t persist_nnz = S_est * 96u + 65536u;
    const size_t merge_nnz = S_est * 120u + 65536u;
    const size_t max_hist = S_est * 8u + 4096u;

    persist_bytes = S_est * sizeof(uint32_t) * 2u + max_hist * sizeof(merge_op) + S_est * sizeof(uint64_t) +
                    (S_est + 65u) * sizeof(uint32_t) + (S_est + 1u) * sizeof(uint32_t) +
                    2u * persist_nnz * sizeof(uint32_t) + 262144u;

    // Step 2 peak: 2 * E * sizeof(ideal_pair) (array + parallel radix tmp) + R * (hash_rel + rel_ptr + alive)
    const size_t step2_peak = 2u * E * sizeof(ideal_pair) + R * (sizeof(hash_rel) * 2u + sizeof(uint32_t) * 2u + 2u) +
                              E * sizeof(uint32_t) + 524288u;
    const size_t step5_peak = E * sizeof(uint32_t) + R * (sizeof(uint32_t) + 1u) +
                              S_est * (sizeof(uint32_t) * 4u + sizeof(uint64_t) + 1u) +
                              merge_nnz * (sizeof(uint32_t) + sizeof(col_node)) + max_hist * sizeof(merge_op) +
                              max_cols * (sizeof(uint32_t) * 5u + 1u + sizeof(uint64_t) * 3u + sizeof(col_deg_pair)) +
                              524288u;
    scratch_bytes = (step2_peak > step5_peak ? step2_peak : step5_peak) + 524288u;
}

status filter_run_ideals(const ideal_source_view &src, const filter_params &params, const team_view &tv, frame &persist,
                         frame &scratch, filter_result &out) noexcept {
    out = {};
    if (src.num_rels == 0) return ok_status();
    const size_t R = src.num_rels;
    const uint32_t num_fixed_dense = src.num_fixed_dense <= 64u ? src.num_fixed_dense : 64u;
    const uint64_t dense_mask = (num_fixed_dense >= 64u) ? ~uint64_t(0) : ((1ull << num_fixed_dense) - 1ull);

    frame_scope sc(scratch);

    uint8_t *alive = scratch.take<uint8_t>(R);

    // Step 1: Parallel hash & dedup of identical canonical ideal vectors
    {
        frame_scope hsc(scratch);
        hash_rel *hlist = scratch.take<hash_rel>(R);
        const unsigned nw = (tv.t != nullptr && tv.width > 1u && R >= 4096u) ? tv.width : 1u;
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
                    const uint64_t qb = (src.rel_dense && num_fixed_dense) ? (src.rel_dense[rb] & dense_mask) : 0ull;
                    if (qa != qb) continue;
                    if (la == 0u || std::memcmp(src.col_ids + src.rel_off[ra], src.col_ids + src.rel_off[rb],
                                                size_t(la) * sizeof(uint64_t)) == 0) {
                        alive[rb] = 0u;
                    }
                }
            }
            i = j;
        }
        out.unique_rels = unique_rels;
    }

    // Step 2: Collect all `(ideal_id, rel)` pairs from alive relations, parallel radix-sort by `id`,
    // immediately kill degree-1 ideals, and compact remaining ideals into `0 .. total_cols - 1`!
    size_t alive_entries = 0;
    for (size_t r = 0; r < R; ++r) {
        if (alive[r]) alive_entries += src.rel_len[r];
    }
    if (alive_entries == 0) {
        out.enough_relations = false;
        return ok_status();
    }

    uint32_t *rel_ptr = scratch.take<uint32_t>(R + 1u);
    uint32_t *rel_cols = scratch.take<uint32_t>(alive_entries);
    uint32_t total_cols = 0;

    {
        frame_scope psc(scratch);
        ideal_pair *pairs = scratch.take<ideal_pair>(alive_entries);
        size_t pos = 0;
        for (size_t r = 0; r < R; ++r) {
            if (!alive[r]) continue;
            const uint64_t *cols = src.col_ids + src.rel_off[r];
            const uint16_t len = src.rel_len[r];
            for (uint16_t k = 0; k < len; ++k) pairs[pos++] = {cols[k], uint32_t(r)};
        }

        // Parallel radix sort by 64-bit ideal_id (hash-mix? No, direct key gives deterministic order!)
        parallel_radix_sort(pairs, pos, [](const ideal_pair &x) noexcept { return x.id; }, tv, scratch);

        // Pass 2a: Count surviving relations' lengths & kill degree-1 ideals immediately!
        uint32_t *rel_cnt = scratch.take<uint32_t>(R);
        std::memset(rel_cnt, 0, R * sizeof(uint32_t));
        for (size_t i = 0; i < pos;) {
            size_t j = i + 1u;
            while (j < pos && pairs[j].id == pairs[i].id) ++j;
            if (j - i == 1u) {
                alive[pairs[i].rel] = 0u;
                pairs[i].id = UINT64_MAX;
            } else {
                const uint32_t cid = total_cols++;
                for (size_t k = i; k < j; ++k) {
                    pairs[k].id = cid;
                    ++rel_cnt[pairs[k].rel];
                }
            }
            i = j;
        }

        // Build rel_ptr prefix sums for still-alive relations
        size_t cur_off = 0;
        for (size_t r = 0; r < R; ++r) {
            rel_ptr[r] = uint32_t(cur_off);
            if (alive[r]) cur_off += rel_cnt[r];
            rel_cnt[r] = rel_ptr[r];  // reuse as write cursor
        }
        rel_ptr[R] = uint32_t(cur_off);

        // Scatter compact column IDs directly in ascending column order (since pairs[] is ALREADY sorted by cid!)
        for (size_t k = 0; k < pos; ++k) {
            if (pairs[k].id == UINT64_MAX) continue;
            const uint32_t r = pairs[k].rel;
            if (!alive[r]) continue;
            rel_cols[rel_cnt[r]++] = uint32_t(pairs[k].id);
        }
    }

    if (total_cols == 0) {
        out.enough_relations = false;
        return ok_status();
    }

    // Step 3: Iterative singleton peeling via O(nnz) XOR-trick
    uint32_t *col_deg = scratch.take<uint32_t>(total_cols);
    uint32_t *col_xor = scratch.take<uint32_t>(total_cols);
    std::memset(col_deg, 0, size_t(total_cols) * sizeof(uint32_t));
    std::memset(col_xor, 0, size_t(total_cols) * sizeof(uint32_t));

    size_t alive_rels = 0;
    for (size_t r = 0; r < R; ++r) {
        if (!alive[r]) continue;
        ++alive_rels;
        for (uint32_t k = rel_ptr[r]; k < rel_ptr[r + 1u]; ++k) {
            const uint32_t c = rel_cols[k];
            ++col_deg[c];
            col_xor[c] ^= uint32_t(r);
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
    return filter_prune_merge_pack(R, total_cols, total_cols, num_fixed_dense, src.rel_dense, alive, rel_ptr, rel_cols,
                                   col_deg, alive_rels, alive_cols, params, persist, scratch, out);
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
