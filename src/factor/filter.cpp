// SPDX-License-Identifier: LGPL-3.0-or-later
// Unified index-calculus relation filter (Purge + Cavallar Markowitz Merge + Matrix Packing).
// Zero heap allocation, zero TLS (contract 01).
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

struct rel_weight {
    uint32_t w;
    uint32_t rel;
    bool operator<(const rel_weight &o) const noexcept { return w > o.w || (w == o.w && rel < o.rel); }  // descending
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

}  // namespace

void filter_bytes(size_t num_rels, uint32_t fb_size, size_t raw_entries, size_t &persist_bytes,
                  size_t &scratch_bytes) noexcept {
    const size_t R = num_rels ? num_rels : 1u;
    const size_t F = size_t(fb_size) + 1u;
    const size_t E = raw_entries > R * 16u ? raw_entries : R * 16u;
    // Post-purge surviving slots S are bounded by ~3.5x FB size (singletons & excess cliques are pruned before merge).
    const size_t S_est = (R < 4u * F + 4096u) ? R : (4u * F + 4096u);
    const size_t max_lp_cols = R + (R >> 1) + 64u;
    const size_t max_cols = F + max_lp_cols;
    const size_t persist_nnz = S_est * 72u + 65536u;
    const size_t merge_nnz = S_est * 128u + 65536u;
    const size_t max_hist = S_est * 6u + 4096u;

    persist_bytes = S_est * sizeof(uint32_t) * 2u                     // slot_orig_rel + col_slot
                    + max_hist * sizeof(merge_op)                     // history
                    + S_est * sizeof(uint64_t)                        // dense_cols
                    + (S_est + F + 1u) * sizeof(uint32_t)             // row_ptr
                    + (S_est + 1u) * sizeof(uint32_t)                 // col_ptr
                    + 2u * persist_nnz * sizeof(uint32_t)             // row_cols + col_rows
                    + 131072u;

    const size_t base_scratch = (E + R * 16u) * sizeof(uint32_t)      // odd_fb_data
                                + E * sizeof(uint32_t)                // rel_cols
                                + R * (sizeof(uint32_t) * 5u + sizeof(uint64_t) * 3u + 2u + sizeof(hash_rel))
                                + max_cols * sizeof(uint32_t) * 3u;   // col_deg, col_xor, queue
    const size_t step2_peak = R * 3u * sizeof(lp_entry) + 65536u;
    const size_t step5_peak = S_est * (sizeof(uint32_t) * 4u + 1u)
                              + merge_nnz * (sizeof(uint32_t) + sizeof(col_node))
                              + max_hist * sizeof(merge_op)
                              + max_cols * (sizeof(uint32_t) * 2u + sizeof(col_deg_pair))
                              + 262144u;
    scratch_bytes = base_scratch + (step2_peak > step5_peak ? step2_peak : step5_peak) + 262144u;
}

status filter_run(const relation_source_view &src, const filter_params &params, frame &persist, frame &scratch,
                  filter_result &out) noexcept {
    out = {};
    if (src.num_rels == 0 || src.fb_size == 0) return ok_status();

    const size_t R = src.num_rels;
    const uint32_t fb_cols = src.fb_size + 1u;  // col 0 = sign (-1), col 1..fb_size = FB primes

    frame_scope sc(scratch);

    // Count raw FB entries so we size buffers tightly to actual input.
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

        // Cancel even-multiplicity FB columns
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

        // Sort & cancel even-multiplicity LPs (rare, e.g., square cofactor)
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

    // Deduplicate identical odd-parity ideal vectors (avoids trivial u == u dependencies)
    algo::sort(hlist, hlist + R);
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
        algo::sort(lp_list, lp_list + lp_pos);

        for (size_t i = 0; i < lp_pos;) {
            size_t j = i + 1u;
            while (j < lp_pos && lp_list[j].lp == lp_list[i].lp) ++j;
            if (j - i == 1u) {
                // LP appears only once across entire relation pool -> instant singleton kill!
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
        // Keep each relation's column list sorted ascending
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

    out.purged_rels = uint32_t(alive_rels);
    out.purged_cols = alive_cols;
    if (alive_rels <= alive_cols) {
        out.enough_relations = false;
        return ok_status();
    }

    // Step 4: Excess clique pruning (drop heaviest relations that cannot create new singletons).
    size_t excess = alive_rels - alive_cols;
    const size_t prune_hi = size_t(params.target_excess) + 64u;
    const size_t prune_lo = size_t(params.target_excess) + 32u;
    if (excess > prune_hi) {
        frame_scope rw_sc(scratch);
        rel_weight *rw = scratch.take<rel_weight>(alive_rels);
        size_t idx = 0;
        for (size_t r = 0; r < R; ++r) {
            if (alive[r]) rw[idx++] = {rel_ptr[r + 1u] - rel_ptr[r], uint32_t(r)};
        }
        algo::sort(rw, rw + idx);
        for (size_t i = 0; i < idx && excess > prune_lo; ++i) {
            const uint32_t r = rw[i].rel;
            bool safe = true;
            for (uint32_t k = rel_ptr[r]; k < rel_ptr[r + 1u]; ++k) {
                if (col_deg[rel_cols[k]] < 3u) {
                    safe = false;
                    break;
                }
            }
            if (!safe) continue;
            alive[r] = 0u;
            --alive_rels;
            --excess;
            for (uint32_t k = rel_ptr[r]; k < rel_ptr[r + 1u]; ++k) --col_deg[rel_cols[k]];
        }
        out.purged_rels = uint32_t(alive_rels);
    }

    // Step 5: Cavallar Markowitz k-way Merge into compact active slots [0 .. S).
    const uint32_t S = uint32_t(alive_rels);
    size_t purged_nnz = 0;
    for (size_t r = 0; r < R; ++r) {
        if (alive[r]) purged_nnz += rel_ptr[r + 1u] - rel_ptr[r];
    }

    const size_t hist_cap = size_t(S) * 6u + 1024u;
    const size_t fixed_56 =
        size_t(S) * (sizeof(uint32_t) * 4u + 1u) +
        size_t(total_cols) * (sizeof(uint32_t) * 2u + sizeof(col_deg_pair)) +
        hist_cap * sizeof(merge_op) + 65536u;
    const size_t min_an_bytes = (purged_nnz + 256u) * (sizeof(uint32_t) + sizeof(col_node));
    if (scratch.room() < fixed_56 + min_an_bytes) {
        return status{code::insufficient, subject::memory_bytes, 0, fixed_56 + min_an_bytes, scratch.room()};
    }
    const size_t max_an_units = (scratch.room() - fixed_56) / (sizeof(uint32_t) + sizeof(col_node));
    const size_t want_cap = purged_nnz * 4u + size_t(S) * 32u + 4096u;
    const size_t arena_cap = want_cap < max_an_units ? want_cap : max_an_units;
    const size_t node_cap = arena_cap;

    uint32_t *slot_orig = scratch.take<uint32_t>(S);
    uint32_t *slot_off = scratch.take<uint32_t>(S);
    uint32_t *slot_len = scratch.take<uint32_t>(S);
    uint8_t *slot_alive = scratch.take<uint8_t>(S);

    uint32_t *arena = scratch.take<uint32_t>(arena_cap);
    size_t arena_used = 0;

    col_node *nodes = scratch.take<col_node>(node_cap);
    size_t node_used = 0;

    uint32_t *col_head = scratch.take<uint32_t>(total_cols);
    for (uint32_t c = 0; c < total_cols; ++c) col_head[c] = kNil;

    merge_op *hist = scratch.take<merge_op>(hist_cap);
    size_t hist_len = 0;

    // Populate slots and column inverted lists
    std::memset(col_deg, 0, size_t(total_cols) * sizeof(uint32_t));
    uint32_t s_idx = 0;
    for (size_t r = 0; r < R; ++r) {
        if (!alive[r]) continue;
        const uint32_t len = rel_ptr[r + 1u] - rel_ptr[r];
        slot_orig[s_idx] = uint32_t(r);
        slot_off[s_idx] = uint32_t(arena_used);
        slot_len[s_idx] = len;
        slot_alive[s_idx] = 1u;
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

    auto gather_live_members = [&](uint32_t c, uint32_t *members, uint32_t cap) noexcept -> uint32_t {
        uint32_t cnt = 0;
        for (uint32_t ni = col_head[c]; ni != kNil; ni = nodes[ni].next) {
            const uint32_t sl = nodes[ni].slot;
            if (!slot_alive[sl]) continue;
            if (!sorted_contains(arena + slot_off[sl], slot_len[sl], c)) continue;
            bool dup = false;
            for (uint32_t m = 0; m < cnt; ++m) {
                if (members[m] == sl) {
                    dup = true;
                    break;
                }
            }
            if (!dup && cnt < cap) members[cnt++] = sl;
        }
        return cnt;
    };

    auto try_merge_col = [&](uint32_t c, uint32_t max_k, bool is_lp) noexcept -> bool {
        if (col_deg[c] == 0u || col_deg[c] > max_k) return false;
        uint32_t members[32];
        const uint32_t cap = max_k < 32u ? max_k : 32u;
        const uint32_t k = gather_live_members(c, members, cap);
        if (k == 0u) {
            col_deg[c] = 0u;
            col_head[c] = kNil;
            return false;
        }
        if (k == 1u) {
            // Singleton created by cancellation: retire slot & its columns (preserves excess).
            const uint32_t p = members[0];
            slot_alive[p] = 0u;
            --active_slots;
            active_nnz -= slot_len[p];
            const uint32_t *pc = arena + slot_off[p];
            for (uint32_t j = 0; j < slot_len[p]; ++j)
                if (col_deg[pc[j]] > 0u) --col_deg[pc[j]];
            col_deg[c] = 0u;
            col_head[c] = kNil;
            return true;
        }
        if (k > max_k) return false;

        // Pick lightest member slot as pivot
        uint32_t piv_idx = 0;
        uint32_t min_w = slot_len[members[0]];
        for (uint32_t m = 1u; m < k; ++m) {
            if (slot_len[members[m]] < min_w) {
                min_w = slot_len[members[m]];
                piv_idx = m;
            }
        }
        const uint32_t p = members[piv_idx];
        const uint32_t wp = slot_len[p];

        // Estimate fill-in & check arena/node/history headroom
        size_t need_arena = 0;
        for (uint32_t m = 0; m < k; ++m) {
            if (m != piv_idx) need_arena += slot_len[members[m]] + wp;
        }
        if (arena_used + need_arena > arena_cap) return false;
        if (node_used + size_t(k - 1u) * wp > node_cap) return false;
        if (hist_len + (k - 1u) > hist_cap) return false;

        // Density guard for non-LP merges with k >= 3
        if (!is_lp && k >= 3u) {
            if (active_slots <= params.target_excess + 96u) return false;
            const size_t est_nnz = active_nnz + size_t(k - 2u) * wp;
            if (est_nnz > size_t(params.target_avg_weight) * (active_slots - 1u)) return false;
        }

        // Retire pivot p
        slot_alive[p] = 0u;
        --active_slots;
        active_nnz -= wp;
        const uint32_t *pcols = arena + slot_off[p];
        for (uint32_t j = 0; j < wp; ++j) {
            if (col_deg[pcols[j]] > 0u) --col_deg[pcols[j]];
        }

        // Merge p into each remaining member slot r
        for (uint32_t m = 0; m < k; ++m) {
            if (m == piv_idx) continue;
            const uint32_t r = members[m];
            const uint32_t wr = slot_len[r];
            const uint32_t *rcols = arena + slot_off[r];
            uint32_t *dst = arena + arena_used;
            const size_t nw = sorted_symdiff(rcols, wr, pcols, wp, dst);

            // Update degrees & column member lists for changed entries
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
        return true;
    };

    // Pass 5a: Eliminate LP columns first (k = 2 .. max(max_merge_deg, 12))
    const uint32_t lp_max_k = params.max_merge_deg > 12u ? params.max_merge_deg : 12u;
    for (uint32_t k = 2u; k <= lp_max_k; ++k) {
        for (uint32_t c = fb_cols; c < total_cols; ++c) {
            if (col_deg[c] >= 1u && col_deg[c] <= k) try_merge_col(c, k, true);
        }
    }

    // Pass 5b: Merge sparse FB columns (k = 2 .. max_merge_deg; k = 2 always reduces nnz)
    for (uint32_t k = 2u; k <= params.max_merge_deg; ++k) {
        for (uint32_t c = total_cols; c-- > 0u;) {
            if (col_deg[c] >= 1u && col_deg[c] <= k) try_merge_col(c, k, c >= fb_cols);
        }
    }

    // Pass 5c: Final sweep for any newly created singletons / degree-2 chains
    for (int pass = 0; pass < 2; ++pass) {
        bool any = false;
        for (uint32_t c = 0; c < total_cols; ++c) {
            if (col_deg[c] == 1u || col_deg[c] == 2u) any |= try_merge_col(c, 2u, c >= fb_cols);
        }
        if (!any) break;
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

    col_deg_pair *active_row_list = scratch.take<col_deg_pair>(total_cols);
    uint32_t final_rows = 0;
    for (uint32_t c = 0; c < total_cols; ++c) {
        if (col_deg[c] > 0u) active_row_list[final_rows++] = {col_deg[c], c};
    }

    if (final_cols <= final_rows || final_rows == 0u) {
        out.enough_relations = false;
        return ok_status();
    }

    // Sort active rows by degree DESCENDING so heaviest <= 64 rows pack into dense_cols.
    algo::sort(active_row_list, active_row_list + final_rows);
    uint32_t *row_remap = scratch.take<uint32_t>(total_cols);
    for (uint32_t c = 0; c < total_cols; ++c) row_remap[c] = kNil;
    for (uint32_t i = 0; i < final_rows; ++i) row_remap[active_row_list[i].col] = i;

    const uint32_t max_dense = params.max_dense_rows <= 64u ? params.max_dense_rows : 64u;
    const uint32_t dense_rows = final_rows < max_dense ? final_rows : max_dense;
    const uint32_t sparse_rows = final_rows - dense_rows;

    // Count sparse nnz & total nnz
    size_t sparse_nnz = 0;
    size_t total_nnz = 0;
    for (uint32_t i = 0; i < final_rows; ++i) {
        total_nnz += active_row_list[i].deg;
        if (i >= dense_rows) sparse_nnz += active_row_list[i].deg;
    }

    // Check `persist` frame room before allocating final outputs
    const size_t need_persist =
        size_t(S) * sizeof(uint32_t) + size_t(final_cols) * sizeof(uint32_t) + hist_len * sizeof(merge_op) +
        size_t(final_cols) * sizeof(uint64_t) + size_t(sparse_rows + 1u) * sizeof(uint32_t) +
        size_t(final_cols + 1u) * sizeof(uint32_t) + 2u * sparse_nnz * sizeof(uint32_t) + 4096u;
    if (persist.room() < need_persist)
        return status{code::insufficient, subject::memory_bytes, 0, need_persist, persist.room()};

    // Allocate persistent metadata & matrix arrays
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

    // Fill dense_cols and CSC (col_ptr / col_rows)
    size_t cp = 0;
    uint32_t col_id = 0;
    for (uint32_t s = 0; s < S; ++s) {
        if (!slot_alive[s]) continue;
        out.col_slot[col_id] = s;
        M.col_ptr[col_id] = uint32_t(cp);
        uint64_t dmask = 0;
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

    // Transpose CSC -> CSR (row_ptr / row_cols) in O(sparse_nnz)
    M.row_ptr[0] = 0;
    for (uint32_t i = 0; i < sparse_rows; ++i) M.row_ptr[i + 1u] = M.row_ptr[i] + active_row_list[dense_rows + i].deg;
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
