// SPDX-License-Identifier: LGPL-3.0-or-later
// GNFS free-relation emission and zero-heap binary relation checkpoint I/O.
#include "factor/gnfs/rels.hpp"
#include "common/algo.hpp"
#include <cstdio>
#include <cstring>

namespace sbn4::factor::gnfs {

namespace {

inline constexpr uint64_t kCkptMagic = 0x344E4253474E4653ull;  // "SBN4GNFS"
inline constexpr uint32_t kCkptVersion = 1u;

struct ckpt_header {
    uint64_t magic;
    uint32_t version;
    uint32_t reserved;
    uint64_t q_done_max;
    uint64_t num_rels;
    uint64_t num_cols;
};

}  // namespace

size_t gnfs_emit_free_relations(const gnfs_fb &fb, uint32_t deg, gnfs_rel_pool &pool) noexcept {
    if (fb.free_count == 0) return 0;
    const size_t n = fb.free_count;
    const size_t cols_per_free = size_t(deg) + 1u;  // 1 rational prime + deg algebraic ideals (no kColNormParity!)
    size_t rbase = 0, cbase = 0;
    if (!pool.reserve(n, n * cols_per_free, rbase, cbase)) return 0;

    for (size_t i = 0; i < n; ++i) {
        const free_relation &fr = fb.free_rels[i];
        const size_t coff = cbase + i * cols_per_free;
        pool.col_ids[coff] = make_rat_ideal(fr.p);
        for (uint32_t j = 0; j < deg; ++j) pool.col_ids[coff + 1u + j] = make_alg_affine_ideal(fr.p, fr.roots[j]);
        algo::sort(pool.col_ids + coff, pool.col_ids + coff + cols_per_free);

        gnfs_rel_rec &rec = pool.rels[rbase + i];
        rec.a = int64_t(fr.p);
        rec.b = 0;
        rec.qc_mask = gnfs_compute_qc_free(fb, fr.p);
        rec.col_offset = coff;
        rec.col_count = uint16_t(cols_per_free);
        rec.nlp0 = 0;
        rec.nlp1 = 0;
        rec.flags = kRelFlagFree;
    }
    return n;
}

status gnfs_rels_save_checkpoint(const char *path, const gnfs_rel_pool &pool, uint64_t q_done_max) noexcept {
    if (!path) return status{code::unsupported, subject::domain, 0, 0, 1};
    std::FILE *fp = std::fopen(path, "wb");
    if (!fp) return status{code::io, subject::none, 0, 0, 0};

    const size_t nr = pool.size();
    const size_t nc = pool.total_cols();
    const ckpt_header hdr{kCkptMagic, kCkptVersion, 0u, q_done_max, uint64_t(nr), uint64_t(nc)};
    bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
    if (ok && nr > 0) ok = (std::fwrite(pool.rels, sizeof(gnfs_rel_rec), nr, fp) == nr);
    if (ok && nc > 0) ok = (std::fwrite(pool.col_ids, sizeof(uint64_t), nc, fp) == nc);
    if (std::fclose(fp) != 0) ok = false;
    return ok ? ok_status() : status{code::io, subject::none, 0, 0, 0};
}

status gnfs_rels_load_checkpoint(const char *path, gnfs_rel_pool &pool, uint64_t &q_done_max_out) noexcept {
    q_done_max_out = 0;
    if (!path) return status{code::unsupported, subject::domain, 0, 0, 1};
    std::FILE *fp = std::fopen(path, "rb");
    if (!fp) return status{code::io, subject::none, 0, 0, 0};

    ckpt_header hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1 || hdr.magic != kCkptMagic || hdr.version != kCkptVersion) {
        std::fclose(fp);
        return status{code::integrity, subject::none, 0, 0, 0};
    }

    size_t rbase = 0, cbase = 0;
    if (!pool.reserve(size_t(hdr.num_rels), size_t(hdr.num_cols), rbase, cbase)) {
        std::fclose(fp);
        return status{code::insufficient, subject::memory_bytes, 0, size_t(hdr.num_rels), pool.rel_cap};
    }

    bool ok = true;
    if (hdr.num_rels > 0) ok = (std::fread(pool.rels + rbase, sizeof(gnfs_rel_rec), size_t(hdr.num_rels), fp) == hdr.num_rels);
    if (ok && hdr.num_cols > 0)
        ok = (std::fread(pool.col_ids + cbase, sizeof(uint64_t), size_t(hdr.num_cols), fp) == hdr.num_cols);
    std::fclose(fp);
    if (!ok) return status{code::io, subject::none, 0, 0, 0};

    // Rebase col_offset when appending into a non-empty pool!
    if (cbase > 0) {
        for (size_t i = 0; i < size_t(hdr.num_rels); ++i) pool.rels[rbase + i].col_offset += cbase;
    }
    q_done_max_out = hdr.q_done_max;
    return ok_status();
}

}  // namespace sbn4::factor::gnfs
