// SPDX-License-Identifier: LGPL-3.0-or-later
// GNFS free-relation emission, binary checkpoint I/O, and zero-heap POSIX NVMe streaming relation spool.
#include "factor/gnfs/rels.hpp"
#include "common/algo.hpp"
#include "factor/filter.hpp"
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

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

namespace {

inline bool spool_write_all(int fd, const void *buf, size_t bytes) noexcept {
    const uint8_t *p = static_cast<const uint8_t *>(buf);
    while (bytes > 0u) {
        const ssize_t n = ::write(fd, p, bytes);
        if (n <= 0) return false;
        p += size_t(n);
        bytes -= size_t(n);
    }
    return true;
}

inline bool spool_read_all(int fd, void *buf, size_t bytes) noexcept {
    uint8_t *p = static_cast<uint8_t *>(buf);
    while (bytes > 0u) {
        const ssize_t n = ::read(fd, p, bytes);
        if (n <= 0) return false;
        p += size_t(n);
        bytes -= size_t(n);
    }
    return true;
}

inline uint64_t spool_hash_mix0(uint64_t h, uint64_t x) noexcept {
    h ^= x + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}

inline uint64_t spool_hash_mix1(uint64_t h, uint64_t x) noexcept {
    h ^= x + 0x517cc1b727220a95ull;
    h = (h ^ (h >> 30u)) * 0xbf58476d1ce4e5b9ull;
    h = (h ^ (h >> 27u)) * 0x94d049bb133111ebull;
    return h ^ (h >> 31u);
}

inline void build_spool_path(char *out, size_t out_cap, const char *dir, const char *name) noexcept {
    (void)std::snprintf(out, out_cap, "%s/%s", dir, name);
}

}  // namespace

status gnfs_rel_spool::open_fresh(const char *work_dir) noexcept {
    close_and_cleanup(true);
    if (!work_dir || work_dir[0] == '\0') return status{code::unsupported, subject::domain, 0, 0, 1};
    size_t dlen = std::strlen(work_dir);
    while (dlen > 1u && work_dir[dlen - 1u] == '/') --dlen;
    if (dlen + 32u >= sizeof(dir_path)) return status{code::unsupported, subject::domain, 0, dlen, sizeof(dir_path)};
    std::memcpy(dir_path, work_dir, dlen);
    dir_path[dlen] = '\0';

    (void)::mkdir(dir_path, 0755);

    char p_meta[560], p_cols[560], p_ab[560];
    build_spool_path(p_meta, sizeof(p_meta), dir_path, "rels_meta.bin");
    build_spool_path(p_cols, sizeof(p_cols), dir_path, "rels_cols.bin");
    build_spool_path(p_ab, sizeof(p_ab), dir_path, "rels_ab.bin");

    fd_meta = ::open(p_meta, O_RDWR | O_CREAT | O_TRUNC, 0644);
    fd_cols = ::open(p_cols, O_RDWR | O_CREAT | O_TRUNC, 0644);
    fd_ab = ::open(p_ab, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd_meta < 0 || fd_cols < 0 || fd_ab < 0) {
        close_and_cleanup(true);
        return status{code::io, subject::none, 0, 0, 0};
    }
    total_rels = 0;
    total_cols = 0;
    return ok_status();
}

status gnfs_rel_spool::flush_pool(gnfs_rel_pool &pool, uint32_t qc_mask_bits, frame &scratch) noexcept {
    const size_t nr = pool.size();
    if (nr == 0u) return ok_status();
    if (fd_meta < 0 || fd_cols < 0 || fd_ab < 0) return status{code::io, subject::none, 0, 0, 0};

    // Always seek to EOF before appending (a prior filter wave may have rewound fd_meta/fd_cols!).
    if (::lseek(fd_meta, 0, SEEK_END) < 0 || ::lseek(fd_cols, 0, SEEK_END) < 0 || ::lseek(fd_ab, 0, SEEK_END) < 0)
        return status{code::io, subject::none, 0, 0, 0};

    const uint64_t dense_mask = (qc_mask_bits >= 64u) ? ~uint64_t(0)
                                                      : (qc_mask_bits ? ((1ull << qc_mask_bits) - 1ull) : 0ull);

    frame_scope sc(scratch);
    size_t meta_cap = 8192u;
    size_t col_cap = 262144u;
    if (scratch.room() < meta_cap * (sizeof(ideal_stream_meta) + sizeof(gnfs_spool_ab)) + col_cap * sizeof(uint64_t) +
                             4096u) {
        meta_cap = 256u;
        col_cap = 8192u;
    }
    const size_t need =
        meta_cap * (sizeof(ideal_stream_meta) + sizeof(gnfs_spool_ab)) + col_cap * sizeof(uint64_t) + 1024u;
    if (scratch.room() < need) return status{code::insufficient, subject::memory_bytes, 0, need, scratch.room()};

    ideal_stream_meta *mbuf = scratch.take<ideal_stream_meta>(meta_cap);
    gnfs_spool_ab *abuf = scratch.take<gnfs_spool_ab>(meta_cap);
    uint64_t *cbuf = scratch.take<uint64_t>(col_cap);
    size_t m_used = 0;
    size_t c_used = 0;
    size_t written_cols = 0;

    auto flush_meta_ab = [&]() noexcept -> bool {
        if (m_used == 0u) return true;
        const bool ok = spool_write_all(fd_meta, mbuf, m_used * sizeof(ideal_stream_meta)) &&
                        spool_write_all(fd_ab, abuf, m_used * sizeof(gnfs_spool_ab));
        m_used = 0;
        return ok;
    };
    auto flush_cols = [&]() noexcept -> bool {
        if (c_used == 0u) return true;
        const bool ok = spool_write_all(fd_cols, cbuf, c_used * sizeof(uint64_t));
        c_used = 0;
        return ok;
    };

    for (size_t r = 0; r < nr; ++r) {
        const gnfs_rel_rec &rec = pool.rels[r];
        const uint16_t len = rec.col_count;
        const uint64_t *cols = pool.col_ids + rec.col_offset;
        const uint64_t qcm = rec.qc_mask & dense_mask;

        uint64_t h0 = spool_hash_mix0(0xcbf29ce484222325ull, uint64_t(len));
        uint64_t h1 = spool_hash_mix1(0x9e3779b97f4a7c15ull, uint64_t(len));
        for (uint16_t k = 0; k < len; ++k) {
            h0 = spool_hash_mix0(h0, cols[k]);
            h1 = spool_hash_mix1(h1, cols[k]);
        }
        if (qc_mask_bits) {
            h0 = spool_hash_mix0(h0, qcm);
            h1 = spool_hash_mix1(h1, qcm);
        }

        mbuf[m_used] = {h0, h1, rec.qc_mask, len, 0u, rec.flags};
        abuf[m_used] = {rec.a, rec.b, rec.qc_mask, rec.flags, 0u};
        ++m_used;
        if (m_used == meta_cap && !flush_meta_ab()) return status{code::io, subject::none, 0, 0, 0};

        if (len > 0u) {
            if (c_used + len > col_cap) {
                if (!flush_cols()) return status{code::io, subject::none, 0, 0, 0};
                if (len > col_cap) {
                    if (!spool_write_all(fd_cols, cols, size_t(len) * sizeof(uint64_t)))
                        return status{code::io, subject::none, 0, 0, 0};
                } else {
                    std::memcpy(cbuf, cols, size_t(len) * sizeof(uint64_t));
                    c_used = len;
                }
            } else {
                std::memcpy(cbuf + c_used, cols, size_t(len) * sizeof(uint64_t));
                c_used += len;
            }
            written_cols += len;
        }
    }

    if (!flush_meta_ab() || !flush_cols()) return status{code::io, subject::none, 0, 0, 0};

    total_rels += nr;
    total_cols += written_cols;
    pool.rel_count.store(0u, std::memory_order_release);
    pool.col_count.store(0u, std::memory_order_release);
    return ok_status();
}

void gnfs_rel_spool::drop_page_cache() noexcept {
#if defined(__linux__)
    if (fd_meta >= 0) (void)::posix_fadvise(fd_meta, 0, 0, POSIX_FADV_DONTNEED);
    if (fd_cols >= 0) (void)::posix_fadvise(fd_cols, 0, 0, POSIX_FADV_DONTNEED);
    if (fd_ab >= 0) (void)::posix_fadvise(fd_ab, 0, 0, POSIX_FADV_DONTNEED);
#endif
}

status gnfs_rel_spool::load_parity_rels(const uint64_t *rel_parity, size_t num_rels, gnfs_rel_rec *rels_out,
                                        uint64_t *parity_out, size_t max_out, size_t &n_out,
                                        frame &scratch) const noexcept {
    n_out = 0;
    if (num_rels == 0u) return ok_status();
    if (fd_ab < 0) return status{code::io, subject::none, 0, 0, 0};
    if (::lseek(fd_ab, 0, SEEK_SET) != 0) return status{code::io, subject::none, 0, 0, 0};

    frame_scope sc(scratch);
    size_t chunk = 65536u;  // 2 MiB
    if (scratch.room() < chunk * sizeof(gnfs_spool_ab) + 1024u) chunk = 1024u;
    if (scratch.room() < chunk * sizeof(gnfs_spool_ab) + 512u)
        return status{code::insufficient, subject::memory_bytes, 0, chunk * sizeof(gnfs_spool_ab), scratch.room()};

    gnfs_spool_ab *buf = scratch.take<gnfs_spool_ab>(chunk);
    for (size_t r = 0; r < num_rels;) {
        const size_t take = (num_rels - r < chunk) ? (num_rels - r) : chunk;
        if (!spool_read_all(fd_ab, buf, take * sizeof(gnfs_spool_ab)))
            return status{code::io, subject::none, 0, 0, 0};
        for (size_t i = 0; i < take; ++i) {
            const uint64_t pm = rel_parity[r + i];
            if (pm == 0ull) continue;
            if (n_out >= max_out) return status{code::insufficient, subject::memory_bytes, 0, n_out + 1u, max_out};
            gnfs_rel_rec &dst = rels_out[n_out];
            dst.a = buf[i].a;
            dst.b = buf[i].b;
            dst.qc_mask = buf[i].qc_mask;
            dst.col_offset = 0;
            dst.col_count = 0;
            dst.nlp0 = 0;
            dst.nlp1 = 0;
            dst.flags = buf[i].flags;
            parity_out[n_out] = pm;
            ++n_out;
        }
        r += take;
    }
    return ok_status();
}

void gnfs_rel_spool::close_and_cleanup(bool remove_files) noexcept {
    if (fd_meta >= 0) {
        (void)::close(fd_meta);
        fd_meta = -1;
    }
    if (fd_cols >= 0) {
        (void)::close(fd_cols);
        fd_cols = -1;
    }
    if (fd_ab >= 0) {
        (void)::close(fd_ab);
        fd_ab = -1;
    }
    if (remove_files && dir_path[0] != '\0') {
        char p[560];
        build_spool_path(p, sizeof(p), dir_path, "rels_meta.bin");
        (void)::unlink(p);
        build_spool_path(p, sizeof(p), dir_path, "rels_cols.bin");
        (void)::unlink(p);
        build_spool_path(p, sizeof(p), dir_path, "rels_ab.bin");
        (void)::unlink(p);
        dir_path[0] = '\0';
    }
    total_rels = 0;
    total_cols = 0;
}

}  // namespace sbn4::factor::gnfs
