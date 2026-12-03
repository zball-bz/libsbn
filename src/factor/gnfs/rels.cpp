// SPDX-License-Identifier: LGPL-3.0-or-later
// GNFS free-relation emission, binary checkpoint I/O, and zero-heap POSIX NVMe streaming relation spool.
#include "factor/gnfs/rels.hpp"
#include "common/algo.hpp"
#include "factor/filter.hpp"
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace sbn4::factor::gnfs {

namespace {

inline constexpr uint64_t kCkptMagic = 0x344E4253474E4653ull;   // "SBN4GNFS"
inline constexpr uint32_t kCkptVersion = 1u;
inline constexpr uint64_t kPolyMagic = 0x34504E47344E4253ull;   // "SBN4GNP4"
inline constexpr uint32_t kPolyVersion = 1u;
inline constexpr uint64_t kSpoolMagic = 0x4C4F5053344E4253ull;  // "SBN4SPOL"
inline constexpr uint32_t kSpoolVersion = 1u;

struct ckpt_header {
    uint64_t magic;
    uint32_t version;
    uint32_t reserved;
    uint64_t q_done_max;
    uint64_t num_rels;
    uint64_t num_cols;
};

struct poly_file_rec {
    uint64_t magic;
    uint32_t version;
    uint32_t deg;
    uint64_t n_hash;
    uint64_t poly_hash;
    core::limb c_w[kMaxDegree + 1u][kMaxCoeffLimbs];
    uint8_t c_n[kMaxDegree + 1u];
    uint8_t c_neg[kMaxDegree + 1u];
    uint8_t pad0[2];
    core::limb g1_w[kMaxCoeffLimbs];
    core::limb g0_w[kMaxCoeffLimbs];
    uint8_t g1_n;
    uint8_t g1_neg;
    uint8_t g0_n;
    uint8_t g0_neg;
    uint32_t pad1;
    double skew;
    double lognorm;
    double alpha;
    double murphy_e;
    uint64_t checksum;
};

struct spool_state_rec {
    uint64_t magic;
    uint32_t version;
    uint32_t reserved;
    uint64_t n_hash;
    uint64_t poly_hash;
    uint64_t q_cur;
    uint64_t total_rels;
    uint64_t total_cols;
    uint64_t bytes_meta;
    uint64_t bytes_cols;
    uint64_t bytes_ab;
    uint64_t checksum;
};

inline uint64_t hash_step64(uint64_t h, uint64_t x) noexcept {
    h ^= x + 0x9e3779b97f4a7c15ull;
    h = (h ^ (h >> 30u)) * 0xbf58476d1ce4e5b9ull;
    h = (h ^ (h >> 27u)) * 0x94d049bb133111ebull;
    return h ^ (h >> 31u);
}

inline uint64_t hash_bytes64(const void *data, size_t len) noexcept {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    uint64_t h = 0xcbf29ce484222325ull ^ uint64_t(len);
    size_t i = 0;
    for (; i + 8u <= len; i += 8u) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8u);
        h = hash_step64(h, w);
    }
    if (i < len) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, len - i);
        h = hash_step64(h, w);
    }
    return h;
}

inline uint64_t hash_sbig64(uint64_t h, const sbig &s) noexcept {
    uint8_t n = s.n;
    while (n > 0u && s.w[n - 1u] == 0u) --n;
    const uint64_t tag = uint64_t(n) | ((n > 0u && s.neg) ? (1ull << 8u) : 0ull);
    h = hash_step64(h, tag);
    for (uint8_t i = 0u; i < n; ++i) h = hash_step64(h, s.w[i]);
    return h;
}

inline bool posix_write_all(int fd, const void *buf, size_t bytes) noexcept {
    const uint8_t *p = static_cast<const uint8_t *>(buf);
    while (bytes > 0u) {
        const ssize_t n = ::write(fd, p, bytes);
        if (n <= 0) return false;
        p += size_t(n);
        bytes -= size_t(n);
    }
    return true;
}

inline bool posix_read_all(int fd, void *buf, size_t bytes) noexcept {
    uint8_t *p = static_cast<uint8_t *>(buf);
    while (bytes > 0u) {
        const ssize_t n = ::read(fd, p, bytes);
        if (n <= 0) return false;
        p += size_t(n);
        bytes -= size_t(n);
    }
    return true;
}

inline bool atomic_write_file(const char *path, const void *data, size_t bytes, bool do_fsync) noexcept {
    if (!path || path[0] == '\0') return false;
    char tmp[600];
    const int n = std::snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    if (n <= 0 || size_t(n) >= sizeof(tmp)) return false;
    const int fd = ::open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    bool ok = posix_write_all(fd, data, bytes);
    if (ok && do_fsync) ok = (::fsync(fd) == 0);
    if (::close(fd) != 0) ok = false;
    if (!ok) {
        (void)::unlink(tmp);
        return false;
    }
    if (::rename(tmp, path) != 0) {
        (void)::unlink(tmp);
        return false;
    }
    return true;
}

inline bool validate_spool_state(const spool_state_rec &st, uint64_t expected_n_hash,
                                 uint64_t expected_poly_hash) noexcept {
    if (st.magic != kSpoolMagic || st.version != kSpoolVersion) return false;
    const uint64_t expect_csum = hash_bytes64(&st, offsetof(spool_state_rec, checksum));
    if (st.checksum != expect_csum) return false;
    if (expected_n_hash != 0ull && st.n_hash != expected_n_hash) return false;
    if (expected_poly_hash != 0ull && st.poly_hash != expected_poly_hash) return false;
    if (st.bytes_meta != st.total_rels * uint64_t(sizeof(ideal_stream_meta))) return false;
    if (st.bytes_cols != st.total_cols * uint64_t(sizeof(uint64_t))) return false;
    if (st.bytes_ab != st.total_rels * uint64_t(sizeof(gnfs_spool_ab))) return false;
    return true;
}

}  // namespace

uint64_t gnfs_n_hash(const core::limb *N, size_t nm) noexcept {
    while (nm > 0u && N[nm - 1u] == 0u) --nm;
    uint64_t h = hash_step64(0x344E42534E484153ull, uint64_t(nm));
    for (size_t i = 0u; i < nm; ++i) h = hash_step64(h, N[i]);
    return h ? h : 1ull;
}

uint64_t gnfs_poly_hash(const gnfs_poly &P) noexcept {
    uint64_t h = hash_step64(0x344E4253504F4C59ull, uint64_t(P.deg));
    const uint32_t d = (P.deg <= kMaxDegree) ? P.deg : kMaxDegree;
    for (uint32_t i = 0u; i <= d; ++i) h = hash_sbig64(h, P.c[i]);
    h = hash_sbig64(h, P.g1);
    h = hash_sbig64(h, P.g0);
    return h ? h : 1ull;
}

bool gnfs_workdir_join(char *out, size_t out_cap, const char *work_dir, const char *name) noexcept {
    if (!out || out_cap == 0u || !work_dir || work_dir[0] == '\0' || !name || name[0] == '\0') return false;
    size_t dlen = std::strlen(work_dir);
    while (dlen > 1u && work_dir[dlen - 1u] == '/') --dlen;
    const size_t nlen = std::strlen(name);
    if (dlen + 1u + nlen + 1u > out_cap) return false;
    std::memcpy(out, work_dir, dlen);
    out[dlen] = '/';
    std::memcpy(out + dlen + 1u, name, nlen + 1u);
    return true;
}

status gnfs_workdir_ensure(const char *work_dir) noexcept {
    if (!work_dir || work_dir[0] == '\0') return status{code::unsupported, subject::domain, 0, 0, 1};
    size_t dlen = std::strlen(work_dir);
    while (dlen > 1u && work_dir[dlen - 1u] == '/') --dlen;
    if (dlen >= 512u) return status{code::unsupported, subject::domain, 0, dlen, 512u};
    char tmp[512];
    std::memcpy(tmp, work_dir, dlen);
    tmp[dlen] = '\0';
    (void)::mkdir(tmp, 0755);
    struct stat sb{};
    if (::stat(tmp, &sb) != 0 || !S_ISDIR(sb.st_mode)) return status{code::io, subject::none, 0, 0, 0};
    return ok_status();
}

bool gnfs_file_exists(const char *path) noexcept {
    return (path && path[0] != '\0' && ::access(path, R_OK) == 0);
}

void gnfs_unlink_file(const char *path) noexcept {
    if (path && path[0] != '\0') (void)::unlink(path);
}

status gnfs_poly_save(const char *path, const gnfs_poly &P, const core::limb *N, size_t nm) noexcept {
    if (!path || path[0] == '\0' || P.deg < 2u || P.deg > kMaxDegree)
        return status{code::unsupported, subject::domain, 0, P.deg, kMaxDegree};
    poly_file_rec rec{};
    rec.magic = kPolyMagic;
    rec.version = kPolyVersion;
    rec.deg = P.deg;
    rec.n_hash = gnfs_n_hash(N, nm);
    rec.poly_hash = gnfs_poly_hash(P);
    for (uint32_t i = 0u; i <= P.deg; ++i) {
        const uint8_t cn = (P.c[i].n <= kMaxCoeffLimbs) ? P.c[i].n : uint8_t(kMaxCoeffLimbs);
        rec.c_n[i] = cn;
        rec.c_neg[i] = P.c[i].neg ? 1u : 0u;
        if (cn > 0u) std::memcpy(rec.c_w[i], P.c[i].w, size_t(cn) * sizeof(core::limb));
    }
    rec.g1_n = (P.g1.n <= kMaxCoeffLimbs) ? P.g1.n : uint8_t(kMaxCoeffLimbs);
    rec.g1_neg = P.g1.neg ? 1u : 0u;
    if (rec.g1_n > 0u) std::memcpy(rec.g1_w, P.g1.w, size_t(rec.g1_n) * sizeof(core::limb));
    rec.g0_n = (P.g0.n <= kMaxCoeffLimbs) ? P.g0.n : uint8_t(kMaxCoeffLimbs);
    rec.g0_neg = P.g0.neg ? 1u : 0u;
    if (rec.g0_n > 0u) std::memcpy(rec.g0_w, P.g0.w, size_t(rec.g0_n) * sizeof(core::limb));
    rec.skew = P.skew;
    rec.lognorm = P.lognorm;
    rec.alpha = P.alpha;
    rec.murphy_e = P.murphy_e;
    rec.checksum = hash_bytes64(&rec, offsetof(poly_file_rec, checksum));
    return atomic_write_file(path, &rec, sizeof(rec), true) ? ok_status() : status{code::io, subject::none, 0, 0, 0};
}

status gnfs_poly_load(const char *path, const core::limb *N, size_t nm, const exec &e, gnfs_poly &P_out) noexcept {
    P_out = {};
    if (!path || path[0] == '\0') return status{code::unsupported, subject::domain, 0, 0, 1};
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) return status{code::io, subject::none, 0, 0, 0};
    poly_file_rec rec{};
    const bool r_ok = posix_read_all(fd, &rec, sizeof(rec));
    (void)::close(fd);
    if (!r_ok) return status{code::io, subject::none, 0, 0, 0};
    if (rec.magic != kPolyMagic || rec.version != kPolyVersion || rec.deg < 2u || rec.deg > kMaxDegree)
        return status{code::integrity, subject::none, 0, 0, 0};
    const uint64_t expect_csum = hash_bytes64(&rec, offsetof(poly_file_rec, checksum));
    if (rec.checksum != expect_csum || rec.n_hash != gnfs_n_hash(N, nm))
        return status{code::integrity, subject::none, 0, 0, 0};

    P_out.deg = rec.deg;
    for (uint32_t i = 0u; i <= rec.deg; ++i) {
        if (rec.c_n[i] > kMaxCoeffLimbs) return status{code::integrity, subject::none, 0, 0, 0};
        P_out.c[i].set_limbs(rec.c_w[i], rec.c_n[i], rec.c_neg[i] != 0u);
    }
    if (rec.g1_n > kMaxCoeffLimbs || rec.g0_n > kMaxCoeffLimbs) return status{code::integrity, subject::none, 0, 0, 0};
    P_out.g1.set_limbs(rec.g1_w, rec.g1_n, rec.g1_neg != 0u);
    P_out.g0.set_limbs(rec.g0_w, rec.g0_n, rec.g0_neg != 0u);
    if (gnfs_poly_hash(P_out) != rec.poly_hash) return status{code::integrity, subject::none, 0, 0, 0};

    if (!gnfs_poly_finalize(P_out, N, nm, e) || !gnfs_poly_verify(P_out, N, nm, e))
        return status{code::integrity, subject::none, 0, 0, 0};
    P_out.skew = rec.skew;
    P_out.lognorm = rec.lognorm;
    P_out.alpha = rec.alpha;
    P_out.murphy_e = rec.murphy_e;
    return ok_status();
}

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

status gnfs_rel_spool::open_fresh(const char *work_dir, uint64_t n_h, uint64_t poly_h) noexcept {
    close_and_cleanup(true);
    if (!work_dir || work_dir[0] == '\0') return status{code::unsupported, subject::domain, 0, 0, 1};
    size_t dlen = std::strlen(work_dir);
    while (dlen > 1u && work_dir[dlen - 1u] == '/') --dlen;
    if (dlen + 32u >= sizeof(dir_path)) return status{code::unsupported, subject::domain, 0, dlen, sizeof(dir_path)};
    std::memcpy(dir_path, work_dir, dlen);
    dir_path[dlen] = '\0';

    (void)::mkdir(dir_path, 0755);

    char p_meta[560], p_cols[560], p_ab[560], p_state[560];
    build_spool_path(p_meta, sizeof(p_meta), dir_path, "rels_meta.bin");
    build_spool_path(p_cols, sizeof(p_cols), dir_path, "rels_cols.bin");
    build_spool_path(p_ab, sizeof(p_ab), dir_path, "rels_ab.bin");
    build_spool_path(p_state, sizeof(p_state), dir_path, "spool_state.bin");
    (void)::unlink(p_state);

    fd_meta = ::open(p_meta, O_RDWR | O_CREAT | O_TRUNC, 0644);
    fd_cols = ::open(p_cols, O_RDWR | O_CREAT | O_TRUNC, 0644);
    fd_ab = ::open(p_ab, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd_meta < 0 || fd_cols < 0 || fd_ab < 0) {
        close_and_cleanup(true);
        return status{code::io, subject::none, 0, 0, 0};
    }
    total_rels = 0;
    total_cols = 0;
    n_hash = n_h;
    poly_hash = poly_h;
    committed_q = 0;
    return ok_status();
}

status gnfs_rel_spool::open_or_resume(const char *work_dir, uint64_t expected_n_hash, uint64_t expected_poly_hash,
                                      bool &resumed_out, uint64_t &q_cur_out) noexcept {
    resumed_out = false;
    q_cur_out = 0;
    close_and_cleanup(false);
    if (!work_dir || work_dir[0] == '\0') return status{code::unsupported, subject::domain, 0, 0, 1};
    size_t dlen = std::strlen(work_dir);
    while (dlen > 1u && work_dir[dlen - 1u] == '/') --dlen;
    if (dlen + 32u >= sizeof(dir_path)) return status{code::unsupported, subject::domain, 0, dlen, sizeof(dir_path)};

    char dtmp[512];
    std::memcpy(dtmp, work_dir, dlen);
    dtmp[dlen] = '\0';
    (void)::mkdir(dtmp, 0755);

    char p_state[560];
    build_spool_path(p_state, sizeof(p_state), dtmp, "spool_state.bin");
    const int fd_st = ::open(p_state, O_RDONLY);
    if (fd_st < 0) {
        return open_fresh(work_dir, expected_n_hash, expected_poly_hash);
    }

    spool_state_rec st{};
    const bool r_ok = posix_read_all(fd_st, &st, sizeof(st));
    (void)::close(fd_st);
    if (!r_ok || !validate_spool_state(st, expected_n_hash, expected_poly_hash)) {
        return status{code::integrity, subject::none, 0, 0, 0};
    }

    std::memcpy(dir_path, dtmp, dlen + 1u);
    char p_meta[560], p_cols[560], p_ab[560];
    build_spool_path(p_meta, sizeof(p_meta), dir_path, "rels_meta.bin");
    build_spool_path(p_cols, sizeof(p_cols), dir_path, "rels_cols.bin");
    build_spool_path(p_ab, sizeof(p_ab), dir_path, "rels_ab.bin");

    fd_meta = ::open(p_meta, O_RDWR, 0644);
    fd_cols = ::open(p_cols, O_RDWR, 0644);
    fd_ab = ::open(p_ab, O_RDWR, 0644);
    if (fd_meta < 0 || fd_cols < 0 || fd_ab < 0) {
        close_and_cleanup(false);
        return status{code::io, subject::none, 0, 0, 0};
    }

    auto verify_and_align = [](int fd, uint64_t expect_bytes) noexcept -> bool {
        struct stat sb{};
        if (::fstat(fd, &sb) != 0) return false;
        if (sb.st_size < 0 || uint64_t(sb.st_size) < expect_bytes) return false;
        if (uint64_t(sb.st_size) > expect_bytes) {
            if (::ftruncate(fd, off_t(expect_bytes)) != 0) return false;
        }
        return ::lseek(fd, off_t(expect_bytes), SEEK_SET) == off_t(expect_bytes);
    };

    if (!verify_and_align(fd_meta, st.bytes_meta) || !verify_and_align(fd_cols, st.bytes_cols) ||
        !verify_and_align(fd_ab, st.bytes_ab)) {
        close_and_cleanup(false);
        return status{code::integrity, subject::none, 0, 0, 0};
    }

    total_rels = size_t(st.total_rels);
    total_cols = size_t(st.total_cols);
    n_hash = st.n_hash;
    poly_hash = st.poly_hash;
    committed_q = st.q_cur;
    q_cur_out = st.q_cur;
    resumed_out = true;
    return ok_status();
}

status gnfs_rel_spool::commit_state(uint64_t q_cur, bool sync_data) noexcept {
    if (fd_meta < 0 || fd_cols < 0 || fd_ab < 0 || dir_path[0] == '\0') return status{code::io, subject::none, 0, 0, 0};
    if (sync_data) {
        if (::fdatasync(fd_meta) != 0 || ::fdatasync(fd_cols) != 0 || ::fdatasync(fd_ab) != 0)
            return status{code::io, subject::none, 0, 0, 0};
    }
    spool_state_rec st{};
    st.magic = kSpoolMagic;
    st.version = kSpoolVersion;
    st.reserved = 0u;
    st.n_hash = n_hash;
    st.poly_hash = poly_hash;
    st.q_cur = q_cur;
    st.total_rels = uint64_t(total_rels);
    st.total_cols = uint64_t(total_cols);
    st.bytes_meta = uint64_t(total_rels) * uint64_t(sizeof(ideal_stream_meta));
    st.bytes_cols = uint64_t(total_cols) * uint64_t(sizeof(uint64_t));
    st.bytes_ab = uint64_t(total_rels) * uint64_t(sizeof(gnfs_spool_ab));
    st.checksum = hash_bytes64(&st, offsetof(spool_state_rec, checksum));

    char p_state[560];
    build_spool_path(p_state, sizeof(p_state), dir_path, "spool_state.bin");
    if (!atomic_write_file(p_state, &st, sizeof(st), sync_data)) return status{code::io, subject::none, 0, 0, 0};
    committed_q = q_cur;
    return ok_status();
}

status gnfs_rel_spool::append_from_dir(const char *src_dir, uint64_t expected_n_hash, uint64_t expected_poly_hash,
                                       frame &scratch, size_t *rels_added_out) noexcept {
    if (rels_added_out) *rels_added_out = 0;
    if (!src_dir || src_dir[0] == '\0') return status{code::unsupported, subject::domain, 0, 0, 1};
    if (fd_meta < 0 || fd_cols < 0 || fd_ab < 0) return status{code::io, subject::none, 0, 0, 0};

    size_t slen = std::strlen(src_dir);
    while (slen > 1u && src_dir[slen - 1u] == '/') --slen;
    if (slen + 32u >= 512u) return status{code::unsupported, subject::domain, 0, slen, 512u};
    char sdir[512];
    std::memcpy(sdir, src_dir, slen);
    sdir[slen] = '\0';

    char p_st[560], p_meta[560], p_cols[560], p_ab[560];
    build_spool_path(p_st, sizeof(p_st), sdir, "spool_state.bin");
    const int fd_st = ::open(p_st, O_RDONLY);
    if (fd_st < 0) return status{code::io, subject::none, 0, 0, 0};
    spool_state_rec sst{};
    const bool ok_st = posix_read_all(fd_st, &sst, sizeof(sst));
    (void)::close(fd_st);
    const uint64_t exp_n = expected_n_hash ? expected_n_hash : n_hash;
    const uint64_t exp_p = expected_poly_hash ? expected_poly_hash : poly_hash;
    if (!ok_st || !validate_spool_state(sst, exp_n, exp_p)) return status{code::integrity, subject::none, 0, 0, 0};
    if (sst.total_rels == 0u) return ok_status();

    build_spool_path(p_meta, sizeof(p_meta), sdir, "rels_meta.bin");
    build_spool_path(p_cols, sizeof(p_cols), sdir, "rels_cols.bin");
    build_spool_path(p_ab, sizeof(p_ab), sdir, "rels_ab.bin");
    const int sm = ::open(p_meta, O_RDONLY);
    const int sc = ::open(p_cols, O_RDONLY);
    const int sa = ::open(p_ab, O_RDONLY);
    auto close_src = [&]() noexcept {
        if (sm >= 0) (void)::close(sm);
        if (sc >= 0) (void)::close(sc);
        if (sa >= 0) (void)::close(sa);
    };
    if (sm < 0 || sc < 0 || sa < 0) {
        close_src();
        return status{code::io, subject::none, 0, 0, 0};
    }

    auto check_min_sz = [](int fd, uint64_t need) noexcept -> bool {
        struct stat sb{};
        return ::fstat(fd, &sb) == 0 && sb.st_size >= 0 && uint64_t(sb.st_size) >= need;
    };
    if (!check_min_sz(sm, sst.bytes_meta) || !check_min_sz(sc, sst.bytes_cols) || !check_min_sz(sa, sst.bytes_ab)) {
        close_src();
        return status{code::integrity, subject::none, 0, 0, 0};
    }

    const off_t off_m = off_t(uint64_t(total_rels) * uint64_t(sizeof(ideal_stream_meta)));
    const off_t off_c = off_t(uint64_t(total_cols) * uint64_t(sizeof(uint64_t)));
    const off_t off_a = off_t(uint64_t(total_rels) * uint64_t(sizeof(gnfs_spool_ab)));
    if (::lseek(fd_meta, off_m, SEEK_SET) != off_m || ::lseek(fd_cols, off_c, SEEK_SET) != off_c ||
        ::lseek(fd_ab, off_a, SEEK_SET) != off_a) {
        close_src();
        return status{code::io, subject::none, 0, 0, 0};
    }

    frame_scope fsc(scratch);
    size_t buf_sz = 4u << 20;
    if (scratch.room() < buf_sz + 4096u) buf_sz = (scratch.room() > 8192u) ? ((scratch.room() - 4096u) & ~size_t(4095u)) : 0u;
    if (buf_sz < 4096u) {
        close_src();
        return status{code::insufficient, subject::memory_bytes, 0, 8192u, scratch.room()};
    }
    uint8_t *buf = scratch.take<uint8_t>(buf_sz);

    auto copy_exact = [&](int sfd, int dfd, uint64_t rem) noexcept -> bool {
        while (rem > 0ull) {
            const size_t take = (rem < uint64_t(buf_sz)) ? size_t(rem) : buf_sz;
            if (!posix_read_all(sfd, buf, take) || !posix_write_all(dfd, buf, take)) return false;
            rem -= uint64_t(take);
        }
        return true;
    };

    const bool ok_cp = copy_exact(sm, fd_meta, sst.bytes_meta) && copy_exact(sc, fd_cols, sst.bytes_cols) &&
                       copy_exact(sa, fd_ab, sst.bytes_ab);
    close_src();
    if (!ok_cp) return status{code::io, subject::none, 0, 0, 0};

    total_rels += size_t(sst.total_rels);
    total_cols += size_t(sst.total_cols);
    const uint64_t new_q = (sst.q_cur > committed_q) ? sst.q_cur : committed_q;
    status cs = commit_state(new_q, true);
    if (!cs.ok()) return cs;
    if (rels_added_out) *rels_added_out = size_t(sst.total_rels);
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
        build_spool_path(p, sizeof(p), dir_path, "spool_state.bin");
        (void)::unlink(p);
        build_spool_path(p, sizeof(p), dir_path, "spool_state.bin.tmp");
        (void)::unlink(p);
        dir_path[0] = '\0';
    }
    total_rels = 0;
    total_cols = 0;
    committed_q = 0;
}

status gnfs_spool_merge_dirs(const char *dst_work_dir, const char *src_work_dir, const core::limb *N, size_t nm,
                             const gnfs_poly &P, frame &scratch, size_t *rels_added_out) noexcept {
    if (!dst_work_dir || !src_work_dir) return status{code::unsupported, subject::domain, 0, 0, 1};
    const uint64_t nh = gnfs_n_hash(N, nm);
    const uint64_t ph = gnfs_poly_hash(P);
    gnfs_rel_spool dst{};
    dst.auto_cleanup = false;
    bool resumed = false;
    uint64_t q_cur = 0;
    status s = dst.open_or_resume(dst_work_dir, nh, ph, resumed, q_cur);
    if (!s.ok()) return s;
    s = dst.append_from_dir(src_work_dir, nh, ph, scratch, rels_added_out);
    dst.close_and_cleanup(false);
    return s;
}

}  // namespace sbn4::factor::gnfs
