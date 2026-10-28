// SPDX-License-Identifier: LGPL-3.0-or-later
#include "plan/tuning.hpp"
#include "core/u52.hpp"
#include "gen/pq16_envelope.hpp"
#include "gen/pq16_fold.hpp"
#include "gen/tuning_default.hpp"
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace sbn4::plan {

namespace {

// Blob layout (little-endian, version 6): a 128-byte header; per route (mul, sqr) an 8-byte record
// (first_total, reserved), then its two key tables (by total, short side); then the short-product
// tables (mullo, sqrlo); then the six width slots (mul and sqr at widths 2, 4, 8, in that order),
// each an 8-byte record (first_total, present) followed, when present, by the route's two tables;
// then the six short-product slots (mullo and sqrlo at widths 2, 4, 8), each an 8-byte record
// (0, present) followed, when present, by its table.
// Each table is one block as in tuning.hpp: the 8-byte header {offset, len, count, key bytes, data
// bytes}, prefix[len], key[count + pad], data[count], each padded to 8 bytes. All tables have u32
// keys. Version 4 (2026-10-20) added the short-product tables, 5 (2026-10-22) the width routes, 6 (the
// same day) the width short-product tables, 7 (2026-10-25) the middle product's routes: four slots (serial, widths
// 2, 4, 8), each a 16-byte record (first key, present, basecase_bn, 0) followed, when present, by its two tables (by
// an + 1 with 16-byte entries, short side); 8 (the same day) a fifth, width 16; 9 (the same day) an entry's width (the
// high half of version 8's np word, so 8 still reads with every width 0); 10 (2026-10-26) the fp operations' routes:
// six slots (plan/tuning.hpp fp_route_op order), each a 16-byte record (first k, present, 0, 0) followed, when present,
// by its table (by k, 4-byte entries); 11 (the same day) a third table per middle-product route, the narrow windows'
// bounds by bn (older blobs: their one short-side table for both); 12 (the same day) the unbalanced products' routes:
// five slots (serial, widths 2, 4, 8, 16), each a 16-byte record (0, present, 0, 0) followed, when present, by its table
// (by bn, 8-byte unbal_entry); 13 (2026-10-27) the rows' further ratio bands: the record's third word their count n,
// and after the table, when n > 0, the rows' first further band (u16 per row, padded to 8 bytes) and the n bands
// (8-byte unbal_entry; version 12's entries, their `more` 0, read as rows of one band); 14 (the same day) the
// cost-planned blocked products (tuning::bcost): one more route, a 16-byte record (present, shapes, bn_lo, bn_hi)
// followed, when present, by the shapes' costs (8 bytes each) and three tables (the frontier by bn, the holder by a
// chunk's total, the route by the total's cost by total; 8-byte entries); 15 (2026-10-28) the folded chunks: after those
// tables the shapes' fold costs (16 bytes each) and two more tables (the cheapest folded shape by a chunk's total, the
// short product's cost by k); 16 (the same day) the NTT48 chunks: after those a record (rows, 0), the rows (112 bytes
// each) and the table of rows by bn; 17 (the same day) the cost planner on a team: four more slots after it (widths 2, 4,
// 8, 16), each a 16-byte record (present, shapes, width, 0) followed, when present, by the shapes' costs (16 bytes each)
// and three tables (the holders of whole chunks per rank and of each chunk's product on the team by a chunk's total,
// the route by the total's cost by total).
constexpr char magic[8] = {'S', 'B', 'N', '4', 'T', 'U', 'N', 'E'};
constexpr uint32_t version = 17;
constexpr uint32_t width_slots = 6;   // mul_w[0], sqr_w[0], mul_w[1], ...
constexpr uint32_t mid_slots = 5;     // mulmid, mulmid_w[0 .. 3] (version 7: the first four)
constexpr uint32_t fp_slots = fp_route_count;   // version 10
constexpr uint32_t unbal_slots = 5;               // version 12: unbal, unbal_w[0 .. 3]
constexpr uint32_t bcost_slots = 5;               // version 14: bcost; 17: bcost_w[0 .. 3]
constexpr uint32_t basecase_bn_max = 64;   // the S tier's basecase band bound a blob may name
constexpr unsigned mullo_offset = 24;   // key_class(8)
constexpr size_t header_bytes = 128, max_blob = size_t(1) << 20;
constexpr uint32_t max_count = 16384, max_classes = 1024, first_total_min = 256;

struct header {
    char magic[8];
    uint32_t version, bytes;
    uint64_t vocabulary, checksum;
    char machine[64];
    uint32_t routes, reserved[7];
};
static_assert(sizeof(header) == header_bytes);

constexpr size_t pad8(size_t n) { return (n + 7) & ~size_t(7); }

template <class K, class T> size_t block_bytes(const key_table<K, T> &t) {
    return 8 + pad8(2 * size_t(t.len)) + pad8(sizeof(K) * (size_t(t.count) + key_pad<K>)) + pad8(sizeof(T) * size_t(t.count));
}

// FNV-1a 64 over the blob with the checksum field as zero.
uint64_t checksum(const uint8_t *p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t b = i >= offsetof(header, checksum) && i < offsetof(header, checksum) + 8 ? 0 : p[i];
        h = (h ^ b) * 0x100000001b3ull;
    }
    return h;
}

status bad(code c) {
    status s;
    s.c = c;
    return s;
}

// Reads one key table block at p[at..n) into t (pointers into p); false when it does not fit.
template <class K, class T> bool read_block(const uint8_t *p, size_t n, size_t &at, key_table<K, T> &t) {
    if (n - at < 8) return false;
    std::memcpy(&t, p + at, 8);
    if (t.key_bytes != sizeof(K) || t.data_bytes != sizeof(T) || !t.len || !t.count || t.len > max_classes ||
        t.count > max_count)
        return false;
    if (block_bytes(t) > n - at) return false;
    at += 8;
    t.prefix = reinterpret_cast<const uint16_t *>(p + at);
    at += pad8(2 * size_t(t.len));
    t.key = reinterpret_cast<const K *>(p + at);
    at += pad8(sizeof(K) * (size_t(t.count) + key_pad<K>));
    t.data = reinterpret_cast<const T *>(p + at);
    at += pad8(sizeof(T) * size_t(t.count));
    return true;
}

template <class K, class T> size_t write_block(uint8_t *p, size_t at, const key_table<K, T> &t) {
    const uint16_t h[3] = {t.offset, t.len, t.count};
    std::memcpy(p + at, h, 6);
    p[at + 6] = uint8_t(sizeof(K));
    p[at + 7] = uint8_t(sizeof(T));
    at += 8;
    std::memcpy(p + at, t.prefix, 2 * size_t(t.len));
    at += pad8(2 * size_t(t.len));
    std::memcpy(p + at, t.key, sizeof(K) * (size_t(t.count) + key_pad<K>));
    at += pad8(sizeof(K) * (size_t(t.count) + key_pad<K>));
    std::memcpy(p + at, t.data, sizeof(T) * size_t(t.count));
    return at + pad8(sizeof(T) * size_t(t.count));
}

// The key table invariants: ascending keys ending in the maximum, the pad keys, no key below the
// first class, prefix[c] = the keys below class c, and for a vector table at most key_window keys
// in a class (the last class holding every remaining finite key).
template <class K, class T> bool check_table(const key_table<K, T> &t) {
    constexpr K top = K(~K(0));
    if (t.offset < 24) return false;   // key_class needs keys >= 8
    if (t.key[t.count - 1] != top) return false;
    for (uint32_t i = 0; i < key_pad<K>; ++i)
        if (t.key[t.count + i] != top) return false;
    for (uint32_t i = 1; i < t.count; ++i)
        if (t.key[i] <= t.key[i - 1]) return false;
    if (t.key[0] < key_class_first(t.offset)) return false;
    for (uint32_t c = 0; c < t.len; ++c) {
        const uint64_t first = key_class_first(t.offset + c);
        uint32_t below = 0;
        while (t.key[below] < first) ++below;
        if (t.prefix[c] != below) return false;
        if (!key_window<K>) continue;
        uint32_t inside = 0;
        const uint64_t next = c + 1 < t.len ? key_class_first(t.offset + c + 1) : UINT64_MAX;
        while (below + inside < t.count - 1u && t.key[below + inside] < next) ++inside;
        if (inside > key_window<K>) return false;
    }
    return true;
}

bool admitted(const tune_entry &e) {
    if (e.radix != 1 && e.radix != 3 && e.radix != 5 && e.radix != 7) return false;
    if (e.recipe > 1 || (e.bits & 0x7f) < 16 || (e.bits & 0x7f) > 20 || e.nfull % e.radix) return false;
    const uint32_t branch = e.nfull / e.radix;
    return branch && !(branch & (branch - 1));
}

bool check_route(const tune_route &r, bool square) {
    if (r.first_total < first_total_min || r.total.offset != key_class(r.first_total)) return false;
    if (!check_table(r.total) || !check_table(r.short_side)) return false;
    const auto &t = r.total;
    for (uint32_t i = 0; i < t.count; ++i) {
        const tune_entry &e = t.data[i];
        const uint64_t top = t.key[i], first = i ? uint64_t(t.key[i - 1]) + 1 : r.first_total;
        const bool open = t.key[i] == UINT32_MAX;
        switch (tune_tier(e.tier)) {
        case tune_tier::small:
            break;
        case tune_tier::u52:   // every split of every total of the interval within the u52 range
            if (open || top > core::u52_max_limbs + 1) return false;
            break;
        case tune_tier::pq16:
            if (open || !admitted(e)) return false;
            if (square ? !core::pq16_supported(tune_shape(e), top / 2, top / 2) : !tune_pq16_covers(tune_shape(e), top))
                return false;
            break;
        case tune_tier::ntt48:
            break;
        case tune_tier::pq16_fold: {   // the interval within the fold range: every split runs (fold.hpp)
            uint64_t lo = 0, hi = 0;
            if (open || !admitted(e) || !core::pq16_fold_range(tune_shape(e), lo, hi) || first < lo || top > hi) return false;
            break;
        }
        default:
            return false;
        }
    }
    return true;
}

bool admitted_ring(const mulmid_entry &e) {
    return admitted(tune_entry{e.nfull, uint8_t(tune_tier::pq16), e.radix, e.recipe, e.bits}) && e.recipe <= 1;
}

// A middle product's route: every PQ16 ring holds its interval's keys (an + 1 <= ring) and runs every total from the
// first key to hi (the linear envelope below its fold range, the fold range to hi: plan/mulmid.cpp's runtime takes
// an + bn <= hi alone); NTT48 rings and middles name 4 .. 10 primes and, in a width class, no width or a narrower one
// of the classes'.
bool check_mulmid(const mulmid_route &r, unsigned width) {
    if (r.first_key < mulmid_first_key_min || r.key.offset != key_class(r.first_key) || r.basecase_bn > basecase_bn_max)
        return false;
    if (!check_table(r.key) || !check_table(r.short_side) || !check_table(r.short_window)) return false;
    for (uint32_t i = 0; i < r.key.count; ++i) {
        const mulmid_entry &e = r.key.data[i];
        const uint64_t top = r.key.key[i];
        switch (mulmid_tune_tier(e.tier)) {
        case mulmid_tune_tier::small:
        case mulmid_tune_tier::full:
            break;
        case mulmid_tune_tier::pq16_ring: {
            uint64_t hi = 0;
            const core::pq16_shape s = mulmid_shape(e);
            if (top == UINT32_MAX || !admitted_ring(e) || core::pq16_ring_limbs(s) < top || !tune_mulmid_ring(s, hi) ||
                e.hi > hi || e.hi < top)
                return false;
            break;
        }
        case mulmid_tune_tier::pq16_fold: {   // the fold runs the Newton shapes of its interval
            const core::pq16_shape s = mulmid_shape(e);
            uint64_t rest = 0;
            if (top == UINT32_MAX || !admitted_ring(e) || !core::pq16_ring_rest(s, rest) || e.hi < top ||
                top <= core::pq16_ring_limbs(s))
                return false;
            break;
        }
        case mulmid_tune_tier::ntt48_ring:
        case mulmid_tune_tier::ntt48_middle:
        case mulmid_tune_tier::ntt48_middle_bailey:
            if (e.np < 4 || e.np > 10) return false;
            if (e.width && (e.width >= width || mulmid_width_index(e.width) < 0)) return false;
            continue;
        default:
            return false;
        }
        if (e.width) return false;
    }
    return true;
}

// width: a team width's table, the only kind that may name rows (within its range: no open end).
bool check_mullo(const mullo_table &t, bool width = false) {
    if (t.offset != mullo_offset || !check_table(t)) return false;
    for (uint32_t i = 0; i < t.count; ++i) {
        const mullo_entry &e = t.data[i];
        switch (mullo_method(e.method)) {
        case mullo_method::full: break;
        case mullo_method::u52:   // within the kernel's range: no open end
            if (t.key[i] == UINT32_MAX || t.key[i] > core::u52_max_limbs) return false;
            break;
        case mullo_method::mulders:
            if (e.beta < 50 || e.beta > 95) return false;
            break;
        case mullo_method::rows:
            if (!width || t.key[i] == UINT32_MAX || t.key[i] > mullo_rows_max) return false;
            break;
        default: return false;
        }
    }
    return true;
}

// Splits a blob into its header and table views (pointers into it); false when malformed. r: mul, sqr, then the width
// slots (an absent one with total.count 0); lw: the width short-product slots (absent: count 0); mid: the middle
// product's slots (absent: key.count 0).
bool views(const uint8_t *p, size_t n, header &h, tune_route r[2 + width_slots], mullo_table lo[2],
           mullo_table lw[width_slots], mulmid_route mid[mid_slots], fp_route fps[fp_slots], unbal_table un[unbal_slots],
           blocked_costs &bc, blocked_team_costs tc[4]) {
    if (n < header_bytes || n > max_blob) return false;
    std::memcpy(&h, p, header_bytes);
    // Versions 4 (no width slots), 5 (no width short products) and 6 (no middle products) still read: those take the
    // serial tables (the full product for a middle product above the S tier); so do 7 to 10.
    const bool v4 = h.version == 4, v5 = h.version == 5, v7 = h.version == 7;
    const uint32_t mids = h.version >= 8 ? mid_slots : v7 ? mid_slots - 1 : 0, nfp = h.version >= 10 ? fp_slots : 0,
                   nun = h.version >= 12 ? unbal_slots : 0, nbc = h.version >= 17 ? bcost_slots : h.version >= 14 ? 1 : 0;
    if (std::memcmp(h.magic, magic, 8) || h.version < 4 || h.version > version || h.bytes != n ||
        h.routes != (v4 ? 2 : 2 + width_slots + mids + nfp + nun + nbc))
        return false;
    size_t at = header_bytes;
    auto route = [&](tune_route &x, bool slot) {
        if (n - at < 8) return false;
        uint32_t rec[2];
        std::memcpy(rec, p + at, 8);
        at += 8;
        x = {};
        x.first_total = rec[0];
        if (slot && rec[1] > 1) return false;
        if (slot && !rec[1]) return rec[0] == 0;
        return read_block(p, n, at, x.total) && read_block(p, n, at, x.short_side);
    };
    if (!route(r[0], false) || !route(r[1], false)) return false;
    if (!read_block(p, n, at, lo[0]) || !read_block(p, n, at, lo[1])) return false;
    for (uint32_t k = 0; k < width_slots; ++k)
        if (v4) r[2 + k] = {};
        else if (!route(r[2 + k], true)) return false;
    for (uint32_t k = 0; k < width_slots; ++k) {
        lw[k] = {};
        if (v4 || v5) continue;
        if (n - at < 8) return false;
        uint32_t rec[2];
        std::memcpy(rec, p + at, 8);
        at += 8;
        if (rec[0] || rec[1] > 1 || (rec[1] && !read_block(p, n, at, lw[k]))) return false;
    }
    for (uint32_t k = 0; k < mid_slots; ++k) {
        mid[k] = {};
        if (k >= mids) continue;
        if (n - at < 16) return false;
        uint32_t rec[4];
        std::memcpy(rec, p + at, 16);
        at += 16;
        if (rec[1] > 1 || rec[3] || (!rec[1] && (rec[0] || rec[2]))) return false;
        if (!rec[1]) continue;
        mid[k].first_key = rec[0];
        mid[k].basecase_bn = rec[2];
        if (!read_block(p, n, at, mid[k].key) || !read_block(p, n, at, mid[k].short_side)) return false;
        if (h.version < 11) mid[k].short_window = mid[k].short_side;
        else if (!read_block(p, n, at, mid[k].short_window)) return false;
    }
    for (uint32_t k = 0; k < fp_slots; ++k) {
        fps[k] = {};
        if (k >= nfp) continue;
        if (n - at < 16) return false;
        uint32_t rec[4];
        std::memcpy(rec, p + at, 16);
        at += 16;
        if (rec[1] > 1 || rec[2] || rec[3] || (!rec[1] && rec[0])) return false;
        if (!rec[1]) continue;
        fps[k].first_k = rec[0];
        if (!read_block(p, n, at, fps[k].key)) return false;
    }
    for (uint32_t k = 0; k < unbal_slots; ++k) {
        un[k] = {};
        if (k >= nun) continue;
        if (n - at < 16) return false;
        uint32_t rec[4];
        std::memcpy(rec, p + at, 16);
        at += 16;
        if (rec[0] || rec[1] > 1 || rec[3] || (rec[2] && (h.version < 13 || !rec[1] || rec[2] > max_count))) return false;
        if (!rec[1]) continue;
        if (!read_block(p, n, at, un[k].row)) return false;
        if (!rec[2]) continue;
        const size_t rows = pad8(2 * size_t(un[k].row.count)), bands = sizeof(unbal_entry) * size_t(rec[2]);
        if (n - at < rows + bands) return false;
        un[k].more_at = reinterpret_cast<const uint16_t *>(p + at);
        un[k].more = reinterpret_cast<const unbal_entry *>(p + at + rows);
        un[k].nmore = rec[2];
        at += rows + bands;
    }
    bc = {};
    if (nbc) {
        if (n - at < 16) return false;
        uint32_t rec[4];
        std::memcpy(rec, p + at, 16);
        at += 16;
        if (rec[0] > 1 || (!rec[0] && (rec[1] || rec[2] || rec[3]))) return false;
        if (rec[0]) {
            if (rec[1] != gen::pq16_envelope_count || n - at < sizeof(blocked_shape_cost) * size_t(rec[1])) return false;
            bc.shape = reinterpret_cast<const blocked_shape_cost *>(p + at);
            bc.nshape = rec[1], bc.bn_lo = rec[2], bc.bn_hi = rec[3];
            at += sizeof(blocked_shape_cost) * size_t(rec[1]);
            if (!read_block(p, n, at, bc.frontier) || !read_block(p, n, at, bc.holder) || !read_block(p, n, at, bc.total))
                return false;
            if (h.version >= 15) {
                if (n - at < sizeof(blocked_fold_cost) * size_t(rec[1])) return false;
                bc.fold = reinterpret_cast<const blocked_fold_cost *>(p + at);
                at += sizeof(blocked_fold_cost) * size_t(rec[1]);
                if (!read_block(p, n, at, bc.fold_holder) || !read_block(p, n, at, bc.mullo)) return false;
            }
            if (h.version >= 16) {
                uint32_t nr[2];
                if (n - at < 8) return false;
                std::memcpy(nr, p + at, 8);
                at += 8;
                if (nr[1] || nr[0] > max_count || n - at < sizeof(blocked_ntt_row) * size_t(nr[0])) return false;
                bc.ntt = reinterpret_cast<const blocked_ntt_row *>(p + at);
                bc.nntt = nr[0];
                at += sizeof(blocked_ntt_row) * size_t(nr[0]);
                if (!read_block(p, n, at, bc.ntt_row)) return false;
            }
        }
    }
    for (unsigned k = 0; k < 4; ++k) {   // version 17: the team widths' costs
        tc[k] = {};
        if (nbc < bcost_slots) continue;
        if (n - at < 16) return false;
        uint32_t rec[4];
        std::memcpy(rec, p + at, 16);
        at += 16;
        if (rec[0] > 1 || rec[3] || (!rec[0] && (rec[1] || rec[2]))) return false;
        if (!rec[0]) continue;
        if (rec[1] != gen::pq16_envelope_count || rec[2] != (k == 3 ? 16u : 2u << k) || !bc.nshape ||
            n - at < sizeof(blocked_team_cost) * size_t(rec[1]))
            return false;
        tc[k].shape = reinterpret_cast<const blocked_team_cost *>(p + at);
        tc[k].width = rec[2];
        at += sizeof(blocked_team_cost) * size_t(rec[1]);
        if (!read_block(p, n, at, tc[k].round_holder) || !read_block(p, n, at, tc[k].split_holder) ||
            !read_block(p, n, at, tc[k].total))
            return false;
    }
    return at == n;
}

// An unbalanced route (docs/design/unbalanced.md §4): every row never blocks, or blocks from a ratio of at least 2 by a
// known kernel (u52 only for bn within its range; NTT48 with m >= 2), a known team mode, and its further bands (within
// the band array) at ascending ratios, each such a kernel or none. A kernel that cannot run a shape sends it back to the
// route by the total (plan/mul.cpp blocked_setup), so these are the table's own sanity.
bool check_unbal(const unbal_table &t) {
    if (!check_table(t.row) || (t.nmore && (!t.more_at || !t.more))) return false;
    auto band = [&](const unbal_entry &e, uint32_t top, bool first) {
        const unbal_kernel k = unbal_kernel(e.kernel);
        if (e.team > uint8_t(unbal_team::product) || !e.m || e.kernel > uint8_t(unbal_kernel::ntt48)) return false;
        if (e.ratio16 < 32 || (first && k == unbal_kernel::none)) return false;
        if (k == unbal_kernel::u52 && top > core::u52_max_limbs) return false;
        return k != unbal_kernel::ntt48 || e.m >= 2;
    };
    for (uint32_t i = 0; i < t.row.count; ++i) {
        const unbal_entry &e = t.row.data[i];
        if (e.ratio16 == UINT32_MAX) {
            if (e.more || e.team > uint8_t(unbal_team::product) || !e.m) return false;
            continue;
        }
        if (!band(e, t.row.key[i], true)) return false;
        if (!e.more) continue;
        if (uint64_t(t.more_at[i]) + e.more > t.nmore) return false;
        uint32_t prev = e.ratio16;
        for (uint32_t j = t.more_at[i]; j < t.more_at[i] + e.more; ++j) {
            const unbal_entry &x = t.more[j];
            if (x.more || x.ratio16 <= prev || x.ratio16 == UINT32_MAX || !band(x, t.row.key[i], false)) return false;
            prev = x.ratio16;
        }
    }
    return true;
}

// The cost planner's tables: every frontier and holder shape one with costs, finite positive cost lines, bn_lo <= bn_hi;
// every folded shape priced with a fold window above its ring (at most ring / fold_deficit_div), every fold holder one.
bool check_bcost(const blocked_costs &b) {
    if (!b.nshape) return true;
    if (b.nshape != gen::pq16_envelope_count || !b.bn_lo || b.bn_lo > b.bn_hi || !check_table(b.frontier) ||
        !check_table(b.holder) || !check_table(b.total))
        return false;
    auto priced = [&](uint32_t i) { return i < b.nshape && b.shape[i].apply_ns > 0; };
    for (uint32_t i = 0; i < b.frontier.count; ++i) {
        const blocked_frontier &f = b.frontier.data[i];
        (void)f.ratio16;   // any: a hint below which the planner is not asked
        for (unsigned k = 0; k < blocked_frontier_width; ++k)
            if (f.shape[k] != 0xff && !priced(f.shape[k])) return false;
    }
    for (uint32_t i = 0; i < b.holder.count; ++i)
        if (b.holder.data[i] != 0xffffffffu && !priced(b.holder.data[i])) return false;
    auto line = [](const cost_line &c) { return c.base > -1e12f && c.base < 1e12f && c.per_limb >= 0 && c.per_limb < 1e6f; };
    for (uint32_t i = 0; i < b.total.count; ++i)
        if (!line(b.total.data[i])) return false;
    if (!b.fold) return true;
    if (!check_table(b.fold_holder) || !check_table(b.mullo)) return false;
    auto folded = [&](uint32_t i) { return i < b.nshape && b.fold[i].base_ns > 0; };
    for (uint32_t i = 0; i < b.nshape; ++i) {
        const blocked_fold_cost &f = b.fold[i];
        if (f.reserved || (!f.base_ns && (f.ring || f.fold_hi))) return false;
        if (f.base_ns && (!priced(i) || !f.ring || f.fold_hi < f.ring + 2 || f.fold_hi - f.ring > f.ring / 8)) return false;
    }
    for (uint32_t i = 0; i < b.fold_holder.count; ++i)
        if (b.fold_holder.data[i] != 0xffffffffu && !folded(b.fold_holder.data[i])) return false;
    for (uint32_t i = 0; i < b.mullo.count; ++i)
        if (!line(b.mullo.data[i])) return false;
    if (!b.ntt) return true;
    // the NTT48 rows: finite non-negative costs, every row index one of them
    if (!check_table(b.ntt_row)) return false;
    for (uint32_t i = 0; i < b.nntt; ++i) {
        const blocked_ntt_row &r = b.ntt[i];
        if (!r.bn || (i && r.bn <= b.ntt[i - 1].bn)) return false;
        for (unsigned j = 0; j < blocked_ntt_ratios; ++j)
            if (!(r.apply[j] >= 0 && r.apply[j] < 1e6f && r.forward[j] >= 0 && r.forward[j] < 1e6f)) return false;
    }
    for (uint32_t i = 0; i < b.ntt_row.count; ++i)
        if (b.ntt_row.data[i] != 0xffffffffu && b.ntt_row.data[i] >= b.nntt) return false;
    return true;
}

// A width's cost planner: every holder one its mode measured, finite cost lines.
bool check_bcost_team(const blocked_team_costs &t, uint32_t nshape) {
    if (!t.shape) return true;
    if (!check_table(t.round_holder) || !check_table(t.split_holder) || !check_table(t.total)) return false;
    for (uint32_t i = 0; i < t.round_holder.count; ++i) {
        const uint32_t s = t.round_holder.data[i];
        if (s != 0xffffffffu && (s >= nshape || !t.shape[s].round_ns)) return false;
    }
    for (uint32_t i = 0; i < t.split_holder.count; ++i) {
        const uint32_t s = t.split_holder.data[i];
        if (s != 0xffffffffu && (s >= nshape || !t.shape[s].split_ns)) return false;
    }
    for (uint32_t i = 0; i < t.total.count; ++i) {
        const cost_line &c = t.total.data[i];
        if (!(c.base > -1e12f && c.base < 1e12f && c.per_limb >= 0 && c.per_limb < 1e6f)) return false;
    }
    return true;
}

// An fp route: from its first k (>= fp_first_k_min, the index's first class), every interval's method able to run it.
bool check_fp(const fp_route &r, unsigned op) {
    if (r.first_k < fp_first_k_min || r.key.offset != key_class(r.first_k) || !check_table(r.key)) return false;
    for (uint32_t i = 0; i < r.key.count; ++i)
        if (!fp_entry_runs(fp_route_op(op), r.key.data[i], r.key.key[i])) return false;
    return true;
}

// The tables a tuning without folded chunks or NTT48 rows writes (one interval each: no index, no cost).
constexpr uint16_t one_prefix[1] = {0};
constexpr uint32_t one_key[3] = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
constexpr uint32_t no_shape[1] = {0xffffffffu};
constexpr cost_line no_cost[1] = {{0, 0}};
constexpr key_table<uint32_t, uint32_t> no_index = {24, 1, 1, 4, 4, one_prefix, one_key, no_shape};
constexpr key_table<uint32_t, cost_line> no_mullo_cost = {24, 1, 1, 4, 8, one_prefix, one_key, no_cost};

// The width slots of a tuning, in blob order.
const tune_route *slot_of(const tuning &t, uint32_t k) { return k % 2 ? &t.sqr_w[k / 2] : &t.mul_w[k / 2]; }
tune_route *slot_of(tuning &t, uint32_t k) { return k % 2 ? &t.sqr_w[k / 2] : &t.mul_w[k / 2]; }
const mullo_table *low_of(const tuning &t, uint32_t k) { return k % 2 ? &t.sqrlo_w[k / 2] : &t.mullo_w[k / 2]; }
mullo_table *low_of(tuning &t, uint32_t k) { return k % 2 ? &t.sqrlo_w[k / 2] : &t.mullo_w[k / 2]; }
const mulmid_route *mid_of(const tuning &t, uint32_t k) { return k ? &t.mulmid_w[k - 1] : &t.mulmid; }
mulmid_route *mid_of(tuning &t, uint32_t k) { return k ? &t.mulmid_w[k - 1] : &t.mulmid; }

}  // namespace

constexpr tuning detail::default_tables = {
    gen::tuning_vocabulary,
    {gen::tuning_mul_first_total,
     {gen::tuning_mul_total_head[0], gen::tuning_mul_total_head[1], gen::tuning_mul_total_head[2], 4, sizeof(tune_entry),
      gen::tuning_mul_total_prefix, gen::tuning_mul_total_key, gen::tuning_mul_total_data},
     {gen::tuning_mul_short_head[0], gen::tuning_mul_short_head[1], gen::tuning_mul_short_head[2], 4, 4,
      gen::tuning_mul_short_prefix, gen::tuning_mul_short_key, gen::tuning_mul_short_data}},
    {gen::tuning_sqr_first_total,
     {gen::tuning_sqr_total_head[0], gen::tuning_sqr_total_head[1], gen::tuning_sqr_total_head[2], 4, sizeof(tune_entry),
      gen::tuning_sqr_total_prefix, gen::tuning_sqr_total_key, gen::tuning_sqr_total_data},
     {gen::tuning_sqr_short_head[0], gen::tuning_sqr_short_head[1], gen::tuning_sqr_short_head[2], 4, 4,
      gen::tuning_sqr_short_prefix, gen::tuning_sqr_short_key, gen::tuning_sqr_short_data}},
    {gen::tuning_mullo_head[0], gen::tuning_mullo_head[1], gen::tuning_mullo_head[2], 4, sizeof(mullo_entry),
     gen::tuning_mullo_prefix, gen::tuning_mullo_key, gen::tuning_mullo_data},
    {gen::tuning_sqrlo_head[0], gen::tuning_sqrlo_head[1], gen::tuning_sqrlo_head[2], 4, sizeof(mullo_entry),
     gen::tuning_sqrlo_prefix, gen::tuning_sqrlo_key, gen::tuning_sqrlo_data},
    {gen::tuning_mul_w2, gen::tuning_mul_w4, gen::tuning_mul_w8},
    {gen::tuning_sqr_w2, gen::tuning_sqr_w4, gen::tuning_sqr_w8},
    {gen::tuning_mullo_w2, gen::tuning_mullo_w4, gen::tuning_mullo_w8},
    {gen::tuning_sqrlo_w2, gen::tuning_sqrlo_w4, gen::tuning_sqrlo_w8},
    gen::tuning_mulmid,
    {gen::tuning_mulmid_w2, gen::tuning_mulmid_w4, gen::tuning_mulmid_w8, gen::tuning_mulmid_w16},
    {gen::tuning_fp_mul, gen::tuning_fp_sqr, gen::tuning_fp_inv, gen::tuning_fp_rsqrt, gen::tuning_fp_div, gen::tuning_fp_sqrt},
    gen::tuning_unbal,
    {gen::tuning_unbal_w2, gen::tuning_unbal_w4, gen::tuning_unbal_w8, gen::tuning_unbal_w16},
    gen::tuning_bcost,
    {gen::tuning_bcost_w2, gen::tuning_bcost_w4, gen::tuning_bcost_w8, gen::tuning_bcost_w16},
};

uint64_t tuning_vocabulary() noexcept {
    uint64_t h = 0xcbf29ce484222325ull;
    auto mix = [&](uint64_t x) {
        for (int i = 0; i < 8; ++i) h = (h ^ ((x >> (8 * i)) & 0xff)) * 0x100000001b3ull;
    };
    mix(3);   // the vocabulary's own schema (the blob format has its own version); 2: fold ranges, 3: mullo methods
    mix(core::u52_max_limbs);
    for (unsigned i = 0; i < gen::pq16_envelope_count; ++i) {
        const auto &a = gen::pq16_envelope_worst[i];
        mix(a.nfull);
        mix(uint64_t(a.radix) | uint64_t(a.recipe) << 8 | uint64_t(a.bits) << 16 | uint64_t(a.balanced) << 24);
    }
    for (unsigned i = 0; i < gen::pq16_fold_count; ++i) {
        const auto &a = gen::pq16_fold_worst[i];
        mix(a.nfull);
        mix(uint64_t(a.radix) | uint64_t(a.recipe) << 8 | uint64_t(a.bits) << 16 | uint64_t(a.balanced) << 24);
        mix(uint64_t(a.lo) | uint64_t(a.hi) << 32);
    }
    return h;
}

bool tune_pq16_covers(core::pq16_shape s, uint64_t total) noexcept {
    if (total < first_total_min) return false;
    // The digit counts depend on each side's residue of 64*an modulo the digit width: the first 64
    // values of an cover every residue (and the mirror splits by symmetry).
    for (uint64_t an = 1; an <= 64 && an < total; ++an)
        if (!core::pq16_supported(s, an, total - an)) return false;
    return core::pq16_supported(s, total - total / 2, total / 2);
}

bool tune_mulmid_ring(core::pq16_shape s, uint64_t &hi) noexcept {
    uint64_t lo = 0;
    return core::pq16_fold_range(s, lo, hi) && (lo <= first_total_min || tune_pq16_covers(s, lo - 1));
}

status tuning_check(const void *blob, size_t n, size_t &table_bytes) noexcept {
    const uint8_t *p = static_cast<const uint8_t *>(blob);
    header h;
    tune_route r[2 + width_slots];
    mullo_table lo[2], lw[width_slots];
    mulmid_route mid[mid_slots];
    fp_route fps[fp_slots];
    unbal_table un[unbal_slots];
    blocked_costs bc;
    blocked_team_costs tc[4];
    if (!p || (uintptr_t(p) & 7) || !views(p, n, h, r, lo, lw, mid, fps, un, bc, tc) || checksum(p, n) != h.checksum)
        return bad(code::integrity);
    if (h.vocabulary != tuning_vocabulary()) return bad(code::unsupported);
    if (!check_route(r[0], false) || !check_route(r[1], true) || !check_mullo(lo[0]) || !check_mullo(lo[1]))
        return bad(code::integrity);
    for (uint32_t k = 0; k < width_slots; ++k)
        if ((r[2 + k].total.count && !check_route(r[2 + k], k % 2)) || (lw[k].count && !check_mullo(lw[k], true)))
            return bad(code::integrity);
    for (uint32_t k = 0; k < mid_slots; ++k)
        if (mid[k].key.count && !check_mulmid(mid[k], k ? mulmid_widths[k - 1] : 1)) return bad(code::integrity);
    for (uint32_t k = 0; k < fp_slots; ++k)
        if (fps[k].key.count && !check_fp(fps[k], k)) return bad(code::integrity);
    for (uint32_t k = 0; k < unbal_slots; ++k)
        if (un[k].row.count && !check_unbal(un[k])) return bad(code::integrity);
    if (!check_bcost(bc)) return bad(code::integrity);
    for (unsigned k = 0; k < 4; ++k)
        if (!check_bcost_team(tc[k], bc.nshape)) return bad(code::integrity);
    table_bytes = sizeof(tuning) + 64 + n + 64;
    return ok_status();
}

status tuning_install(frame &tables, const void *blob, size_t n, const tuning *&out) noexcept {
    size_t need = 0;
    const status s = tuning_check(blob, n, need);
    if (!s.ok()) return s;
    if (tables.room(64) < need) {
        status r = bad(code::insufficient);
        r.about = subject::memory_bytes;
        r.needed = need;
        r.limit = tables.room(64);
        return r;
    }
    tuning *t = static_cast<tuning *>(tables.take(sizeof(tuning), 64));
    uint8_t *copy = static_cast<uint8_t *>(tables.take(n, 64));
    std::memcpy(copy, blob, n);
    header h;
    tune_route r[2 + width_slots];
    mullo_table lo[2], lw[width_slots];
    mulmid_route mid[mid_slots];
    fp_route fps[fp_slots];
    unbal_table un[unbal_slots];
    blocked_costs bc;
    blocked_team_costs tc[4];
    views(copy, n, h, r, lo, lw, mid, fps, un, bc, tc);
    *t = {h.vocabulary, r[0], r[1], lo[0], lo[1], {}, {}, {}, {}, {}, {}, {}, un[0], {un[1], un[2], un[3], un[4]}, bc,
          {tc[0], tc[1], tc[2], tc[3]}};
    for (uint32_t k = 0; k < width_slots; ++k) *slot_of(*t, k) = r[2 + k], *low_of(*t, k) = lw[k];
    for (uint32_t k = 0; k < mid_slots; ++k) *mid_of(*t, k) = mid[k];
    for (uint32_t k = 0; k < fp_slots; ++k) t->fp[k] = fps[k];
    out = t;
    return ok_status();
}

status tuning_load(frame &tables, frame &scratch, const char *path, const tuning *&out) noexcept {
    const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return bad(code::io);
    struct stat st;
    if (::fstat(fd, &st) != 0 || st.st_size <= 0 || size_t(st.st_size) > max_blob) {
        ::close(fd);
        return bad(st.st_size > 0 ? code::integrity : code::io);
    }
    const size_t n = size_t(st.st_size);
    if (scratch.room(64) < n) {
        ::close(fd);
        status r = bad(code::insufficient);
        r.about = subject::memory_bytes;
        r.needed = n;
        r.limit = scratch.room(64);
        return r;
    }
    frame_scope scope(scratch);
    uint8_t *buf = static_cast<uint8_t *>(scratch.take(n, 64));
    size_t got = 0;
    while (got < n) {
        const ssize_t k = ::read(fd, buf + got, n - got);
        if (k <= 0) break;
        got += size_t(k);
    }
    ::close(fd);
    if (got != n) return bad(code::io);
    return tuning_install(tables, buf, n, out);
}

size_t tuning_serialize(const tuning &t, const char *machine, void *out, size_t cap) noexcept {
    const tune_route *rs[2] = {&t.mul, &t.sqr};
    size_t n = header_bytes;
    for (int k = 0; k < 2; ++k) n += 8 + block_bytes(rs[k]->total) + block_bytes(rs[k]->short_side);
    n += block_bytes(t.mullo) + block_bytes(t.sqrlo);
    for (uint32_t k = 0; k < width_slots; ++k) {
        const tune_route &w = *slot_of(t, k);
        n += 8 + (w.total.count ? block_bytes(w.total) + block_bytes(w.short_side) : 0);
        n += 8 + (low_of(t, k)->count ? block_bytes(*low_of(t, k)) : 0);
    }
    for (uint32_t k = 0; k < mid_slots; ++k) {
        const mulmid_route &m = *mid_of(t, k);
        n += 16 + (m.key.count ? block_bytes(m.key) + block_bytes(m.short_side) + block_bytes(m.short_window) : 0);
    }
    for (uint32_t k = 0; k < fp_slots; ++k) n += 16 + (t.fp[k].key.count ? block_bytes(t.fp[k].key) : 0);
    const unbal_table *uns[unbal_slots] = {&t.unbal, &t.unbal_w[0], &t.unbal_w[1], &t.unbal_w[2], &t.unbal_w[3]};
    for (uint32_t k = 0; k < unbal_slots; ++k) {
        const unbal_table &u = *uns[k];
        if (u.row.count) n += block_bytes(u.row) + (u.nmore ? pad8(2 * size_t(u.row.count)) + sizeof(unbal_entry) * u.nmore : 0);
        n += 16;
    }
    const blocked_costs &bc = t.bcost;
    // (a tuning without folded chunks writes none: zero fold costs and one-interval tables)
    const key_table<uint32_t, uint32_t> fold_holder = bc.fold ? bc.fold_holder : no_index;
    const key_table<uint32_t, cost_line> mullo_cost = bc.fold ? bc.mullo : no_mullo_cost;
    const key_table<uint32_t, uint32_t> ntt_row = bc.ntt ? bc.ntt_row : no_index;
    const uint32_t nntt = bc.ntt ? bc.nntt : 0;
    n += 16 + (bc.nshape ? (sizeof(blocked_shape_cost) + sizeof(blocked_fold_cost)) * size_t(bc.nshape) +
                               block_bytes(bc.frontier) + block_bytes(bc.holder) + block_bytes(bc.total) +
                               block_bytes(fold_holder) + block_bytes(mullo_cost) + 8 +
                               sizeof(blocked_ntt_row) * size_t(nntt) + block_bytes(ntt_row)
                         : 0);
    for (const blocked_team_costs &w : t.bcost_w)
        n += 16 + (w.shape && bc.nshape ? sizeof(blocked_team_cost) * size_t(bc.nshape) + block_bytes(w.round_holder) +
                                              block_bytes(w.split_holder) + block_bytes(w.total)
                                        : 0);
    if (!out || cap < n) return n;
    uint8_t *p = static_cast<uint8_t *>(out);
    std::memset(p, 0, n);
    header h = {};
    std::memcpy(h.magic, magic, 8);
    h.version = version;
    h.bytes = uint32_t(n);
    h.vocabulary = t.vocabulary;
    if (machine) std::strncpy(h.machine, machine, sizeof h.machine - 1);
    h.routes = 2 + width_slots + mid_slots + fp_slots + unbal_slots + bcost_slots;
    std::memcpy(p, &h, header_bytes);
    size_t at = header_bytes;
    for (int k = 0; k < 2; ++k) {
        const uint32_t rec[2] = {rs[k]->first_total, 0};
        std::memcpy(p + at, rec, 8);
        at = write_block(p, at + 8, rs[k]->total);
        at = write_block(p, at, rs[k]->short_side);
    }
    at = write_block(p, at, t.mullo);
    at = write_block(p, at, t.sqrlo);
    for (uint32_t k = 0; k < width_slots; ++k) {
        const tune_route &w = *slot_of(t, k);
        const uint32_t rec[2] = {w.total.count ? w.first_total : 0, w.total.count ? 1u : 0u};
        std::memcpy(p + at, rec, 8);
        at += 8;
        if (w.total.count) {
            at = write_block(p, at, w.total);
            at = write_block(p, at, w.short_side);
        }
    }
    for (uint32_t k = 0; k < width_slots; ++k) {
        const mullo_table &w = *low_of(t, k);
        const uint32_t rec[2] = {0, w.count ? 1u : 0u};
        std::memcpy(p + at, rec, 8);
        at += 8;
        if (w.count) at = write_block(p, at, w);
    }
    for (uint32_t k = 0; k < mid_slots; ++k) {
        const mulmid_route &m = *mid_of(t, k);
        const uint32_t rec[4] = {m.key.count ? m.first_key : 0, m.key.count ? 1u : 0u, m.key.count ? m.basecase_bn : 0, 0};
        std::memcpy(p + at, rec, 16);
        at += 16;
        if (m.key.count) {
            at = write_block(p, at, m.key);
            at = write_block(p, at, m.short_side);
            at = write_block(p, at, m.short_window);
        }
    }
    for (uint32_t k = 0; k < fp_slots; ++k) {
        const fp_route &f = t.fp[k];
        const uint32_t rec[4] = {f.key.count ? f.first_k : 0, f.key.count ? 1u : 0u, 0, 0};
        std::memcpy(p + at, rec, 16);
        at += 16;
        if (f.key.count) at = write_block(p, at, f.key);
    }
    for (uint32_t k = 0; k < unbal_slots; ++k) {
        const unbal_table &u = *uns[k];
        const uint32_t nmore = u.row.count ? u.nmore : 0, rec[4] = {0, u.row.count ? 1u : 0u, nmore, 0};
        std::memcpy(p + at, rec, 16);
        at += 16;
        if (!u.row.count) continue;
        at = write_block(p, at, u.row);
        if (!nmore) continue;
        std::memcpy(p + at, u.more_at, 2 * size_t(u.row.count));
        at += pad8(2 * size_t(u.row.count));
        std::memcpy(p + at, u.more, sizeof(unbal_entry) * nmore);
        at += sizeof(unbal_entry) * nmore;
    }
    {
        const uint32_t rec[4] = {bc.nshape ? 1u : 0u, bc.nshape, bc.nshape ? bc.bn_lo : 0, bc.nshape ? bc.bn_hi : 0};
        std::memcpy(p + at, rec, 16);
        at += 16;
        if (bc.nshape) {
            std::memcpy(p + at, bc.shape, sizeof(blocked_shape_cost) * size_t(bc.nshape));
            at += sizeof(blocked_shape_cost) * size_t(bc.nshape);
            at = write_block(p, at, bc.frontier);
            at = write_block(p, at, bc.holder);
            at = write_block(p, at, bc.total);
            if (bc.fold) std::memcpy(p + at, bc.fold, sizeof(blocked_fold_cost) * size_t(bc.nshape));   // (else zeros)
            at += sizeof(blocked_fold_cost) * size_t(bc.nshape);
            at = write_block(p, at, fold_holder);
            at = write_block(p, at, mullo_cost);
            const uint32_t nr[2] = {nntt, 0};
            std::memcpy(p + at, nr, 8);
            at += 8;
            if (nntt) std::memcpy(p + at, bc.ntt, sizeof(blocked_ntt_row) * size_t(nntt));
            at += sizeof(blocked_ntt_row) * size_t(nntt);
            at = write_block(p, at, ntt_row);
        }
    }
    for (unsigned k = 0; k < 4; ++k) {
        const blocked_team_costs &w = t.bcost_w[k];
        const bool present = w.shape && bc.nshape;
        const uint32_t rec[4] = {present ? 1u : 0u, present ? bc.nshape : 0, present ? w.width : 0, 0};
        std::memcpy(p + at, rec, 16);
        at += 16;
        if (!present) continue;
        std::memcpy(p + at, w.shape, sizeof(blocked_team_cost) * size_t(bc.nshape));
        at += sizeof(blocked_team_cost) * size_t(bc.nshape);
        at = write_block(p, at, w.round_holder);
        at = write_block(p, at, w.split_holder);
        at = write_block(p, at, w.total);
    }
    const uint64_t c = checksum(p, n);
    std::memcpy(p + offsetof(header, checksum), &c, 8);
    return n;
}

}  // namespace sbn4::plan
