// SPDX-License-Identifier: LGPL-3.0-or-later
#include "plan/tuning.hpp"
#include "core/u52.hpp"
#include "gen/pq16_envelope.hpp"
#include "gen/tuning_default.hpp"
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace sbn4::plan {

namespace {

// Blob layout (little-endian, version 1): a 128-byte header, one 32-byte record per route
// (mul, sqr), then per route: last[count] (u64), entry[count] (8 B), index[class_count] (u16)
// and short_max[short_count] (u32), each array padded to 8 bytes.
constexpr char magic[8] = {'S', 'B', 'N', '4', 'T', 'U', 'N', 'E'};
constexpr uint32_t version = 1;
constexpr size_t header_bytes = 128, route_bytes = 32, max_blob = size_t(1) << 20;
constexpr uint32_t max_count = 65536, max_classes = 4096, max_short = 1024, first_total_min = 256;

struct header {
    char magic[8];
    uint32_t version, bytes;
    uint64_t vocabulary, checksum;
    char machine[64];
    uint32_t routes, reserved[7];
};
static_assert(sizeof(header) == header_bytes);

struct route_record {
    uint32_t first_total, count, class_lo, class_count, short_lo, short_count, reserved[2];
};
static_assert(sizeof(route_record) == route_bytes);

constexpr size_t pad8(size_t n) { return (n + 7) & ~size_t(7); }

size_t arrays_bytes(const route_record &r) {
    return pad8(8 * size_t(r.count)) + pad8(8 * size_t(r.count)) + pad8(2 * size_t(r.class_count)) +
           pad8(4 * size_t(r.short_count));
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

bool admitted(const tune_entry &e) {
    if (e.radix != 1 && e.radix != 3 && e.radix != 5 && e.radix != 7) return false;
    if (e.recipe > 2 || (e.bits & 0x7f) < 16 || (e.bits & 0x7f) > 20 || e.nfull % e.radix) return false;
    const uint32_t branch = e.nfull / e.radix;
    return branch && !(branch & (branch - 1));
}

// One route's arrays, read from the blob (pointers into it).
struct route_view {
    route_record rec;
    const uint64_t *last;
    const tune_entry *entry;
    const uint16_t *index;
    const uint32_t *short_max;
};

bool check_route(const route_view &v, bool square) {
    const route_record &r = v.rec;
    if (r.first_total < first_total_min || r.class_lo != tune_class(r.first_total)) return false;
    if (!r.count || r.count > max_count || !r.class_count || r.class_count > max_classes || !r.short_count ||
        r.short_count > max_short || r.short_lo < tune_quarter(4))
        return false;
    if (v.last[r.count - 1] != UINT64_MAX || v.last[0] < r.first_total) return false;
    for (uint32_t i = 1; i < r.count; ++i)
        if (v.last[i] <= v.last[i - 1]) return false;
    // The classes cover every finite bound, so a lookup walks at most within one class.
    if (r.count > 1 && tune_class(v.last[r.count - 2]) >= r.class_lo + r.class_count) return false;
    for (uint32_t c = 0; c < r.class_count; ++c) {
        const uint64_t first = tune_class_first(r.class_lo + c);
        uint32_t j = 0;
        while (v.last[j] < first) ++j;
        if (v.index[c] != j) return false;
    }
    for (uint32_t i = 0; i < r.count; ++i) {
        const tune_entry &e = v.entry[i];
        const uint64_t top = v.last[i];
        switch (tune_tier(e.tier)) {
        case tune_tier::small:
            break;
        case tune_tier::u52:   // every split of every total of the interval within the u52 range
            if (top == UINT64_MAX || top > core::u52_max_limbs + 1) return false;
            break;
        case tune_tier::pq16:
            if (top == UINT64_MAX || !admitted(e)) return false;
            if (square ? !core::pq16_supported(tune_shape(e), top / 2, top / 2) : !tune_pq16_covers(tune_shape(e), top))
                return false;
            break;
        case tune_tier::ntt48:
            break;
        default:
            return false;
        }
    }
    return true;
}

// Splits a checked-size blob into its header and route views; false when the sizes disagree.
bool views(const uint8_t *p, size_t n, header &h, route_view v[2]) {
    if (n < header_bytes + 2 * route_bytes || n > max_blob) return false;
    std::memcpy(&h, p, header_bytes);
    if (std::memcmp(h.magic, magic, 8) || h.version != version || h.bytes != n || h.routes != 2) return false;
    size_t at = header_bytes + 2 * route_bytes;
    for (int k = 0; k < 2; ++k) {
        std::memcpy(&v[k].rec, p + header_bytes + k * route_bytes, route_bytes);
        const route_record &r = v[k].rec;
        if (r.count > max_count || r.class_count > max_classes || r.short_count > max_short) return false;
        if (arrays_bytes(r) > n - at) return false;
        v[k].last = reinterpret_cast<const uint64_t *>(p + at);
        at += pad8(8 * size_t(r.count));
        v[k].entry = reinterpret_cast<const tune_entry *>(p + at);
        at += pad8(8 * size_t(r.count));
        v[k].index = reinterpret_cast<const uint16_t *>(p + at);
        at += pad8(2 * size_t(r.class_count));
        v[k].short_max = reinterpret_cast<const uint32_t *>(p + at);
        at += pad8(4 * size_t(r.short_count));
    }
    return at == n;
}

size_t install_bytes(const route_view v[2]) {
    size_t n = sizeof(tuning) + 64;
    for (int k = 0; k < 2; ++k) n += arrays_bytes(v[k].rec) + 4 * 64;
    return n;
}

template <class T> const T *copy(frame &f, const T *src, size_t count) {
    T *d = static_cast<T *>(f.take(count * sizeof(T) + 1, 64));
    std::memcpy(d, src, count * sizeof(T));
    return d;
}

constexpr tune_route route_of(const uint32_t (&r)[6], const uint64_t *last, const tune_entry *entry,
                              const uint16_t *index, const uint32_t *short_max) {
    return {r[0], r[1], r[2], r[3], r[4], r[5], last, entry, index, short_max};
}

constexpr tuning default_tables = {
    gen::tuning_vocabulary,
    route_of(gen::tuning_mul_route, gen::tuning_mul_last, gen::tuning_mul_entry, gen::tuning_mul_index,
             gen::tuning_mul_short),
    route_of(gen::tuning_sqr_route, gen::tuning_sqr_last, gen::tuning_sqr_entry, gen::tuning_sqr_index,
             gen::tuning_sqr_short),
};

}  // namespace

const tuning &default_tuning() noexcept { return default_tables; }

uint64_t tuning_vocabulary() noexcept {
    uint64_t h = 0xcbf29ce484222325ull;
    auto mix = [&](uint64_t x) {
        for (int i = 0; i < 8; ++i) h = (h ^ ((x >> (8 * i)) & 0xff)) * 0x100000001b3ull;
    };
    mix(version);
    mix(core::u52_max_limbs);
    for (unsigned i = 0; i < gen::pq16_envelope_count; ++i) {
        const auto &a = gen::pq16_envelope_worst[i];
        mix(a.nfull);
        mix(uint64_t(a.radix) | uint64_t(a.recipe) << 8 | uint64_t(a.bits) << 16 | uint64_t(a.balanced) << 24);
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

status tuning_check(const void *blob, size_t n, size_t &table_bytes) noexcept {
    const uint8_t *p = static_cast<const uint8_t *>(blob);
    header h;
    route_view v[2];
    if (!p || (uintptr_t(p) & 7) || !views(p, n, h, v) || checksum(p, n) != h.checksum) return bad(code::integrity);
    if (h.vocabulary != tuning_vocabulary()) return bad(code::unsupported);
    if (!check_route(v[0], false) || !check_route(v[1], true)) return bad(code::integrity);
    table_bytes = install_bytes(v);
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
    header h;
    route_view v[2];
    views(static_cast<const uint8_t *>(blob), n, h, v);
    tuning *t = static_cast<tuning *>(tables.take(sizeof(tuning), 64));
    tune_route *rs[2] = {&t->mul, &t->sqr};
    t->vocabulary = h.vocabulary;
    for (int k = 0; k < 2; ++k) {
        const route_record &r = v[k].rec;
        *rs[k] = {r.first_total, r.count, r.class_lo, r.class_count, r.short_lo, r.short_count,
                  copy(tables, v[k].last, r.count), copy(tables, v[k].entry, r.count),
                  copy(tables, v[k].index, r.class_count), copy(tables, v[k].short_max, r.short_count)};
    }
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
    route_record rec[2] = {};
    size_t n = header_bytes + 2 * route_bytes;
    for (int k = 0; k < 2; ++k) {
        rec[k] = {rs[k]->first_total, rs[k]->count, rs[k]->class_lo, rs[k]->class_count, rs[k]->short_lo,
                  rs[k]->short_count, {0, 0}};
        n += arrays_bytes(rec[k]);
    }
    if (!out || cap < n) return n;
    uint8_t *p = static_cast<uint8_t *>(out);
    std::memset(p, 0, n);
    header h = {};
    std::memcpy(h.magic, magic, 8);
    h.version = version;
    h.bytes = uint32_t(n);
    h.vocabulary = t.vocabulary;
    if (machine) std::strncpy(h.machine, machine, sizeof h.machine - 1);
    h.routes = 2;
    std::memcpy(p, &h, header_bytes);
    size_t at = header_bytes + 2 * route_bytes;
    for (int k = 0; k < 2; ++k) {
        std::memcpy(p + header_bytes + k * route_bytes, &rec[k], route_bytes);
        std::memcpy(p + at, rs[k]->last, 8 * size_t(rec[k].count));
        at += pad8(8 * size_t(rec[k].count));
        std::memcpy(p + at, rs[k]->entry, 8 * size_t(rec[k].count));
        at += pad8(8 * size_t(rec[k].count));
        std::memcpy(p + at, rs[k]->index, 2 * size_t(rec[k].class_count));
        at += pad8(2 * size_t(rec[k].class_count));
        std::memcpy(p + at, rs[k]->short_max, 4 * size_t(rec[k].short_count));
        at += pad8(4 * size_t(rec[k].short_count));
    }
    const uint64_t c = checksum(p, n);
    std::memcpy(p + offsetof(header, checksum), &c, 8);
    return n;
}

}  // namespace sbn4::plan
