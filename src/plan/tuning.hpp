// SPDX-License-Identifier: LGPL-3.0-or-later
// The measured tuning tables of the multiplication route (contract 05; owner 2026-10-20).
// Above a small-size threshold the route picks by an+bn alone: one table per operation (mul,
// sqr) of intervals of totals, each with one choice (u52, a PQ16 shape, NTT48); a shorter side
// up to a bound, itself a table over the longer side, goes back to the small dispatch. The
// tables come from measurement on the machine (plan/tune.hpp), never from a fitted cost model.
// The library carries a default (src/gen/tuning_default.hpp, measured on the reference
// machine); a blob made by the tuner on another machine replaces it at run time without a
// rebuild (tuning_install, tuning_load). A blob is checked before use: it can change which
// correct kernel runs, never a result.
#pragma once
#include "common/frame.hpp"
#include "common/status.hpp"
#include "core/pq16.hpp"
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

namespace sbn4::plan {

// key_table<T>: intervals of 64-bit keys (owner's design, 2026-10-20). Interval i ends at key[i]
// (inclusive; ascending; the last key is UINT64_MAX) and carries data[i]. The index has 8
// classes per octave, linear in the mantissa (key_class); prefix[c] is the number of keys below
// class offset + c, and no class holds more than 8 keys, so the 8 keys from prefix[c] hold every
// bound a query in that class can pass: one vector compare counts them, then one data load.
// 7 padding keys (UINT64_MAX) follow the last, so the 8-key load never leaves the array.
// In a blob and in memory the table is one block: an 8-byte header, prefix[len] (padded to 8
// bytes), key[count + 7], data[count] (padded to 8 bytes).
constexpr unsigned key_class(uint64_t k) noexcept {   // k >= 8
    const unsigned e = 63 - unsigned(__builtin_clzll(k));
    return 8 * e + unsigned((k >> (e - 3)) & 7);
}
constexpr uint64_t key_class_first(unsigned c) noexcept { return uint64_t(8 + c % 8) << (c / 8 - 3); }
inline constexpr unsigned key_window = 8;

template <class T> struct key_table {
    uint16_t offset;   // the class of prefix[0]; keys below its first value are not allowed
    uint16_t len;      // classes in the index
    uint16_t count;    // keys = data entries
    uint16_t size;     // sizeof(T), checked on load
    const uint16_t *prefix;
    const uint64_t *key;
    const T *data;
};

template <class T> inline const T &query(const key_table<T> &t, uint64_t k) noexcept {
    unsigned c = k < 8 ? 0 : key_class(k);
    c = c < t.offset ? 0 : c - t.offset >= t.len ? t.len - 1u : c - t.offset;
    const unsigned p = t.prefix[c];
    const __m512i keys = _mm512_loadu_si512(t.key + p);
    const unsigned n = unsigned(__builtin_popcount(_mm512_cmplt_epu64_mask(keys, _mm512_set1_epi64(int64_t(k)))));
    return t.data[p + n];
}

// The reference: the first interval whose bound reaches k (gates).
template <class T> inline const T &query_scalar(const key_table<T> &t, uint64_t k) noexcept {
    uint32_t i = 0;
    while (t.key[i] < k) ++i;
    return t.data[i];
}

enum class tune_tier : uint8_t { small = 0, u52 = 1, pq16 = 2, ntt48 = 3 };

// One interval's choice: the tier and, for PQ16, the shape (branch = nfull / radix).
struct tune_entry {
    uint32_t nfull;
    uint8_t tier, radix, recipe, bits;   // bits | 0x80 when the digits are balanced
};
static_assert(sizeof(tune_entry) == 8);

constexpr core::pq16_shape tune_shape(const tune_entry &e) noexcept {
    return {e.nfull, e.radix ? e.nfull / e.radix : 0, e.radix, false, core::pq16::Recipe(e.recipe),
            unsigned(e.bits & 0x7f), (e.bits & 0x80) != 0};
}

struct tune_route {
    uint32_t first_total;                // totals below go to the small dispatch
    key_table<tune_entry> total;         // by an+bn
    key_table<uint32_t> short_side;      // by the longer side: the longest shorter side that
                                         // still goes to the small dispatch
};

struct tuning {
    uint64_t vocabulary;   // tuning_vocabulary() of the build that measured it
    tune_route mul, sqr;
};

inline const tune_entry &tune_lookup(const tune_route &r, uint64_t total) noexcept { return query(r.total, total); }
inline uint32_t tune_short(const tune_route &r, uint64_t longer) noexcept { return query(r.short_side, longer); }

// The library's default tables: the reference machine's measurement (src/gen/tuning_default.hpp).
const tuning &default_tuning() noexcept;

// A hash of what tables can name: the u52 range and the admitted PQ16 shapes. A blob from a build
// with another vocabulary is refused (re-run the tuner).
uint64_t tuning_vocabulary() noexcept;

// True if the shape runs every split an + bn = total (an, bn >= 1) within its envelope; then
// it also runs every total from 256 up to this one.
bool tune_pq16_covers(core::pq16_shape s, uint64_t total) noexcept;

// Checks a tuning blob (8-byte aligned: format, checksum, vocabulary, every table's keys, index
// and window bound, every entry able to run its interval) and gives the bytes tuning_install
// takes from the tables frame. integrity: malformed or damaged; unsupported: another build's
// vocabulary.
status tuning_check(const void *blob, size_t n, size_t &table_bytes) noexcept;

// Checks, then copies the blob into `tables` (immutable after; the tables point into the copy).
// insufficient (memory_bytes) when `tables` has less room than tuning_check reported.
status tuning_install(frame &tables, const void *blob, size_t n, const tuning *&out) noexcept;

// Reads a blob file into `scratch` (rewound before return) and installs it into `tables`.
// io when the file cannot be read; then as tuning_install.
status tuning_load(frame &tables, frame &scratch, const char *path, const tuning *&out) noexcept;

// The blob of t (machine: a free-form label, at most 63 bytes kept). Returns the blob's size and
// writes it only when it fits in cap.
size_t tuning_serialize(const tuning &t, const char *machine, void *out, size_t cap) noexcept;

}  // namespace sbn4::plan
