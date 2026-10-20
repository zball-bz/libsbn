// SPDX-License-Identifier: LGPL-3.0-or-later
// The measured tuning tables of the multiplication route (contract 05; owner 2026-10-20).
// Above a small-size threshold the route picks by an+bn alone: one table per operation (mul,
// sqr) of intervals of totals, each with one choice (u52, a PQ16 shape, NTT48), found by a
// two-level index (the total's size class, then one or two compares); a shorter side up to a
// per-class bound goes back to the small dispatch. The tables come from measurement on the
// machine (plan/tune.hpp), never from a fitted cost model. The library carries a default
// (src/gen/tuning_default.hpp, measured on the reference machine); a blob made by the tuner on
// another machine replaces it at run time without a rebuild (tuning_install, tuning_load). A
// blob is checked before use: it can change which correct kernel runs, never a result.
#pragma once
#include "common/frame.hpp"
#include "common/status.hpp"
#include "core/pq16.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::plan {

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

// 16 classes per octave, linear in the mantissa: 16 floor(log2 t) + the next four bits (t >= 16).
constexpr unsigned tune_class(uint64_t t) noexcept {
    const unsigned e = 63 - unsigned(__builtin_clzll(t));
    return 16 * e + unsigned((t >> (e - 4)) & 15);
}
// The smallest total of class c.
constexpr uint64_t tune_class_first(unsigned c) noexcept { return uint64_t(16 + c % 16) << (c / 16 - 4); }
// 4 classes per octave of the longer side, for the short-side bounds (a >= 4).
constexpr unsigned tune_quarter(uint64_t a) noexcept {
    const unsigned e = 63 - unsigned(__builtin_clzll(a));
    return 4 * e + unsigned((a >> (e - 2)) & 3);
}
constexpr uint64_t tune_quarter_first(unsigned q) noexcept { return uint64_t(4 + q % 4) << (q / 4 - 2); }

struct tune_route {
    uint32_t first_total;    // totals below go to the small dispatch
    uint32_t count;          // intervals; last[count - 1] == UINT64_MAX
    uint32_t class_lo, class_count;
    uint32_t short_lo, short_count;
    const uint64_t *last;    // inclusive upper total of each interval, ascending
    const tune_entry *entry;
    const uint16_t *index;   // the first interval reaching class class_lo + i
    const uint32_t *short_max;   // per quarter class of the longer side: the longest shorter
                                 // side that still goes to the small dispatch
};

struct tuning {
    uint64_t vocabulary;     // tuning_vocabulary() of the build that measured it
    tune_route mul, sqr;
};

// The entry for a total >= r.first_total: one index load, then the interval bound (a class
// holds at most a few bounds).
inline const tune_entry &tune_lookup(const tune_route &r, uint64_t total) noexcept {
    const unsigned c = tune_class(total);
    uint32_t i = c <= r.class_lo                       ? 0
                 : c - r.class_lo >= r.class_count     ? r.index[r.class_count - 1]
                                                       : r.index[c - r.class_lo];
    while (r.last[i] < total) ++i;
    return r.entry[i];
}

inline uint32_t tune_short(const tune_route &r, uint64_t longer) noexcept {
    const unsigned q = tune_quarter(longer);
    const uint32_t i = q <= r.short_lo ? 0 : q - r.short_lo >= r.short_count ? r.short_count - 1 : q - r.short_lo;
    return r.short_max[i];
}

// The library's default tables: the reference machine's measurement (src/gen/tuning_default.hpp).
const tuning &default_tuning() noexcept;

// A hash of what tables can name: the blob format, the u52 range and the admitted PQ16 shapes.
// A blob from a build with another vocabulary is refused (re-run the tuner).
uint64_t tuning_vocabulary() noexcept;

// True if the shape runs every split an + bn = total (an, bn >= 1) within its envelope; then
// it also runs every total from 256 up to this one.
bool tune_pq16_covers(core::pq16_shape s, uint64_t total) noexcept;

// Checks a tuning blob (8-byte aligned: format, checksum, vocabulary, every interval and index,
// every entry able to run its interval) and gives the bytes tuning_install takes from the tables
// frame.
// integrity: malformed or damaged; unsupported: another build's vocabulary.
status tuning_check(const void *blob, size_t n, size_t &table_bytes) noexcept;

// Checks, then copies the tables into `tables` (immutable after); out points into it.
// insufficient (memory_bytes) when `tables` has less room than tuning_check reported.
status tuning_install(frame &tables, const void *blob, size_t n, const tuning *&out) noexcept;

// Reads a blob file into `scratch` (rewound before return) and installs it into `tables`.
// io when the file cannot be read; then as tuning_install.
status tuning_load(frame &tables, frame &scratch, const char *path, const tuning *&out) noexcept;

// The blob of t (machine: a free-form label, at most 63 bytes kept). Returns the blob's size and
// writes it only when it fits in cap.
size_t tuning_serialize(const tuning &t, const char *machine, void *out, size_t cap) noexcept;

}  // namespace sbn4::plan
