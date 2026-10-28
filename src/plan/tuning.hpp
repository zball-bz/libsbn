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

// key_table<K, T>: intervals of keys (owner's design, 2026-10-20). Interval i ends at key[i]
// (inclusive; ascending; the last key is the key type's maximum, the open end) and carries
// data[i]. The index has 8 classes per octave, linear in the mantissa (key_class); prefix[c] is
// the number of keys below class offset + c, so a query starts at the first key of its class.
// In a blob and in memory the table is one block: an 8-byte header, prefix[len] (padded to 8
// bytes), key[count + pad] (padded), data[count] (padded); the pad keys repeat the maximum.
//   K = uint32_t (the route): scalar groups of three compares, looping while a whole group is
//     below the key (the dense index makes one group the rule; no limit per class needed);
//     keys above 2^32 - 1 clamp to it, the open end. 2 pad keys.
//   K = uint64_t (kept for larger paths): one AVX-512 compare of the 8 keys at the prefix; needs
//     at most 8 keys in a class. 7 pad keys.
constexpr unsigned key_class(uint64_t k) noexcept {   // k >= 8
    const unsigned e = 63 - unsigned(__builtin_clzll(k));
    return 8 * e + unsigned((k >> (e - 3)) & 7);
}
constexpr uint64_t key_class_first(unsigned c) noexcept { return uint64_t(8 + c % 8) << (c / 8 - 3); }

template <class K> inline constexpr unsigned key_pad = sizeof(K) == 4 ? 2 : 7;
template <class K> inline constexpr unsigned key_window = sizeof(K) == 4 ? 0 : 8;   // 0: no limit

template <class K, class T> struct key_table {
    uint16_t offset;   // the class of prefix[0]; keys below its first value are not allowed
    uint16_t len;      // classes in the index
    uint16_t count;    // keys = data entries
    uint8_t key_bytes, data_bytes;   // sizeof(K), sizeof(T), checked on load
    const uint16_t *prefix;
    const K *key;
    const T *data;
};

inline unsigned key_index(unsigned offset, unsigned len, uint64_t k) noexcept {
    const unsigned c = k < 8 ? 0 : key_class(k);
    return c < offset ? 0 : c - offset >= len ? len - 1u : c - offset;
}

template <class T> inline const T &query(const key_table<uint32_t, T> &t, uint64_t k64) noexcept {
    const uint32_t k = k64 > UINT32_MAX ? UINT32_MAX : uint32_t(k64);
    const uint32_t *q = t.key;
    uint32_t i = t.prefix[key_index(t.offset, t.len, k64)];
    for (;;) {
        const uint32_t n = uint32_t(q[i] < k) + uint32_t(q[i + 1] < k) + uint32_t(q[i + 2] < k);
        i += n;
        if (n < 3) return t.data[i];
    }
}

template <class T> inline const T &query(const key_table<uint64_t, T> &t, uint64_t k) noexcept {
    const unsigned p = t.prefix[key_index(t.offset, t.len, k)];
    const __m512i keys = _mm512_loadu_si512(t.key + p);
    const unsigned n = unsigned(__builtin_popcount(_mm512_cmplt_epu64_mask(keys, _mm512_set1_epi64(int64_t(k)))));
    return t.data[p + n];
}

// The reference: the first interval whose bound reaches k (gates).
template <class K, class T> inline const T &query_scalar(const key_table<K, T> &t, uint64_t k64) noexcept {
    const K k = k64 > K(~K(0)) ? K(~K(0)) : K(k64);
    uint32_t i = 0;
    while (t.key[i] < k) ++i;
    return t.data[i];
}

// pq16_fold: the shape's minus ring plus mullo, folded (plan/fold.hpp), for totals in the shape's
// measured fold range (core::pq16_fold_range), past its linear capacity.
enum class tune_tier : uint8_t { small = 0, u52 = 1, pq16 = 2, ntt48 = 3, pq16_fold = 4 };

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
    key_table<uint32_t, tune_entry> total;      // by an+bn
    key_table<uint32_t, uint32_t> short_side;   // by the longer side: the longest shorter side
                                                // that still goes to the small dispatch
};

// The short-product route (plan/fold.hpp mullo; owner 2026-10-20: optimized like the product):
// by k, the method of a k x k low product. full: the routed product, its low half kept; u52: the
// u52 low-half kernel (core::mullo_u52, k <= u52_max_limbs); mulders: a full p x p product, p =
// ceil(beta k / 100), plus the cross terms of k - p limbs by this same table (one, twice, for a
// square); rows (a team width's table only, k <= mullo_rows_max): the row blocks on the team
// (plan/fold.hpp mullo_rows).
enum class mullo_method : uint8_t { full = 0, u52 = 1, mulders = 2, rows = 3 };
inline constexpr size_t mullo_rows_max = 1024;   // the row blocks' u52 products on the workers' stacks
struct mullo_entry {
    uint8_t method, beta, reserved[2];   // beta: percent, 50..95 (Mulders only)
};
static_assert(sizeof(mullo_entry) == 4);
using mullo_table = key_table<uint32_t, mullo_entry>;

// The middle product's route (docs/design/mulmid.md, 2026-10-25): by k = an + 1 = len + bn (the transform a ring
// product needs), measured on the Newton shapes (2n - 1) x n; each interval one choice: small (the S tier, plan/mulmid.cpp:
// u52 or the basecase), a PQ16 shape's minus ring (for totals an + bn up to hi; above it the full product), the NTT48
// Flat ring of np primes, or the full product. A short bn up to a bound over len, or a narrow window len up to a bound
// over bn, goes to the S tier (two bounds since 2026-10-26: one for both kept the short bn's, which loses first, and
// sent fp sqrt's 77-limb windows over 512 limbs to a PQ16 ring 1.4x slower than u52).
enum class mulmid_tune_tier : uint8_t { small = 0, pq16_ring = 1, ntt48_ring = 2, full = 3, ntt48_middle = 4,
                                        ntt48_middle_bailey = 5, pq16_fold = 6 };
struct mulmid_entry {
    uint32_t nfull;
    uint8_t tier, radix, recipe, bits;   // bits | 0x80 when the digits are balanced
    uint32_t hi;                         // pq16_ring: the longest total the ring runs (within its fold range);
                                         // pq16_fold: the largest key its fold runs (the Newton shapes)
    uint16_t np;                         // the NTT48 tiers: primes
    uint16_t width;                      // the NTT48 tiers in a width class: the team width they run on when narrower
                                         // (0: the class's own; 2026-10-25: 16 ranks span both CCDs, and a Flat
                                         // recipe of whole primes per rank leaves 6-12 of them idle)
};
static_assert(sizeof(mulmid_entry) == 16);
// Every middle-product route's S tier reaches this key (tuning_check; without a table, route_rule's own bound): the
// inline S tier of sbn4::mulmid needs no table below it.
inline constexpr uint32_t mulmid_first_key_min = 256;
struct mulmid_route {
    uint32_t first_key;                         // keys below go to the S tier
    uint32_t basecase_bn;                       // the S tier: the basecase band up to this bn, u52 above where it runs
    key_table<uint32_t, mulmid_entry> key;      // by an + 1 (key.count 0: no table, the full product)
    key_table<uint32_t, uint32_t> short_side;     // bn <= len, by len: the longest bn for the S tier
    key_table<uint32_t, uint32_t> short_window;   // len < bn, by bn: the longest window for the S tier
};
constexpr core::pq16_shape mulmid_shape(const mulmid_entry &e) noexcept {
    return {e.nfull, e.radix ? e.nfull / e.radix : 0, e.radix, false, core::pq16::Recipe(e.recipe),
            unsigned(e.bits & 0x7f), (e.bits & 0x80) != 0};
}

// The fp operations above the inline S range (plan/fp.hpp, docs/design/fp-large.md; owner 2026-10-26: "use the
// benchmark-based dispatcher for >200 limbs whenever possible (just like integral case)"): one route per operation, by
// k (the result's limbs), each interval one method of that operation (plan/fp.hpp fp_method; the S kernel only where
// it runs, k <= 512). The routes are serial: below 512 limbs no product uses a team, above it only the integer layer's
// own routes see the width.
enum class fp_route_op : uint8_t { mul = 0, sqr = 1, inv = 2, rsqrt = 3, div = 4, sqrt = 5 };
inline constexpr unsigned fp_route_count = 6;
struct fp_entry {
    uint8_t method;     // plan/fp.hpp fp_method
    uint8_t param[3];   // the method's parameters (the products: 0)
};
static_assert(sizeof(fp_entry) == 4);
inline constexpr uint32_t fp_first_k_min = 201;   // k <= 200: the S kernels, inline (api/fp.hpp)
struct fp_route {
    uint32_t first_k;                     // keys below take the S kernel (>= fp_first_k_min)
    key_table<uint32_t, fp_entry> key;    // by k (key.count 0: none, the operation's own rule)
};
// True if the entry's method runs every k up to `last` for this operation (plan/fp.cpp; tuning_check).
bool fp_entry_runs(fp_route_op, const fp_entry &, uint32_t last) noexcept;

// The unbalanced products' route (docs/design/unbalanced.md): by bn, the shorter side, the ratio an / bn from which a
// product an x bn (an >= 2 bn, not a square) runs in chunks of a, each times b, and the chunks' kernel and length;
// below it the route by the total. rows: the basecase rows over the whole of a (no chunks); u52: chunks of at most
// u52_max_limbs; pq16: b's PQ16 spectrum stored once, each chunk one linear application on the shape the route takes
// at the chunk's total; ntt48 (m >= 2): b's spectrum stored on a linear Flat plan of the chunk's length, the L tier's
// prime count. A row may hold further ratio bands (version 13, owner 2026-10-27: the chunks' m and the threshold by
// ratio band): each from its own ratio to the next band's, with its own kernel and m, or none (the route by the
// total) between blocked bands.
enum class unbal_kernel : uint8_t { none = 0, rows = 1, u52 = 2, pq16 = 3, ntt48 = 4 };
struct unbal_entry {
    uint32_t ratio16;   // in chunks when 16 an >= ratio16 bn (owner 2026-10-26: a fixed-point ratio); UINT32_MAX: never
    uint8_t kernel;     // unbal_kernel
    uint8_t m;          // the chunks: at most m bn limbs each (u52: also at most u52_max_limbs)
    uint8_t team;       // on a team (unbal_w): unbal_team (whole chunks per rank, or each chunk's product on the team)
    uint8_t more;       // a row's first band: the row's further bands (unbal_table::more); a further band: 0
};
enum class unbal_team : uint8_t { chunks = 0, product = 1 };
static_assert(sizeof(unbal_entry) == 8);
struct unbal_table {
    key_table<uint32_t, unbal_entry> row;   // by bn: each row's first band (row.count 0: none, every product by its total)
    const uint16_t *more_at = nullptr;      // by row (row.data's index): its first further band in `more`
    const unbal_entry *more = nullptr;      // the further bands, each row's ascending in ratio16
    uint32_t nmore = 0;
};
// The band of a product an x bn (an >= 2 bn) on the table: the last band of bn's row whose ratio16 16 an reaches;
// nullptr below the row's first band and in a band of the route by the total.
inline const unbal_entry *unbal_band(const unbal_table &t, uint64_t an, uint64_t bn) noexcept {
    const unbal_entry &e = query(t.row, bn);
    const unsigned __int128 a16 = (unsigned __int128)an * 16;
    if (a16 < (unsigned __int128)e.ratio16 * bn) return nullptr;
    const unbal_entry *u = &e;
    if (e.more)
        for (const unbal_entry *x = t.more + t.more_at[&e - t.row.data], *end = x + e.more;
             x < end && a16 >= (unsigned __int128)x->ratio16 * bn; ++x)
            u = x;
    return unbal_kernel(u->kernel) == unbal_kernel::none ? nullptr : u;
}

// The cost-planned blocked PQ16 products (version 14; owner 2026-10-27: the chunks' transform from measured costs, the
// hull tangent and the wedge, docs/design/unbalanced.md §14): per admitted shape (gen::pq16_envelope_worst order) the
// measured cost of one chunk's application A and of b's spectrum F (the tables and the forward), in the blocked loop;
// by bn the frontier: per band of capacity (below 2 bn, 2-4, 4-8, 8 bn and more) the shape of the least cost per limb
// A / capacity, best first (the first: the tangent to the lower hull of (ring, A)); by a chunk's total the cheapest shape holding it at every split; and the serial route by
// the total's cost by total (a line per interval). A serial unbalanced product with bn in [bn_lo, bn_hi] runs the
// cheapest of these chunks against the route by the total (plan/mul.cpp blocked_plan); other shapes by tuning::unbal.
struct blocked_shape_cost {
    uint32_t apply_ns, forward_ns;   // 0 0: not measured (never planned)
};
static_assert(sizeof(blocked_shape_cost) == 8);
inline constexpr unsigned blocked_frontier_width = 4;
struct blocked_frontier {
    uint8_t shape[blocked_frontier_width];   // envelope indices, best first; 0xff: none
    uint32_t ratio16;   // below 16 an < ratio16 bn the route by the total, unpriced: two 1/16-octave steps below the
                        // least ratio at which the planner chose chunks at the interval's ends (tune_costs)
};
static_assert(sizeof(blocked_frontier) == 8);
struct cost_line {
    float base, per_limb;   // ns at total T: base + per_limb T
};
static_assert(sizeof(cost_line) == 8);
// A shape's folded chunks (version 15): a chunk's total t in (ring + 1, fold_hi] runs on the ring with its low k = t - ring
// limbs by the short product (plan/spectrum.hpp's linear fold); one costs base_ns + the k x k short product's (k <= bn).
struct blocked_fold_cost {
    uint32_t base_ns;   // 0: never folded
    uint32_t ring;      // the ring's limbs
    uint32_t fold_hi;   // the longest total: min(the shape's fold range, ring + ring / fold_deficit_div)
    uint32_t reserved;  // 0
};
static_assert(sizeof(blocked_fold_cost) == 16);
// NTT48 chunks (version 16): per row of short sides (the row's reference bn, the 1/2-octave grid), the blocked NTT48
// loop's cost at chunks of c = 2^(j/2) bn: per chunk limb (apply) and per limb of the chunk's total (forward: b's
// spectrum, the tables, the planning); 0: not measured (a chunk the tuner's buffers did not hold).
inline constexpr unsigned blocked_ntt_ratios = 13;   // c / bn = 1 .. 64
struct blocked_ntt_row {
    float apply[blocked_ntt_ratios], forward[blocked_ntt_ratios];
    uint32_t ratio16;    // below 16 an < ratio16 bn the route by the total, unpriced (as blocked_frontier's)
    uint32_t bn;         // the short side measured (the row's first; the planner interpolates to the next row's)
};
static_assert(sizeof(blocked_ntt_row) == 112);
struct blocked_costs {
    const blocked_shape_cost *shape = nullptr;   // nshape entries (nshape 0: no cost planner)
    uint32_t nshape = 0;
    uint32_t bn_lo = 0, bn_hi = 0;               // the short sides it plans
    key_table<uint32_t, blocked_frontier> frontier = {};   // by bn
    key_table<uint32_t, uint32_t> holder = {};             // by a chunk's total c + bn: an envelope index
    key_table<uint32_t, cost_line> total = {};             // by an + bn
    const blocked_fold_cost *fold = nullptr;               // nshape entries; null: no folded chunks (version 14)
    key_table<uint32_t, uint32_t> fold_holder = {};        // by a chunk's total: the cheapest folded shape (0xffffffff none)
    key_table<uint32_t, cost_line> mullo = {};             // by k: the k x k short product's cost
    const blocked_ntt_row *ntt = nullptr;                  // nntt rows; null: no NTT48 chunks (versions 14, 15)
    uint32_t nntt = 0;
    key_table<uint32_t, uint32_t> ntt_row = {};            // by bn: a row index (0xffffffff: none)
};
// The cost planner on a team (version 17; owner 2026-10-28): per width class (unbal_width_index) and admitted PQ16 shape,
// the blocked loop on that many ranks with whole chunks per rank (a round: one chunk on every rank at once, measured at
// one and two rounds; rest: the tables, b's spectrum, the tops' sums) and with each chunk's product on the team where
// the shape splits there (at 2 and 6 chunks); by a chunk's total the cheapest shape holding it for each; the route by
// the total at that width by total. A team product with bn in the serial planner's [bn_lo, bn_hi] runs the cheapest
// of these against it (plan/mul.cpp blocked_team_plan); NTT48 and u52 chunks on a team by tuning::unbal_w.
struct blocked_team_cost {
    uint32_t round_ns, round_rest_ns;   // whole chunks per rank (0 0: not measured)
    uint32_t split_ns, split_rest_ns;   // each chunk's product on the team (0 0: not measured, or the shape not split)
};
static_assert(sizeof(blocked_team_cost) == 16);
struct blocked_team_costs {
    const blocked_team_cost *shape = nullptr;          // blocked_costs::nshape entries (null: none at this width)
    uint32_t width = 0;                                 // the ranks it was measured on
    key_table<uint32_t, uint32_t> round_holder = {};    // by a chunk's total: an envelope index (0xffffffff none)
    key_table<uint32_t, uint32_t> split_holder = {};    // likewise for each chunk's product on the team
    key_table<uint32_t, cost_line> total = {};          // by an + bn, the route by the total at this width
};

// The team widths with routes of their own (owner 2026-10-22: the multithreaded curve as smooth as the serial one):
// products on 2, 4 or 8 ranks choose among the shapes measured at that width (split where the shape splits, else
// serial), the folds whose ring splits, u52 and NTT48, as the serial route does among its own.
inline constexpr unsigned tune_widths[3] = {2, 4, 8};
constexpr int tune_width_index(unsigned w) noexcept { return w == 2 ? 0 : w == 4 ? 1 : w == 8 ? 2 : -1; }
struct tuning {
    uint64_t vocabulary;   // tuning_vocabulary() of the build that measured it
    tune_route mul, sqr;
    mullo_table mullo, sqrlo;   // keys from 8 (k below 8 takes the first interval)
    // By team width (tune_widths): the routes of products on that many ranks, from their own first total; totals
    // below it take mul / sqr. total.count 0: none (a blob tuned without a team): mul / sqr serve every width.
    tune_route mul_w[3], sqr_w[3];
    // By team width: the short products of a call whose team has that width (count 0: none; mullo / sqrlo serve).
    mullo_table mullo_w[3], sqrlo_w[3];
    // The middle product's routes, serial and by team width (mulmid_widths; key.count 0: none; a width without one
    // takes the serial route, a blob without any the full product above the S tier).
    mulmid_route mulmid, mulmid_w[4];
    // The fp operations' routes (fp_route_op order; key.count 0: none, the operation's rule in plan/fp.cpp).
    fp_route fp[fp_route_count];
    // The unbalanced products' route (row.count 0: none, every product by its total), serial and by team width
    // (unbal_width_index: 2, 4, 8, and 16 for a call of more than 8 threads; row.count 0: the serial one): on a team whole
    // chunks go to ranks, so a width blocks only with enough chunks (docs/design/unbalanced.md §13 steps 3, 5).
    unbal_table unbal, unbal_w[4];
    blocked_costs bcost = {};   // serial
    blocked_team_costs bcost_w[4] = {};   // by unbal_width_index (version 17; shape null: the width's unbal_w table)
};
// The middle product's team widths: the product's and 16 (its NTT48 rings and full product on 16 ranks, as the L tier's
// own width classes; its PQ16 rings on 8 of them).
inline constexpr unsigned mulmid_widths[4] = {2, 4, 8, 16};
constexpr int mulmid_width_index(unsigned w) noexcept { return w == 2 ? 0 : w == 4 ? 1 : w == 8 ? 2 : w == 16 ? 3 : -1; }
// The middle product's route on `width` ranks for key k (nullptr: the blob has none).
inline const mulmid_route *mulmid_route_for(const tuning &t, unsigned width, uint64_t k) noexcept {
    const int i = mulmid_width_index(width);
    if (i >= 0 && t.mulmid_w[i].key.count && k >= t.mulmid_w[i].first_key) return &t.mulmid_w[i];
    return t.mulmid.key.count ? &t.mulmid : nullptr;
}
// The route of a product of `total` limbs on `width` ranks.
inline const tune_route &tune_route_for(const tuning &t, bool square, unsigned width, uint64_t total) noexcept {
    const int i = tune_width_index(width);
    if (i >= 0) {
        const tune_route &r = square ? t.sqr_w[i] : t.mul_w[i];
        if (r.total.count && total >= r.first_total) return r;
    }
    return square ? t.sqr : t.mul;
}

inline const tune_entry &tune_lookup(const tune_route &r, uint64_t total) noexcept { return query(r.total, total); }
inline const mullo_entry &tune_mullo(const tuning &t, bool square, uint64_t k) noexcept {
    return query(square ? t.sqrlo : t.mullo, k);
}
// The short-product table of a call on a team of `width` ranks (1: serial): its own when the blob has one.
inline const mullo_table &tune_mullo_table(const tuning &t, bool square, unsigned width) noexcept {
    const int i = tune_width_index(width);
    if (i >= 0) {
        const mullo_table &w = square ? t.sqrlo_w[i] : t.mullo_w[i];
        if (w.count) return w;
    }
    return square ? t.sqrlo : t.mullo;
}
inline uint32_t tune_short(const tune_route &r, uint64_t longer) noexcept { return query(r.short_side, longer); }
// The unbalanced routes' width classes: the products' (tune_widths) and 16, the class of a call of more than 8 threads
// (whose whole products the L tier runs on up to all of them; the blocked tier then on up to 16 ranks).
constexpr int unbal_width_index(unsigned w) noexcept { return w > 8 ? 3 : tune_width_index(w); }
// The unbalanced route of a product on `width` ranks: its own when the tuning has one.
inline const unbal_table &tune_unbal_table(const tuning &t, unsigned width) noexcept {
    const int i = unbal_width_index(width);
    return i >= 0 && t.unbal_w[i].row.count ? t.unbal_w[i] : t.unbal;
}

// The library's default tables: the reference machine's measurement (src/gen/tuning_default.hpp). Inline: sbn4::mul
// takes it as a default argument, and a call per product cost the 1-8 limb products a few per cent.
namespace detail {
extern const tuning default_tables;
}
inline const tuning &default_tuning() noexcept { return detail::default_tables; }

// A hash of what tables can name: the u52 range and the admitted PQ16 shapes. A blob from a build
// with another vocabulary is refused (re-run the tuner).
uint64_t tuning_vocabulary() noexcept;

// True if the shape runs every split an + bn = total (an, bn >= 1) within its envelope; then
// it also runs every total from 256 up to this one.
bool tune_pq16_covers(core::pq16_shape s, uint64_t total) noexcept;

// The middle product's use of a shape's minus ring (plan/mulmid.cpp): true when every total from 256 to the end of its
// fold range runs on it (the linear envelope below the range), with that end in hi.
bool tune_mulmid_ring(core::pq16_shape s, uint64_t &hi) noexcept;

// Checks a tuning blob (8-byte aligned: format, checksum, vocabulary, every table's keys and
// index, every entry able to run its interval, the u52 low kernel only within its range) and gives the bytes tuning_install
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
