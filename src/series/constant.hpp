// SPDX-License-Identifier: LGPL-3.0-or-later
// The constants (docs/design/bsplit.md 3.7, step 4): each a few series of the catalog (series/catalog.hpp), a
// combination of their sums S_i and a terminal, written once here as data; a caller asks for a constant and an error
// bound, or for decimal digits. Terminals:
//   ratio:      value = sum_i c_i S_i / divisor + offset                         (e, log 2, zeta(3), Catalan, Machin)
//   root_ratio: value = C sqrt(R) / S_0 = C R rsqrt(R) D / N  for S_0 = N / D   (Chudnovsky's pi: C 426880, R 10005)
// Each series to the bits its share of the error needs (series/plan.hpp), then the fp operations of the terminal (v4's
// fp layer: the division, rsqrt and products at their measured routes) with the rest of the bound shared between
// them: |z - value| < 2^leps (fp/kernel.hpp's contract). Decimal digits: the value's enclosure on a binary grid
// formatted ENCLOSED (plan/radix.hpp): only digits every value in it shares are returned (the guard separation).
#pragma once
#include "common/plan_shape.hpp"
#include "core/fp/kernel.hpp"
#include "plan/fp.hpp"
#include "plan/radix.hpp"
#include "series/harmonic.hpp"
#include "series/plan.hpp"

namespace sbn4::series {

enum class constant_id : uint8_t {
    pi = 0,            // Chudnovsky
    e = 1,             // sum 1 / k!
    log2 = 2,          // Zuniga (2024-ii)
    zeta3 = 3,         // Zuniga (2023-vi)
    catalan = 4,       // Pilehrood (short)
    pi_machin = 5,     // 16 acot(5) - 4 acot(239): an independent pi (the gates' check)
    log2_machin = 6,   // 18 acoth(26) - 2 acoth(4801) + 8 acoth(8749): an independent log 2
    zeta3_az = 7,      // Amdeberhan and Zeilberger: an independent zeta(3)
    gamma = 8,         // Euler-Mascheroni: Brent-McMillan with the refinement (docs/design/gamma.md)
};
inline constexpr unsigned constant_count = 9;
// table: the catalog's table (series/gen/constant_tables.hpp; bsplit.md 9.3), no series
enum class terminal : uint8_t { ratio = 0, root_ratio = 1, gamma = 2, table = 3 };
// (16: log(n)'s Machin-type formulas, series/logn.hpp, take a basis of four and one series per large prime)
inline constexpr unsigned constant_max_components = 16;

// Limit ids reported with subject::size_limit (spec/entries.json "limits"); the series' own (series/facts.hpp), log n's
// (series/logn.hpp), the harmonic sums' (series/harmonic.hpp) and the products' (101) pass through.
enum : uint32_t {
    constant_limit_id = 306,          // an id outside the catalog
    constant_limit_precision = 307,   // leps outside [-2^40, 0] (gamma: [-2^40, -64])
    constant_limit_formula = 308,     // 1..16 components, a divisor in [1, 2^63); gamma's components within 16
    constant_limit_magnitude = 309,   // a component's |sum| at or above 2^(2^40)
};
static_assert(constant_limit_id == spec::limit_constant_id.id && constant_limit_precision == spec::limit_constant_precision.id &&
              constant_limit_formula == spec::limit_constant_formula.id &&
              constant_limit_magnitude == spec::limit_constant_magnitude.id && constant_count == spec::limit_constant_id.bound);

struct constant_formula {
    terminal kind;
    unsigned n;                                // components
    series_term term[constant_max_components];
    int64_t coeff[constant_max_components];    // ratio: c_i
    uint64_t divisor;                          // ratio: >= 1, below 2^63
    int64_t offset;                            // ratio: an integer added after the division
    uint64_t scale, root;                      // root_ratio: C, R
    double log2_value;                         // log2 |value| rounded up (the result's top limb)
};
const char *constant_name(constant_id) noexcept;
constant_formula constant_of(constant_id) noexcept;

struct constant_plan {
    constant_id id;                            // the catalog's (a formula's own: constant_id::pi, unused)
    terminal kind;
    uint16_t reserved0;
    unsigned n;
    int64_t leps;                              // |z - value| < 2^leps
    int64_t limbs;                             // z's room (limbs)
    int64_t coeff[constant_max_components];
    uint64_t divisor;
    int64_t offset;
    uint64_t scale, root;
    f64 log2_value;
    int64_t op_leps[4];                        // ratio: the divisions'; root_ratio: rsqrt, division, product
    int64_t room[4];                           // the terminal's buffers (limbs)
    uint64_t frame_bytes;                      // value-stack bytes execution takes at most
    uint64_t worker_stack_bytes;
    uint32_t threads, reserved1;
    // gamma = A / B - C / B^2 - ln n (gamma.md 1, 6, 8): Brent-McMillan's n = c 2^bm_m (c odd), A and B (harmonic),
    // comp[0] C's sum (4n C), comp[1 .. n) ln n's (series/logn.hpp: sum c_i S_i / divisor); room[0] / room[1] the
    // terminal's limbs (A / B's path, C's), room[2] its last sums', room[3] ln n's
    uint64_t bm_n;
    uint32_t bm_m;
    int32_t rel_c;                             // C's path: relative bits
    // The parts a kind reads, last: comp[0 .. n) (n = 0 for a table), h for gamma; the rest unspecified (a query
    // clears the fields above and each part it plans, not the 62 KB: bsplit.md 9.3, a table read's)
    series_plan comp[constant_max_components];
    harmonic_plan h;
};
SBN4_JOB_PLAN_SHAPE(constant_plan, 62632);   // a job plan (contract 05, 07)

// The query (contracts 02, 05): pure, no allocation. leps in [-2^40, 0]. ok; insufficient (subject::memory_bytes,
// needed = the quote) when limits.memory_bytes is below it; unsupported with a limit id: the ones above, or its
// series', log n's, the harmonic sums' or a product's past the L tier (101).
status constant_query(constant_id, int64_t leps, const series_limits &, const series_switches &,
                      constant_plan &) noexcept;
// The same for a formula of the caller's (log(n), series/logn.hpp): at most constant_max_components series; ratio
// terminals only (root_ratio is pi's)
status constant_query(const constant_formula &, int64_t leps, const series_limits &, const series_switches &,
                      constant_plan &) noexcept;
// z (room plan.limbs) = the constant within 2^plan.leps; e.stack plan.frame_bytes (rewound), e.team plan.threads
// ranks (none for 1). Never fails.
fp::fxr constant_execute(const constant_plan &, const exec &e, fp::limb *z) noexcept;

// Decimal digits: the constant's integer part and `digits` fraction digits, each proven (the fp value within 2^-(digits
// log2 10 + 66) bits enclosed on a binary grid, formatted ENCLOSED).
struct digits_plan {
    uint64_t digits;
    plan::format_layout layout;                // the output's (format_layout_of)
    uint64_t frame_bytes;
    // a table's value is known to its query: the cut its enclosure takes (fmt_cut) and the format plan of that shape,
    // which the run uses instead of querying again (fmt_on; a series' cut is its run's)
    uint32_t fmt_on, reserved;
    int64_t fmt_cut;
    plan::format_plan fmt;
    constant_plan value;
};
SBN4_JOB_PLAN_SHAPE(digits_plan, 63160);   // a job plan (contract 05, 07)
status constant_digits_query(constant_id, uint64_t digits, const series_limits &, const series_switches &,
                             digits_plan &) noexcept;
status constant_digits_query(const constant_formula &, uint64_t digits, const series_limits &,
                             const series_switches &, digits_plan &) noexcept;
// out (layout.bytes) = the integer area and the fraction digits (ASCII); every fraction digit returned is the
// constant's (a truncation), and there are `digits` of them unless the value lies within 4 10^-(digits+8) of a multiple
// of 10^-digits, or within 2^(leps+1) of a multiple of 2^(leps+37) (leps = -ceil(digits log2 10) - 66: the enclosure's
// cut past 36 bits); then fewer: ask for more (docs/proofs/series.md#digits).
plan::format_result constant_digits(const digits_plan &, const exec &e, uint8_t *out) noexcept;

}  // namespace sbn4::series
