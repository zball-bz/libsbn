// SPDX-License-Identifier: LGPL-3.0-or-later
// Radix conversion of dyadic numbers (docs/design/radix.md sections 1 and 7): the plan layer under api/radix.hpp.
// format: X = M 2^exponent (M of `limbs` limbs, top zeros allowed) -> the integer area (floor(X), MSD first, leading
// zeros included, a multiple of 64 digits) and the fraction area (the first fraction digits, EXACT or ENCLOSED). parse:
// digits before and after the point -> M = floor(value 2^bits), exactly. Bases 2..64: the powers of two by the bit
// codecs, the others by the trees (plan/radix_format.hpp, plan/radix_parse.hpp). Bytes are digit values or, with an
// alphabet, its bytes (the first `base` of 64, distinct). Contract 05: the queries are pure and quote the frame exactly;
// execution recomputes every decision by the same rules and never fails.
#pragma once
#include "common/plan_shape.hpp"
#include "core/radix/leaf.hpp"
#include "team/exec.hpp"
#include "plan/mul.hpp"
#include "plan/radix_format.hpp"
#include "plan/tuning.hpp"
#include <type_traits>

namespace sbn4::plan {

struct format_shape {
    uint64_t base = 10;                    // 2..64
    uint64_t limbs = 1;                    // M's limbs, >= 1 (top zeros allowed)
    int64_t exponent = 0;                  // X = M 2^exponent
    uint64_t fraction_digits = 0;          // digits after the point asked for
    radix_mode mode = radix_mode::exact;   // enclosed: exponent <= 0
    uint8_t reserved[7] = {};              // (contract 05: a plan's bytes all defined)
};

// The output, a function of the shape alone.
struct format_layout {
    uint64_t integer_digits = 0;    // the integer area, bytes [0, integer_digits): a multiple of 64 holding floor(X) for
                                    // every M of the shape, leading zeros included (0 when X < 1 for every M)
    uint64_t fraction_digits = 0;   // the fraction area, from byte integer_digits: the digits execution returns at most
                                    // (the request; ENCLOSED: fewer where 2^exponent cannot determine them)
    uint64_t bytes = 0;             // the output's size: integer_digits + 64 per started 64 fraction digits
};

struct format_result {
    uint64_t integer_first = 0;     // the integer area's first nonzero digit (integer_digits when floor(X) = 0)
    uint64_t fraction_digits = 0;   // the fraction digits that hold (EXACT: layout.fraction_digits); the bytes after
                                    // them in the fraction area are unspecified
};

struct format_plan {
    format_shape shape;
    format_layout layout;
    uint64_t frame_bytes;           // value-stack bytes execution takes: an exact upper bound, alignment included
    uint32_t threads;               // the widest team the products may use
    uint8_t lean;                   // budget ladder: defer top tree forks
    uint8_t ntt_lean;               // budget ladder: NTT48 Bailey prime group cap (0: full, 4/2/1: lean)
    uint8_t reserved[2];
    core::radix::DigitPlan digits;  // the base and the alphabet
};
static_assert(std::is_trivially_copyable_v<format_plan>);
SBN4_PLAN_SHAPE(format_plan, plan_bytes_composite);

struct parse_shape {
    uint64_t base = 10;             // 2..64
    uint64_t integer_digits = 0;    // digits before the point
    uint64_t fraction_digits = 0;   // digits after it: the input is integer_digits + fraction_digits bytes, MSD first
    uint64_t bits = 0;              // M = floor(value 2^bits)
};

struct parse_plan {
    parse_shape shape;
    uint64_t limbs;                 // M's limbs, all written: M < base^integer_digits 2^bits
    uint64_t frame_bytes;
    uint32_t threads;
    uint32_t reserved;
    core::radix::DigitPlan digits;
};
static_assert(std::is_trivially_copyable_v<parse_plan>);
SBN4_PLAN_SHAPE(parse_plan, plan_bytes_composite);

// The layout of a shape (zeros when the query would refuse it), and M's limbs for a parse.
format_layout format_layout_of(const format_shape &) noexcept;
size_t parse_limbs_of(const parse_shape &) noexcept;

// The queries (contracts 02, 05): pure, no allocation. alphabet: nullptr (digit values) or 64 bytes, the first `base`
// distinct. ok; insufficient (subject::memory_bytes, needed = the quote) when limits.memory_bytes is below the quote;
// unsupported for a base outside 2..64, a repeated alphabet byte, ENCLOSED with exponent > 0 or a size beyond the
// limits (subject::size_limit; value spec::limit_radix_limbs.id (201): limbs above 2^30, radix_exponent (202): |exponent|
// above 2^46, radix_digits (203): digits above 2^36).
status format_query(const format_shape &, const uint8_t *alphabet, const mul_limits &, format_plan &,
                    const tuning &tu = default_tuning()) noexcept;
status parse_query(const parse_shape &, const uint8_t *alphabet, const mul_limits &, parse_plan &,
                   const tuning &tu = default_tuning()) noexcept;

// out has layout.bytes; m has shape.limbs limbs; they do not overlap. e.stack has plan.frame_bytes of room (rewound
// before return), e.team at least plan.threads ranks when it is above 1. Never fails.
format_result format_execute(const format_plan &, const exec &e, uint8_t *out, const core::limb *m,
                             const tuning &tu = default_tuning()) noexcept;
// out has plan.limbs limbs, digits the shape's bytes; they do not overlap. Returns the first byte that is not a digit
// (out unspecified), or the byte count when all are.
uint64_t parse_execute(const parse_plan &, const exec &e, core::limb *out, const uint8_t *digits,
                       const tuning &tu = default_tuning()) noexcept;

// One call (api/radix.hpp): the query with e.stack's room and e.team's width, then the execution. Fails only as the
// query does (out untouched).
status format_dyadic(const exec &e, uint8_t *out, format_result &, const core::limb *m, const format_shape &,
                     const uint8_t *alphabet, const tuning &tu = default_tuning()) noexcept;
status parse_dyadic(const exec &e, core::limb *out, uint64_t &first_invalid, const uint8_t *digits, const parse_shape &,
                    const uint8_t *alphabet, const tuning &tu = default_tuning()) noexcept;

}  // namespace sbn4::plan
