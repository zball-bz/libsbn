// SPDX-License-Identifier: LGPL-3.0-or-later
// Integer division by fdiv_residue (docs/design/div.md; owner 2026-10-29: "fdiv_residue应该成为一个接口用来统一处理div
// 的问题"). a (na limbs, top limb nonzero) by b (nb limbs, top limb nonzero), qn = na - nb + 1: the dividend's top nb - 1
// limbs are the first remainder, its other qn limbs go from the top in blocks; each block's quotient is a quotient
// estimate one guard limb below the integer grid, and its residue a - q b is computed only where the caller wants it or
// the guard limb cannot decide the floor, as a product on a ring of at least nb limbs, whatever the quotient's length.
// Only the whole-quotient block pays for its residue: the other methods keep each block's residue as the next block's
// remainder (owner 2026-10-29). The methods are block lengths: the whole quotient
// (fdiv), blocks of about nb limbs on b's reciprocal (Barrett), one limb (schoolbook), a one- or two-limb divisor
// (core::div_short). Contract 05: the query is pure and quotes exactly, execution never fails. Callers use api/div.hpp.
#pragma once
#include "common/plan_shape.hpp"
#include "plan/fp.hpp"
#include "plan/residue.hpp"
#include "plan/spectrum.hpp"

namespace sbn4::plan {

// What the caller wants besides q = floor(a / b).
enum class residue_want : uint8_t {
    quotient = 0,    // q only: the residue only where the guard limb cannot decide
    remainder = 1,   // q and r = a - q b, 0 <= r < b
    exact = 2,       // b divides a (the caller's promise): q = a / b, the nearest integer to the estimate, no residue
};

// The block length (docs/design/div.md section 3).
enum class div_method : uint8_t {
    word = 0,     // nb <= 2: core::div_short (linear)
    school = 1,   // one limb: core::div_school (linear in na for a fixed nb)
    single = 2,   // the whole quotient: fdiv at qn + 1 limbs (the fp div route), one residue
    blocks = 3,   // blocks of s limbs on 1/b at s + 2 limbs (the fp inv route): each block's quotient by one product, its
                  // residue the next block's remainder
    halves = 4,   // divexact only: the top qn - s limbs by fdiv one guard limb below their grid, the low s limbs by Hensel
                  // division (plan/bdiv.hpp) of a and b without their common factor 2^j (b's trailing zero bits), the
                  // guard limb against the low part's top limb rounds the top (its error is below 5 units of B^(s - 1))
    hensel = 5,   // divexact only: the whole quotient by the Hensel schoolbook (core/bdiv.hpp) of a' and b' as for halves:
                  // linear in na for a fixed nb, no frame
};
// The residue's product (plan/residue.hpp residue_kind): low, mod B^L by plan::mullo; ring, mod (B^L - 1) on a PQ16
// shape's ring (b's spectrum once); ntt48_ring, mod (B^L - 1) on an NTT48 Flat ring (where no PQ16 shape holds the
// residue: from about 100K limbs).

// The dispatch (measured at bh's pinned clock: docs/design/div.md section 5, bench/runs/2026-10-29_div).
// - school: a quotient of at most div_school_area / nb limbs (for the quotient alone: on divisors of at most
//   div_school_quotient_nb limbs, or of at most 16 within div_school_quotient_area limb products), or of at most
//   div_school_qn on a divisor of at most div_school_nb limbs (its divisor then has at most div_school_area limbs: the
//   one-call path's machine stack);
// - blocks of a target length: max(nb, div_block_min) below div_block_mid divisor limbs, one block (single) while the
//   quotient holds at most two targets; 3 nb / 2 below div_ring_min; from div_ring_min (the residue on a ring) nb / 2 for
//   quotients to 3 nb, 2 nb / 3 to 6 nb, 3 nb / 4 beyond; above div_block_mid one block where the quotient rounds to one.
// - without the last block's residue (the quotient, divexact) the whole quotient's block costs its fdiv alone: from
//   div_ring_min one block to nb + 1 quotient limbs, na <= 2 nb (below, the remainder's rule).
// - from div_block_long divisor limbs (no PQ16 ring holds the residue past about 98K limbs: an NTT48 ring, or the low
//   product for an estimate below nb / 2) one block to nb quotient limbs (11 nb / 10 without the last residue), else
//   blocks of 3 nb / 5 to 2 nb, 3 nb / 4 beyond (bench/runs/2026-10-30_divmt tlen1.tsv, tlen2.tsv: nb 131072-524288 at
//   W1, W8, W16; the nb / 2 blocks took up to 1.38 times the best, two blocks of 3 nb / 8 on the low product at
//   qn = 3 nb / 4; geomean against each point's best 1.073 -> 1.007 W1, 1.054 -> 1.008 W8, 1.045 -> 1.033 W16).
// - the residue on a ring from div_ring_min divisor limbs where the estimate has at least nb / 4 limbs (nb / 8 from
//   div_ring_short).
// - divexact: hensel for quotients of at most div_hensel_qn limbs, of at most div_hensel_area limb products qn nb, or
//   where the blocks would take a divisor of at most div_hensel_nb limbs, to div_hensel_mid quotient limbs (above two
//   divisor limbs; probe abx: 0.88-0.96 of the blocks there, 1.07-1.33 of the single block below): the IFMA kernel from
//   div_hensel_u52_nb divisor and div_hensel_u52_qn quotient limbs, else the scalar one (beyond, the u52 blocks are as
//   fast or faster);
//   halves from div_halves_qn quotient limbs to nb + 1 (na <= 2 nb; to 2 nb below div_halves_short divisor limbs,
//   3 nb / 2 below div_halves_mid), the low half qn / 2 limbs (qn / 3 above 3 nb / 2); the rest as the quotient's.
inline constexpr size_t div_school_nb = 6, div_school_qn = 64, div_school_area = 192;
inline constexpr size_t div_school_quotient_nb = 10, div_school_quotient_area = 48;
inline constexpr size_t div_block_min = 32, div_block_mid = 256, div_block_long = 131072;
inline constexpr size_t div_ring_min = 384, div_ring_short = 1024;
// Where no PQ16 shape holds the residue, an NTT48 ring from this divisor for estimates of at least nb / 2 limbs (else
// the low product).
inline constexpr size_t div_ntt48_ring_min = 16384;
inline constexpr size_t div_hensel_qn = 32, div_hensel_area = 768, div_hensel_nb = 32, div_hensel_mid = 128;
inline constexpr size_t div_hensel_u52_nb = 10, div_hensel_u52_qn = 48;
static_assert(div_hensel_area / (div_hensel_qn + 1) <= div_hensel_nb && div_hensel_qn <= div_hensel_nb,
              "hensel: b' within div_hensel_nb limbs");
inline constexpr size_t div_halves_qn = 200, div_halves_short = 512, div_halves_mid = 1536;

// The plan value (contract 05: typed, fixed size, every byte defined).
struct div_plan {
    uint64_t na, nb;          // as queried
    uint64_t s, t;            // blocks: t blocks of s limbs (the top one takes the rest, at most s); single: qn, 1;
                              // halves: the Hensel limbs, 1
    uint64_t frame_bytes;     // value-stack bytes execution takes: an exact upper bound, alignment included
    uint32_t threads;         // the widest team the products may use
    uint8_t method;           // div_method
    uint8_t want;             // residue_want
    uint8_t yspec;            // blocks: the estimate's products on Y's stored spectrum (ysp)
    uint8_t reserved;
    residue_plan res;         // the residue's product
    spectrum_plan ysp;        // yspec: the estimate's (W's top limbs, fresh, times Y, stored: linear)
};
static_assert(std::is_trivially_copyable_v<div_plan>);
SBN4_PLAN_SHAPE(div_plan, plan_bytes_composite);

// The method and block length the dispatch gives (na >= nb >= 1).
div_method div_method_for(size_t na, size_t nb, residue_want) noexcept;

// The query (contracts 02, 05): pure, no allocation. a of na limbs, its top limb nonzero, na >= nb. ok; insufficient
// (subject::memory_bytes, needed = the quote) when limits.memory_bytes is below the quote; unsupported as the products.
// div_query_method: one method, forced (gates, the bench); s = 0 takes the dispatch's block length; residue -1 the
// rule's residue, 0 low, 1 a ring (low where no PQ16 shape runs it), 2 a split NTT48 ring (plan/residue.hpp
// residue_split; low where none runs). halves: s = 0 takes the dispatch's split (half
// outside the dispatch's range), else min(s, qn) Hensel limbs; halves and hensel: residue_want::exact only.
status div_query(size_t na, size_t nb, residue_want, const mul_limits &, div_plan &,
                 const tuning &tu = default_tuning()) noexcept;
status div_query_method(size_t na, size_t nb, residue_want, div_method, size_t s, const mul_limits &,
                        div_plan &, const tuning &tu = default_tuning(), int residue = -1) noexcept;

// q[0 .. qn) = floor(a / b) and, for residue_want::remainder, r[0 .. nb) = a - q b, by the plan: a, b of the queried
// limbs (a's top limb nonzero, b's too); q, r overlap neither each other nor a, b; r may be null otherwise. e.stack has
// plan.frame_bytes of room (rewound before return), e.team at least plan.threads ranks when it is above 1. Never fails.
// exact: b | a (else q is unspecified).
void div_execute(const div_plan &, const exec &e, core::limb *q, core::limb *r, const core::limb *a, const core::limb *b,
                 const tuning &tu = default_tuning()) noexcept;

// Plan for exact division of two dividends a0 (na0 limbs), a1 (na1 limbs) by the same divisor b (nb limbs).
// When div_method_for(max(na0, na1), nb, exact) is blocks, p0 holds the shared blocks plan quoting both top-block
// lengths (reusing 1/b, Y's spectrum, and b's ring spectrum for both dividends); otherwise p0 and p1 hold the two
// pre-queried plans so execution performs zero queries and stays strictly within frame_bytes.
struct div_pair_plan {
    div_plan p0;
    div_plan p1;
    uint64_t frame_bytes;
    uint64_t na0, na1;
    uint8_t shared;
    uint8_t reserved[7];
};
static_assert(std::is_trivially_copyable_v<div_pair_plan> && std::has_unique_object_representations_v<div_pair_plan>);

status div_pair_query(size_t na0, size_t na1, size_t nb, const mul_limits &, div_pair_plan &,
                      const tuning &tu = default_tuning()) noexcept;

void divexact_pair_execute(const div_pair_plan &, const exec &e, core::limb *q0, const core::limb *a0, size_t na0,
                           core::limb *q1, const core::limb *a1, size_t na1, const core::limb *b,
                           const tuning &tu = default_tuning()) noexcept;

// One call (api/div.hpp): a of any na >= nb limbs (top zeros allowed), b's top limb nonzero; the word and schoolbook
// methods without a frame, the others by the query with the frame's room and the team's width. Fails only as the query
// does (q, r untouched).
status fdiv_residue(const exec &e, core::limb *q, core::limb *r, const core::limb *a, size_t na, const core::limb *b,
                    size_t nb, residue_want want, const tuning &tu = default_tuning()) noexcept;

// What a plan runs.
struct div_info {
    div_method method;
    residue_kind residue;
    bool yspec;          // blocks: the estimates on Y's stored spectrum
    uint64_t s, t, ring;
};
div_info div_describe(const div_plan &) noexcept;
const char *div_method_name(div_method) noexcept;   // "word", "school", "single", "blocks", "halves", "hensel"

}  // namespace sbn4::plan
