// SPDX-License-Identifier: LGPL-3.0-or-later
// The NTT48 plan value and its constants (contract 05; docs/design/layout.md 4.5): what the kernels (core/ntt48/avx512/)
// execute and the planner (plan/ntt48.hpp: the queries, the execution entries) builds. Namespace sbn4::plan, as the
// planner's.
#pragma once
#include "common/plan_shape.hpp"
#include "gen/entries.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::plan {

// The widest team a Bailey plan takes (a team of SMT pairs on 16 cores; ntt48_plan::width is one byte).
inline constexpr unsigned ntt48_max_width = 32;

// The plan value (contract 05: typed, fixed size, at most 128 bytes, every byte defined).
// It pins the arithmetic geometry (primes, trunk bits, columns, rows) and carries the quote;
// prepare and execute rebuild the full transform geometry from it by the same pure rules.
struct ntt48_plan {
    uint64_t an, bn;                 // operand limbs (bn == an for a square)
    uint64_t table_bytes;            // tables (prepare), 64-byte aligned
    uint64_t work_bytes;             // workspace (execute), work_alignment aligned
    uint64_t work_alignment;
    uint64_t stack_bytes;            // machine stack of execute
    uint16_t trunk_bits;
    uint8_t np, square, flat, fused, column_log, row_log;
    uint8_t codec_mode, crt_mode, borrow_output, streamed, ladder_step;
    uint8_t ring;                    // a Flat ring (fold-back): P mod (2^(64c) - 1), c = 2^row_log * trunk_bits / 8 limbs
    uint8_t width;                   // the team ranks execute runs on (Bailey; Flat and rings 1); work holds their spans
    uint8_t middle;                  // the middle product (ntt48_query_middle): an the long side, bn the short
    uint8_t lead, top;               // middle: zero limbs below and above the long side (the window's guard and reach)
    uint8_t mac;                     // a two-term dot (ntt48_query_mac): the CRT range of twice the product's terms
    uint8_t rows_stored;             // a linear Bailey plan's stored spectrum holds b's rows alone (the caller's choice,
                                     // the same for ntt48_forward and ntt48_apply): each application's tile transforms
                                     // its columns (no column pass written back and read again; 2026-11-03)
    uint8_t lean;                    // the budget ladder's lean step (2026-11-07; a linear Bailey product, not a square):
                                     // its primes in groups of `lean` (1 .. np - 1), each group's rows, tile and inverse
                                     // rows on np + lean planes (b's np planes hold the products, a's group shares
                                     // `lean`), then one emit; 0: every prime at once (2 np planes)
    uint8_t reserved[3];
};
static_assert(sizeof(ntt48_plan) <= 128);
SBN4_PLAN_SHAPE(ntt48_plan, plan_bytes_single);

// The frame bytes of the plan's tables and work taken one after the other (each at its worst padding).
constexpr uint64_t ntt48_frame_takes(const ntt48_plan &p) noexcept {
    return p.table_bytes + 63 + p.work_bytes + (p.work_alignment > 64 ? p.work_alignment : 64) - 1;
}

// Limit ids reported with subject::size_limit (spec/entries.json, "limits").
enum : uint32_t {
    ntt48_limit_root_order = 101,    // the transform needs a root of order > 2^36
    ntt48_limit_crt = 102,           // no trunk width fits the CRT capacity of 10 primes
    ntt48_limit_threads = 103,       // threads < 1
};
static_assert(ntt48_limit_root_order == spec::limit_ntt48_root_order.id && ntt48_limit_crt == spec::limit_ntt48_crt.id &&
              ntt48_limit_threads == spec::limit_ntt48_threads.id);

inline size_t ntt48_ring_limbs(const ntt48_plan &p) noexcept {
    return (size_t(1) << (p.column_log + p.row_log)) * p.trunk_bits / 8;
}

// The short sides one ntt48_forward_n call transforms at most.
inline constexpr unsigned ntt48_forward_max = 4;

}  // namespace sbn4::plan
