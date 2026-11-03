// SPDX-License-Identifier: LGPL-3.0-or-later
// The tuner (contract 05; owner 2026-10-20): measures the route's candidates on this machine and
// writes a tuning blob (plan/tuning.hpp) that tuning_install / tuning_load put in place of the
// default, without a rebuild. It is a measurement, not a query: it reads the clock.
//
// What it measures, per route (mul: an = total - total/2, bn = total/2; sqr: n x n):
//   - every admitted PQ16 shape at its capacity, the largest total every split of which it runs;
//     its time is taken as constant at every total below (within 2 %, 8 % at most, measured
//     2026-10-20), so the PQ16 cost is a step function of the total;
//   - u52 and NTT48 on the 1/16-octave grid of totals near their hand-overs (linear between
//     grid points, made non-decreasing); u52 products at two neighbouring splits of each total,
//     averaged (its time moves 5-7 % between neighbouring shapes);
//   - first, the short products (owner 2026-10-20: optimized like the product, their own table):
//     mullo of k x k plus the fold assembly on the 1/16-octave grid of k up to the largest fold
//     reach, by each method: the full product and the u52 low kernel (to 2048), then Mulders with
//     beta 60..90 % (32..4096) whose cross terms use the table of the first two; the fastest gives
//     the fold correction C(k) (linear between grid points, non-decreasing), and the methods the
//     short-product table (tolerance intervals from k = 8);
//   - every PQ16 shape with a fold range (core::pq16_fold_range) just past its ring (k = 2; its
//     ring time is that less C(2)): owner 2026-10-20, C(k) does not depend on the transform, so the
//     folded cost of a shape at total t is its ring time plus C(t - ring) (the fold candidates);
//     and once more in place an eighth of a ring past it: the excess over that sum (mullo's work
//     right before the ring's transform slows it, up to 8 % at small rings) is added past the ring;
//   - mul only: the small dispatch (u52, or the basecase above the u52 range) for a short side
//     b on a fixed grid (up to 256, or 64 for the basecase) against a longer side a at the first
//     length of each quarter octave;
//   - with a team (tune_options::team; owner 2026-10-22: the multithreaded curve as smooth as the
//     serial one), at each width w of tune_widths within it, on its first w ranks: every admitted
//     shape that splits at w at its capacity (with the team's scratch), every fold whose ring splits
//     at w just past its ring and in place (as the serial folds), and the fold correction C_w(k) on
//     the k grid: mullo by the rule at width w (plan::mullo: the table's method, the team's full
//     product from 2k = team_min_total) plus the assembly as a fold does it (on the team from
//     fold_team_low). Twice: first with the serial routes only, then again with the width routes
//     the first pass gave (the products inside a fold's mullo take their shapes from those; the
//     report sees these items once per pass).
// Every item is timed in turn: calibrated to sample_ns per sample (at least min_calls calls), then
// `rounds` rounds, each over groups of like work (u52, basecase, PQ16 linear and folded, mullo,
// NTT48; by size within a group) after a settling run, the items of a group in rotated order,
// each sample after one untimed call (the items in between evict the caches; a cold single call
// misjudged classic PQ16 by up to 15 %, while bh's fresh calls repeat warm; and the preceding
// kind of work shifts PQ16 times by up to 11 %); the median per call counts.
//
// A shape's fold candidate starts past the shape's own linear capacity: within it the linear
// product of the same transform is never slower (no wrap; the fold also copies the product out
// of a ring-sized temporary there).
// The intervals: from total 256, keep the choice that is fastest now, or within `tolerance` of
// the fastest, for as long as it stays so; at each switch take the candidate that stays so
// longest. Each width's route does the same from team_min_total (below it products are serial)
// over: the split shapes and folds at their times at w, every other shape and fold at its serial
// time (it runs serially there), u52 and NTT48; its short-side bounds are the serial route's. This gives the fewest intervals with every total within `tolerance` of the fastest:
// differences inside the noise do not split intervals. Above the last PQ16 capacity, NTT48.
// The short-side bound of each quarter class: the longest b on the grid up to which the small
// dispatch is never slower than the table's choice at a + b.
#pragma once
#include "common/frame.hpp"
#include "common/status.hpp"
#include "core/pq16/pq16.hpp"
#include "plan/tuning.hpp"
#include "team/team.hpp"

namespace sbn4::plan {

struct tune_options {
    double sample_ns = 2e4;     // each sample: calls for about this long, at least min_calls
    unsigned min_calls = 1;     // calls per sample at least (single calls of large items scatter 5-10 %)
    unsigned rounds = 5;        // samples per item (at most 15)
    double tolerance = 0.015;   // a choice stays while within this fraction of the fastest
    bool fold = true;           // false: no fold candidates (a same-vocabulary reference table)
    bool mullo_kernels = true;  // false: short products by the full product only (a reference table)
    uint64_t middle_lo = 0;     // tune_mulmid: the NTT48 middle recipe's first key (0: 8192; a reference table)
    bool mid_short = false;     // tune_mulmid: only the short-side bounds, against base's own serial route (every
                                // other table base's)
    unsigned fp_ops = 3;        // tune_fp: the operations measured, bits by fp_route_op (default mul and sqr)
    unsigned unbal_width = 0;   // tune_unbal: only this width's table (1 the serial one, 2 .. 16), the others base's;
                                // 0 every width
    uint64_t unbal_rows_hi = 0; // tune_unbal: only the rows up to this bn, base's entries above (0: every row)
    uint64_t unbal_rows_lo = 0; // tune_unbal: only the rows reaching this bn, base's entries below (0: every row)
    bool unbal_dense = true;    // tune_unbal: PQ16 rows' ratio bands on the 1/16-octave grid (false: the coarse threshold)
    team_view team{};           // the widths of tune_widths within it get routes of their own (led by the caller)
};

// mid_*: the middle product's candidates (tune_mulmid): the S tier (role 0 the basecase band, 1 u52), a PQ16 shape's
// minus ring, an NTT48 Flat ring (np primes), the full product, the NTT48 middle recipe on Flat (mid_ntt48m) and on
// Bailey's layout (mid_ntt48mb), a PQ16 shape's minus ring folded (mid_pq16f).
enum class tune_kind : uint8_t {
    pq16 = 0, u52 = 1, ntt48 = 2, small = 3, fold = 4, mullo = 5, mid_small = 6, mid_pq16 = 7, mid_ntt48 = 8, mid_full = 9,
    mid_ntt48m = 10, mid_ntt48mb = 11, mid_pq16f = 12, fp_mul = 13, fp_sqr = 14, fp_inv = 15, fp_rsqrt = 16, fp_div = 17, fp_sqrt = 18,
    unbal = 19, cost = 20
};

struct tune_sample {
    bool square;
    tune_kind kind;
    uint64_t an, bn;
    core::pq16_shape shape;   // pq16 and fold (mullo: an = bn = k)
    double ns;                // median ns per call
    const double *reps;       // the samples, ns per call
    unsigned nreps;
    mullo_entry lo;           // mullo: the method timed (width > 1: the rule's)
    uint8_t role;             // fold: 0 just past the ring, 1 the in-place probe; mid_small: bit 0 u52 (else the
                              // basecase band), bits 1-2 a short-side probe (1: the short side as bn, 2: as the window);
                              // mid_full: bit 4 a probe's reference, the route on its shape with no S-tier bound
    uint8_t width;            // the team ranks it ran on (1: serial)
    uint8_t np = 0;           // mid_ntt48: primes
};

using tune_report = void (*)(void *ctx, const tune_sample &);

// The bytes of stack `tune` needs beyond the kernels' own workspace (operands, records, tables).
size_t tune_stack_bytes() noexcept;

// Measures and writes the blob to out (bytes: its size; insufficient when cap is too small or
// the stack frame is). Everything comes from `stack`, rewound before return. report, when given,
// sees every item's samples (bh and logs).
status tune(frame &stack, const tune_options &, const char *machine, void *out, size_t cap, size_t &bytes,
            tune_report report = nullptr, void *ctx = nullptr) noexcept;

// The middle product's routes (docs/design/mulmid.md §5; plan/tuning.hpp mulmid_route), measured alone and written
// with every other table of `base` (the dispatch-table rule: only what the new routes decide is measured). By the
// key k = an + 1 on the Newton shapes (k - 1) x floor(k / 2):
//   - the S tier: the basecase band and u52 at every bn from 4 to 64 (the bound basecase_bn: the stable crossover) and
//     on the 1/16-octave grid of keys to u52's end (2 x 832);
//   - every admitted PQ16 shape whose minus ring serves the middle product (tune_mulmid_ring) at its largest Newton
//     key, its time taken as constant below (the transform does not change);
//   - the NTT48 Flat rings of 4 .. 10 primes: at every 1/8-octave grid key from 8192 to mid_ring_key_hi the ring the
//     query takes there, each distinct ring measured once at the largest grid key taking it; a key between grid keys
//     counts at the next one's ring;
//   - the full product on the 1/16-octave grid of keys from 256 to mid_key_hi, then on the rings' 1/8-octave grid to
//     mid_ring_key_hi (linear between);
//   - short sides: per quarter octave of the longer side (128 .. 131072) the S tier at every short side of the grid,
//     with the short side as bn and as the window, against the table's choice at the key;
//   - with a team, at each width of tune_widths within it: the PQ16 rings that split there, the NTT48 rings on the
//     width's ranks (whole primes per rank) and the full product there (the product's own plan: the L tier on up to
//     ntt48_max_width ranks), every other candidate at its serial time; the short-side bounds are the serial route's.
// The intervals, from key 256 (a width's from team_min_total), as tune's: the choice that stays within `tolerance` of
// the fastest longest. Above the last measured key the last interval's choice stays (the full product or an NTT48
// ring, which falls back to the product where none fits).
inline constexpr uint64_t mid_key_hi = uint64_t(1) << 19, mid_ring_key_hi = uint64_t(1) << 23;
size_t tune_mulmid_stack_bytes() noexcept;
status tune_mulmid(frame &stack, const tune_options &, const tuning &base, const char *machine, void *out, size_t cap,
                   size_t &bytes, tune_report report = nullptr, void *ctx = nullptr) noexcept;

// The fp operations' routes (plan/tuning.hpp fp_route, docs/design/fp-large.md steps 1-2; owner 2026-10-26: by
// measurement above 200 limbs), measured alone (options.fp_ops) and written with every other table of `base`:
// - fmul and fsqr on the high shape (k x k operands, k result limbs) at every k of the 1/16-octave grid from
//   fp_first_k_min to fp_key_hi, each method (plan/fp.hpp fp_method: the S kernel to 512, the full product, for fmul the
//   middle product's window);
// - inv and rsqrt (an operand of k limbs, k result limbs) where their methods compete, the grid from fp_first_k_min to
//   512, 512 itself and 513 (the S kernel, the Newton ladder; above 512 only the ladder runs): the ladder's lower levels
//   by the route being measured (a first pass on base's, then the ladders whose seed changed again on the new one);
// - div and sqrt (operands of k limbs) on the same grid: the S kernel, Karp-Markstein on base's inv, resp. rsqrt, route
//   (tune them after those: a blob that holds them as base);
// each executed serially by its plan (the products' own routes from `base`), by tune's protocol (fp_mul / fp_sqr /
// fp_inv / fp_rsqrt / fp_div / fp_sqrt samples: role = the method, an = bn = k). The intervals from fp_first_k_min as tune's: the method that stays
// within `tolerance` of the fastest longest; above the last grid key the last interval's method stays.
inline constexpr uint64_t fp_key_hi = uint64_t(1) << 22;

// The unbalanced products' routes (plan/tuning.hpp unbal_table, docs/design/unbalanced.md §8), measured alone and
// written with every other table of `base`, serially and at each width of 2, 4, 8, 16 within the team. Rows: the
// quarter-octave grid of bn from 8 to 2^20, each the interval up to the next row (the first also bn 3..7). Per row: every candidate (rows to
// bn 16; u52 chunks of 2..255 bn (at most u52_max_limbs) where the row's interval stays within u52_max_limbs; PQ16 chunks of 1..8 bn from bn 64
// to 65536; NTT48 chunks of 2..8 bn from bn 2048; on a team both team modes) forced by a one-row table, timed by the
// one-call path at the largest ratio of the grid within an an of 2^22; the fastest is the row's kernel; it and the route
// by the total on the ratio grid (2 .. 4096); the threshold the smallest ratio where the kernel wins and from which it
// stays within `tolerance` of the route by the total (none: never; serial u52 chunks: only the ratios past
// u52_max_limbs, ratio 2 when it wins at every one of them). A PQ16 row (unbal_dense, 2026-10-27): rows of its four
// 1/16-octave short sides, each of ratio bands on the 1/16-octave ratio grid from half the threshold to twice it and on
// to 64 (an up to 2^20): per point the route by the total and the chunks of at most 2, 4, 8 bn; the threshold the
// lowest point from which the fastest chunks stay within `tolerance` of the route by the total at every larger point and
// win there, above it at most three bands of m of the least summed loss against each point's fastest chunks (a point
// that decides re-timed with twice the rounds), the row's m past the last point. unbal samples: role = kernel << 4 | team << 3 | log2 m (0: the route by
// the total), width the ranks.
// The mul route's short-side bounds measured alone (2026-10-27), written with every other table of `base`: per 1/16
// octave of the longer side a from 128 to 2^17, the small dispatch (u52 within its range, else the basecase rows) and
// the route by the total (base's tables without the bound and the unbalanced routes) on the shape a x b, serially, for
// b on the full tune's grid to 32 then every 1/16 octave to 256 (to 64 above the u52 range); the bound the longest b to
// which the small dispatch stays within `tolerance` of the route at every b. The serial route only (the width routes'
// bounds, between the serial small dispatch and a product on the team, stay base's).
// small samples: role 0 the small dispatch, 1 the route by the total.
size_t tune_short_stack_bytes() noexcept;
status tune_short(frame &stack, const tune_options &, const tuning &base, const char *machine, void *out, size_t cap,
                  size_t &bytes, tune_report report = nullptr, void *ctx = nullptr) noexcept;
// The cost-planned blocked products' tables (tuning::bcost, docs/design/unbalanced.md §14), measured alone and written
// with every other table of `base`, serially: per admitted PQ16 shape its blocked loop (mul_blocked_on) at a reference
// short side bn = ring / 6 with chunks at 31/32 of the shape's capacity, at 2 and 6 chunks: A = (T6 - T2) / 4 and F = T2 - 2 A
// (the costs in the loop, its caches and memory traffic included), F with the planning a blocked call adds (its query
// against the route by the total's, measured where the tables block); the frontier on the 1/32-octave grid of bn from
// bn_lo to bn_hi (per band of capacity below 2 bn, 2-4, 4-8, 8 bn and more, its shape of least A / capacity); the holder (the cheapest A + F / 3 among the shapes whose ring holds
// a total at every split); and the route by the total (base's tables without the unbalanced routes and the short-side
// bound) 1/16 of each piece inside its ends (its intervals cut at every 1/8 octave), a line per piece; the folded chunks
// (version 15): the k x k short product on the 1/8-octave grid of k (a line per piece), per shape with a fold range its
// loop at bn = ring / 6 with chunks of total ring + ring / 16 (base: a chunk's cost less its short product's), and the
// cheapest folded shape by a chunk's total. Every cost the median over three frame layouts (the stack's take before
// the call). cost samples: role 0 the loop (np: the chunks), 1 the route by the total, 2 the folded loop, 3 the short
// product.
// NTT48 chunks (version 16): per row on the 1/2-octave grid of bn from tune_bcost_ntt_lo (tune_bcost_ntt_rows rows, the
// last open), the blocked NTT48 loop (mul_blocked_ntt48_on) at chunks of c = 2^(j/2) bn, j = 0 .. 12, where 3 c fits the
// tuner's buffers, at 2 and 3 chunks in alternation: A = T3 - T2, F = T2 - 2 A, per chunk limb and per limb of the total;
// each row's prefilter as the frontier's. cost samples role 4.
inline constexpr uint32_t tune_bcost_bn_lo = 76, tune_bcost_bn_hi = 55108;
inline constexpr uint32_t tune_bcost_ntt_lo = 32768, tune_bcost_ntt_rows = 11;
size_t tune_costs_stack_bytes() noexcept;
status tune_costs(frame &stack, const tune_options &, const tuning &base, const char *machine, void *out, size_t cap,
                  size_t &bytes, tune_report report = nullptr, void *ctx = nullptr) noexcept;
size_t tune_unbal_stack_bytes() noexcept;
status tune_unbal(frame &stack, const tune_options &, const tuning &base, const char *machine, void *out, size_t cap,
                  size_t &bytes, tune_report report = nullptr, void *ctx = nullptr) noexcept;
status tune_fp(frame &stack, const tune_options &, const tuning &base, const char *machine, void *out, size_t cap,
               size_t &bytes, tune_report report = nullptr, void *ctx = nullptr) noexcept;

}  // namespace sbn4::plan
