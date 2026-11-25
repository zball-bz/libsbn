// SPDX-License-Identifier: LGPL-3.0-or-later
// L-tier NTT48 products (contracts 02, 03, 05): the IFMA number-theoretic transform over
// 4..10 primes a*2^36+1 < 2^48, ported from libsbn v3 (linear MUL and SQR; Flat and Bailey layouts,
// fused or separate inverse; Bailey also on a team). The query is pure, returns a typed plan value
// and an exact resource quote, and is the only step that can fail.
#pragma once
#include "common/frame.hpp"
#include "common/status.hpp"
#include "core/word.hpp"
#include "team/team.hpp"
#include "core/ntt48/plan.hpp"

namespace sbn4::plan {

// The caller's limits (contract 02). memory_bytes = 0: no limit. threads: the widest team a Bailey plan may take.
// frame_takes: the caller takes the tables (64-byte aligned) and the work (at the plan's work_alignment) from one frame;
// the ladder then compares each candidate's frame, ntt48_frame_takes, with memory_bytes (an exact quote at every
// candidate's own alignment), else its tables + work.
struct ntt48_limits {
    uint64_t memory_bytes = 0;
    unsigned threads = 1;
    bool frame_takes = false;
};


// ok with a plan; unsupported (subject::size_limit, value = limit id); insufficient
// (subject::memory_bytes, needed = the smallest quote of the budget ladder, limit = the
// caller's). Pure: no allocation, no hidden state.
status ntt48_query(size_t an, size_t bn, bool square, const ntt48_limits &, ntt48_plan &) noexcept;

// One candidate of the rule, forced (offline measurement only, contract 05): np primes, Flat
// or Bailey on `width` team ranks (Flat: 1). The plan is otherwise built exactly as the query builds its candidates.
status ntt48_query_candidate(size_t an, size_t bn, bool square, unsigned np, bool flat, ntt48_plan &,
                             unsigned width = 1) noexcept;

// The lean step's candidate (2026-11-07; the ladder's last steps): the linear Bailey product of np primes in prime
// groups of `group` (1 <= group < np; not a square): each group's rows of both operands, its tile and inverse rows, on
// np + group planes (instead of 2 np: np = 8, group 1 about 0.56 of the work), then one emit; the same product as the
// other plans. Team plans as the product's (row strips, tile chunks and inverse rows by items, one region per group).
status ntt48_query_lean(size_t an, size_t bn, unsigned np, unsigned group, ntt48_plan &, unsigned width = 1) noexcept;

// Fold-back (2026-10-23): the Flat ring of np primes just below the total, c = M2 * T / 8 limbs for the largest
// power-of-two M2 with c < an + bn, an, bn <= c and k = an + bn - c below the longer operand (fold_bnm1's condition):
// P mod (2^(64c) - 1) at full length. Unsupported when no ring fits. ntt48_ring_limbs(p) is c.
status ntt48_query_fold(size_t an, size_t bn, bool square, unsigned np, ntt48_plan &) noexcept;

// A Flat plan's cost (a ring's or a linear product's, 2^row_log slots per prime): its transform work np 2^r r (r =
// row_log) times the prime count's unit cost on one rank (CRT and codecs grow with np; ns / 1000 per unit,
// bench/runs/2026-10-30_divmt/rings1.tsv: 2.04-2.26 to 8 primes, 2.43-2.45 for 9 and 10), over the ranks a team gives
// it (whole primes per rank: np / ceil(np / width)).
inline constexpr uint16_t ntt48_flat_unit[11] = {0, 0, 0, 0, 226, 204, 213, 218, 222, 245, 243};
inline uint64_t ntt48_flat_cost(const ntt48_plan &q, unsigned threads) noexcept {
    const unsigned np = q.np, w = threads >= 2 ? threads : 1, rounds = (np + w - 1) / w;
    return (uint64_t(q.row_log) * ntt48_flat_unit[np] * rounds) << q.row_log;   // np 2^r r unit / (np / rounds)
}

// The middle product's ring (docs/design/mulmid.md): the smallest Flat ring of np primes with c >= min_ring limbs
// (min_ring >= an, bn): P mod (2^(64c) - 1) at full length, on `width` team ranks (whole primes per rank, then the emit
// chunks; 1: the caller alone). Unsupported when none fits (the CRT bound of np primes for these operands, or the Flat
// length). At most three instance queries: the trunk does not depend on the ring, so the rings of np primes double from
// the first that may hold min_ring. square: a square (bn = an; execution with b = a).
status ntt48_query_ring(size_t an, size_t bn, size_t min_ring, unsigned np, ntt48_plan &, unsigned width = 1,
                        bool square = false) noexcept;
// The Flat ring of exactly 2^row_log slots per prime (its limbs ntt48_ring_limbs), where it holds both operands.
status ntt48_query_ring_at(size_t an, size_t bn, unsigned np, unsigned row_log, ntt48_plan &, unsigned width = 1,
                           bool square = false) noexcept;

// The middle product by the transposed truncated transforms (v3's SBN3_PRODUCT_TMP; docs/design/mulmid.md), an >= bn
// (a the long side): r[0 .. an-bn+1) = floor(a*b / B^(bn-1)) + c mod B^(an-bn+1), c = -1 or 0. np primes; Flat on
// `width` team ranks (whole primes per rank, then the emit chunks; 1: the caller alone). The transforms cover about
// an + 8 trunks (the window of the short side over the long), truncated (TFT granularity, no ring steps). Unsupported
// when the CRT bound of np primes fails for these operands or the Flat length does not hold them.
// bailey: the same on Bailey's layout (fused with row-major product planes when M2 <= 8192, else in-place tile +
// transposed rows + emit; on a team row strips, lag-2 tile chunks, and fused row ranges).
status ntt48_query_middle(size_t an, size_t bn, unsigned np, ntt48_plan &, unsigned width = 1, bool bailey = false) noexcept;

// The loaded rule (src/gen/znver5/ntt48_loaded_rule.hpp; docs/design/bsplit.md 3.10): for a product that runs while every
// other rank of the machine runs work of its own (a fork part of a binary-splitting tree), the NTT48 candidate measured
// fastest under full load (16 / w copies of it at once, each on its own w ranks) for a caller of `threads` ranks (the
// classes 1, 2, 4, 8: the widest at most threads) at this total: np primes, Flat (on a team by whole primes) or
// Bailey, on `width` ranks. False: the unloaded plan (below the class's first measured total, or where it won).
bool ntt48_loaded_candidate(uint64_t total, unsigned threads, unsigned &np, bool &flat, unsigned &width) noexcept;

// The first total from which a call with `threads` (>= 2) takes the L tier where the PQ16 width tables still route
// PQ16 (they were tuned before NTT48 ran on a team; measured per thread class, gen/ntt48_team_rule.hpp). UINT64_MAX:
// never (and for threads < 2).
uint64_t ntt48_team_handover(unsigned threads, bool square) noexcept;

// Builds the plan's tables in `tables` (plan.table_bytes bytes); returns their handle. A plan of width > 1 builds
// its computed root towers on the first plan.width ranks of `team` (called by its leader), else on the caller.
const void *ntt48_prepare(const ntt48_plan &, frame &tables, team_view team = {}) noexcept;

// r[0 .. an+bn) = a * b (b ignored for a square). r is disjoint from a, b and the workspace and need not be 64-byte
// aligned (the emits store lines through the line assembler or unaligned; 2026-10-31); work holds plan.work_bytes
// bytes at plan.work_alignment. No failure. A middle plan writes r[0 .. an-bn+1) (its window). A plan of width > 1
// runs on the first plan.width ranks of `team` (called by its leader; the view holds at least that many).
void ntt48_execute(const ntt48_plan &, const void *tables, core::limb *r, const core::limb *a,
                   const core::limb *b, void *work, team_view team = {}, size_t actual_an = 0) noexcept;

// Stored spectra (docs/design/spectrum.md): a middle plan's short side b (plan.bn limbs) transformed once into storage
// of ntt48_spectrum_bytes (0: none; Flat: its packed spectrum per prime, Bailey: its A planes after the rows and the
// columns, which the tile then skips), then any number of middle products of the plan's shape with it (a: plan.an
// limbs, r: the window), each bit-identical to ntt48_execute's. A linear Flat product (not a square, not a ring;
// docs/design/unbalanced.md) stores its b the same way, and its products (r: an + bn limbs, 64-byte aligned) are
// ntt48_execute's; so does a linear Bailey product (2026-11-03: b's rows and columns in the A planes; r any limb
// alignment), alone or on its team, unless its plan borrows the output for the transpose (spectrum bytes 0). All take
// work as an execution does (plan.work_bytes at plan.work_alignment) and run on the plan's ranks of team.
uint64_t ntt48_spectrum_bytes(const ntt48_plan &) noexcept;
void ntt48_forward(const ntt48_plan &, const void *tables, void *storage, const core::limb *b, void *work,
                   team_view team = {}) noexcept;
void ntt48_apply(const ntt48_plan &, const void *tables, core::limb *r, const core::limb *a, const void *storage,
                 void *work, team_view team = {}, size_t actual_an = 0) noexcept;
// count (1 .. ntt48_forward_max) short sides at once, b[j] into storage[j], each bit-identical to ntt48_forward's; a
// Flat plan on a team: its ranks claim the count x np (prime, side) forwards (no idle ranks between one side's rounds of
// primes and the next's). Work as one forward's.
void ntt48_forward_n(const ntt48_plan &, const void *tables, void *const *storage, const core::limb *const *b,
                     unsigned count, void *work, team_view team = {}) noexcept;

// The two-term dot (libsbn v3's MAC2, the Flat recipe's fourth kind): a linear Flat plan of np primes whose CRT range
// holds twice the product's terms (the widest such trunk); width > 1: on up to that many ranks of a team (each rank
// a work span; the primes' products, then the emit's chunks, claimed by the ranks as a Flat product's on a team).
// Unsupported where none fits.
status ntt48_query_mac(size_t an, size_t bn, unsigned np, ntt48_plan &, unsigned width = 1, bool bailey = false) noexcept;
// The same on the Flat or Bailey ring of the smallest 2^l slots with c >= min_ring limbs (min_ring >= an, bn):
// (a0 b0 + a1 b1) mod (2^(64c) - 1).
status ntt48_query_mac_ring(size_t an, size_t bn, size_t min_ring, unsigned np, ntt48_plan &, unsigned width = 1,
                            bool bailey = false) noexcept;
// r[0 .. an + bn) = a0 b0 + a1 b1 for the stored spectra s0, s1 of b0, b1 (ntt48_forward of this plan, bn limbs) and
// a0, a1 of an limbs; the sum below B^(an + bn). A ring plan's r: c = ntt48_ring_limbs limbs, the sum mod B^c - 1 (not
// necessarily canonical). Per prime both pointwise products summed, one inverse, one emit. r 64-byte aligned, disjoint
// from the operands and the work; work as an execution's.
void ntt48_mac(const ntt48_plan &, const void *tables, core::limb *r, const core::limb *a0, const void *s0,
               const core::limb *a1, const void *s1, void *work, team_view team = {}) noexcept;
// ntt48_forward_n of the count sides, then ntt48_mac(r, a0, storage[j0], a1, storage[j1]): the same results. On a team
// in one region: a free rank takes the dot's next prime product once both its sides' forwards of that prime are stored,
// else the next forward (the dot's sides first), so the products' rounds of 9 or 10 primes on 8 ranks fill with the
// other forwards; then the emit. No memory more than the forwards' and the dot's.
void ntt48_forward_mac(const ntt48_plan &, const void *tables, void *const *storage, const core::limb *const *b,
                       unsigned count, core::limb *r, const core::limb *a0, unsigned j0, const core::limb *a1,
                       unsigned j1, void *work, team_view team = {}) noexcept;
// Two stored sides + two independent MAC2 dots in one team region across up to 16 ranks (on 1 rank: sequential,
// ntt48_mac_pair_work_bytes == p.work_bytes).
uint64_t ntt48_mac_pair_work_bytes(const ntt48_plan &) noexcept;
void ntt48_forward_mac2(const ntt48_plan &, const void *tables, void *const storage[2], const core::limb *const b[2],
                        core::limb *r0, const core::limb *x00, unsigned j00, const core::limb *x01, unsigned j01,
                        core::limb *r1, const core::limb *x10, unsigned j10, const core::limb *x11, unsigned j11,
                        void *work, team_view team = {}) noexcept;
// 2x2 matrix composition by MAC2: forwards b[0..3] once, forwards each row of a[0..3] once (fused two-column row
// pointwise), and emits all four outputs r[0..3] in one team region across up to 16 ranks.
uint64_t ntt48_mac_mat_work_bytes(const ntt48_plan &) noexcept;
void ntt48_mac_mat(const ntt48_plan &, const void *tables, void *const s1[4], const core::limb *const b[4],
                   const core::limb *const a[4], core::limb *const r[4], void *work, team_view team = {}) noexcept;

}  // namespace sbn4::plan
