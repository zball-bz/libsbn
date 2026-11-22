// SPDX-License-Identifier: LGPL-3.0-or-later
// The parts of the planned exp (plan/fexp.cpp), log (plan/flog.cpp) and trig (plan/ftrig.cpp) share (docs/proofs/fp-exp.md
// 10-25, docs/proofs/fp-log.md 10-17, docs/proofs/fp-trig.md 11, 24): the reduction by prime logs (greedy over the
// relation table, Babai over a basis), the values cut to the run's limbs, the binary splitting of exp(u 2^-sb) and its
// chunks on a team, e's series and powers, the routed division, the tiny series. Internal to the plan layer (namespace
// fparts); the bodies in plan/fexp_parts.cpp, one copy (contract 03), the small helpers and the templates in four
// headers this one includes in order: plan/fexp_parts_run.hpp (switches, numbers, the run's sizes and context, the
// reductions, cut values, readings), plan/fexp_parts_bsplit.hpp (the binary splitting and its chunks),
// plan/fexp_parts_tree.hpp (the tree's choices on a team), plan/fexp_parts_chunks.hpp (the chunks' choices on a team);
// here the real ring's calls.
#pragma once
#include "common/algo.hpp"
#include "plan/fexp_parts_run.hpp"
#include "plan/fexp_parts_bsplit.hpp"
#include "plan/fexp_parts_tree.hpp"
#include "plan/fexp_parts_chunks.hpp"

namespace sbn4::plan {

namespace fparts {

// ---- the real ring's calls (plan/fexp_parts.cpp) ----
// One chunk: exp(u 2^-sb) = num / den to N terms (den = Q 2^(sb N), num = den + T) multiplied into up and dn (cut)
void chunk(ctx &c, const val &u, int64_t sb, uint64_t N, val &up, val &dn, int64_t tx = 0) noexcept;
// up *= the chunks' numerators, dn *= their denominators (a swapped chunk the other way): one after the other on one
// rank, in parts on a team (by the bound family's plan to depth Dend: the quote's)
void run_chunks(ctx &c, cspec *cs, int n, val &up, val &dn, int64_t Dend, const task_args *const *ta = nullptr,
                const task_args *const *tb = nullptr, int nta = 0) noexcept;
// the bound family's chunks (the quotes', docs/design/fp-team-tree.md 2.2): the top limb all ones in the split's pieces
// (the first with nf folded, its T tx_fold extra limbs), then (D, L) = (1, 1), (2, 2), (4, 4), ... below Dend; their
// (N, sb, u's limbs) alone (a deeper chunk's u is not read)
int bound_specs(int64_t Wd, int64_t Dend, const int *sp, int nsp, limb nf, int64_t tx_fold, cspec *cs) noexcept;
// the chunks' frame on w ranks past the run's buffers: the bound family's plan within no limit (a run plans its own
// chunks within the frame it has: a smaller frame, fewer forks)
inline int add_tasks(cspec *cs, int n, const task_args *const *ta, int nta) noexcept {   // (each N 1: present)
    for (int t = 0; t < nta && n < CHUNK_SPECS; ++t) cs[n++] = cspec{0, val{}, 0, 1, 0, 0, false, 0, ta[t]};
    return n;
}
template <class R>
uint64_t chunks_frame(const geo &g, const tuning &tu, unsigned w, int64_t Dend, const int *sp, int nsp, limb nf,
                      int64_t tx_fold, const task_args *const *ta = nullptr, int nta = 0, int *tie_k = nullptr) noexcept {
    if (w <= 1 || g.Wd < EXP_CHUNKS_PAR_MIN) return 0;
    cspec cs[CHUNK_SPECS];
    const int n = add_tasks(cs, bound_specs(g.Wd, Dend, sp, nsp, nf, tx_fold, cs), ta, nta);
    pplan P;
    slot_store<1024> sm;   // (shared by the scan's plans)
    const double est = tied_plan<R>(g, tu, cs, n, w, P, &sm, -1, tie_k);
    return est < 1e300 ? P.n[0].bytes : 0;
}
// the real ring's (exp, log: the team split, NFOLD folded) to depth Dend
uint64_t chunks_frame(const geo &g, const tuning &tu, unsigned w, int64_t Dend, const task_args *const *ta = nullptr,
                      int nta = 0, int *tie_k = nullptr) noexcept;
// the chunks a burst takes at most (the top limb's pieces and the doubling depths below B^-1)
int chunk_specs_max(int64_t Wd) noexcept;

// The top limb's chunks when f has no zero top limb (D0 = 0), by bit widths from its leading zeros z (0 when an integer
// part is folded in): piece i is u_i 2^-(d_i + w_i), u_i < 2^w_i, x_i < 2^-d_i, d_0 = z, the widths cut at the limb's
// end (measured from z = 0 2026-11-05, bench/runs/2026-11-05_exp_burst)
constexpr int TOP_SPLIT[] = {32, 32};
static_assert(TOP_SPLIT[0] + NFOLD_BITS <= 64 && (NFOLD >> NFOLD_BITS) == 0 && (NFOLD + 1) * 1.4427 < 64 * NFOLD_EXTRA,
              "fp exp: the folded integer part within the first chunk's word, its bounds");
#ifndef EXP_TEAM_SPLIT
#define EXP_TEAM_SPLIT 16, 16, 32   // (on a team: W8 -5 .. -8 %, W16 -10 .. -17 % against 32 + 32, 2026-11-06, fp-exp.md 25)
#endif
constexpr int TEAM_SPLIT[] = {EXP_TEAM_SPLIT};   // (the top limb's pieces on a team, exp's burst and log's top chunks)
static_assert(TEAM_SPLIT[0] + NFOLD_BITS <= 64, "fp exp: nf folds into the team split's first piece");
template <size_t K>
constexpr int nsplit(const int (&)[K]) noexcept { return int(K); }
// The top word t 2^-64 B^-D in the pieces of the split sp[0 .. nsp) (bit widths from t's leading zeros, cut at the word's
// end; nf, an integer part (D = 0), folded into the first piece): emit(u, sb, db, folded) for each nonzero piece, the
// chunk's argument u 2^-sb below 2^-db (folded: below nf + 1, db = -bitw(nf)) (fp-exp.md 18, fp-log.md 12, fp-trig.md 11)
template <class F>
void top_pieces(limb t, limb nf, int64_t D, const int *sp, int nsp, F &&emit) noexcept {
    int64_t d = nf || !t ? 0 : __builtin_clzll(t);
    for (int si = 0; si < nsp; ++si) {
        const int w = int(sbn4::algo::min<int64_t>(sp[si], 64 - d));
        if (w <= 0) break;
        const limb ui = (t >> (64 - d - w)) & (w == 64 ? ~limb(0) : (limb(1) << w) - 1);
        if (d == 0 && nf) emit(ui | nf << w, int64_t(w), -int64_t(bitw(nf)), true);
        else if (ui) emit(ui, 64 * D + d + w, 64 * D + d, false);
        d += w;
    }
}
// The burst's chunks of f (Wd fraction limbs, f < B^-D0; nf an integer part folded into the top piece, D0 = 0 then):
// (D, L) = (D0, max(D0, 1)), the top limb (D = 0) in the split's pieces, then L = D (doubling), while D < Wd, D < Dend
// and fewer than J; appended to cs[n ..] (the folded piece's T tx_fold extra limbs; swap: the factors' inverse) with
// their costs at cap; z0: f's limbs from z0 up consumed; returns the depth reached (the rest below B^-D)
int64_t burst_specs(limb *f, int64_t Wd, limb nf, int64_t D0, int J, int64_t Dend, const int *sp, int nsp, int64_t tx_fold,
                    bool swap, int64_t cap, cspec *cs, int &n, int64_t &z0) noexcept;
// e = (Q + T) / Q, the series of exp(1) to N(0) terms at Wd: num into cs, den into cd
void econst(ctx &c, int64_t Wd, val &num, val &den) noexcept;


// rq, c.b.div = A / Bd within B^(A.e - Bd.e + 1 - kq) (kq quotient limbs; A.e, Bd.e the tops) on the fp route: as it is
// where the frame has its room, else at the plan's kq_plan >= kq with Bd padded below to g.cap limbs (quoted: section 15)
status divide(ctx &c, fxr &rq, const val &A, val &Bd, int64_t kq, int64_t kq_plan) noexcept;
// up = up e^n (n > NFOLD), e = num / den by its series at Wd: one division and its powers, left to right below the top
// bit (on the chunk buffers cn, cs; docs/proofs/fp-exp.md 18)
status epow(ctx &c, int64_t Wd, limb n, val &up) noexcept;
status epow_value(ctx &c, int64_t Wd, limb n, val &R) noexcept;
// task_time on the real ring (its tree's forks where forks), for traces
double task_time_real(const geo &g, const tuning &tu, const task_args &a, unsigned w, bool ld, unsigned busy, bool forks) noexcept;   // R = e^n (in c.b.cs; cn, cd, ar, lx, lt, div used)

// The tiny arguments' cubic above the S tier, the one plan-level copy (expm1, log1p: tiny_series below; sin, tan, atan,
// asin and atan2's small angle: ftrig_sct.inc's tiny3; docs/proofs/fp-exp.md 14, fp-log.md 14, fp-trig.md 16): z = x + sq
// x^2 / 2 + (plus ? x^3 : -x^3) / d3 (sq -1, 0 or 1) for tiny x (|x| < 1, x.e - L2 <= k) on grid G = L2 - 1 by integers:
// acc (n + 2 limbs, n = x.e - G + 1) takes |x|, then the terms' magnitudes added or subtracted by their signs against
// x's (x^2 / 2 < |x| / 2: no borrow out); the products exact on the slot (c.b.prod, 2 nt limbs) with x cut to its top nt
// = min(n_x, k + 3) limbs (relative B^-(k + 2) of terms below |x|^2); X2 (m2 limbs) takes x^2's top m2 = min(2 nt,
// 3 x.e - G + 1) limbs, X3 (n + 1 limbs; it may be X2, consumed by then) x^3 / d3 on grid G (div1); then cut to L2
// (floor), at most k limbs, x's sign
fxr tiny_cubic(ctx &c, limb *z, const fx &x, int64_t L2, int64_t k, int sq, limb d3, bool plus, limb *acc, limb *X2,
               limb *X3) noexcept;
// expm1 (L1p false) and log1p (true) for tiny x (core::fp::expm1_tiny, fp::log1p_tiny on grid L2: |x| < 2^-z, 4 z >= -64
// L2 + 8): x + x^2 / 2 + x^3 / 6, resp. x - x^2 / 2 + x^3 / 3, by tiny_cubic on v (acc, then X2 and X3 after it)
template <bool L1p>
fxr tiny_series(ctx &c, limb *z, const fx &x, int64_t L2, int64_t k) noexcept {
    const int64_t n = x.e - (L2 - 1) + 1;
    return tiny_cubic(c, z, x, L2, k, L1p ? -1 : 1, L1p ? 3 : 6, true, c.b.v, c.b.v + (n + 2), c.b.v + (n + 2));
}

}  // namespace fparts

}  // namespace sbn4::plan
