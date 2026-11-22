// SPDX-License-Identifier: LGPL-3.0-or-later
// exp and expm1 above the S tier (plan/fexp.hpp; docs/proofs/fp-exp.md sections 10-24).
#include "common/algo.hpp"
#include "gen/entries.hpp"
#include "common/query_count.hpp"
#include "plan/fexp_parts.hpp"

namespace sbn4::plan {

using namespace fparts;   // (plan/fexp_parts.hpp)

namespace {

// P = prod_{j >= 1} p_j^e_j (e_j >= 0) into P (returns its limbs): one squaring per exponent bit, then the odd-subset
// product by words (FLINT's vector exponentiation; the table's 3 .. 41 within one word, a basis's primes in words of
// as many as fit)
int64_t prime_power(ctx &c, limb *P, const int64_t *e, const logsrc &src) noexcept {
    int64_t mx = 0;
    for (int j = 1; j < src.n; ++j) mx = e[j] > mx ? e[j] : mx;
    P[0] = 1;
    int64_t n = 1;
    if (!mx) return 1;
    for (int b = 63 - __builtin_clzll(uint64_t(mx)); b >= 0; --b) {
        if (n > 1 || P[0] > 1) {
            mulx(c, c.b.prod, P, n, P, n);
            n *= 2;
            while (n > 1 && !c.b.prod[n - 1]) --n;
            std::memcpy(P, c.b.prod, size_t(n) * 8);
        }
        limb m = 1;
        auto flush = [&] {
            if (m > 1) {
                const limb cy = core::mul_1(P, P, size_t(n), m);
                if (cy) P[n++] = cy;
            }
            m = 1;
        };
        for (int j = 1; j < src.n; ++j)
            if (e[j] >> b & 1) {
                const u128 mp = u128(m) * src.primes[j];
                if (mp >> 64) flush();
                m *= src.primes[j];
            }
        flush();
    }
    return n;
}
// The sinh series' terms for f < 2^-R at Wd limbs: the smallest N with (N + 1) 2R + lg((2N + 1)!) >= 64 Wd + 3
int sinh_terms(int64_t R, int64_t Wd) noexcept {
    int N = 1;
    double lf = 0;
    for (;; ++N) {
        lf += std::log2(double(2 * N)) + std::log2(double(2 * N + 1));
        if (double(N + 1) * 2.0 * double(R) + lf >= 64.0 * double(Wd) + 3) return N;
    }
}

// ---- sizes (limbs) from the plan's exp limbs k: the working limbs Wd = k + 2 (dioph, basis: W + 1 <= k + 2, one guard
// limb, docs/proofs/fp-exp.md 1, 10, 21; burst: k + 2 relative, 18) ----
geo geo_of(int64_t k, int method) noexcept {
    geo g;
    g.k = k;
    g.method = method;
    g.Wd = k + 2;
    g.cap = g.Wd + 3;    // a cut value's limbs at most (the bit-burst's values, the products' accumulators)
    if (method == M_DIOPH) {
        g.WF = k + 3;    // x's fraction limbs (t's top Wd + 1 of them)
        g.pm = g.Wd + 2;   // P and Q: below 2^(64 Wd) together (the weight bound)
        g.ws = int64_t(MMAX + 5) * (g.Wd + 3) + 8;
    } else if (method == M_BASIS) {   // (the reduction's as dioph's, P Q within the weight cap; the series' as burst's)
        g.WF = k + 3;
        g.pm = sbn4::min<int64_t>(g.Wd, fp_exp_basis_wcap / 64) + 2;
        const int64_t Ds = burst_stop(g.Wd);
        g.ws = Ds >= g.Wd ? 1 : int64_t(blocks_of(sinh_terms(64 * Ds, g.Wd)) + 5) * (g.Wd + 3) + 8;
    } else if (method == M_LEAN) {   // (burst to the end: no series; the binary splitting right first)
        g.lean = true;
        g.WF = g.Wd;
        g.pm = 1;
        g.ws = 1;
        g.arena = arena_of(g.Wd, g.cap, true, true);
        return g;
    } else {
        g.WF = g.Wd;     // f = frac(|x|) at Wd limbs
        g.pm = 1;
        const int64_t Ds = burst_stop(g.Wd);   // (the rest below B^-Ds: its series' blocks)
        g.ws = Ds >= g.Wd ? 1 : int64_t(blocks_of(sinh_terms(64 * Ds, g.Wd)) + 5) * (g.Wd + 3) + 8;
    }
    g.arena = arena_of(g.Wd, g.cap);
    g.arena_leaf = arena_of(g.Wd, g.cap, true, true);   // (the leaf parts on a team)
    g.table = arena_table_of(g.Wd, g.cap);              // (a part of one chunk on a team: the table kept, chunk_tq)
    g.arena_fork = arena_of(g.Wd, g.cap, false, false, false);   // (a forked node's: the chunk's table)
    g.arena_fork_leaf = arena_of(g.Wd, g.cap, true, false, false);
    return g;
}
template <class F>
void layout(const geo &g, F &&take) noexcept {   // every buffer once, in order (the quote sums the same takes)
    if (g.method == M_LEAN) {   // (section 26: what the divisions keep, then the chunks' region, chunk_layout)
        take(&bufs::T, g.WF + 1);
        take(&bufs::NUM, g.cap + 2), take(&bufs::DEN, g.cap + 2);
        take(&bufs::div, g.cap + 8);
        take(&bufs::cd, g.cap + 2), take(&bufs::cs, g.cap + 2);   // (e's denominator and numerator in epow's division)
        for (limb *bufs::*f : {&bufs::t, &bufs::acc, &bufs::y, &bufs::s, &bufs::sh, &bufs::q, &bufs::root, &bufs::v})
            take(f, 1);
        take(&bufs::ws, g.ws), take(&bufs::P, g.pm), take(&bufs::Q, g.pm);
        return;
    }
    const bool d = g.method != M_BURST;           // (dioph, basis: the reduction's buffers)
    take(&bufs::T, g.WF + 1);                     // T: |x| B^WF (one integer limb)
    take(&bufs::t, d || g.method == M_BURST ? g.WF : 1);   // t: dioph's reduced argument; burst: the rest's series' f
    take(&bufs::acc, d ? g.Wd + 2 : 1);           // acc: its residual
    take(&bufs::y, g.Wd + 3);                     // y
    take(&bufs::ws, g.ws);                        // ws (series_rect)
    take(&bufs::s, g.Wd + 4), take(&bufs::sh, g.Wd + 4), take(&bufs::q, g.Wd + 4);   // s, sh, q
    take(&bufs::root, g.Wd + 8);                  // root
    take(&bufs::prod, 2 * g.cap + 2);             // prod: the slot's output room
    take(&bufs::P, g.pm), take(&bufs::Q, g.pm);   // P, Q
    take(&bufs::ar, g.arena);                     // ar: the power table and the pending left values
    take(&bufs::lx, leaf_limbs(g)), take(&bufs::lt, leaf_limbs(g));   // lx, lt
    take(&bufs::cn, g.cap + 2), take(&bufs::cd, g.cap + 2), take(&bufs::cs, g.cap + 2);   // cn, cd, cs: a chunk's T and
                                                                                            // Q, its numerator (e's)
    take(&bufs::NUM, g.cap + 2), take(&bufs::DEN, g.cap + 2);   // NUM, DEN
    take(&bufs::div, g.cap + 8);                  // div: the quotient
    take(&bufs::v, 3 * g.cap + 16);               // v: expm1's exp (w), the tiny path's x^2 and x^3
}
// lean (section 26): the chunks' buffers in one region after the others, each at a 64-byte boundary; the divisions
// release it (fparts::divide) and take it again at the same place
constexpr uint64_t up64(uint64_t b) noexcept { return (b + 63) & ~uint64_t(63); }
template <class F>
void chunk_layout(const geo &g, F &&carve) noexcept {
    carve(&bufs::prod, 2 * g.cap + 2);
    carve(&bufs::ar, g.arena);
    carve(&bufs::lx, leaf_limbs(g)), carve(&bufs::lt, leaf_limbs(g));
    carve(&bufs::cn, g.cap + 2);
}
uint64_t chunk_region(const geo &g) noexcept {
    if (g.method != M_LEAN) return 0;
    uint64_t b = 0;
    chunk_layout(g, [&](limb *bufs::*, int64_t n) { b += up64(uint64_t(n) * 8); });
    return b;
}
// the buffers but the chunks' region; own_bytes: all of them
uint64_t long_bytes(const geo &g) noexcept {
    uint64_t b = 0;
    layout(g, [&](limb *bufs::*, int64_t n) { b += take_bytes(uint64_t(n) * 8); });
    return b;
}
uint64_t own_bytes(const geo &g) noexcept {
    const uint64_t r = chunk_region(g);
    return long_bytes(g) + (r ? take_bytes(r) : 0);
}
bufs take_bufs(const exec &e, const geo &g, frame::mark &chunk_at) noexcept {
    bufs b{};
    layout(g, [&](limb *bufs::*f, int64_t n) { b.*f = e.stack.take<limb>(size_t(n)); });
    chunk_at = e.stack.save();
    if (const uint64_t r = chunk_region(g)) {
        auto *p = static_cast<uint8_t *>(e.stack.take(size_t(r), 64));
        chunk_layout(g, [&](limb *bufs::*f, int64_t n) {
            b.*f = reinterpret_cast<limb *>(p);
            p += up64(uint64_t(n) * 8);
        });
    }
    return b;
}

int lead_zeros(const limb *f, int64_t Wd) noexcept {   // f's leading zero bits (Wd limbs; 64 Wd for zero)
    int64_t z = 0, i = Wd - 1;
    while (i >= 0 && !f[i]) --i, z += 64;
    if (i >= 0) z += __builtin_clzll(f[i]);
    return int(z < 64 * Wd ? z : 64 * Wd);
}
// Chunks of f (Wd limbs, f < B^-D0): (D, L) = (D0, max(D0, 1)) (D0 = 0: the top limb by TOP_SPLIT), then L = D
// (doubling), while D < Dend and fewer than J; each exp(u B^-(D + L)) = num / den multiplied into up and dn; f's
// consumed limbs zeroed; returns the depth reached (the rest below B^-D). nf (<= NFOLD): an integer part folded into
// the top limb's first chunk (u = nf 2^w + its bits, x < nf + 1; D0 is then 0)
int64_t burst(ctx &c, limb *f, int64_t Wd, int64_t D0, int J, int64_t Dend, val &up, val &dn, limb nf = 0,
              const task_args *E = nullptr, task_args *S = nullptr, const task_args *Eb = nullptr,
              const task_args *Sb = nullptr) noexcept {
    cspec cs[CHUNK_SPECS];   // (the chunks first, then run: one after the other, or in parts of the team, section 25)
    int n = 0;
    int64_t z0 = Wd;         // (f's limbs from z0 up are consumed: zeroed after the run)
    const bool team = !c.serial && c.e->team.t && c.e->team.width >= 2 && Wd >= EXP_CHUNKS_PAR_MIN;   // (more pieces on a team: the
    const int64_t D = burst_specs(f, Wd, nf, D0, J, Dend, team ? TEAM_SPLIT : TOP_SPLIT,          // first one's weight
                                  team ? nsplit(TEAM_SPLIT) : nsplit(TOP_SPLIT), NFOLD_EXTRA, false,   // bounds the parts)
                                  c.g.cap, cs, n, z0);
    SBN4_INVARIANT(n <= chunk_specs_max(Wd), "fp exp: the chunks within the quote's");
    const task_args *ta[2], *tb[2];
    int nta = 0;
    if (E) ta[nta] = E, tb[nta++] = Eb;
    if (S) {   // (the rest's series on f below the burst's limbs, a copy in t: the chunks read f as they run)
        limb *r = c.b.t;
        for (int64_t i = 0; i < Wd; ++i) r[i] = i < z0 ? f[i] : 0;
        const int R = lead_zeros(r, Wd);
        if (R < 64 * Wd) {   // (else its factor is 1)
            S->f = r, S->sN = sinh_terms(R, Wd), S->sm = blocks_of(S->sN), S->sR = R;
            ta[nta] = S, tb[nta++] = Sb;
        }
    }
    run_chunks(c, cs, n, up, dn, Dend, ta, tb, nta);
    for (int64_t i = z0; i < Wd; ++i) f[i] = 0;
    return D;
}

// y (Wd + 1 limbs) = exp(f), f (Wd limbs) < 2^-R, R >= 64 ... (f's top limb zero)
status exp_sinh(ctx &c, const limb *f, int64_t Wd, limb *y) noexcept {
    const int R = lead_zeros(f, Wd);
    for (int64_t i = 0; i <= Wd; ++i) y[i] = 0;
    y[Wd] = 1;
    if (R >= 64 * Wd) return ok_status();
    limb *s = c.b.s, *sh = c.b.sh, *q = c.b.q;
    hmul(c, s, f, f, Wd);   // s = f^2 < 2^-2R
    const int N = sinh_terms(R, Wd), m = blocks_of(N);
    limb *Sg = c.b.root;   // (the root's buffer first holds the series)
    xp::series_rect(s, Wd, 2 * R, N, m, Sg, c.b.ws, [&](limb *r, const limb *a, const limb *b, int64_t n) {
        hmul(c, r, a, b, n); }, [](int k) { return limb(2 * k + 2) * limb(2 * k + 3); });
    // sinh = f S = f + f (S - 1)
    hmul(c, sh, f, Sg, Wd);
    {
        unsigned long long cy = 0;
        for (int64_t i = 0; i < Wd; ++i) sh[i] = __builtin_addcll(sh[i], f[i], cy, &cy);
        // (sinh < 1: no carry out)
    }
    // q = 1 + sinh^2 (Wd + 1 limbs), root = sqrt(q) at Wd fraction limbs: as it is where the frame has its room, else
    // at the plan's shape (q padded below to c.g.Wd + 1 limbs, root at c.g.Wd fraction limbs; quoted, section 15: the
    // fp routes' needs are not monotone in the shape)
    hmul(c, q, sh, sh, Wd);
    q[Wd] = 1;
    fxr rs;
    status st = fp_sqrt_call(*c.e, rs, c.b.root, fx{q, 1, uint64_t(Wd + 1)}, -64 * Wd + 2, *c.tu);
    if (st.c == code::insufficient && Wd < c.g.Wd) {   // (a failed call took nothing and wrote nothing)
        const int64_t d = c.g.Wd - Wd;
        std::memmove(q + d, q, size_t(Wd + 1) * 8);
        for (int64_t i = 0; i < d; ++i) q[i] = 0;
        st = fp_sqrt_call(*c.e, rs, c.b.root, fx{q, 1, uint64_t(c.g.Wd + 1)}, -64 * c.g.Wd + 2, *c.tu);
    }
    if (!st.ok()) return st;
    // y = root + sinh (root in [1, 2) on grid -Wd, or -c.g.Wd padded: its limbs below -Wd dropped)
    const int64_t nr = fp::len(rs.ns), gr = rs.e - nr;
    for (int64_t i = 0; i <= Wd; ++i) y[i] = 0;
    for (int64_t i = 0; i < nr; ++i) {
        const int64_t at = gr + Wd + i;
        if (at >= 0 && at <= Wd) y[at] = c.b.root[i];
    }
    unsigned long long cy = 0;
    for (int64_t i = 0; i < Wd; ++i) y[i] = __builtin_addcll(y[i], sh[i], cy, &cy);
    y[Wd] += cy;
    return ok_status();
}

// The bit-burst chunks before the series, by W (measured on this code 2026-11-04, bench/runs/2026-11-04_exp_large
// README 3: none to 1120 limbs, 2 to 1360, then 3; 4 never ahead to 4000)
int chunks_of(int64_t W) noexcept { return W <= 1120 ? 0 : W <= 1360 ? 2 : 3; }

// ---- exp(x) on grid L2 at k limbs by the dioph method into z (docs/proofs/fp-exp.md 10; with a basis, 21-23: its
// logs, Babai's reduction, the chunks from the residual's depth to burst_stop) ----
status dioph_exp(ctx &c, limb *z, const fx &x, int64_t L2, int64_t k, fxr &out, const fp_exp_basis *bs) noexcept {
    const geo &g = c.g;
    const logsrc src = bs ? basis_src(*bs) : table_src();
    const bool neg = x.ns & fp::sign_bit;
    const int64_t WF = k + 3;
    xp::scaled(c.b.T, x, WF);
    const int64_t q = xp::reduce_log2(c.b.T, c.b.t, src.row(0) + (src.L - WF), WF, neg);
    const int64_t s = q - 64 * L2;
    if (s < -1) {
        out = fxr{0, 0};
        return ok_status();
    }
    const int64_t W = (s + 12 + 63) / 64, Wd = W + 1;
    SBN4_INVARIANT(Wd <= g.Wd, "fp exp: W within the plan's");
    // (W below the plan's: expm1 at exp's limbs, exp_top one or more limbs high)
    const int J = bs ? 64 : chunks_of(W);
    c.cut = Wd + 3;
    const limb *tw = c.b.t + (WF - Wd);
    int64_t cr[PMAX] = {};
    bool tneg;   // t' = -acc (exp(t') = 1 / exp(acc))
    if (bs) {
        babai(*bs, tw, Wd, double(sbn4::min<int64_t>(64 * Wd, fp_exp_basis_wcap)), cr);
        dot(c.b.acc, tw, Wd, cr, src);
        tneg = negate_if(c.b.acc, Wd);
    } else {
        tneg = reduce_primes(tw, Wd, cr, c.b.acc, 64.0 * double(Wd));
    }
    // NUM = P prod num_j y, DEN = Q prod den_j: exp(|t'|)'s parts on DEN's side for a negative t'
    int64_t ep[PMAX] = {}, eq[PMAX] = {};
    for (int j = 1; j < src.n; ++j) (cr[j] > 0 ? ep : eq)[j] = cr[j] > 0 ? cr[j] : -cr[j];
    const int64_t pn = prime_power(c, c.b.P, ep, src), qn = prime_power(c, c.b.Q, eq, src);
    val NUM{c.b.NUM, pn, 0}, DEN{c.b.DEN, qn, 0};
    std::memcpy(NUM.p, c.b.P, size_t(pn) * 8);
    std::memcpy(DEN.p, c.b.Q, size_t(qn) * 8);
    val &up = tneg ? DEN : NUM, &dn = tneg ? NUM : DEN;
    if (J > 0) (void)burst(c, c.b.acc, Wd, lead_zeros(c.b.acc, Wd) / 64, J, bs ? burst_stop(Wd) : Wd, up, dn);
    status st = exp_sinh(c, c.b.acc, Wd, c.b.y);
    if (!st.ok()) return st;
    {
        val Y{c.b.y, Wd + 1, -Wd};
        trim(Y);
        vmul(c, up, up, Y);
    }
    // Yq = NUM / DEN within B^(top - Wd - 2) relative; DEN padded to cap limbs below (the quoted shape)
    if (DEN.n < g.cap) {
        const int64_t d = g.cap - DEN.n;
        std::memmove(DEN.p + d, DEN.p, size_t(DEN.n) * 8);
        for (int64_t i = 0; i < d; ++i) DEN.p[i] = 0;
        DEN.n = g.cap, DEN.e -= d;
    }
    // (as it is where the frame has its room, else at the plan's quotient limbs g.Wd + 2: quoted, section 15)
    const fx A{NUM.p, NUM.e + NUM.n, uint64_t(NUM.n)}, Bd{DEN.p, DEN.e + DEN.n, uint64_t(DEN.n)};
    fxr rq;
    st = fp_div_call(*c.e, rq, c.b.div, A, Bd, 64 * (A.e - Bd.e + 1 - (Wd + 2)) + 2, *c.tu);
    if (st.c == code::insufficient && Wd < g.Wd)
        st = fp_div_call(*c.e, rq, c.b.div, A, Bd, 64 * (A.e - Bd.e + 1 - (g.Wd + 2)) + 2, *c.tu);
    if (!st.ok()) return st;
    // y (W + 1 limbs) = floor(Yq 2^(q... c_0) B^W): Yq = div B^(rq.e - n), shifted by 64 (rq.e - n + W) + c_0 bits
    const int64_t nq = fp::len(rq.ns);
    const int64_t shb = 64 * (rq.e - nq + W) + cr[0];
    limb *y = c.b.y;
    for (int64_t i = 0; i <= W; ++i) {   // y[i] = bits [64 i, 64 i + 64) of div 2^shb
        const int64_t lo = 64 * i - shb;   // div's bit position of y[i]'s bit 0
        const int64_t li = lo >= 0 ? lo >> 6 : -((-lo + 63) >> 6);
        const unsigned bb = unsigned(lo - 64 * li);
        const limb a0 = li >= 0 && li < nq ? c.b.div[li] : 0, a1 = li + 1 >= 0 && li + 1 < nq ? c.b.div[li + 1] : 0;
        y[i] = bb ? (a0 >> bb) | (a1 << (64 - bb)) : a0;
    }
    out = xp::exp_cut(z, y, W, s, L2, k);
    return ok_status();
}


// ---- exp(x) on grid L2 at k limbs above the prime logs: e^n exp(f), n = floor(|x|), f = |x| - n, exp(-|x|) =
// 1 / exp(|x|); exp(f) by chunks from depth 0 and the sinh series of the rest (docs/proofs/fp-exp.md 18, 19) ----
// the bound family's tasks (docs/design/fp-team-tree.md 3f): e^n of a 35-bit n (p(n)'s exp(C)), the rest's series
// below B^-Dend (its most terms); the quote's and the run's bound family's (the same plan)
void bound_tasks(const geo &g, int64_t Dend, task_args &E, task_args &S) noexcept {
    E = task_args{1, (limb(1) << 34) + 0x2aaaaaaa, g.Wd, 0, 0, 0, nullptr, bufs{}, nullptr};
    const int sN = sinh_terms(64 * Dend, g.Wd);
    S = task_args{2, 0, g.Wd, sN, blocks_of(sN), 64 * Dend, nullptr, bufs{}, nullptr};
}
// the tasks in the parts where they repay the planner: their time on all w ranks (e's series unforked) at least
// TASKS_REPAY times its (EXP_PLAN_NS per chunk and level, three plans: the run's own, the bound family's, the
// tasks-first rest)
constexpr double TASKS_REPAY = 10;
bool tasks_repay(const geo &g, const tuning &tu, const task_args *E, const task_args &S, unsigned w) noexcept {
    double t = task_time_real(g, tu, S, w, false, w, false);
    if (E) t += task_time_real(g, tu, *E, w, false, w, false);
    const double plan = 3 * double(chunk_specs_max(g.Wd) + 2) * (std::log2(double(w)) + 1) * EXP_PLAN_NS;
    return t >= TASKS_REPAY * plan;
}
status burst_exp(ctx &c, limb *z, const fx &x, int64_t L2, int64_t k, fxr &out) noexcept {
    const int64_t Wd = k + 2;
    SBN4_INVARIANT(Wd <= c.g.Wd, "fp exp: the limbs within the plan's");
    c.cut = Wd + 3;
    const bool neg = x.ns & fp::sign_bit;
    limb *f = c.b.T;
    xp::scaled(f, x, Wd);   // |x| B^Wd: f its Wd fraction limbs, n the integer limb
    const limb n = f[Wd];
    val NUM{c.b.NUM, 1, 0}, DEN{c.b.DEN, 1, 0};
    NUM.p[0] = DEN.p[0] = 1;
    val &up = neg ? DEN : NUM, &dn = neg ? NUM : DEN;
    const int64_t Dend = c.serial ? Wd : team_stop(burst_stop(Wd), Wd, *c.e, EXP_TEAM_STOP);   // (lean: to the end)
#ifdef EXP_FORK_TRACE
    const double ph0 = fparts::fork_now();
#endif
    status st = ok_status();
    const bool team = !c.serial && c.e->team.t && c.e->team.width >= 2 && Wd >= EXP_CHUNKS_PAR_MIN;
    task_args E{1, n, Wd, 0, 0, 0, nullptr, c.b, nullptr}, S{2, 0, Wd, 0, 0, 0, nullptr, c.b, &exp_sinh}, Eb, Sb;
    if (team && EXP_TASKS && Dend < Wd) {   // (the quote's task arguments: the bound family's)
        bound_tasks(c.g, Dend, Eb, Sb);
        Eb.run = Sb.run = c.b, Sb.series = &exp_sinh;
    }
    if (team && EXP_TASKS && Dend < Wd && tasks_repay(c.g, *c.tu, n > NFOLD ? &Eb : nullptr, Sb, c.e->team.width)) {
        // (e^n and the rest's series as tasks in the chunks' parts, docs/design/fp-team-tree.md 3f)
        (void)burst(c, f, Wd, lead_zeros(f, Wd) / 64, 64, Dend, up, dn, n <= NFOLD ? n : 0, n > NFOLD ? &E : nullptr, &S,
                    &Eb, &Sb);
    } else {
#ifdef EXP_FORK_TRACE
        const unsigned tw = c.e->team.t ? c.e->team.width : 1u;
        auto pred = [&](const task_args &a) {   // (the tasks' model on all ranks, unloaded: its calibration)
            return task_time_real(c.g, *c.tu, a, tw, false, c.busy, tw > 1 && !c.serial);
        };
        const double t0 = fparts::fork_now();
#endif
        if (n > NFOLD) {   // e^n (n <= NFOLD: in the top chunk)
            st = epow(c, Wd, n, up);
            if (!st.ok()) return st;
        }
#ifdef EXP_FORK_TRACE
        const double t1 = fparts::fork_now();
#endif
        (void)burst(c, f, Wd, lead_zeros(f, Wd) / 64, 64, Dend, up, dn, n <= NFOLD ? n : 0);
#ifdef EXP_FORK_TRACE
        const double t2 = fparts::fork_now();
#endif
        if (!c.serial) {
            st = exp_sinh(c, f, Wd, c.b.y);
            if (!st.ok()) return st;
            val Y{c.b.y, Wd + 1, -Wd};
            trim(Y);
            vmul(c, up, up, Y);
        }
#ifdef EXP_FORK_TRACE
        {
            const double t3 = fparts::fork_now();
            const int R = lead_zeros(f, Wd), sN = R < 64 * Wd ? sinh_terms(R, Wd) : 1;
            task_args E{1, n > NFOLD ? n : 16, Wd, 0, 0, 0, nullptr, c.b, nullptr}, S{2, 0, Wd, sN, blocks_of(sN), R, nullptr, c.b, nullptr};
            std::fprintf(stderr, "cal w %u: e^n pred %.3f took %.3f ms; burst %.3f ms; rest (N %d m %d) pred %.3f took %.3f ms\n", tw,
                         pred(E) / 1e6, (t1 - t0) / 1e6, (t2 - t1) / 1e6, S.sN, S.sm, pred(S) / 1e6, (t3 - t2) / 1e6);
        }
#endif
    }
#ifdef EXP_FORK_TRACE
    const double ph2 = fparts::fork_now();
#endif
    // exp(x) = NUM / DEN within 4 B^(L2 - 1) (as it is: on grid L2 - 1; the plan's shape below it), then cut to L2
    fxr rq;
    st = divide(c, rq, NUM, DEN, NUM.e + NUM.n - (DEN.e + DEN.n) + 2 - L2, c.g.k + 3);
    if (!st.ok()) return st;
#ifdef EXP_FORK_TRACE
    std::fprintf(stderr, "phases: Wd %lld Dend %lld (burst_stop %lld) n %llu: e^n + burst + rest %.3f ms, divide %.3f ms\n",
                 (long long)Wd, (long long)Dend, (long long)burst_stop(Wd), (unsigned long long)n, (ph2 - ph0) / 1e6,
                 (fparts::fork_now() - ph2) / 1e6);
#endif
    const int64_t nq = fp::len(rq.ns), G = rq.e - nq, nz = rq.e - L2;
    if (!nq || nz <= 0) {
        out = fxr{0, 0};
        return ok_status();
    }
    if (nz > k) {   // (exp(x) < B^(L2 + k): within the errors of B^(L2 + k))
        for (int64_t i = 0; i < k; ++i) z[i] = ~limb(0);
        out = fxr{L2 + k, uint64_t(k)};
        return ok_status();
    }
    std::memcpy(z, c.b.div + (L2 - G), size_t(nz) * 8);
    out = fxr{L2 + nz, uint64_t(nz)};
    return ok_status();
}

// expm1 from exp on grid L2 (ke limbs; w its value): w B^L2 - 1, cut to k limbs (core/fp/exp.cpp's tail)
fxr minus_one(limb *z, const limb *w, const fxr &r, int64_t L2, int64_t k, limb *v) noexcept {
    const int64_t nw = fp::len(r.ns), p1 = -L2;
    if (p1 < 0) {
        std::memcpy(z, w, size_t(nw) * 8);
        return fxr{r.e, uint64_t(nw)};
    }
    const int64_t nb = (nw > p1 + 1 ? nw : p1 + 1) + 1;
    for (int64_t i = 0; i < nb; ++i) v[i] = i < nw ? w[i] : 0;
    core::sub_1(v + p1, size_t(nb - p1), 1);
    const bool negv = v[nb - 1] >> 63;
    if (negv) {
        limb cc = 1;
        for (int64_t i = 0; i < nb; ++i) {
            const u128 d = u128(~v[i]) + cc;
            v[i] = limb(d);
            cc = limb(d >> 64);
        }
    }
    int64_t n = nb;
    while (n && !v[n - 1]) --n;
    if (!n) return fxr{0, 0};
    if (n > k) {
        for (int64_t i = 0; i < k; ++i) z[i] = ~limb(0);
        return fxr{L2 + k, uint64_t(k) | (negv ? fp::sign_bit : 0)};
    }
    std::memcpy(z, v, size_t(n) * 8);
    return fxr{L2 + n, uint64_t(n) | (negv ? fp::sign_bit : 0)};
}

// the products' and the fp routes' needs past the own buffers; fp_part (lean): the fp routes' (the divisions') apart;
// floor: the needs but the chunks' frame on a team (a frame from there up runs: the chunks plan within it,
// docs/design/fp-team-tree.md 2.2)
status needs(const geo &g, const mul_limits &rest, const tuning &tu, slot &S, mul_rule &rule,
             uint64_t &bytes, unsigned ntt_lean = 0, uint64_t *fp_part = nullptr, uint64_t *floor = nullptr,
             bool chunks = true, int *tie_k = nullptr) noexcept {
    rule = mul_rule{&tu, rest.threads ? rest.threads : 1u, false};
    rule.ntt_lean = uint8_t(ntt_lean);   // (the slot's L-tier products; the fp routes' by their limits)
    S = slot_of(size_t(g.cap), size_t(g.cap), rule);
    uint64_t b = slot_bytes(S), fb = 0;
    uint64_t &into = fp_part ? fb : b;
    status short_st = ok_status();   // (a part short of room: its quote counted, the other parts still asked)
    auto take = [&](status st, const fp_plan &f) {
        if (st.ok()) into = sbn4::max(into, f.frame_bytes);
        else if (st.c == code::insufficient) into = sbn4::max(into, st.needed), short_st = st, st = ok_status();
        return st;
    };
    fp_plan a{}, d{};
    if (g.method != M_BURST && g.method != M_LEAN) {   // (dioph, basis: the same run)
        for (int64_t kk : {g.Wd, g.Wd + 1}) {   // (W = k or k + 1: the run's sqrt at Wd + 1, the division at Wd + 2 limbs)
            status st = take(fp_sqrt_query(kk, kk, rest, a, tu), a);
            if (!st.ok()) return st;
            st = take(fp_div_query(kk + 1, g.cap, rest, d, tu), d);
            if (!st.ok()) return st;
        }
    } else {   // burst: the sqrt at Wd + 1 (lean: none), the result's quotient at k + 3, e's at cap + 1 (each over cap)
        status st = ok_status();
        if (g.method != M_LEAN) {
            st = take(fp_sqrt_query(g.Wd + 1, g.Wd + 1, rest, a, tu), a);
            if (!st.ok()) return st;
        }
        st = take(fp_div_query(g.k + 3, g.cap, rest, d, tu), d);
        if (!st.ok()) return st;
        if (g.cap + 1 != g.k + 3) {   // (the same division planned once: contract 05)
            st = take(fp_div_query(g.cap + 1, g.cap, rest, d, tu), d);
            if (!st.ok()) return st;
        }
    }
    if (floor) *floor = b;
    if (chunks && g.method != M_LEAN) {   // (lean: the chunks one after the other; else the chunks' plan on a team)
        const int64_t Dend = g.method == M_DIOPH ? g.Wd : g.method == M_BASIS ? burst_stop(g.Wd)
                                                     : team_stop(burst_stop(g.Wd), g.Wd, rule.threads, EXP_TEAM_STOP);
        task_args E, S;
        const task_args *ta[2];
        int nta = 0;
        if (g.method == M_BURST && rule.threads >= 2 && EXP_TASKS && Dend < g.Wd) {   // (the tasks' frames in the parts)
            bound_tasks(g, Dend, E, S);
            if (tasks_repay(g, tu, &E, S, rule.threads)) ta[nta++] = &E, ta[nta++] = &S;
        }
        b = sbn4::max(b, chunks_frame(g, tu, rule.threads, Dend, ta, nta, tie_k));
    }
    bytes = b;
    if (fp_part) *fp_part = fb;
    return short_st;
}
// lean's quote (section 26): the kept buffers, then the larger of the chunks' region with the slot's products and the
// divisions (which run where the region was)
uint64_t lean_quote(const geo &g, uint64_t slot_part, uint64_t fp_part) noexcept {
    return long_bytes(g) + sbn4::max(take_bytes(chunk_region(g)) + slot_part, fp_part);
}


// expm1's exp limbs on its grid: below 4 k / 3 + 3 where the tiny path does not apply (docs/proofs/fp-exp.md 14)
int64_t expm1_exp_limbs(int64_t k) noexcept { return (4 * k) / 3 + 3; }

// bk: the plan's basis limbs (0: none); bs the basis then
status run(const exec &e, fxr &out, limb *z, const fx &x, int64_t k, bool m1, const tuning &tu, const fp_exp_basis *bs,
           int64_t bk, bool lean = false, unsigned ntt_lean = 0, int tie_k = -1) noexcept {
    const int64_t top = m1 ? fp::expm1_top(x) : fp::exp_top(x), L2 = top - k;
    const bool tiny = m1 && fp::expm1_tiny(x, 64 * L2 + 2);
    const int64_t ke = m1 && !tiny ? fp::exp_top(x) - L2 : k;   // exp's limbs on the grid (expm1: may exceed k)
    const int64_t kp = m1 ? expm1_exp_limbs(k) : k, dmax = fp_exp_dioph_max();   // the plan's exp limbs
    SBN4_INVARIANT(!m1 || tiny || ke <= kp, "fp expm1: exp's limbs within the plan's");
    // dioph where the run's exp is within the prime logs (an expm1 plan above them quotes both, section 15); above,
    // the basis where the run's exp is within the plan's basis limbs (section 23)
    const bool dio = kp <= dmax || (m1 && !tiny && ke <= dmax);
    const bool bas = !dio && bk > 0 && ke <= bk;
    const geo g = dio ? geo_of(sbn4::min(kp, dmax), M_DIOPH)
                      : bas ? geo_of(sbn4::min(kp, bk), M_BASIS) : geo_of(kp, lean ? M_LEAN : M_BURST);
    if (e.stack.room(1) < own_bytes(g)) return insufficient(0, 0);
    frame_scope scope(e.stack);
    frame::mark chunk_at{};
    ctx c{&e, mul_rule{&tu, e.team.t ? e.team.width : 1u, false}, {}, &tu, take_bufs(e, g, chunk_at), g, g.cap};
    c.busy = e.team.t ? e.team.width : 1u;
    c.serial = g.method == M_LEAN;
    c.tie_k = g.method == M_BURST ? tie_k : -1;
    c.chunk_at = chunk_at;
    c.chunk_bytes = chunk_region(g);
    uint64_t pb = 0;
    const status nq = needs(g, mul_limits{0, c.rule.threads}, tu, c.S, c.rule, pb, c.serial ? ntt_lean : 0, nullptr,
                            nullptr, false);   // (the run's chunks plan within the frame it has)
    if (!nq.ok()) return nq;
    auto expo = [&](limb *zz, int64_t kk, fxr &r) {
        return dio ? dioph_exp(c, zz, x, L2, kk, r, nullptr)
                   : bas ? dioph_exp(c, zz, x, L2, kk, r, bs) : burst_exp(c, zz, x, L2, kk, r);
    };
    if (!m1) return expo(z, k, out);
    if (tiny) {
        out = tiny_series<false>(c, z, x, L2, k);
        return ok_status();
    }
    limb *w = c.b.v;
    fxr r{0, 0};
    if (ke > 0) {
        const status st = expo(w, ke, r);
        if (!st.ok()) return st;
    }
    out = minus_one(z, w, r, L2, k, c.b.div);
    return ok_status();
}

}  // namespace

int64_t fp_exp_dioph_max() noexcept { return tb::plog_limbs - 3; }
int64_t fp_exp_basis_kmax() noexcept { return BURST_MAX; }
int64_t fp_exp_kmax(bool m1) noexcept {
    if (!m1) return EXP_MAX;
    int64_t k = (3 * BURST_MAX) / 4;
    while (expm1_exp_limbs(k) > BURST_MAX) --k;
    return k;
}

status fp_exp_query(int64_t k, bool m1, const mul_limits &lim, fp_exp_plan &p, const tuning &tu,
                    const fp_exp_basis *basis) noexcept {
    SBN4_COUNT_QUERY_KEY(fp_exp, uint64_t(k), m1, lim.memory_bytes, lim.threads, &tu, basis);
    fp_exp_plan q{};
    q.k = k;
    q.m1 = m1;
    q.threads = lim.threads ? lim.threads : 1;
    // the S kernel where every argument of this k is in its tier (exp to exp_max_limbs, expm1 to expm1_s_every: 383);
    // expm1 above it to exp_max_limbs: the planned path quoted (a non-tiny |x| < 1 takes exp at up to floor(4 k / 3) + 2
    // limbs), the S kernel run where the argument's test holds (fp_exp_execute; docs/proofs/fp-exp.md 14)
    if (m1 ? core::fp::expm1_s_every(k) : k <= core::fp::exp_max_limbs) {
        q.method = uint8_t(fp_exp_method::s_kernel);
        p = q;
        return ok_status();
    }
    // expm1 runs exp at exp's own limbs on its grid (or the tiny path)
    if (k > fp_exp_kmax(m1)) {
        status r;
        r.c = code::unsupported;
        r.about = subject::size_limit;
        r.value = m1 ? spec::limit_fp_expm1_limbs.id : spec::limit_fp_exp_limbs.id;
        r.needed = uint64_t(k);
        r.limit = uint64_t(fp_exp_kmax(m1));
        return r;
    }
    const int64_t kk = m1 ? expm1_exp_limbs(k) : k, dmax = fp_exp_dioph_max();
    // the geometries a run may take: dioph within the prime logs; above them the basis within its limbs, else burst
    // (and dioph for an expm1 whose exp is within the prime logs on the grid, the basis for one within the basis)
    geo gs[3];
    int ng = 0;
    auto chunks_from_0 = [](int64_t Wd) {
        int J = 0;
        for (int64_t D = 0, L = 1, Ds = burst_stop(Wd); D < Wd && D < Ds; D += L, L = D) ++J;
        return uint8_t(J);
    };
    const int64_t bk = basis && basis->head->k > dmax ? basis->head->k : 0;
    if (kk <= dmax) {
        gs[ng++] = geo_of(kk, M_DIOPH);
        q.method = uint8_t(fp_exp_method::dioph);
        q.J = uint8_t(chunks_of(gs[0].Wd - 1));
    } else if (bk && kk <= bk) {
        gs[ng++] = geo_of(kk, M_BASIS);
        if (m1) gs[ng++] = geo_of(dmax, M_DIOPH);
        q.method = uint8_t(fp_exp_method::basis);
        q.J = chunks_from_0(gs[0].Wd);
        q.bk = kk, q.nb = uint8_t(basis->head->n);
    } else {
        gs[ng++] = geo_of(kk, M_BURST);
        if (m1) gs[ng++] = geo_of(dmax, M_DIOPH);
        if (m1 && bk) gs[ng++] = geo_of(bk, M_BASIS), q.bk = bk, q.nb = uint8_t(basis->head->n);
        q.method = uint8_t(fp_exp_method::burst);
        q.J = chunks_from_0(gs[0].Wd);
    }
    uint64_t own = 0;
    for (int i = 0; i < ng; ++i) own = sbn4::max(own, own_bytes(gs[i]));
    const bool short_room = lim.memory_bytes && lim.memory_bytes < own;
    const mul_limits rest{!lim.memory_bytes ? 0 : short_room ? 1 : lim.memory_bytes - own ? lim.memory_bytes - own : 1,
                                lim.threads};
    slot S;
    mul_rule rule;
    uint64_t bytes = 0;
    status r = ok_status();
    for (int i = 0; i < ng && (r.ok() || r.c == code::insufficient); ++i) {
        uint64_t b = 0;
        int tk = 0;
        const status ri = needs(gs[i], rest, tu, S, rule, b, 0, nullptr, nullptr, true, &tk);
        if (i == 0 && gs[0].method == M_BURST) q.tie_k = uint8_t(tk);
        bytes = sbn4::max(bytes, b);
        if (!ri.ok()) r = ri;
    }
    if (!r.ok() && r.c != code::insufficient) return r;
    if (short_room || !r.ok() || (lim.memory_bytes && lim.memory_bytes < own + bytes)) {
        // the ladder's next steps for a burst exp: lean (its live buffers only, the chunks one after the other), then
        // lean with the slot's L-tier products in prime groups of 2, then of 1 (ntt48_query_lean) and the division's
        // within what the own buffers leave (its products' ladders); each step only where it quotes less than the
        // one before
        uint64_t last = own + bytes;
        // first the same method in smaller frames: the chunks' plan takes the frame it has (fewer forks; docs/design/
        // fp-team-tree.md 2.2): steps from the full quote halfway down to the floor (the needs at full speed but the
        // chunks' frame) six times, then the floor; the largest within the limit
        if (lim.memory_bytes && lim.threads >= 2) {   // (one rank: no chunks' plan, the floor the full quote)
            uint64_t floor = 0;
            bool ok = true;
            for (int i = 0; i < ng && ok; ++i) {
                uint64_t bl = 0, fl = 0;
                ok = needs(gs[i], mul_limits{0, lim.threads}, tu, S, rule, bl, 0, nullptr, &fl, false).ok();
                floor = sbn4::max(floor, own + fl);
            }
            if (ok && floor < last) {
                for (int st = 1; st <= 7; ++st) {
                    const uint64_t f = st == 7 ? floor : floor + (((last - floor) >> st) & ~uint64_t(63));
                    if (f <= lim.memory_bytes && f < last) {
                        q.frame_bytes = f;
                        p = q;
                        return ok_status();
                    }
                }
                last = floor;
            }
        }
        if (q.method == uint8_t(fp_exp_method::burst) && !m1) {
            const geo gl = geo_of(kk, M_LEAN);
            const uint64_t keep = long_bytes(gl);   // (the divisions run on what the kept buffers leave)
            for (unsigned nl : {0u, 2u, 1u}) {
                const mul_limits restl{nl ? (lim.memory_bytes > keep ? lim.memory_bytes - keep : 1) : 0, lim.threads};
                uint64_t bl = 0, fl = 0;
                const status rl = needs(gl, restl, tu, S, rule, bl, nl, &fl);
                if (!rl.ok() && rl.c != code::insufficient) return rl;
                const uint64_t ql = lean_quote(gl, bl, fl);
                if (ql >= last) continue;
                last = ql;
                if (!rl.ok() || lim.memory_bytes < last) continue;
                q.method = uint8_t(fp_exp_method::lean);
                q.ntt_lean = uint8_t(nl);
                q.J = 64;
                q.frame_bytes = last;
                p = q;
                return ok_status();
            }
        }
        return insufficient(last, lim.memory_bytes);
    }
    q.frame_bytes = own + bytes;
    p = q;
    return ok_status();
}

fxr fp_exp_execute(const fp_exp_plan &p, const exec &e, limb *z, const fx &x, const tuning &tu,
                   const fp_exp_basis *basis) noexcept {
    SBN4_EXECUTION_SCOPE();
    if (p.k <= 0) return {0, 0};
    // the S kernel: the plan's method, or an expm1 plan of k <= exp_max_limbs above expm1_s_every whose argument is in
    // the kernel's tier (the others run the planned path the query quoted)
    const bool s = fp_exp_method(p.method) == fp_exp_method::s_kernel;
    if (s || (p.m1 && p.k <= core::fp::exp_max_limbs)) {
        const int64_t top = p.m1 ? fp::expm1_top(x) : fp::exp_top(x), leps = 64 * (top - p.k) + 2;
        if (s || core::fp::expm1_s_tier(x, leps)) return p.m1 ? sbn4_fp_expm1(z, &x, leps) : sbn4_fp_exp(z, &x, leps);
    }
    SBN4_REQUIRE(!p.bk || (basis && basis->head && basis->head->k >= p.bk), "fp exp: the plan's basis");
    fxr out{};
    const status st = run(e, out, z, x, p.k, p.m1, tu, p.bk ? basis : nullptr, p.bk,
                          fp_exp_method(p.method) == fp_exp_method::lean, p.ntt_lean,
                          fp_exp_method(p.method) == fp_exp_method::burst ? int(p.tie_k) : -1);
    SBN4_INVARIANT(st.ok(), "fp exp: a plan's frame runs it");
    return out;
}

status fp_exp_fresh(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps, bool m1, const tuning &tu,
                    const fp_exp_basis *basis) noexcept {
    const int64_t k = m1 ? fp::expm1_need(x, leps) : fp::exp_need(x, leps);
    if (k <= 0) {
        out = fxr{0, 0};
        return ok_status();
    }
    // the S kernel where the argument is in its tier (expm1: the tiny ones too, whatever exp's need), else the plan
    if (m1 ? core::fp::expm1_s_tier(x, leps) : k <= core::fp::exp_max_limbs) {
        out = m1 ? sbn4_fp_expm1(z, &x, leps) : sbn4_fp_exp(z, &x, leps);
        return ok_status();
    }
    fp_exp_plan p;
    const uint64_t room = e.stack.room(1);
    const status q = fp_exp_query(k, m1, mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu, basis);
    if (!q.ok()) return q;
    out = fp_exp_execute(p, e, z, x, tu, basis);
    return ok_status();
}

// ---- the basis's block (fexp.hpp) ----
uint64_t fp_exp_basis_level_words(unsigned n) noexcept {
    const uint64_t m = n;
    return 1 + (m * m + 1) / 2 + m * (m + 1) + m;
}
uint64_t fp_exp_basis_bytes(unsigned n, int64_t L, uint32_t levels) noexcept {
    return sizeof(fp_exp_basis_head) + 8 * (2 * uint64_t(n) + uint64_t(n) * uint64_t(L + 1) +
                                            uint64_t(levels) * fp_exp_basis_level_words(n));
}
uint64_t fp_exp_basis_hash(const void *data, uint64_t bytes) noexcept {
    // four lanes of a multiply-xorshift over the words after the head, then folded (a check against damage, not an
    // adversary's)
    const uint64_t *w = static_cast<const uint64_t *>(data) + sizeof(fp_exp_basis_head) / 8;
    const uint64_t n = bytes / 8 - sizeof(fp_exp_basis_head) / 8;
    uint64_t h[4] = {0x243f6a8885a308d3ull, 0x13198a2e03707344ull, 0xa4093822299f31d0ull, 0x082efa98ec4e6c89ull};
    constexpr uint64_t M = 0x9e3779b97f4a7c15ull;
    uint64_t i = 0;
    for (; i + 4 <= n; i += 4)
        for (int l = 0; l < 4; ++l) {
            const uint64_t v = (h[l] ^ w[i + l]) * M;
            h[l] = v ^ (v >> 29);
        }
    for (; i < n; ++i) {
        const uint64_t v = (h[0] ^ w[i]) * M;
        h[0] = v ^ (v >> 29);
    }
    uint64_t r = n * M;
    for (int l = 0; l < 4; ++l) {
        const uint64_t v = (r ^ h[l]) * M;
        r = v ^ (v >> 31);
    }
    return r;
}
status fp_exp_basis_open(const void *data, uint64_t bytes, fp_exp_basis &out) noexcept {
    status bad;
    bad.c = code::integrity;
    if (!data || (reinterpret_cast<uintptr_t>(data) & 7) || bytes < sizeof(fp_exp_basis_head) || bytes % 8) return bad;
    const auto *h = static_cast<const fp_exp_basis_head *>(data);
    if (h->magic != fp_exp_basis_magic || h->version != fp_exp_basis_version || h->n < 1 ||
        h->n > fp_exp_basis_primes_max || h->k < 1 || h->k > BURST_MAX || h->L < h->k + 5 || h->L > BURST_MAX + 64 ||
        h->levels > 4096 || h->bytes != bytes || bytes != fp_exp_basis_bytes(h->n, h->L, h->levels) ||
        h->check != fp_exp_basis_hash(data, bytes))
        return bad;
    const uint64_t *w = static_cast<const uint64_t *>(data) + sizeof(fp_exp_basis_head) / 8;
    // (the reduction takes 2 first, as a shift, and the others as odd factors in words; the weights positive)
    if (w[0] != 2) return bad;
    for (unsigned j = 1; j < h->n; ++j)
        if (w[j] <= w[j - 1] || !(w[j] & 1) || w[j] >> 32) return bad;
    for (unsigned j = 0; j < h->n; ++j)
        if (int64_t(w[h->n + j]) < 1 || int64_t(w[h->n + j]) > (1 << 20)) return bad;
    out.head = h;
    out.primes = w;
    out.omega = reinterpret_cast<const int64_t *>(w + h->n);
    out.logs = w + 2 * uint64_t(h->n);
    out.levels = w + 2 * uint64_t(h->n) + uint64_t(h->n) * uint64_t(h->L + 1);
    return ok_status();
}

}  // namespace sbn4::plan
