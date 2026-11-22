// SPDX-License-Identifier: LGPL-3.0-or-later
// sin, cos, tan, atan above the S tier (plan/ftrig.hpp; docs/proofs/fp-trig.md sections 10-16): exp(i t) by exp's
// bit-burst on a complex binary splitting (sin, cos, tan), its dual for atan (the angle read from V / U, the vector
// rotated back by each chunk), pi / 2 from the table or as 2 atan(1) beyond it. Every integer product on the run's slot,
// the divisions on their fp routes (plan/fexp_parts.hpp).
// One translation unit in parts, included in this order at their places: plan/ftrig_ring.inc (the rotation ring),
// ftrig_atan.inc (atan's readings), ftrig_burst.inc (the reduction, the chunks on a team, exp(i t)), ftrig_sct.inc
// (sin, cos, tan, the tiny arguments, atan), ftrig_basis.inc (with a basis), ftrig_inverse.inc (asin, acos, atan2);
// here the sizes, the run's context, the signed values, the run's dispatch and the entries.
#include "common/algo.hpp"
#include "plan/ftrig.hpp"
#include "common/query_count.hpp"
#include "common/machine.hpp"
#include "plan/fexp_parts.hpp"
#include "core/fp/gen/trig_tables.hpp"

namespace sbn4::plan {

using namespace fparts;   // (plan/fexp_parts.hpp)

namespace {

// ---- sizes (limbs; docs/proofs/fp-trig.md 10) ----
// The working grid G = L2 - 1 (one guard limb), Wd = 1 - L2 = k + 1 - top fraction limbs: sin and atan off the tiny
// path have x.e > -k / 4 - 2 (trig_tiny), so Wd <= 5 k / 4 + 3; tan near a pole adds 2 lz + 2 (lz <= k / 2 + 1). The
// buffers take Wd + MX + 2 more for pi / 2 at the reduction's WR = Wd + m + 2 (m = x.e <= MX) beyond the table.
constexpr int64_t MX = core::fp::trig_max_exp;
int64_t twork(int64_t k, int fn) noexcept { return fn == int(fp_trig_fn::tan) ? 2 * k + 6 : (5 * k) / 4 + 3; }
constexpr int64_t WT = 3;   // atan's estimate below its depth (the top chunk rounded to 2^-64 from 3 limbs)
constexpr int64_t WTB = 24;   // with a basis: Babai's levels read up to 24 limbs (plan/fexp_parts_run.hpp babai)
// The chunks' end: the rest below B^-tstop, then the series (measured 2026-11-06 against Wd >> 5 .. 12, README 8: sin,
// cos, tan Wd >> 7 (exp's burst_stop; >> 8 within 1 %, deeper or shallower 2-20 % slower), atan Wd >> 9 (5-7 % ahead of 7))
#ifndef TRIG_STOP_SHIFT
#define TRIG_STOP_SHIFT 7
#endif
#ifndef TRIG_ATAN_STOP_SHIFT
#define TRIG_ATAN_STOP_SHIFT 9
#endif
int64_t tstop(int64_t Wd) noexcept { return sbn4::max<int64_t>(1, Wd >> TRIG_STOP_SHIFT); }
// the top limb's pieces (exp's TOP_SPLIT {32, 32} to start; measured below)
#ifndef TRIG_TOP_SPLIT
#define TRIG_TOP_SPLIT 32, 32
#endif
constexpr int TSPLIT[] = {TRIG_TOP_SPLIT};
constexpr int WIDE_SPLIT[] = {32, 32};   // (atan_wide's with units nf: w's top 32 bits with nf, then its low 32)
int64_t astop(int64_t Wd) noexcept { return sbn4::max<int64_t>(1, Wd >> TRIG_ATAN_STOP_SHIFT); }
// sin, cos, tan: t halved to below 2^-TRIG_HALVE first (FLINT notab's trick: the costly top chunk shrinks), then
// 1 - cos doubled back (one square each) and sin by one root, on ceil(2 HALVE / 64) more limbs (0: off). Measured
// 2026-11-06 (README 9) against 8 .. 96: 32 best, 14-20 % faster than none at 505 .. 16384 (36 1 %, 24, 28, 40 2-7 % behind
// 32: then the top limb's first 32-bit piece is zero)
#ifndef TRIG_HALVE
#define TRIG_HALVE 32
#endif
// the complex products by three multiplications (Gauss) instead of four (0: four): 1-2.5 % (README 9)
#ifndef TRIG_CMUL3
#define TRIG_CMUL3 1
#endif
#ifdef TRIG_PROFILE   // (a probe's phase counters: 0 reduce, 1 chunks, 2 complex products, 3 series, 4 final products,
                      // 5 final division, 6 readings, 7 sin / cos / tan's first chunk)
}  // namespace
}  // namespace sbn4::plan
extern "C" uint64_t trig_prof[8];
uint64_t trig_prof[8];
namespace sbn4::plan {

using namespace fparts;   // (plan/fexp_parts.hpp)
namespace {
#define TPROF(i, ...) do { const uint64_t t0_ = sbn4::machine::cycles(); __VA_ARGS__; trig_prof[i] += sbn4::machine::cycles() - t0_; } while (0)
#else
#define TPROF(i, ...) do { (void)sizeof(i); __VA_ARGS__; } while (0)
#endif

// the series' terms to the result's need 2^-(64 (W - 1) + 16) (core/fp/trig.cpp's, docs/proofs/fp-trig.md 3): sin r and
// 1 - cos r in u = r^2 < 2^-Ru; atan t / t in u = t^2 < 2^-Ru ((2N + 3) Ru / 2 >= 64 (W - 1) + 16)
int sc_terms(int64_t W, int64_t Ru) noexcept {
    double lf = 1;
    for (int N = 0;; ++N) {
        if (double(N + 1) * double(Ru) + lf >= 64.0 * double(W - 1) + 16) return N;
        lf += std::log2(double(2 * N + 3)) + std::log2(double(2 * N + 4));
    }
}
int atan_terms(int64_t W, int64_t Ru) noexcept {
    int N = 0;
    while (double(2 * N + 3) * double(Ru) / 2 < 64.0 * double(W - 1) + 16) ++N;
    return N;
}
int blocks_even(int N, int64_t room) noexcept {   // the alternating series' even block length within the workspace
    int m = 2;
    while ((m + 2) * (m + 2) * 3 <= 2 * N && m + 2 <= MMAX && m + 2 <= room) m += 2;
    return m;
}

struct tgeo {
    geo g;
    int64_t px;   // the reduction's buffers (sin, cos, tan)
    bool basis;   // a plan with a basis: its buffers too
};
tgeo tgeo_of(int64_t k, int fn, bool basis = false) noexcept {
    tgeo t;
    t.basis = basis;
    geo &g = t.g;
    g.k = k;
    g.method = fn;
    const bool red = fn <= int(fp_trig_fn::tan);
    g.Wd = twork(k, fn) + (red ? MX + 2 : 0);   // (the largest Wd a run takes: pi / 2 at WR)
    g.cap = g.Wd + 3;
    g.WF = (basis ? WTB : WT) + 8;   // (with a basis: its estimate at WTB limbs)
    g.pm = 0;
    // the series' workspace (m + 4)(W + 3) + 8: r and t below B^-burst_stop (at most 2 + 64 (W - 1) / (64 burst_stop)
    // terms in u < B^-2 burst_stop)
    const int64_t Rs = 128 * sbn4::min(tstop(g.Wd), astop(g.Wd));
    const int mb = blocks_even(sbn4::max(sc_terms(g.Wd, Rs), atan_terms(g.Wd, Rs)) + 2, MMAX);
    g.ws = int64_t(mb + 4) * (g.Wd + 3) + 8;
    g.arena = 2 * arena_of(g.Wd, g.cap) + 64;   // (the complex splitting: two T rooms a level; exp's bound twice)
    g.table = arena_table_of(g.Wd, g.cap);       // (the same powers of the real u)
    g.arena_fork = 2 * arena_of(g.Wd, g.cap, false, false, false) + 64;   // (a forked node's: the chunk's table)
    const bool c1 = fn == int(fp_trig_fn::asin) || fn == int(fp_trig_fn::acos);
    t.px = red ? twork(k, fn) + 3 * MX + 12 : c1 ? 2 * g.Wd + 8 : g.Wd + 4;   // (atan: pi / 2 in X; asin, acos: 1 -+ |x|)
    return t;
}
struct tbufs {
    limb *v, *A, *acc, *s, *sh, *q, *cr, *ci, *cq, *Ur, *Ui, *Dn, *t0, *t1, *t2, *t3, *X, *PI, *E;
    limb *Ar, *Ai, *G1, *G2, *rho;   // with a basis: A, its square's temporaries (atan: A^2); atan's residual
};
template <class F>
void layout(const tgeo &t, F &&take) noexcept {   // every buffer once, in order (the quote sums the same takes)
    const geo &g = t.g;
    take(g.ws);                                   // ws: the series
    take(2 * g.cap + 2);                          // prod: the slot's output room
    take(g.cap + 8);                              // div: the quotients
    take(g.arena);                                // ar: the power table and the pending left values
    take(leaf_limbs(g)), take(leaf_limbs(g));     // lx, lt: a leaf's work, a node's temporaries
    take(leaf_limbs(g)), take(leaf_limbs(g));     // the complex leaf's two more
    take(g.Wd + 4);                               // v: the reduced argument (the burst's rest); atan: a reading
    take(g.Wd + 4), take(g.Wd + 4);               // A, acc: sin r, cos r; atan's chunks' sum and result
    take(g.Wd + 4), take(g.Wd + 4), take(g.Wd + 4);   // s, sh, q: the series' u, H, products
    take(g.cap + 2), take(g.cap + 2), take(g.cap + 2);   // cr, ci, cq: a chunk's C, S, D
    take(g.cap + 2), take(g.cap + 2), take(g.cap + 2);   // Ur, Ui, Dn: the accumulated exp(i a) (atan: U, V)
    take(g.cap + 2), take(g.cap + 2), take(g.cap + 2), take(g.cap + 2);   // t0 .. t3: the products
    take(t.px), take(t.px);                       // X, PI: the reduction
    take(g.WF);                                   // E: atan's estimate
    if (t.basis) {
        for (int i = 0; i < 4; ++i) take(g.cap + 2);   // Ar, Ai, G1, G2: the Gaussian values
        take(g.WF);                                    // rho: atan's residual
    }
}
uint64_t own_bytes(const tgeo &t) noexcept {
    uint64_t b = 0;
    layout(t, [&](int64_t n) { b += take_bytes(uint64_t(n) * 8); });
    return b;
}
struct run_ctx {
    ctx c;
    tbufs x;
    limb *w[4];                          // the leaf's buffers
    const fp_trig_basis *bs = nullptr;   // a caller's basis (pi / 2 from its theta_0 beyond the table)
};
void take_all(const exec &e, const tgeo &t, run_ctx &r) noexcept {
    limb *p[32] = {};
    int i = 0;
    layout(t, [&](int64_t n) { p[i++] = e.stack.take<limb>(size_t(n)); });
    bufs &b = r.c.b;
    b = bufs{};
    b.ws = p[0], b.prod = p[1], b.div = p[2], b.ar = p[3], b.lx = p[4], b.lt = p[5];
    r.w[0] = p[4], r.w[1] = p[5], r.w[2] = p[6], r.w[3] = p[7];
    r.x = tbufs{p[8],  p[9],  p[10], p[11], p[12], p[13], p[14], p[15], p[16], p[17], p[18], p[19],
                p[20], p[21], p[22], p[23], p[24], p[25], p[26], p[27], p[28], p[29], p[30], p[31]};
    b.s = r.x.s, b.sh = r.x.sh, b.q = r.x.q, b.v = r.x.v;
}
// the products' and the divisions' needs past the own buffers: the slot (cap x cap), a division at Wd + 4 quotient
// limbs over cap
uint64_t tchunks_bytes(const tgeo &t, const tuning &tu, unsigned w) noexcept;
status needs(const tgeo &t, const mul_limits &rest, const tuning &tu, slot &S, mul_rule &rule, uint64_t &bytes) noexcept {
    const geo &g = t.g;
    rule = mul_rule{&tu, rest.threads ? rest.threads : 1u, false};
    S = slot_of(size_t(g.cap), size_t(g.cap), rule);
    uint64_t b = slot_bytes(S);
    fp_plan d{};
    status st = fp_div_query(g.Wd + 4, g.cap, rest, d, tu);
    if (!st.ok()) return st;
    b = sbn4::max(b, d.frame_bytes);
    if constexpr (TRIG_HALVE > 0) {   // (the halved path's root)
        st = fp_sqrt_query(g.Wd + 4, g.Wd + 4, rest, d, tu);
        if (!st.ok()) return st;
        b = sbn4::max(b, d.frame_bytes);
    }
    b = sbn4::max(b, tchunks_bytes(t, tu, rule.threads));   // (the chunks' parts on a team, section 24)
    bytes = b;
    return ok_status();
}

// ---- signed values (cut to the run's limbs) ----
struct sval {
    val v;
    bool neg;
};
// dst = a + b (signed), distinct from both
void sadd(ctx &c, sval &dst, const sval &a, const sval &b) noexcept {
    if (a.neg == b.neg || !a.v.n || !b.v.n) {
        vadd(c, dst.v, a.v, b.v);
        dst.neg = a.v.n ? a.neg : b.neg;
    } else {
        dst.neg = vdiff(c, dst.v, a.v, b.v) ? b.neg : a.neg;
    }
    if (!dst.v.n) dst.neg = false;
}

int64_t mlen(const limb *a, int64_t n) noexcept {
    while (n && !a[n - 1]) --n;
    return n;
}
// r = a u (an limbs; u: L limbs; r distinct from a), r's limbs trimmed
int64_t mul_u(limb *r, const limb *a, int64_t an, const val &u) noexcept {
    if (!an) return 0;
    if (u.n == 1) {
        r[an] = core::mul_1(r, a, size_t(an), u.p[0]);
        return mlen(r, an + 1);
    }
    core::mul_basecase(r, a, size_t(an), u.p, size_t(u.n));
    return mlen(r, an + u.n);
}
// (Ur + i Ui) <- (Ur + i Ui) (C + i S), or (C - i S) for back (four products, signed)
void cmul(run_ctx &r, sval &Ur, sval &Ui, const sval &C, const sval &S, bool back) noexcept {
    ctx &c = r.c;
    if constexpr (TRIG_CMUL3 != 0) {   // k1 = C (Ur + Ui), k2 = Ur (S' - C), k3 = Ui (C + S'), S' = -+ S: real k1 - k3, imag k1 + k2
        const sval Sp{S.v, S.neg != back};
        sval su{val{r.x.t0, 0, 0}, false}, d{val{r.x.t1, 0, 0}, false}, e{val{r.x.t2, 0, 0}, false};
        sadd(c, su, Ur, Ui);
        sadd(c, d, Sp, sval{C.v, !C.neg});
        sadd(c, e, C, Sp);
        sval k1{val{r.x.t3, 0, 0}, su.neg != C.neg}, k2{val{r.w[2], 0, 0}, Ur.neg != d.neg}, k3{val{r.w[3], 0, 0}, Ui.neg != e.neg};
        vmul(c, k1.v, su.v, C.v);
        vmul(c, k2.v, Ur.v, d.v);
        vmul(c, k3.v, Ui.v, e.v);
        for (sval *p : {&k1, &k2, &k3})
            if (!p->v.n) p->neg = false;
        k3.neg = k3.v.n && !k3.neg;
        sadd(c, Ur, k1, k3);
        sadd(c, Ui, k1, k2);
        return;
    }
    sval a{val{r.x.t0, 0, 0}, Ur.neg != C.neg}, b2{val{r.x.t1, 0, 0}, Ui.neg != S.neg};
    sval e{val{r.x.t2, 0, 0}, Ur.neg != S.neg}, f{val{r.x.t3, 0, 0}, Ui.neg != C.neg};
    vmul(c, a.v, Ur.v, C.v);    // Ur C
    vmul(c, b2.v, Ui.v, S.v);   // Ui S
    vmul(c, e.v, Ur.v, S.v);    // Ur S
    vmul(c, f.v, Ui.v, C.v);    // Ui C
    if (!back) b2.neg = !b2.neg;   // real: Ur C -+ Ui S
    else e.neg = !e.neg;           // imaginary: Ui C +- Ur S
    for (sval *p : {&a, &b2, &e, &f})
        if (!p->v.n) p->neg = false;
    sadd(c, Ur, a, b2);
    sadd(c, Ui, f, e);
}

#include "plan/ftrig_ring.inc"   // the rotation ring


#include "plan/ftrig_atan.inc"   // atan's readings

#include "plan/ftrig_burst.inc"   // the reduction, the chunks, exp(i t)

#include "plan/ftrig_sct.inc"   // sin, cos, tan, tiny arguments, atan

#include "plan/ftrig_basis.inc"   // with a basis

#include "plan/ftrig_inverse.inc"   // asin, acos, atan2

int64_t top_of(const fx &x, int fn, int64_t *lz) noexcept {
    switch (fp_trig_fn(fn)) {
    case fp_trig_fn::sin: return fp::sin_top(x);
    case fp_trig_fn::cos: return fp::cos_top(x);
    case fp_trig_fn::tan: return sbn4_fp_tan_top(&x, lz);
    case fp_trig_fn::asin: return fp::asin_top(x);
    case fp_trig_fn::acos: return fp::acos_top(x);
    default: return fp::atan_top(x);
    }
}

// the plan's k (the need) and function; x within the plan (tan: its pole's zero limbs lz <= k)
status run(const exec &e, fxr &out, limb *z, const fx &x, int64_t k, int fn, const tuning &tu,
           const fp_trig_basis *bs = nullptr, const fx *y = nullptr) noexcept {
    const tgeo t = tgeo_of(k, fn, bs != nullptr);
    if (e.stack.room(1) < own_bytes(t)) return insufficient(0, 0);
    frame_scope scope(e.stack);
    run_ctx r{};
    r.c = ctx{&e, mul_rule{&tu, e.team.t ? e.team.width : 1u, false}, {}, &tu, {}, t.g, t.g.cap};
    r.c.busy = e.team.t ? e.team.width : 1u;
    take_all(e, t, r);
    r.bs = bs;
    uint64_t pb = 0;
    const status nq = needs(t, mul_limits{0, r.c.rule.threads}, tu, r.c.S, r.c.rule, pb);
    if (!nq.ok()) return nq;
    int64_t lz = 0;
    const bool a2 = fn == int(fp_trig_fn::atan2);
    const int64_t top = a2 ? fp::atan2_top(*y, x) : top_of(x, fn, &lz), L2 = top - k;
    if (a2) return atan2_general(r, z, *y, x, L2, k, out);
    if (fn != int(fp_trig_fn::cos) && fn != int(fp_trig_fn::acos) && fp::trig_tiny(x, 64 * L2 + 2)) {
        const bool s6 = fn == int(fp_trig_fn::sin) || fn == int(fp_trig_fn::asin);
        out = tiny3(r, z, x, L2, k, s6 ? 6 : 3, fn == int(fp_trig_fn::tan) || fn == int(fp_trig_fn::asin));
        return ok_status();
    }
    if (fn == int(fp_trig_fn::asin) || fn == int(fp_trig_fn::acos))
        return asin_general(r, z, x, fn == int(fp_trig_fn::acos), L2, k, out);
    // a basis where the working limbs are within its rows (L - 3) and the angle is not below B^-1 (smaller ones: the
    // burst from their depth)
    const bool use_b = bs && x.e >= 0 && (1 - L2) + 3 <= bs->v.head->L;
    if (fn == int(fp_trig_fn::atan)) return use_b ? atan_general_b(r, z, x, L2, k, out) : atan_general(r, z, x, L2, k, out);
    const int64_t Wd = (1 - L2) + (fn == int(fp_trig_fn::tan) && lz ? 2 * lz + 2 : 0);
    SBN4_INVARIANT(Wd <= twork(k, fn), "fp trig: the working limbs within the plan's");
    if (use_b && Wd + 3 <= bs->v.head->L) return sct_basis(r, z, x, fn, L2, k, Wd, out);
    return sct_general(r, z, x, fn, L2, k, Wd, out);
}

}  // namespace

int64_t fp_trig_kmax() noexcept { return BURST_MAX / 2 - 8; }

status fp_trig_query(int64_t k, fp_trig_fn fn, const mul_limits &lim, fp_trig_plan &p, const tuning &tu,
                     const fp_trig_basis *basis) noexcept {
    SBN4_COUNT_QUERY_KEY(fp_trig, uint64_t(k), unsigned(fn), lim.memory_bytes, lim.threads, &tu, basis);
    fp_trig_plan q{};
    q.k = k;
    q.fn = uint8_t(fn);
    q.nb = basis && basis->v.head ? uint8_t(basis->v.head->n) : 0;
    q.threads = lim.threads ? lim.threads : 1;
    // the S kernel for every argument of this k (cos, acos: their working limbs k + 1 at most; sin .. atan2 to
    // trig_s_every); above it to trig_max_limbs (and tan) the plan's path is quoted, the S kernel run where the
    // argument's test holds (s_tier below)
    if (k <= core::fp::trig_max_limbs && fn != fp_trig_fn::tan &&
        (fn == fp_trig_fn::cos || fn == fp_trig_fn::acos || core::fp::trig_s_every(k))) {
        q.s_kernel = 1;
        p = q;
        return ok_status();
    }
    if (k > fp_trig_kmax()) return trig_detail::size_limit(spec::limit_fp_trig_limbs.id, k, fp_trig_kmax());
    const tgeo t = tgeo_of(k, int(fn), q.nb != 0);
    const uint64_t own = own_bytes(t);
    const bool short_room = lim.memory_bytes && lim.memory_bytes < own;
    const mul_limits rest{!lim.memory_bytes ? 0 : short_room ? 1 : lim.memory_bytes - own ? lim.memory_bytes - own : 1,
                          lim.threads};
    slot S;
    mul_rule rule;
    uint64_t bytes = 0;
    const status r = needs(t, rest, tu, S, rule, bytes);
    if (!r.ok() && r.c != code::insufficient) return r;
    if (short_room || !r.ok() || (lim.memory_bytes && lim.memory_bytes < own + bytes)) {
        // (needed: the quote without a limit; the products' and the divisions' needs past a failed one too)
        if ((short_room || !r.ok()) && !needs(t, mul_limits{0, lim.threads}, tu, S, rule, bytes).ok()) bytes = 0;
        return insufficient(own + bytes, lim.memory_bytes);
    }
    q.frame_bytes = own + bytes;
    p = q;
    return ok_status();
}

namespace {
// the argument within the S kernel (core/fp/kernel.hpp: need, working limbs or a tiny path)
bool s_tier(fp_trig_fn fn, const fx &x, int64_t leps) noexcept {
    switch (fn) {
    case fp_trig_fn::sin: return core::fp::sin_s_tier(x, leps);
    case fp_trig_fn::cos: return core::fp::cos_s_tier(x, leps);
    case fp_trig_fn::tan: return core::fp::tan_s_tier(x, leps);
    case fp_trig_fn::asin: return core::fp::asin_s_tier(x, leps);
    case fp_trig_fn::acos: return core::fp::acos_s_tier(x, leps);
    default: return core::fp::atan_s_tier(x, leps);
    }
}
}  // namespace

fxr fp_trig_execute(const fp_trig_plan &p, const exec &e, limb *z, const fx &x, const tuning &tu,
                    const fp_trig_basis *basis) noexcept {
    SBN4_EXECUTION_SCOPE();
    SBN4_REQUIRE(p.fn != uint8_t(fp_trig_fn::atan2), "fp trig: atan2's plan runs on fp_atan2_execute");
    if (p.k <= 0) return {0, 0};
    const int fn = int(p.fn);
    int64_t lz = 0;
    const int64_t leps = 64 * (top_of(x, fn, &lz) - p.k) + 2;
    if (p.s_kernel || (p.k <= core::fp::trig_max_limbs && s_tier(fp_trig_fn(fn), x, leps))) {
        switch (fp_trig_fn(fn)) {
        case fp_trig_fn::sin: return sbn4_fp_sin(z, &x, leps);
        case fp_trig_fn::cos: return sbn4_fp_cos(z, &x, leps);
        case fp_trig_fn::tan: return sbn4_fp_tan(z, &x, leps);
        case fp_trig_fn::asin: return sbn4_fp_asin(z, &x, leps);
        case fp_trig_fn::acos: return sbn4_fp_acos(z, &x, leps);
        default: return sbn4_fp_atan(z, &x, leps);
        }
    }
    fxr out{};
    SBN4_REQUIRE(!p.nb || (basis && basis->v.head && basis->v.head->n == p.nb), "fp trig: the plan's basis");
    const status st = run(e, out, z, x, p.k, fn, tu, p.nb ? basis : nullptr);
    SBN4_INVARIANT(st.ok(), "fp trig: a plan's frame runs it");
    return out;
}

status fp_trig_fresh(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps, fp_trig_fn fn, const tuning &tu,
                     const fp_trig_basis *basis) noexcept {
    SBN4_REQUIRE(fn != fp_trig_fn::atan2, "fp trig: atan2 on fp_atan2_fresh");
    const int f = int(fn);
    if (fn <= fp_trig_fn::tan && x.e > core::fp::trig_max_exp) return trig_detail::size_limit(spec::limit_fp_trig_argument.id, x.e, core::fp::trig_max_exp);
    int64_t lz = 0;
    const int64_t k = top_of(x, f, &lz) - ((leps - 2) >> 6);
    if (k <= 0) {
        out = fxr{0, 0};
        return ok_status();
    }
    const bool s = s_tier(fn, x, leps);
    if (s) {
        switch (fn) {
        case fp_trig_fn::sin: out = sbn4_fp_sin(z, &x, leps); break;
        case fp_trig_fn::cos: out = sbn4_fp_cos(z, &x, leps); break;
        case fp_trig_fn::tan: out = sbn4_fp_tan(z, &x, leps); break;
        case fp_trig_fn::asin: out = sbn4_fp_asin(z, &x, leps); break;
        case fp_trig_fn::acos: out = sbn4_fp_acos(z, &x, leps); break;
        default: out = sbn4_fp_atan(z, &x, leps); break;
        }
        return ok_status();
    }
    if (fn == fp_trig_fn::tan && lz > k) return trig_detail::size_limit(spec::limit_fp_tan_pole.id, lz, k);   // (or the pole's distance unknown)
    fp_trig_plan p;
    const uint64_t room = e.stack.room(1);
    const status q = fp_trig_query(k, fn, mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu, basis);
    if (!q.ok()) return q;
    out = fp_trig_execute(p, e, z, x, tu, basis);
    return ok_status();
}

fxr fp_atan2_execute(const fp_trig_plan &p, const exec &e, limb *z, const fx &y, const fx &x, const tuning &tu,
                     const fp_trig_basis *basis) noexcept {
    SBN4_EXECUTION_SCOPE();
    SBN4_REQUIRE(p.fn == uint8_t(fp_trig_fn::atan2), "fp atan2: an atan2 plan");
    if (p.k <= 0) return {0, 0};
    const int64_t leps = 64 * (fp::atan2_top(y, x) - p.k) + 2;
    if (p.s_kernel || core::fp::atan2_s_tier(y, x, leps)) return sbn4_fp_atan2(z, &y, &x, leps);
    SBN4_REQUIRE(!p.nb || (basis && basis->v.head && basis->v.head->n == p.nb), "fp trig: the plan's basis");
    fxr out{};
    const status st = run(e, out, z, x, p.k, int(fp_trig_fn::atan2), tu, p.nb ? basis : nullptr, &y);
    SBN4_INVARIANT(st.ok(), "fp trig: a plan's frame runs it");
    return out;
}
status fp_atan2_fresh(const exec &e, fxr &out, limb *z, const fx &y, const fx &x, int64_t leps, const tuning &tu,
                      const fp_trig_basis *basis) noexcept {
    const int64_t k = fp::atan2_need(y, x, leps);
    if (k <= 0) {
        out = fxr{0, 0};
        return ok_status();
    }
    if (core::fp::atan2_s_tier(y, x, leps)) {
        out = sbn4_fp_atan2(z, &y, &x, leps);
        return ok_status();
    }
    fp_trig_plan p;
    const uint64_t room = e.stack.room(1);
    const status q = fp_trig_query(k, fp_trig_fn::atan2, mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu, basis);
    if (!q.ok()) return q;
    out = fp_atan2_execute(p, e, z, y, x, tu, basis);
    return ok_status();
}

// ---- the basis's view and the build's angles ----
status fp_trig_basis_open(const void *data, uint64_t bytes, fp_trig_basis &out) noexcept {
    status bad;
    bad.c = code::integrity;
    if (!data || (reinterpret_cast<uintptr_t>(data) & 7) || bytes < sizeof(fp_exp_basis_head) || bytes % 8) return bad;
    const auto *h = static_cast<const fp_exp_basis_head *>(data);
    if (h->magic != fp_trig_basis_magic || h->version != fp_trig_basis_version || h->n < 1 ||
        h->n > fp_exp_basis_primes_max || h->k < 1 || h->k > BURST_MAX || h->L < h->k + 8 || h->L > BURST_MAX + 64 ||
        h->levels > 4096 || h->bytes != bytes || bytes != fp_exp_basis_bytes(h->n, h->L, h->levels) ||
        h->check != fp_exp_basis_hash(data, bytes))
        return bad;
    const uint64_t *w = static_cast<const uint64_t *>(data) + sizeof(fp_exp_basis_head) / 8;
    // the norms: 2, then increasing primes 1 mod 4 below 2^20, each a^2 + b^2 (a > b > 0); the weights positive
    if (w[0] != 2) return bad;
    fp_trig_basis v{};
    v.ga[0] = v.gb[0] = 1;
    for (unsigned j = 1; j < h->n; ++j) {
        if (w[j] <= w[j - 1] || (w[j] & 3) != 1 || w[j] >= (uint64_t(1) << 20)) return bad;
        uint32_t a = 0, b = 1;
        for (; 2 * uint64_t(b) * b < w[j]; ++b) {
            const uint64_t a2 = w[j] - uint64_t(b) * b;
            uint64_t s = uint64_t(std::sqrt(double(a2)));
            while (s * s > a2) --s;
            while ((s + 1) * (s + 1) <= a2) ++s;
            if (s * s == a2) {
                a = uint32_t(s);
                break;
            }
        }
        if (!a) return bad;
        v.ga[j] = a, v.gb[j] = b;
    }
    for (unsigned j = 0; j < h->n; ++j)
        if (int64_t(w[h->n + j]) < 1 || int64_t(w[h->n + j]) > (1 << 20)) return bad;
    v.v.head = h;
    v.v.primes = w;
    v.v.omega = reinterpret_cast<const int64_t *>(w + h->n);
    v.v.logs = w + 2 * uint64_t(h->n);
    v.v.levels = w + 2 * uint64_t(h->n) + uint64_t(h->n) * uint64_t(h->L + 1);
    out = v;
    return ok_status();
}
uint64_t fp_trig_angle_bytes(int64_t L, uint32_t threads, const tuning &tu) noexcept {
    const tgeo t = tgeo_of(L + 1, int(fp_trig_fn::atan));
    slot S;
    mul_rule rule;
    uint64_t b = 0;
    if (!needs(t, mul_limits{0, threads ? threads : 1u}, tu, S, rule, b).ok()) return ~uint64_t(0);
    return own_bytes(t) + b;
}
void fp_trig_angle(const exec &e, limb *out, uint64_t a, uint64_t b, int64_t L, const tuning &tu) noexcept {
    SBN4_REQUIRE(a >= b && b > 0 && a < (uint64_t(1) << 32) && L >= 1, "fp trig: an angle's integers");
    const tgeo t = tgeo_of(L + 1, int(fp_trig_fn::atan));
    frame_scope scope(e.stack);
    run_ctx r{};
    r.c = ctx{&e, mul_rule{&tu, e.team.t ? e.team.width : 1u, false}, {}, &tu, {}, t.g, t.g.cap};
    r.c.busy = e.team.t ? e.team.width : 1u;
    take_all(e, t, r);
    uint64_t pb = 0;
    const status nq = needs(t, mul_limits{0, r.c.rule.threads}, tu, r.c.S, r.c.rule, pb);
    SBN4_INVARIANT(nq.ok(), "fp trig: an angle's frame");
    const int64_t Wd = L + 1;
    r.c.cut = Wd + 3;
    const limb ya = b, xa = a;
    const fx Y{&ya, 1, 1}, X{&xa, 1, 1};
    limb *o = r.x.acc;
    const status st = atan_core(r, Y, X, Wd, 0, o);
    SBN4_INVARIANT(st.ok(), "fp trig: an angle");
    // out = 2 o / B (the lowest limb dropped): L + 1 limbs, the units on top
    for (int64_t i = 0; i <= L; ++i) out[i] = (o[i + 1] << 1) | (o[i] >> 63);
}

}  // namespace sbn4::plan
