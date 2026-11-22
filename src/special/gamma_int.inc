// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of special/gamma.cpp's translation unit, included there at its place inside the file's anonymous namespace (not
// a header of its own: it uses what the file and the parts before it define). The integer points
// (docs/proofs/gamma-fn.md 15; the product tree of special/gamma_context.inc, the factorial of
// special/gamma_factorial.inc). Before it: special/gamma_low.inc; after it: the dispatch in special/gamma.cpp.

// ---------------------------------------------------------------------------------------------------------------
// Integer points (proof 15): x = n >= 1. Gamma(n) = (n - 1)! exact by a product tree, then rounded; 1/Gamma and log
// Gamma from it; psi(n) = H_(n-1) - gamma (H by binary splitting, a finite sum of 1/k; Euler's constant from the catalog).
// Taken where it is cheaper than the other routes (measured: int_rule).

struct int_shape {
    bool use = false;
    uint64_t n = 0;
    double lb = 0;       // log2 (n - 1)!
    int64_t pw = 0;      // the bits the rounding keeps: relative (Gamma, 1/Gamma), of log's argument, psi's absolute
    size_t Lw = 0;
    const gamma_ctx *eg = nullptr;   // psi: a covering context holding Euler's constant
};
// n up to this: the integer route (bench/runs/2026-11-10_exact gx.cpp: the measured crossovers against the other
// routes, with a context covering the call and without); probes set it (-DSBN4_GAMMA_INT_PROBE)
#ifdef SBN4_GAMMA_INT_PROBE
}  // namespace
uint64_t gamma_int_nmax_probe = 0;
namespace {
bool int_take(uint64_t n, int64_t, bool, gamma_fn) noexcept { return n <= gamma_int_nmax_probe; }
#else
// The crossovers at p = 64 2^(k / 2), k = 0 .. 20 (pw = p + 8): Gamma's (the factorial by prime swing; 1/Gamma's alike;
// log|Gamma|'s alike without a context, 0.65 - 0.95 of Gamma's with one: its other route ends in the same log) and psi's,
// with a covering context and without. Without a context psi's Euler constant comes from the catalog's table up to 8192 bits and is computed above
// (0.5 ms at 8192 bits): that row's points from k = 14 on are past the table. Between the points log n is interpolated
// linearly in log p; beyond 65536 bits along the last half-octave's slope, psi without a context below the table's end
// along the table's last slope.
constexpr uint32_t int_cross[5][21] = {
    {480, 650, 880, 1614, 2004, 3371, 5198, 8016, 11839, 16033, 26964, 39821, 64132, 98905, 173701, 332674, 610127,
     1220254, 2337038, 4104429, 7860829},
    {61413, 66971, 39821, 38133, 39821, 103283, 139872, 206567, 279744, 413134, 559489, 826268, 1071537, 1652536, 2661393,
     4475911, 7208412, 12659789, 23218155, 39048127, 60220444},
    {386, 459, 740, 1002, 1300, 2004, 3371, 5198, 8016, 13482, 19911, 30706, 51642, 79642, 152532, 305063, 513054,
     1118978, 2052214, 3930414, 7208412},
    {202, 251, 262, 354, 501, 622, 919, 1141, 1614, 2282, 3228, 4371, 6741, 10396, 17484, 29405, 51642, 98905, 173701,
     318570, 559489},
    {4978, 5668, 3838, 3520, 3838, 9129, 12363, 16743, 23678, 32066, 41584, 58809, 76266, 117618, 128263, 215712, 347403,
     637140, 1118978, 1881889, 2779223}};
// (n at or below both ends of its half-octave: taken, above both: not, without the logs; between them interpolated)
bool int_take(uint64_t n, int64_t pw, bool ctx, gamma_fn fn) noexcept {
    const bool psi = fn == gamma_fn::digamma;
    const uint32_t *t = int_cross[psi ? (ctx ? 3 : 4) : !ctx ? 1 : fn == gamma_fn::lgamma ? 2 : 0];
    const uint64_t p = uint64_t(sbn4::algo::max<int64_t>(64, pw - 8));
    const unsigned b = unsigned(std::bit_width(p)) - 1;   // k = floor(2 log2(p / 64)): 2 (b - 6), + 1 past 2^b sqrt 2
    const int kf = int(2 * (b - 6)) + ((unsigned __int128)p * p >= ((unsigned __int128)1 << (2 * b + 1)) ? 1 : 0);
    int lo = 0, hi = 20;   // the rows' span
    if (psi && !ctx) {   // (a covering context holds Euler's constant)
        if (pw <= 64 * int64_t(series::gen::constant_table_limbs) + 3) hi = 13;   // (Euler's constant on 2^(-pw + 4))
        else lo = 14;
    }
    const int a = sbn4::algo::max(lo, sbn4::algo::min(kf, hi - 1));
    if (n <= sbn4::algo::min(t[a], t[a + 1])) return true;
    if (n > sbn4::algo::max(t[a], t[a + 1]) && kf < hi) return false;   // (beyond the rows: extrapolated)
    const double kk = sbn4::algo::max(2 * std::log2(double(p) / 64), double(lo));
    const double l = std::log2(double(t[a])) + (kk - a) * (std::log2(double(t[a + 1])) - std::log2(double(t[a])));
    return double(n) <= std::exp2(sbn4::algo::min(l, 40.0));
}
#endif
int_shape int_shape_of(const fx &x, int64_t leps, gamma_fn fn, const gamma_ctx *ctx) noexcept {
    int_shape c;
    const int64_t n = fp::len(x.ns);
    if (!n || (x.ns & fp::sign_bit) || x.e != 1) return c;
    for (int64_t i = 0; i < n - 1; ++i)
        if (x.d[i]) return c;   // a fraction
    const uint64_t v = x.d[n - 1];
    if (v < 1 || v >= (uint64_t(1) << 40)) return c;
    c.n = v;
    c.lb = lf2(v - 1);
    if (fn == gamma_fn::digamma) {
        c.pw = sbn4::algo::max<int64_t>(16, -leps + 8);
        if (ctx && ctx->p >= c.pw + 8 && ctx->eg.len) c.eg = ctx;   // (its constant within 2^-(p + 23) <= 2^(leps - 4))
        if (!int_take(v, c.pw, ctx && ctx->p >= c.pw + 8, fn)) return c;
    } else {
        const double lres = lres_of(fn, c.lb);
        if (lres + 2 < double(leps)) return c.use = true, c;   // (a zero result: the call answers 0)
        c.pw = sbn4::algo::max<int64_t>(16, fn == gamma_fn::lgamma ? -leps + 8 : int64_t(std::ceil(lres - double(leps))) + 8);
        if (!int_take(v, c.pw, ctx && ctx->p >= c.pw + 4, fn)) return c;
    }
    c.Lw = size_t((double(c.pw) + 128 + std::log2(c.lb + 2)) / 64) + 6;
    c.use = true;
    return c;
}

// the route's shape: psi's tree of (0, n - 1] with P (H_(n-1) on 2^(leps - 4), H < 2^5); (n - 1)! to relative pw + 64
// bits by prime swing
struct int_plan {
    ptree t;
    fshape f;
};
void int_shape_run(int_plan &q, const int_shape &c, int64_t leps, gamma_fn fn) noexcept {
    if (fn == gamma_fn::digamma) tree_shape(q.t, 0, c.n - 1, sbn4::algo::max<int64_t>(16, -leps + 12));
    else fact_shape(q.f, c.n - 1, c.pw + 64);
}
// Euler's constant within 2^lh from the catalog's table (its error below 2^-8192, the cut's below 2^(-64 k)), for
// 1 - lh <= 8192
inline constexpr int64_t gamma_table_bits = 64 * int64_t(series::gen::constant_table_limbs);
fx euler_table(int64_t lh) noexcept {
    const int64_t k = sbn4::algo::min<int64_t>((1 - lh + 63) / 64, series::gen::constant_table_limbs);
    return fx{series::gen::table_gamma.frac + (series::gen::constant_table_limbs - k), 0, uint64_t(k)};
}

template <bool M> bool run_int(mem<M> &m, const exec &e, const int_shape &c, const int_plan &q, int64_t leps, gamma_fn fn,
                               fxr &out, limb *z) noexcept {
    ops o{e};
    const bool fo = fn != gamma_fn::gamma;   // (fp ops: none for Gamma itself)
    o.kq = int64_t(c.Lw) + 4;
    if (fo) o.pa = m.take(size_t(o.kq) + 2), o.pb = m.take(size_t(o.kq) + 2);
    const size_t Lw = 2 * c.Lw + 8;
    limb ow = 1;
    const fx one{&ow, 1, 1};
    limb *k1 = fo ? m.take(Lw) : nullptr, *k2 = fo ? m.take(Lw) : nullptr;
    fx res{nullptr, 0, 0};
    if (fn == gamma_fn::digamma) {   // H_(n-1) - gamma on 2^(leps - 2); Euler's constant from the context, the table, else
                                     // the catalog
        const ptree &t = q.t;
        limb *Q = m.take(t.RQ[0]), *P = m.take(t.RP[0]);
        const int64_t lh = leps - 4;
        fx g{nullptr, 0, 0};
        if (c.eg) {
            if constexpr (!M) g = trunc_view(coef_fx(*c.eg, c.eg->eg), lh);
        } else if (1 - lh <= gamma_table_bits) {
            g = euler_table(lh);
        } else {   // (its plan's frame above the takes: int_frame)
            series::constant_plan gp;
            if (!series::constant_query(series::constant_id::gamma, lh, series::series_limits{}, series::series_switches{}, gp).ok())
                return false;
            limb *gz = m.take(size_t(gp.limbs));
            if constexpr (!M) {
                const fxr gr = series::constant_execute(gp, exec{e.stack, e.team}, gz);
                g = fx{gz, gr.e, gr.ns};
            }
        }
        if constexpr (!M) {
            size_t qn = 0, pn = 0;
            int64_t ex = 0;
            tree_run(t, e.stack, 0, 0, c.n - 1, Q, qn, P, pn, ex);
            const fx H = c.n >= 2 ? o.div(k1, fx{P, int64_t(pn) + ex, uint64_t(pn)}, fx{Q, int64_t(qn) + ex, uint64_t(qn)}, lh)
                                  : fx{nullptr, 0, 0};
            res = ops::add(k2, H, g, leps - 2, true);
        }
    } else {   // (n - 1)! by prime swing: on the machine stack in the stack mode, else on the frame (its products' and the
               // sieve's frames above the takes: int_frame)
        alignas(64) limb sb[fact_stack_limbs];
        limb *buf = q.f.stack ? sb : m.take(q.f.total);
        if constexpr (!M) {
            const fx F = fact_run(q.f, e.stack, buf);
            if (fn == gamma_fn::gamma) res = F;
            else if (fn == gamma_fn::rgamma) res = o.div(k1, one, F, leps - 2);
            else res = o.log(k1, F, leps - 2);
            const fx tr = trunc_view(res, leps - 1);
            if (fp::len(tr.ns)) std::memcpy(z, tr.d, size_t(fp::len(tr.ns)) * 8);
            out = fxr{tr.e, tr.ns};
        } else {
            (void)buf, (void)sb;
        }
        return o.ok;
    }
    if constexpr (!M) {
        const fx tr = trunc_view(res, leps - 1);
        if (fp::len(tr.ns)) std::memcpy(z, tr.d, size_t(fp::len(tr.ns)) * 8);
        out = fxr{tr.e, tr.ns};
    }
    return o.ok;
}

uint64_t int_frame(const int_shape &c, const int_plan &q, int64_t leps, gamma_fn fn) noexcept {
    if (!c.use) return UINT64_MAX / 4;
    if (!c.pw) return 0;   // (a zero result)
    mem<true> m;
    frame df;
    exec dummy{df};
    fxr o{0, 0};
    if (!run_int(m, dummy, c, q, leps, fn, o, nullptr)) return UINT64_MAX / 4;
    // the tree or the factorial, the fp op (a division, log Gamma's log; none for Gamma itself), the constant: in turn
    const bool psi = fn == gamma_fn::digamma;
    uint64_t extra = sbn4::algo::max(fn == gamma_fn::gamma ? 0 : sub_frame_one(int64_t(c.Lw) + 4, fn == gamma_fn::lgamma),
                              psi ? q.t.frame : q.f.need);
    if (psi && !c.eg && 1 - (leps - 4) > gamma_table_bits) {
        series::constant_plan gp;
        if (series::constant_query(series::constant_id::gamma, leps - 4, series::series_limits{}, series::series_switches{}, gp).ok())
            extra = sbn4::algo::max(extra, gp.frame_bytes);
    }
    return m.used ? m.used + extra : extra;
}
uint64_t int_frame(const int_shape &c, int64_t leps, gamma_fn fn) noexcept {
    if (!c.use || !c.pw) return c.use ? 0 : UINT64_MAX / 4;
    int_plan q;
    int_shape_run(q, c, leps, fn);
    return int_frame(c, q, leps, fn);
}
