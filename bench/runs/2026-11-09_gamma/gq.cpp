// special::gamma_call against MPFR 4.2 on random arguments (bench/runs/2026-11-09_gamma): x = r + u with r in
// [-R, R] and u random, near 0 (2^-k), near 1/2, exact integers and half-integers, short and long fractions, and the
// zeros of log|Gamma| (1, 2, -2.457..., -2.747...) and of psi (1.4616..., -0.5040..., -1.5734...), integers below 2^18 (the
// integer route); p from a list; leps relative (floor(log2 |f|) - p) or absolute (-p);
// Gamma, 1/Gamma, log|Gamma| (with the sign), psi, with a context covering the call, a short one, or none. Every call on a
// frame of exactly gamma_frame bytes, or a third of them gamma_frame_least (the low-memory route), the peak checked, and
// z of gamma_need limbs (a sentinel after it). The reference at
// p + 256 bits (MPFR's correctly rounded values); |z - f| < 2^leps required.
// usage: gq [cases] [seed]
#include <gmp.h>
#include <mpfr.h>
#include "special/gamma.hpp"
#include "region/region.hpp"
#include <cmath>
#include <sanitizer/asan_interface.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace sbn4;
using namespace sbn4::special;
static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint64_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static void to_mpfr(mpfr_t r, const fx &x) {
    const int64_t n = fp::len(x.ns);
    if (!n) { mpfr_set_zero(r, 1); return; }
    mpz_t z; mpz_init(z);
    mpz_import(z, size_t(n), -1, 8, 0, 0, x.d);
    mpfr_set_z(r, z, MPFR_RNDN);
    mpfr_mul_2si(r, r, 64 * (x.e - n), MPFR_RNDN);
    if (x.ns & fp::sign_bit) mpfr_neg(r, r, MPFR_RNDN);
    mpz_clear(z);
}
// x (exact) from an mpfr value: the limbs of |v| 2^(64 L) rounded down, L fraction limbs
static fx from_mpfr(std::vector<uint64_t> &d, const mpfr_t v, size_t L) {
    mpfr_t t; mpfr_init2(t, mpfr_get_prec(v) + 64);
    mpfr_abs(t, v, MPFR_RNDN);
    mpfr_mul_2si(t, t, 64 * long(L), MPFR_RNDN);
    mpz_t z; mpz_init(z);
    mpfr_get_z(z, t, MPFR_RNDD);
    size_t n = 0;
    d.assign(L + 4, 0);
    mpz_export(d.data(), &n, -1, 8, 0, 0, z);
    while (n && !d[n - 1]) --n;
    const bool neg = mpfr_sgn(v) < 0;
    mpz_clear(z); mpfr_clear(t);
    return fx{d.data(), int64_t(n) - int64_t(L), uint64_t(n) | (neg && n ? fp::sign_bit : 0)};
}
int main(int argc, char **argv) {
    const long cases = argc > 1 ? atol(argv[1]) : 3000;
    if (argc > 2) rs ^= strtoull(argv[2], nullptr, 0) * 0x2545F4914F6CDD1Dull;
    region reg; region_options o; o.bytes = uint64_t(8) << 30;
    if (!reg.create(o).ok()) return 5;
    const exec &e = reg.exec();
    const long ps[] = {8, 30, 53, 64, 65, 100, 128, 150, 192, 200, 250, 256, 300, 384, 500, 512, 700, 1000, 1024, 1300, 1536, 2000, 2200, 2272, 2300, 2600, 3000, 4096};
    // contexts per p (built once), at p + 64 and at p / 2 (short: the call builds its own)
    std::vector<std::vector<uint64_t>> cst(sizeof ps / sizeof *ps);
    std::vector<gamma_ctx> ctxs(sizeof ps / sizeof *ps);
    for (size_t i = 0; i < sizeof ps / sizeof *ps; ++i) {
        gamma_ctx_plan cp;
        if (!gamma_ctx_query(ps[i] + 64, gamma_limits{}, cp).ok()) return 6;
        cst[i].assign(cp.storage_bytes / 8 + 1, 0);
        frame_scope sc(e.stack);
        if (!gamma_ctx_execute(cp, e, cst[i].data(), ctxs[i]).ok()) return 7;
    }
    unsigned bad = 0, checked = 0, zeros = 0;
    mpfr_t mx, mf, mz, md, mt;
    mpfr_inits2(64, mx, mf, mz, md, mt, (mpfr_ptr)0);
    std::vector<uint64_t> xd, fm, z;
    for (long c = 0; c < cases; ++c) {
        const size_t pi = rnd() % (sizeof ps / sizeof *ps);
        const long p = ps[pi];
        const int kind = int(rnd() % 8);
        const int64_t R = (rnd() % 4 == 0) ? 3000 : (rnd() % 2 ? 400 : 8);
        const int64_t r = int64_t(rnd() % uint64_t(2 * R + 1)) - R;
        const size_t L = kind == 5 ? 1 : kind == 6 ? size_t(3 * p / 64 + 3) : size_t(p / 64 + 2);
        mpfr_set_prec(mx, mpfr_prec_t(64 * L + 160));
        mpfr_set_si(mx, long(r), MPFR_RNDN);
        mpfr_set_prec(mt, mpfr_prec_t(64 * L + 160));
        // u
        mpz_t zz; mpz_init(zz);
        std::vector<uint64_t> rl(L);
        for (auto &w : rl) w = rnd();
        mpz_import(zz, L, -1, 8, 0, 0, rl.data());
        mpfr_set_z(mt, zz, MPFR_RNDN);
        mpfr_mul_2si(mt, mt, -64 * long(L), MPFR_RNDN);   // [0, 1)
        mpz_clear(zz);
        switch (kind) {
        case 0: case 5: case 6: mpfr_sub_d(mt, mt, 0.5, MPFR_RNDN); break;                       // (-1/2, 1/2)
        case 1: mpfr_mul_2si(mt, mt, -long(rnd() % uint64_t(64 * L + 60)), MPFR_RNDN);           // near r
            if (rnd() & 1) mpfr_neg(mt, mt, MPFR_RNDN);
            break;
        case 2: mpfr_mul_2si(mt, mt, -long(rnd() % uint64_t(64 * L)), MPFR_RNDN);                // near r + 1/2
            mpfr_add_d(mt, mt, (rnd() & 1) ? 0.5 : -0.5, MPFR_RNDN);
            break;
        case 3: mpfr_set_d(mt, (rnd() & 1) ? 0.5 : 0.0, MPFR_RNDN); break;                       // exact
        case 4: {                                                                               // log|Gamma|'s zeros
            const double zs[] = {1, 2, -2.4570247382208005860, -2.7476826467274126919,   // log|Gamma|'s; psi's:
                                 1.4616321449683623413, -0.50408300826445540925, -1.5734984731623904588};
            const double z0 = zs[rnd() % 7];
            mpfr_set_si(mx, 0, MPFR_RNDN);
            mpfr_set_d(md, z0, MPFR_RNDN);
            mpfr_mul_2si(mt, mt, -long(rnd() % 200), MPFR_RNDN);
            if (rnd() & 1) mpfr_neg(mt, mt, MPFR_RNDN);
            mpfr_add(mt, mt, md, MPFR_RNDN);
            break;
        }
        default: {                                                                              // large integers (the integer route)
            const uint64_t n = 1 + rnd() % (uint64_t(1) << (4 + rnd() % 15));
            mpfr_set_ui(mx, (unsigned long)n, MPFR_RNDN);
            mpfr_set_d(mt, 0.0, MPFR_RNDN);
            break;
        }
        }
        mpfr_add(mx, mx, mt, MPFR_RNDN);
        const fx x = from_mpfr(xd, mx, L);
        if (!fp::len(x.ns)) continue;
        to_mpfr(mt, x);   // the exact argument
        mpfr_set_prec(mx, mpfr_get_prec(mt));
        mpfr_set(mx, mt, MPFR_RNDN);
        const bool pole = mpfr_integer_p(mx) && mpfr_sgn(mx) <= 0;
        const gamma_fn fn = gamma_fn(rnd() % 4);
        const int cm = int(rnd() % 3);   // 0 none, 1 covering, 2 the context of a smaller p
        const gamma_ctx *ctx = cm == 0 ? nullptr : cm == 1 ? &ctxs[pi] : &ctxs[pi ? pi - 1 : 0];
        // the reference
        mpfr_set_prec(mf, mpfr_prec_t(p + 256));
        int sg = 1;
        if (!pole) {
            if (fn == gamma_fn::lgamma) mpfr_lgamma(mf, &sg, mx, MPFR_RNDN);
            else if (fn == gamma_fn::digamma) {
                mpfr_digamma(mf, mx, MPFR_RNDN);
                mpfr_t tg; mpfr_init2(tg, 64); mpfr_gamma(tg, mx, MPFR_RNDN); sg = mpfr_sgn(tg) < 0 ? -1 : 1; mpfr_clear(tg);
            } else {
                mpfr_gamma(mf, mx, MPFR_RNDN);
                sg = mpfr_sgn(mf) < 0 ? -1 : 1;
                if (fn == gamma_fn::rgamma) mpfr_ui_div(mf, 1, mf, MPFR_RNDN);
            }
        }
        long lf = pole ? 0 : (mpfr_zero_p(mf) ? -100000 : long(mpfr_get_exp(mf)) - 1);
        const bool absl = rnd() % 4 == 0;
        int64_t leps = absl ? -p : lf - p;
        if (pole) leps = -p;
        if (!pole && absl && lf - (p + 256) > leps - 64) {   // an absolute request on a large value: the reference to 2^(leps - 256)
            mpfr_set_prec(mf, mpfr_prec_t(lf - leps + 256));
            if (fn == gamma_fn::lgamma) mpfr_lgamma(mf, &sg, mx, MPFR_RNDN);
            else if (fn == gamma_fn::digamma) mpfr_digamma(mf, mx, MPFR_RNDN);
            else {
                mpfr_gamma(mf, mx, MPFR_RNDN);
                if (fn == gamma_fn::rgamma) mpfr_ui_div(mf, 1, mf, MPFR_RNDN);
            }
        }
        const bool least = rnd() % 3 == 0;   // a frame of the least route's quote (the low-memory route where it is smaller)
        const uint64_t need = least ? gamma_frame_least(x, leps, fn, ctx) : gamma_frame(x, leps, fn, ctx);
        const int64_t zn = gamma_need(x, leps, fn);
        // (a frame of the quote; GQ_ROOM=1: twice the quote plus 1 MB, to report overruns instead of crashing)
        const bool roomy = getenv("GQ_ROOM") != nullptr;
        const uint64_t room = roomy ? 2 * need + (1 << 20) : need;
        fm.assign(size_t(room / 8) + 2, 0);
        frame f(fm.data(), size_t(room));
        z.assign(size_t(zn) + 1, 0x5555555555555555ull);
        fxr out{0, 0};
        int csg = 0;
        const status s = gamma_call(exec{f, e.team}, out, z.data(), x, leps, fn, ctx, &csg);
        const size_t fpeak = f.peak();
        ASAN_UNPOISON_MEMORY_REGION(fm.data(), fm.size() * 8);   // (checked frames poison what they release)
        ++checked;
        if (pole) {
            const bool ok = fn == gamma_fn::rgamma ? (s.ok() && !fp::len(out.ns)) : s.about == subject::domain;
            if (!ok) { ++bad; std::printf("pole r %lld fn %d: status %d\n", (long long)r, int(fn), int(s.c)); }
            continue;
        }
        if (!s.ok()) { ++bad; std::printf("p %ld kind %d r %lld fn %d ctx %d: status %d about %d need %llu\n", p, kind, (long long)r, int(fn), cm, int(s.c), int(s.about), (unsigned long long)need); continue; }
        if (fpeak > need) { ++bad; std::printf("p %ld kind %d r %lld fn %d: frame %zu over %llu\n", p, kind, (long long)r, int(fn), fpeak, (unsigned long long)need); }
        if (z.back() != 0x5555555555555555ull) { ++bad; std::printf("p %ld kind %d r %lld fn %d: z beyond gamma_need %lld\n", p, kind, (long long)r, int(fn), (long long)zn); }
        if (csg != sg) { ++bad; std::printf("p %ld kind %d r %lld fn %d: sign %d, MPFR %d\n", p, kind, (long long)r, int(fn), csg, sg); }
        const fx zz2{z.data(), out.e, out.ns};
        mpfr_set_prec(mz, mpfr_prec_t(64 * (fp::len(out.ns) + 2)));
        to_mpfr(mz, zz2);
        mpfr_set_prec(md, mpfr_get_prec(mf) + mpfr_prec_t(64 * (fp::len(out.ns) + 2)));
        mpfr_sub(md, mz, mf, MPFR_RNDN);
        if (!fp::len(out.ns)) ++zeros;
        if (!mpfr_zero_p(md) && mpfr_get_exp(md) - 1 >= leps) {   // |d| >= 2^(exp - 1)
            mpfr_abs(md, md, MPFR_RNDN);
            mpfr_mul_2si(md, md, -leps, MPFR_RNDN);
            if (mpfr_cmp_ui(md, 1) >= 0) {
                ++bad;
                std::printf("p %ld kind %d r %lld fn %d ctx %d leps %lld (%s): |z - f| = %.3f 2^leps\n", p, kind, (long long)r, int(fn), cm,
                            (long long)leps, absl ? "abs" : "rel", mpfr_get_d(md, MPFR_RNDN));
            }
        }
    }
    std::printf("gq: %u calls, %u failures (%u zero results)\n", checked, bad, zeros);
    return bad ? 1 : 0;
}
