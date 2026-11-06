/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* fpbench's competitor rows (fpcomp.h): the research copy's comp6.c calls (MPFR RNDZ, arf ARF_RND_DOWN, nfloat, mpf, arb,
   mp_real; FLINT's headers are C, so this file is C), on a pool of up to COMP_PMAX slots. */
#include <gmp.h>
#include <mpfr.h>
#include <flint/flint.h>
#include <flint/arf.h>
#include <flint/arb.h>
#include <flint/gr.h>
#include <flint/nfloat.h>
#include <flint/mp_real.h>
#include "fpcomp.h"

#define P COMP_PMAX
static long nout, prec;
static int np, inited, nok;
static const comp_fx *g_a, *g_b;
static mpfr_t ma[P], mb[P], mz[P];
static arf_t fa[P], fb[P], fz[P];
static arb_t xa[P], xb[P], xz[P];
static mpf_t pa[P], pb[P], pz[P];
static mp_real_t ra[P], rb[P], rz[P], rone;
static gr_ctx_t nctx;
static ulong na[P][NFLOAT_MAX_ALLOC], nb[P][NFLOAT_MAX_ALLOC], nz[P][NFLOAT_MAX_ALLOC];

void comp_setup(const comp_fx *a, const comp_fx *b, int slots, long nout_limbs) {
    nout = nout_limbs;
    prec = 64 * nout;
    np = slots;
    g_a = a, g_b = b;
    if (!inited) {
        for (int i = 0; i < P; ++i) {
            mpfr_inits2(64, ma[i], mb[i], mz[i], (mpfr_ptr)0);
            arf_init(fa[i]); arf_init(fb[i]); arf_init(fz[i]);
            arb_init(xa[i]); arb_init(xb[i]); arb_init(xz[i]);
            mpf_init2(pa[i], 64); mpf_init2(pb[i], 64); mpf_init2(pz[i], 64);
            mp_real_init(ra[i]); mp_real_init(rb[i]); mp_real_init(rz[i]);
        }
        mp_real_init(rone);
        mp_real_set_ui(rone, 1);
        inited = 1;
    } else if (nok) gr_ctx_clear(nctx);
    nok = nout <= NFLOAT_MAX_LIMBS && nfloat_ctx_init(nctx, prec, 0) == GR_SUCCESS;
    mpz_t z;
    mpz_init(z);
    for (int i = 0; i < np; ++i)
        for (int k = 0; k < 2; ++k) {
            const comp_fx *v = k ? &b[i] : &a[i];
            long n = (long)(v->ns & ~(1ull << 63)), eb = 64 * (long)(v->e - n), bits = 64 * n;
            int neg = (int)(v->ns >> 63);
            mpz_import(z, (size_t)n, -1, 8, 0, 0, v->d);
            if (neg) mpz_neg(z, z);
            mpfr_ptr m = k ? mb[i] : ma[i];
            mpfr_set_prec(m, bits);
            mpfr_set_z_2exp(m, z, eb, MPFR_RNDN);
            arf_ptr f = k ? fb[i] : fa[i];
            arf_set_mpz(f, z);
            arf_mul_2exp_si(f, f, eb);
            arb_set_arf(k ? xb[i] : xa[i], f);
            mpf_ptr q = k ? pb[i] : pa[i];
            mpf_set_prec(q, bits);
            mpf_set_z(q, z);
            if (eb >= 0) mpf_mul_2exp(q, q, (unsigned long)eb); else mpf_div_2exp(q, q, (unsigned long)(-eb));
            mp_real_ptr r = k ? rb[i] : ra[i];
            _mp_real_set_mpn_2exp(r, v->d, (slong)n, eb);
            r->negative = neg;
            if (nok) nfloat_set_arf(k ? nb[i] : na[i], f, nctx);
            if (!k) { mpfr_set_prec(mz[i], prec); mpf_set_prec(pz[i], prec); }
        }
    mpz_clear(z);
}

int comp_has(int lib, int op) {
    if (op == COMP_CBRT || op == COMP_ROOT7) return lib == COMP_MPFR || lib == COMP_ARB || lib == COMP_MPREAL;
    if (op == COMP_POW) return lib == COMP_MPFR || lib == COMP_ARB;
    if (op == COMP_EXP) return lib == COMP_MPFR || lib == COMP_ARB || lib == COMP_MPREAL || (lib == COMP_NFLOAT && nok);
    if (op == COMP_EXPM1) return lib == COMP_MPFR || lib == COMP_ARB || (lib == COMP_NFLOAT && nok);
    if (op == COMP_LOG) return lib == COMP_MPFR || lib == COMP_ARB || lib == COMP_MPREAL || (lib == COMP_NFLOAT && nok);
    if (op == COMP_LOG1P) return lib == COMP_MPFR || lib == COMP_ARB || (lib == COMP_NFLOAT && nok);
    if (op == COMP_SIN || op == COMP_COS || op == COMP_ATAN) return lib == COMP_MPFR || lib == COMP_ARB || lib == COMP_MPREAL;
    if (op == COMP_TAN || op == COMP_ASIN || op == COMP_ACOS || op == COMP_ATAN2 || (op >= COMP_SINH && op <= COMP_ATANH)) return lib == COMP_MPFR || lib == COMP_ARB;
    if (lib == COMP_NFLOAT) return nok;
    if (lib == COMP_MPF) return op != COMP_RSQRT;
    return lib >= 0 && lib < COMP_NLIB;
}

static inline int slot(const comp_fx *v) { return v >= g_a && v < g_a + np ? (int)(v - g_a) : (int)(v - g_b); }

/* one wrapper per (library, operation): the kernels' signature, the slot from the operand's address */
#define U(NAME, CALL) static comp_fxr NAME(uint64_t *z_, const comp_fx *v_, int64_t l_) { \
    (void)z_; (void)l_; const int i = slot(v_); CALL; comp_fxr r = {0, 0}; return r; }
#define B(NAME, CALL) static comp_fxr NAME(uint64_t *z_, const comp_fx *a_, const comp_fx *b_, int64_t l_) { \
    (void)z_; (void)b_; (void)l_; const int i = (int)(a_ - g_a); CALL; comp_fxr r = {0, 0}; return r; }
U(mpfr_inv_, mpfr_ui_div(mz[i], 1, mb[i], MPFR_RNDZ))
U(arf_inv_, arf_ui_div(fz[i], 1, fb[i], prec, ARF_RND_DOWN))
U(nfloat_inv_, nfloat_inv(nz[i], nb[i], nctx))
U(mpf_inv_, mpf_ui_div(pz[i], 1, pb[i]))
U(arb_inv_, arb_inv(xz[i], xb[i], prec))
U(mpreal_inv_, mp_real_div(rz[i], rone, rb[i], nout))
U(mpfr_sqrt_, mpfr_sqrt(mz[i], ma[i], MPFR_RNDZ))
U(arf_sqrt_, arf_sqrt(fz[i], fa[i], prec, ARF_RND_DOWN))
U(nfloat_sqrt_, nfloat_sqrt(nz[i], na[i], nctx))
U(mpf_sqrt_, mpf_sqrt(pz[i], pa[i]))
U(arb_sqrt_, arb_sqrt(xz[i], xa[i], prec))
U(mpreal_sqrt_, mp_real_sqrt(rz[i], ra[i], nout))
U(mpfr_rsqrt_, mpfr_rec_sqrt(mz[i], ma[i], MPFR_RNDZ))
U(arf_rsqrt_, arf_rsqrt(fz[i], fa[i], prec, ARF_RND_DOWN))
U(nfloat_rsqrt_, nfloat_rsqrt(nz[i], na[i], nctx))
U(arb_rsqrt_, arb_rsqrt(xz[i], xa[i], prec))
U(mpreal_rsqrt_, mp_real_rsqrt(rz[i], ra[i], nout))
U(mpfr_cbrt_, mpfr_cbrt(mz[i], ma[i], MPFR_RNDZ))
U(arb_cbrt_, arb_root_ui(xz[i], xa[i], 3, prec))
U(mpreal_cbrt_, mp_real_root_ui(rz[i], ra[i], 3, nout))
U(mpfr_root7_, mpfr_rootn_ui(mz[i], ma[i], 7, MPFR_RNDZ))
U(arb_root7_, arb_root_ui(xz[i], xa[i], 7, prec))
U(mpreal_root7_, mp_real_root_ui(rz[i], ra[i], 7, nout))
B(mpfr_pow_, mpfr_pow(mz[i], ma[i], mb[i], MPFR_RNDZ))
B(arb_pow_, arb_pow(xz[i], xa[i], xb[i], prec))
U(mpfr_exp_, mpfr_exp(mz[i], ma[i], MPFR_RNDZ))
U(arb_exp_, arb_exp(xz[i], xa[i], prec))
U(nfloat_exp_, nfloat_exp(nz[i], na[i], nctx))
U(mpreal_exp_, mp_real_exp_bits(rz[i], ra[i], prec))
U(mpfr_expm1_, mpfr_expm1(mz[i], ma[i], MPFR_RNDZ))
U(arb_expm1_, arb_expm1(xz[i], xa[i], prec))
U(nfloat_expm1_, nfloat_expm1(nz[i], na[i], nctx))
U(mpfr_log_, mpfr_log(mz[i], ma[i], MPFR_RNDZ))
U(arb_log_, arb_log(xz[i], xa[i], prec))
U(nfloat_log_, nfloat_log(nz[i], na[i], nctx))
U(mpreal_log_, mp_real_log_bits(rz[i], ra[i], prec))
U(mpfr_log1p_, mpfr_log1p(mz[i], ma[i], MPFR_RNDZ))
U(arb_log1p_, arb_log1p(xz[i], xa[i], prec))
U(mpfr_sin_, mpfr_sin(mz[i], ma[i], MPFR_RNDZ))
U(arb_sin_, arb_sin(xz[i], xa[i], prec))
U(mpreal_sin_, mp_real_sin_cos_bits(rz[i], NULL, ra[i], prec))
U(mpfr_cos_, mpfr_cos(mz[i], ma[i], MPFR_RNDZ))
U(arb_cos_, arb_cos(xz[i], xa[i], prec))
U(mpreal_cos_, mp_real_sin_cos_bits(NULL, rz[i], ra[i], prec))
U(mpfr_atan_, mpfr_atan(mz[i], ma[i], MPFR_RNDZ))
U(arb_atan_, arb_atan(xz[i], xa[i], prec))
U(mpreal_atan_, mp_real_atan_bits(rz[i], ra[i], prec))
U(mpfr_tan_, mpfr_tan(mz[i], ma[i], MPFR_RNDZ))
U(arb_tan_, arb_tan(xz[i], xa[i], prec))
U(mpfr_asin_, mpfr_asin(mz[i], ma[i], MPFR_RNDZ))
U(arb_asin_, arb_asin(xz[i], xa[i], prec))
U(mpfr_acos_, mpfr_acos(mz[i], ma[i], MPFR_RNDZ))
U(arb_acos_, arb_acos(xz[i], xa[i], prec))
U(nfloat_log1p_, nfloat_log1p(nz[i], na[i], nctx))
U(mpfr_sqr_, mpfr_sqr(mz[i], ma[i], MPFR_RNDZ))
U(arf_sqr_, arf_mul(fz[i], fa[i], fa[i], prec, ARF_RND_DOWN))
U(nfloat_sqr_, nfloat_sqr(nz[i], na[i], nctx))
U(mpf_sqr_, mpf_mul(pz[i], pa[i], pa[i]))
U(arb_sqr_, arb_mul(xz[i], xa[i], xa[i], prec))
U(mpreal_sqr_, mp_real_mul(rz[i], ra[i], ra[i], nout))
B(mpfr_div_, mpfr_div(mz[i], ma[i], mb[i], MPFR_RNDZ))
B(arf_div_, arf_div(fz[i], fa[i], fb[i], prec, ARF_RND_DOWN))
B(nfloat_div_, nfloat_div(nz[i], na[i], nb[i], nctx))
B(mpf_div_, mpf_div(pz[i], pa[i], pb[i]))
B(arb_div_, arb_div(xz[i], xa[i], xb[i], prec))
B(mpfr_atan2_, mpfr_atan2(mz[i], ma[i], mb[i], MPFR_RNDZ))
B(arb_atan2_, arb_atan2(xz[i], xa[i], xb[i], prec))
U(mpfr_sinh_, mpfr_sinh(mz[i], ma[i], MPFR_RNDZ))
U(arb_sinh_, arb_sinh(xz[i], xa[i], prec))
U(mpfr_cosh_, mpfr_cosh(mz[i], ma[i], MPFR_RNDZ))
U(arb_cosh_, arb_cosh(xz[i], xa[i], prec))
U(mpfr_tanh_, mpfr_tanh(mz[i], ma[i], MPFR_RNDZ))
U(arb_tanh_, arb_tanh(xz[i], xa[i], prec))
U(mpfr_asinh_, mpfr_asinh(mz[i], ma[i], MPFR_RNDZ))
U(arb_asinh_, arb_asinh(xz[i], xa[i], prec))
U(mpfr_acosh_, mpfr_acosh(mz[i], ma[i], MPFR_RNDZ))
U(arb_acosh_, arb_acosh(xz[i], xa[i], prec))
U(mpfr_atanh_, mpfr_atanh(mz[i], ma[i], MPFR_RNDZ))
U(arb_atanh_, arb_atanh(xz[i], xa[i], prec))
B(mpreal_div_, mp_real_div(rz[i], ra[i], rb[i], nout))
B(mpfr_add_, mpfr_add(mz[i], ma[i], mb[i], MPFR_RNDZ))
B(arf_add_, arf_add(fz[i], fa[i], fb[i], prec, ARF_RND_DOWN))
B(nfloat_add_, nfloat_add(nz[i], na[i], nb[i], nctx))
B(mpf_add_, mpf_add(pz[i], pa[i], pb[i]))
B(arb_add_, arb_add(xz[i], xa[i], xb[i], prec))
B(mpreal_add_, mp_real_add(rz[i], ra[i], rb[i], nout))
B(mpfr_sub_, mpfr_sub(mz[i], ma[i], mb[i], MPFR_RNDZ))
B(arf_sub_, arf_sub(fz[i], fa[i], fb[i], prec, ARF_RND_DOWN))
B(nfloat_sub_, nfloat_sub(nz[i], na[i], nb[i], nctx))
B(mpf_sub_, mpf_sub(pz[i], pa[i], pb[i]))
B(arb_sub_, arb_sub(xz[i], xa[i], xb[i], prec))
B(mpreal_sub_, mp_real_sub(rz[i], ra[i], rb[i], nout))
B(mpfr_mul_, mpfr_mul(mz[i], ma[i], mb[i], MPFR_RNDZ))
B(arf_mul_, arf_mul(fz[i], fa[i], fb[i], prec, ARF_RND_DOWN))
B(nfloat_mul_, nfloat_mul(nz[i], na[i], nb[i], nctx))
B(mpf_mul_, mpf_mul(pz[i], pa[i], pb[i]))
B(arb_mul_, arb_mul(xz[i], xa[i], xb[i], prec))
B(mpreal_mul_, mp_real_mul(rz[i], ra[i], rb[i], nout))

/* one hot round: the research copy's THR loop body (every slot, a compiler barrier after each call) */
#define LOOP(CALL) for (int i = 0; i < np; ++i) { CALL; __asm__ volatile("" ::: "memory"); } return 1;
int comp_round(int lib, int op) {
    switch (op * 8 + lib) {
    case COMP_INV * 8 + COMP_MPFR: LOOP(mpfr_ui_div(mz[i], 1, mb[i], MPFR_RNDZ))
    case COMP_INV * 8 + COMP_ARF: LOOP(arf_ui_div(fz[i], 1, fb[i], prec, ARF_RND_DOWN))
    case COMP_INV * 8 + COMP_NFLOAT: LOOP(nfloat_inv(nz[i], nb[i], nctx))
    case COMP_INV * 8 + COMP_MPF: LOOP(mpf_ui_div(pz[i], 1, pb[i]))
    case COMP_INV * 8 + COMP_ARB: LOOP(arb_inv(xz[i], xb[i], prec))
    case COMP_INV * 8 + COMP_MPREAL: LOOP(mp_real_div(rz[i], rone, rb[i], nout))
    case COMP_DIV * 8 + COMP_MPFR: LOOP(mpfr_div(mz[i], ma[i], mb[i], MPFR_RNDZ))
    case COMP_DIV * 8 + COMP_ARF: LOOP(arf_div(fz[i], fa[i], fb[i], prec, ARF_RND_DOWN))
    case COMP_DIV * 8 + COMP_NFLOAT: LOOP(nfloat_div(nz[i], na[i], nb[i], nctx))
    case COMP_DIV * 8 + COMP_MPF: LOOP(mpf_div(pz[i], pa[i], pb[i]))
    case COMP_DIV * 8 + COMP_ARB: LOOP(arb_div(xz[i], xa[i], xb[i], prec))
    case COMP_DIV * 8 + COMP_MPREAL: LOOP(mp_real_div(rz[i], ra[i], rb[i], nout))
    case COMP_SQRT * 8 + COMP_MPFR: LOOP(mpfr_sqrt(mz[i], ma[i], MPFR_RNDZ))
    case COMP_SQRT * 8 + COMP_ARF: LOOP(arf_sqrt(fz[i], fa[i], prec, ARF_RND_DOWN))
    case COMP_SQRT * 8 + COMP_NFLOAT: LOOP(nfloat_sqrt(nz[i], na[i], nctx))
    case COMP_SQRT * 8 + COMP_MPF: LOOP(mpf_sqrt(pz[i], pa[i]))
    case COMP_SQRT * 8 + COMP_ARB: LOOP(arb_sqrt(xz[i], xa[i], prec))
    case COMP_SQRT * 8 + COMP_MPREAL: LOOP(mp_real_sqrt(rz[i], ra[i], nout))
    case COMP_RSQRT * 8 + COMP_MPFR: LOOP(mpfr_rec_sqrt(mz[i], ma[i], MPFR_RNDZ))
    case COMP_RSQRT * 8 + COMP_ARF: LOOP(arf_rsqrt(fz[i], fa[i], prec, ARF_RND_DOWN))
    case COMP_RSQRT * 8 + COMP_NFLOAT: LOOP(nfloat_rsqrt(nz[i], na[i], nctx))
    case COMP_RSQRT * 8 + COMP_ARB: LOOP(arb_rsqrt(xz[i], xa[i], prec))
    case COMP_RSQRT * 8 + COMP_MPREAL: LOOP(mp_real_rsqrt(rz[i], ra[i], nout))
    case COMP_CBRT * 8 + COMP_MPFR: LOOP(mpfr_cbrt(mz[i], ma[i], MPFR_RNDZ))
    case COMP_CBRT * 8 + COMP_ARB: LOOP(arb_root_ui(xz[i], xa[i], 3, prec))
    case COMP_CBRT * 8 + COMP_MPREAL: LOOP(mp_real_root_ui(rz[i], ra[i], 3, nout))
    case COMP_EXP * 8 + COMP_MPFR: LOOP(mpfr_exp(mz[i], ma[i], MPFR_RNDZ))
    case COMP_EXP * 8 + COMP_ARB: LOOP(arb_exp(xz[i], xa[i], prec))
    case COMP_EXP * 8 + COMP_NFLOAT: LOOP(nfloat_exp(nz[i], na[i], nctx))
    case COMP_EXP * 8 + COMP_MPREAL: LOOP(mp_real_exp_bits(rz[i], ra[i], prec))
    case COMP_EXPM1 * 8 + COMP_MPFR: LOOP(mpfr_expm1(mz[i], ma[i], MPFR_RNDZ))
    case COMP_EXPM1 * 8 + COMP_ARB: LOOP(arb_expm1(xz[i], xa[i], prec))
    case COMP_EXPM1 * 8 + COMP_NFLOAT: LOOP(nfloat_expm1(nz[i], na[i], nctx))
    case COMP_LOG * 8 + COMP_MPFR: LOOP(mpfr_log(mz[i], ma[i], MPFR_RNDZ))
    case COMP_LOG * 8 + COMP_ARB: LOOP(arb_log(xz[i], xa[i], prec))
    case COMP_LOG * 8 + COMP_NFLOAT: LOOP(nfloat_log(nz[i], na[i], nctx))
    case COMP_LOG * 8 + COMP_MPREAL: LOOP(mp_real_log_bits(rz[i], ra[i], prec))
    case COMP_LOG1P * 8 + COMP_MPFR: LOOP(mpfr_log1p(mz[i], ma[i], MPFR_RNDZ))
    case COMP_LOG1P * 8 + COMP_ARB: LOOP(arb_log1p(xz[i], xa[i], prec))
    case COMP_LOG1P * 8 + COMP_NFLOAT: LOOP(nfloat_log1p(nz[i], na[i], nctx))
    case COMP_SIN * 8 + COMP_MPFR: LOOP(mpfr_sin(mz[i], ma[i], MPFR_RNDZ))
    case COMP_SIN * 8 + COMP_ARB: LOOP(arb_sin(xz[i], xa[i], prec))
    case COMP_SIN * 8 + COMP_MPREAL: LOOP(mp_real_sin_cos_bits(rz[i], NULL, ra[i], prec))
    case COMP_COS * 8 + COMP_MPFR: LOOP(mpfr_cos(mz[i], ma[i], MPFR_RNDZ))
    case COMP_COS * 8 + COMP_ARB: LOOP(arb_cos(xz[i], xa[i], prec))
    case COMP_COS * 8 + COMP_MPREAL: LOOP(mp_real_sin_cos_bits(NULL, rz[i], ra[i], prec))
    case COMP_ATAN * 8 + COMP_MPFR: LOOP(mpfr_atan(mz[i], ma[i], MPFR_RNDZ))
    case COMP_ATAN * 8 + COMP_ARB: LOOP(arb_atan(xz[i], xa[i], prec))
    case COMP_ATAN * 8 + COMP_MPREAL: LOOP(mp_real_atan_bits(rz[i], ra[i], prec))
    case COMP_TAN * 8 + COMP_MPFR: LOOP(mpfr_tan(mz[i], ma[i], MPFR_RNDZ))
    case COMP_TAN * 8 + COMP_ARB: LOOP(arb_tan(xz[i], xa[i], prec))
    case COMP_ASIN * 8 + COMP_MPFR: LOOP(mpfr_asin(mz[i], ma[i], MPFR_RNDZ))
    case COMP_ASIN * 8 + COMP_ARB: LOOP(arb_asin(xz[i], xa[i], prec))
    case COMP_ACOS * 8 + COMP_MPFR: LOOP(mpfr_acos(mz[i], ma[i], MPFR_RNDZ))
    case COMP_ACOS * 8 + COMP_ARB: LOOP(arb_acos(xz[i], xa[i], prec))
    case COMP_ATAN2 * 8 + COMP_MPFR: LOOP(mpfr_atan2(mz[i], ma[i], mb[i], MPFR_RNDZ))
    case COMP_ATAN2 * 8 + COMP_ARB: LOOP(arb_atan2(xz[i], xa[i], xb[i], prec))
    case COMP_SINH * 8 + COMP_MPFR: LOOP(mpfr_sinh(mz[i], ma[i], MPFR_RNDZ))
    case COMP_SINH * 8 + COMP_ARB: LOOP(arb_sinh(xz[i], xa[i], prec))
    case COMP_COSH * 8 + COMP_MPFR: LOOP(mpfr_cosh(mz[i], ma[i], MPFR_RNDZ))
    case COMP_COSH * 8 + COMP_ARB: LOOP(arb_cosh(xz[i], xa[i], prec))
    case COMP_TANH * 8 + COMP_MPFR: LOOP(mpfr_tanh(mz[i], ma[i], MPFR_RNDZ))
    case COMP_TANH * 8 + COMP_ARB: LOOP(arb_tanh(xz[i], xa[i], prec))
    case COMP_ASINH * 8 + COMP_MPFR: LOOP(mpfr_asinh(mz[i], ma[i], MPFR_RNDZ))
    case COMP_ASINH * 8 + COMP_ARB: LOOP(arb_asinh(xz[i], xa[i], prec))
    case COMP_ACOSH * 8 + COMP_MPFR: LOOP(mpfr_acosh(mz[i], ma[i], MPFR_RNDZ))
    case COMP_ACOSH * 8 + COMP_ARB: LOOP(arb_acosh(xz[i], xa[i], prec))
    case COMP_ATANH * 8 + COMP_MPFR: LOOP(mpfr_atanh(mz[i], ma[i], MPFR_RNDZ))
    case COMP_ATANH * 8 + COMP_ARB: LOOP(arb_atanh(xz[i], xa[i], prec))
    case COMP_ROOT7 * 8 + COMP_MPFR: LOOP(mpfr_rootn_ui(mz[i], ma[i], 7, MPFR_RNDZ))
    case COMP_ROOT7 * 8 + COMP_ARB: LOOP(arb_root_ui(xz[i], xa[i], 7, prec))
    case COMP_ROOT7 * 8 + COMP_MPREAL: LOOP(mp_real_root_ui(rz[i], ra[i], 7, nout))
    case COMP_POW * 8 + COMP_MPFR: LOOP(mpfr_pow(mz[i], ma[i], mb[i], MPFR_RNDZ))
    case COMP_POW * 8 + COMP_ARB: LOOP(arb_pow(xz[i], xa[i], xb[i], prec))
    case COMP_ADD * 8 + COMP_MPFR: LOOP(mpfr_add(mz[i], ma[i], mb[i], MPFR_RNDZ))
    case COMP_ADD * 8 + COMP_ARF: LOOP(arf_add(fz[i], fa[i], fb[i], prec, ARF_RND_DOWN))
    case COMP_ADD * 8 + COMP_NFLOAT: LOOP(nfloat_add(nz[i], na[i], nb[i], nctx))
    case COMP_ADD * 8 + COMP_MPF: LOOP(mpf_add(pz[i], pa[i], pb[i]))
    case COMP_ADD * 8 + COMP_ARB: LOOP(arb_add(xz[i], xa[i], xb[i], prec))
    case COMP_ADD * 8 + COMP_MPREAL: LOOP(mp_real_add(rz[i], ra[i], rb[i], nout))
    case COMP_SUB * 8 + COMP_MPFR: LOOP(mpfr_sub(mz[i], ma[i], mb[i], MPFR_RNDZ))
    case COMP_SUB * 8 + COMP_ARF: LOOP(arf_sub(fz[i], fa[i], fb[i], prec, ARF_RND_DOWN))
    case COMP_SUB * 8 + COMP_NFLOAT: LOOP(nfloat_sub(nz[i], na[i], nb[i], nctx))
    case COMP_SUB * 8 + COMP_MPF: LOOP(mpf_sub(pz[i], pa[i], pb[i]))
    case COMP_SUB * 8 + COMP_ARB: LOOP(arb_sub(xz[i], xa[i], xb[i], prec))
    case COMP_SUB * 8 + COMP_MPREAL: LOOP(mp_real_sub(rz[i], ra[i], rb[i], nout))
    case COMP_MUL * 8 + COMP_MPFR: LOOP(mpfr_mul(mz[i], ma[i], mb[i], MPFR_RNDZ))
    case COMP_MUL * 8 + COMP_ARF: LOOP(arf_mul(fz[i], fa[i], fb[i], prec, ARF_RND_DOWN))
    case COMP_MUL * 8 + COMP_NFLOAT: LOOP(nfloat_mul(nz[i], na[i], nb[i], nctx))
    case COMP_MUL * 8 + COMP_MPF: LOOP(mpf_mul(pz[i], pa[i], pb[i]))
    case COMP_MUL * 8 + COMP_ARB: LOOP(arb_mul(xz[i], xa[i], xb[i], prec))
    case COMP_MUL * 8 + COMP_MPREAL: LOOP(mp_real_mul(rz[i], ra[i], rb[i], nout))
    case COMP_SQR * 8 + COMP_MPFR: LOOP(mpfr_sqr(mz[i], ma[i], MPFR_RNDZ))
    case COMP_SQR * 8 + COMP_ARF: LOOP(arf_mul(fz[i], fa[i], fa[i], prec, ARF_RND_DOWN))
    case COMP_SQR * 8 + COMP_NFLOAT: LOOP(nfloat_sqr(nz[i], na[i], nctx))
    case COMP_SQR * 8 + COMP_MPF: LOOP(mpf_mul(pz[i], pa[i], pa[i]))
    case COMP_SQR * 8 + COMP_ARB: LOOP(arb_mul(xz[i], xa[i], xa[i], prec))
    case COMP_SQR * 8 + COMP_MPREAL: LOOP(mp_real_mul(rz[i], ra[i], ra[i], nout))
    }
    return 0;
}
#undef LOOP
comp_fn comp_fn_of(int lib, int op) {
    static const comp_fn t[22][COMP_NLIB] = {
        {mpfr_sqr_, arf_sqr_, nfloat_sqr_, mpf_sqr_, arb_sqr_, mpreal_sqr_},
        {mpfr_inv_, arf_inv_, nfloat_inv_, mpf_inv_, arb_inv_, mpreal_inv_},
        {mpfr_sqrt_, arf_sqrt_, nfloat_sqrt_, mpf_sqrt_, arb_sqrt_, mpreal_sqrt_},
        {mpfr_rsqrt_, arf_rsqrt_, nfloat_rsqrt_, 0, arb_rsqrt_, mpreal_rsqrt_},
        {mpfr_cbrt_, 0, 0, 0, arb_cbrt_, mpreal_cbrt_},
        {mpfr_exp_, 0, nfloat_exp_, 0, arb_exp_, mpreal_exp_},
        {mpfr_expm1_, 0, nfloat_expm1_, 0, arb_expm1_, 0},
        {mpfr_log_, 0, nfloat_log_, 0, arb_log_, mpreal_log_},
        {mpfr_log1p_, 0, nfloat_log1p_, 0, arb_log1p_, 0},
        {mpfr_sin_, 0, 0, 0, arb_sin_, mpreal_sin_},
        {mpfr_cos_, 0, 0, 0, arb_cos_, mpreal_cos_},
        {mpfr_atan_, 0, 0, 0, arb_atan_, mpreal_atan_},
        {mpfr_tan_, 0, 0, 0, arb_tan_, 0},
        {mpfr_asin_, 0, 0, 0, arb_asin_, 0},
        {mpfr_acos_, 0, 0, 0, arb_acos_, 0},
        {mpfr_sinh_, 0, 0, 0, arb_sinh_, 0},
        {mpfr_cosh_, 0, 0, 0, arb_cosh_, 0},
        {mpfr_tanh_, 0, 0, 0, arb_tanh_, 0},
        {mpfr_asinh_, 0, 0, 0, arb_asinh_, 0},
        {mpfr_acosh_, 0, 0, 0, arb_acosh_, 0},
        {mpfr_atanh_, 0, 0, 0, arb_atanh_, 0},
        {mpfr_root7_, 0, 0, 0, arb_root7_, mpreal_root7_}};
    const int r = op == COMP_SQR ? 0 : op == COMP_INV ? 1 : op == COMP_SQRT ? 2 : op == COMP_RSQRT ? 3 : op == COMP_CBRT ? 4
                : op == COMP_EXP ? 5 : op == COMP_EXPM1 ? 6 : op == COMP_LOG ? 7 : op == COMP_LOG1P ? 8
                : op == COMP_SIN ? 9 : op == COMP_COS ? 10 : op == COMP_ATAN ? 11 : op == COMP_TAN ? 12
                : op == COMP_ASIN ? 13 : op == COMP_ACOS ? 14 : op == COMP_ROOT7 ? 21
                : op >= COMP_SINH && op <= COMP_ATANH ? 15 + (op - COMP_SINH) : -1;
    return r < 0 || lib < 0 || lib >= COMP_NLIB ? 0 : t[r][lib];
}
comp_fn2 comp_fn2_of(int lib, int op) {
    static const comp_fn2 t[6][COMP_NLIB] = {
        {mpfr_add_, arf_add_, nfloat_add_, mpf_add_, arb_add_, mpreal_add_},
        {mpfr_sub_, arf_sub_, nfloat_sub_, mpf_sub_, arb_sub_, mpreal_sub_},
        {mpfr_mul_, arf_mul_, nfloat_mul_, mpf_mul_, arb_mul_, mpreal_mul_},
        {mpfr_div_, arf_div_, nfloat_div_, mpf_div_, arb_div_, mpreal_div_},
        {mpfr_atan2_, 0, 0, 0, arb_atan2_, 0},
        {mpfr_pow_, 0, 0, 0, arb_pow_, 0}};
    const int r = op == COMP_ADD ? 0 : op == COMP_SUB ? 1 : op == COMP_MUL ? 2 : op == COMP_DIV ? 3 : op == COMP_ATAN2 ? 4
                : op == COMP_POW ? 5 : -1;
    return r < 0 || lib < 0 || lib >= COMP_NLIB ? 0 : t[r][lib];
}

/* fresh top limbs: the top-limb pointers of every library's copies (comp6.c's side_tops, slots 0 .. np) */
static const uint64_t *mut_tab;
static unsigned mut_rc[COMP_NLIB];
static uint64_t *mtop[COMP_NLIB][P], *mtopb[COMP_NLIB][P];
static int mut_two, mut_both, mut_units, mut_sets = 64;
static void side_tops(int which, uint64_t *(*mt)[P]) {
    for (int i = 0; i < np; ++i) {
        { mpfr_ptr x = which ? mb[i] : ma[i]; long sz = (long)((mpfr_get_prec(x) + 63) / 64); mt[COMP_MPFR][i] = (uint64_t *)x->_mpfr_d + sz - 1; }
        { arf_ptr x = which ? fb[i] : fa[i]; nn_srcptr d; slong sz; ARF_GET_MPN_READONLY(d, sz, x); mt[COMP_ARF][i] = (uint64_t *)d + sz - 1; }
        { arf_ptr x = arb_midref(which ? xb[i] : xa[i]); nn_srcptr d; slong sz; ARF_GET_MPN_READONLY(d, sz, x); mt[COMP_ARB][i] = (uint64_t *)d + sz - 1; }
        mt[COMP_NFLOAT][i] = nok ? (uint64_t *)NFLOAT_D((which ? nb[i] : na[i])) + nout - 1 : 0;
        { mpf_ptr q = which ? pb[i] : pa[i]; long sz = q->_mp_size < 0 ? -q->_mp_size : q->_mp_size; mt[COMP_MPF][i] = (uint64_t *)q->_mp_d + sz - 1; }
        { mp_real_ptr r = which ? rb[i] : ra[i]; mt[COMP_MPREAL][i] = (uint64_t *)r->d + r->size - 1; }
    }
}
void comp_mut_prepare(const uint64_t *tab, int which, int sets, int units) {
    mut_tab = tab;
    mut_units = units;
    mut_sets = sets;
    mut_two = nout >= 2;
    mut_both = which == 2;
    for (int l = 0; l < COMP_NLIB; ++l) mut_rc[l] = 0;
    if (!tab) return;
    side_tops(which == 2 ? 0 : which, mtop);
    if (which == 2) side_tops(1, mtopb);
}
static void put(uint64_t **t, const uint64_t *m, int bitnorm) {
    if (!t[0]) return;
    if (mut_units && bitnorm)   /* 1 + u 2^-64 normalized to the top bit (comp_mut_prepare; one limb: its top 63 bits) */
        for (int i = 0; i < np; ++i) {
            const uint64_t u = m[2 * i + 1];
            t[i][0] = (1ull << 63) | (u >> 1);
            if (mut_two) t[i][-1] = (u << 63) | (t[i][-1] & ~(1ull << 63));
        }
    else if (mut_two) for (int i = 0; i < np; ++i) { t[i][0] = m[2 * i]; t[i][-1] = m[2 * i + 1]; }
    else for (int i = 0; i < np; ++i) t[i][0] = m[2 * i];
}
void comp_mut_apply(int lib, int s) {
    if (!mut_tab) return;
    const unsigned m = (unsigned)mut_sets - 1;
    const int bitnorm = lib == COMP_MPFR || lib == COMP_ARF || lib == COMP_ARB || lib == COMP_NFLOAT;
    put(mtop[lib], mut_tab + (size_t)((unsigned)s & m) * (2 * np), bitnorm);
    if (mut_both) put(mtopb[lib], mut_tab + (size_t)(((unsigned)s + m / 2 + 1) & m) * (2 * np), bitnorm);
}
void comp_mut_next(int lib) { comp_mut_apply(lib, (int)(mut_rc[lib]++)); }

const char *comp_lib_label(int lib) {
    static const char *n[COMP_NLIB] = {"mpfr", "flint/arf", "flint/nfloat", "gmp/mpf", "flint/arb", "flint/mp_real"};
    return lib >= 0 && lib < COMP_NLIB ? n[lib] : "?";
}
const char *comp_ver_label(int lib) { return lib == COMP_MPFR || lib == COMP_MPF ? "default" : "3.7-dev"; }
