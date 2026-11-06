/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* The competitor rows of fpbench (bench/ndjson/fpbench.cpp, built with FPB_COMP when FPBENCH_COMP_* name the libraries):
   MPFR, FLINT's arf / arb / nfloat / mp_real and GMP's mpf on the same operand values as libsbn's rows, converted exactly
   outside the timer, at the same working precision (64 nout bits). Adapted from the research copy's comp6.c (libsbn_v3-u52
   experiments, libsbn_bench_2026-10-17 build/fp/tools; its calls and its fresh-bits scheme unchanged), with a pool of up to
   COMP_PMAX slots of any limb count (fpbench's pools: fewer slots above 512 limbs) and one wrapper per (library, operation)
   with the kernels' signature, the slot taken from the operand's address in the pool, so the rows run in fpbench's own hot
   and cold loops. */
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define COMP_PMAX 32
enum { COMP_MPFR, COMP_ARF, COMP_NFLOAT, COMP_MPF, COMP_ARB, COMP_MPREAL, COMP_NLIB };
enum { COMP_ADD, COMP_SUB, COMP_MUL, COMP_SQR, COMP_DIV, COMP_INV, COMP_SQRT, COMP_RSQRT, COMP_CBRT, COMP_EXP, COMP_EXPM1, COMP_LOG, COMP_LOG1P, COMP_SIN, COMP_COS, COMP_ATAN, COMP_TAN, COMP_ASIN, COMP_ACOS, COMP_ATAN2, COMP_SINH, COMP_COSH, COMP_TANH, COMP_ASINH, COMP_ACOSH, COMP_ATANH, COMP_ROOT7, COMP_POW };   /* INV: 1 / b; SQRT .. ACOS, SINH .. ATANH, ROOT7 (a^(1/7)): of a; ATAN2: (a, b) = (y, x); POW: a^b */
typedef struct { const uint64_t *d; int64_t e; uint64_t ns; } comp_fx;   /* = sbn4::fp::fx */
typedef struct { int64_t e; uint64_t ns; } comp_fxr;                       /* = sbn4::fp::fxr (the wrappers return {0, 0}) */
typedef comp_fxr (*comp_fn)(uint64_t *z, const comp_fx *v, int64_t leps);
typedef comp_fxr (*comp_fn2)(uint64_t *z, const comp_fx *a, const comp_fx *b, int64_t leps);
/* The pool: a[0 .. np), b[0 .. np) converted into every library (np <= COMP_PMAX), nout result limbs. The wrappers find a
   slot by its operand's address in these arrays. */
void comp_setup(const comp_fx *a, const comp_fx *b, int np, long nout);
/* 1 when the library has the operation at the current nout (nfloat: nout <= NFLOAT_MAX_LIMBS; mpf: no rsqrt; cbrt: MPFR
   (mpfr_cbrt), arb and mp_real (root_ui 3) only; exp: MPFR, arb, nfloat, mp_real (exp_bits); expm1: MPFR, arb, nfloat;
   log: MPFR, arb, nfloat, mp_real (log_bits); log1p: MPFR, arb, nfloat) */
int comp_has(int lib, int op);
/* one hot round: every slot once, direct library calls in one loop (the research copy's THR loop: no call through a
   pointer per slot); 0 when the library lacks the operation */
int comp_round(int lib, int op);
comp_fn comp_fn_of(int lib, int op);    /* SQR, INV, SQRT, RSQRT, CBRT, EXP, EXPM1, LOG, LOG1P, SIN, COS, ATAN: one call through the kernels' signature (cold mode) */
comp_fn2 comp_fn2_of(int lib, int op);  /* ADD, SUB, MUL, DIV, ATAN2 (MPFR, arb), POW (MPFR, arb) */
/* fresh top limbs (fpbench's mutation): tab = `sets` sets x np slots x 2 limbs (top, next); which 0: a, 1: b, 2: a and b
   (b from the set half a period further on). comp_mut_next writes the next set into lib's copies (a pool round's own work, timed as
   fpbench's mutate is for libsbn's rows); comp_mut_apply writes set s (cold rounds, untimed). */
/* sets: a power of two (fpbench's MUTSETS); units: the sets' top limb is the units limb 1 of an x in [1, 2) (acosh's
   pools): the libraries whose mantissas are normalized to their top bit (MPFR, arf, arb, nfloat) take 1 + u 2^-64 as
   their two top limbs (2^63 | u >> 1, u << 63 | the old limb's low bits), the limb-aligned ones (mpf, mp_real) as given */
void comp_mut_prepare(const uint64_t *tab, int which, int sets, int units);
void comp_mut_next(int lib);
void comp_mut_apply(int lib, int s);
const char *comp_lib_label(int lib);    /* bh's lib labels: mpfr, flint/arf, ... */
const char *comp_ver_label(int lib);
#ifdef __cplusplus
}
#endif
