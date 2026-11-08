/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* ballbench's competitor (bench/ndjson/ballbench.cpp, built with BALLB_ARB when BALLBENCH_COMP_* name FLINT, MPFR and GMP):
   FLINT 3.7-dev's arb on the same midpoints and radii as libsbn's rows, converted exactly outside the timer. Like fpcomp,
   the library's headers are seen by this C file only. */
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* the operations: ballbench's order (BC_FN0 + i: sbn4::ball::fn i: exp expm1 log log1p sin cos tan atan asin acos sinh cosh
   tanh asinh acosh atanh cbrt) */
enum { BC_ADD, BC_MUL, BC_DIV, BC_SQRT, BC_FN0, BC_POW = BC_FN0 + 17, BC_ATAN2, BC_ROOT7, BC_NOPS };
/* a ball: midpoint limbs d[0 .. len) (ns: sign | len), limb exponent e (|x| < 2^(64 e)), radius rm 2^(re - 30) */
typedef struct {
    const uint64_t *d;
    int64_t e;
    uint64_t ns;
    uint64_t rm;
    int64_t re;
} bc_ball;
/* the pool: a[0 .. S), b[0 .. S) as arb values */
void bc_setup(const bc_ball *a, const bc_ball *b, int S);
/* one round: every slot once at prec bits, the operation chosen outside the loop; returns a word of the results */
uint64_t bc_round(int op, long prec);
void bc_clear(void);
#ifdef __cplusplus
}
#endif
