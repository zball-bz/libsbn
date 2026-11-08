/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* ballbench's arb rows (ballcomp.h). */
#include "ballcomp.h"
#include <flint/arb.h>

static arb_ptr A, B, Z;
static int S;

static void to_arb(arb_t t, const bc_ball *x) {
    const int64_t n = (int64_t)(x->ns & ~(UINT64_C(1) << 63));
    fmpz_t m;
    fmpz_init(m);
    for (int64_t j = n - 1; j >= 0; --j) {
        fmpz_mul_2exp(m, m, 64);
        fmpz_add_ui(m, m, x->d[j]);
    }
    if (x->ns >> 63) fmpz_neg(m, m);
    arb_set_fmpz(t, m);
    arb_mul_2exp_si(t, t, 64 * (x->e - n));
    if (x->rm) mag_set_ui_2exp_si(arb_radref(t), x->rm, x->re - 30);
    fmpz_clear(m);
}

void bc_setup(const bc_ball *a, const bc_ball *b, int s) {
    S = s;
    A = _arb_vec_init(S);
    B = _arb_vec_init(S);
    Z = _arb_vec_init(1);
    for (int i = 0; i < S; ++i) {
        to_arb(A + i, a + i);
        to_arb(B + i, b + i);
    }
}

void bc_clear(void) {
    _arb_vec_clear(A, S);
    _arb_vec_clear(B, S);
    _arb_vec_clear(Z, 1);
}

typedef void (*fn1)(arb_t, const arb_t, slong);

uint64_t bc_round(int op, long prec) {
    static const fn1 f[17] = {arb_exp, arb_expm1, arb_log,  arb_log1p, arb_sin,   arb_cos,   arb_tan,   arb_atan, arb_asin,
                              arb_acos, arb_sinh, arb_cosh, arb_tanh,  arb_asinh, arb_acosh, arb_atanh, 0};
    uint64_t w = 0;
    int i;
    switch (op) {
    case BC_ADD: for (i = 0; i < S; ++i) arb_add(Z, A + i, B + i, prec), w += MAG_MAN(arb_radref(Z)); break;
    case BC_MUL: for (i = 0; i < S; ++i) arb_mul(Z, A + i, B + i, prec), w += MAG_MAN(arb_radref(Z)); break;
    case BC_DIV: for (i = 0; i < S; ++i) arb_div(Z, A + i, B + i, prec), w += MAG_MAN(arb_radref(Z)); break;
    case BC_SQRT: for (i = 0; i < S; ++i) arb_sqrt(Z, A + i, prec), w += MAG_MAN(arb_radref(Z)); break;
    case BC_POW: for (i = 0; i < S; ++i) arb_pow(Z, A + i, B + i, prec), w += MAG_MAN(arb_radref(Z)); break;
    case BC_ATAN2: for (i = 0; i < S; ++i) arb_atan2(Z, A + i, B + i, prec), w += MAG_MAN(arb_radref(Z)); break;
    case BC_ROOT7: for (i = 0; i < S; ++i) arb_root_ui(Z, A + i, 7, prec), w += MAG_MAN(arb_radref(Z)); break;
    case BC_FN0 + 16: for (i = 0; i < S; ++i) arb_root_ui(Z, A + i, 3, prec), w += MAG_MAN(arb_radref(Z)); break;
    default: {
        const fn1 g = f[op - BC_FN0];
        for (i = 0; i < S; ++i) g(Z, A + i, prec), w += MAG_MAN(arb_radref(Z));
    }
    }
    return w;
}
