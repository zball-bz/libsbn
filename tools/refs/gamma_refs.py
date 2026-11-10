#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The Gamma family's reference values (docs/design/special-gamma.md 5): MPFR 4.2's mpfr_gamma, mpfr_lgamma, 1/mpfr_gamma and mpfr_digamma
(correctly rounded at p + 96 bits), an independent implementation. Writes tests/support/gamma_refs.hpp (test data; the
gates never link MPFR).

Arguments: x = a + f / 2^128 with a in a list and f a fixed 128-bit fraction per a (two limbs), exact in both libraries;
and the special arguments (SPECIAL, both signs, at SPECIAL_PS): x near 0, 1, 2 and the poles from either side (2^-100
away), exact halves, an exact integer, near a half, near the zeros of log|Gamma| at -2.457... and -2.747..., and mid
|x| (the table route against Stirling; docs/proofs/gamma-fn.md 11).
Each reference: the value as sign, binary exponent and the hex digits of its top p + 64 bits (integer mantissa m:
f(x) ~ m 2^exp).

Usage: python3 -B tools/refs/gamma_refs.py   (under the benchmark locks, CPUs 2-5: compiles and runs a helper in
build/scratch and deletes it; MPFR and GMP are the system's static libmpfr and the GMP install below, linked only)
"""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'tests/support/gamma_refs.hpp'
GMP = Path('/home/dev/bigint/libsbn_v3/experiments/.work/gmp630_zen3_2026-10-07/install')
AS = [0, 1, 2, 3, 10, 100, 1000, 123456]
PS = [64, 256, 1024, 4096]
NEG_PS = [64, 256, 1024]   # x = -(a + f) as well (the reflection)
SPECIAL_PS = [64, 256, 1024, 2048]


def frac128(dec):
    from fractions import Fraction
    v = int(Fraction(dec) * (1 << 128))
    return v >> 64, v & ((1 << 64) - 1)


ONES = (1 << 64) - 1
SPECIAL = [
    (0, 0, 1 << 28),                       # 2^-100
    (1, 0, 1 << 28),                       # 1 + 2^-100 (log Gamma's zero; the pole -1)
    (2, 0, 1 << 28),                       # 2 + 2^-100
    (1, ONES, ONES ^ ((1 << 36) - 1)),     # 2 - 2^-100 (the pole -2 from the other side)
    (3, 1 << 63, 0),                       # 3.5
    (5, 0, 0),                             # 5 (and its pole, skipped)
    (7, 1 << 63, 1 << 38),                 # 7.5 + 2^-90
    (2, *frac128('0.4570247382208005860')),   # log|Gamma|'s zeros near -2.457 and -2.748
    (2, *frac128('0.7476826467274126919')),
    (40, 0x243f6a8885a308d3, 0x13198a2e03707344),
    (300, 0xa4093822299f31d0, 0x082efa98ec4e6c89),
    (1, 0, 0), (2, 0, 0), (10, 0, 0), (1000, 0, 0), (123456, 0, 0),   # integers (the exact route, Stirling past it)
]

HELPER = r'''
#include <gmp.h>
#include <mpfr.h>
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    unsigned long a = strtoul(argv[1], 0, 10);
    int neg = atoi(argv[6]);
    unsigned long long f1 = strtoull(argv[2], 0, 16), f0 = strtoull(argv[3], 0, 16);
    long p = atol(argv[4]);
    int fn = atoi(argv[5]);
    mpfr_t x, y, t; mpfr_inits2(256, x, t, (mpfr_ptr)0); mpfr_init2(y, p + 96);
    mpz_t z; mpz_init(z);
    mpz_set_ui(z, a); mpz_mul_2exp(z, z, 64); mpz_add_ui(z, z, (unsigned long)f1); mpz_mul_2exp(z, z, 64); mpz_add_ui(z, z, (unsigned long)f0);
    mpfr_set_z(x, z, MPFR_RNDN); mpfr_div_2ui(x, x, 128, MPFR_RNDN);
    if (neg) mpfr_neg(x, x, MPFR_RNDN);
    int sg = 0;
    if (fn == 0) mpfr_gamma(y, x, MPFR_RNDN);
    else if (fn == 1) { mpfr_set_prec(t, p + 160); mpfr_gamma(t, x, MPFR_RNDN); mpfr_ui_div(y, 1, t, MPFR_RNDN); }
    else if (fn == 2) mpfr_lgamma(y, &sg, x, MPFR_RNDN);
    else mpfr_digamma(y, x, MPFR_RNDN);
    if (mpfr_zero_p(y)) { printf("Z\n"); return 0; }   /* (log Gamma(1) = log Gamma(2) = 0: no relative reference) */
    /* top p + 64 bits as an integer m, f ~ m 2^e */
    mpfr_exp_t ex = mpfr_get_exp(y);
    mpfr_t m; mpfr_init2(m, p + 96); mpfr_abs(m, y, MPFR_RNDN);
    mpfr_mul_2si(m, m, (long)(p + 64) - (long)ex, MPFR_RNDN);
    mpz_t mi; mpz_init(mi); mpfr_get_z(mi, m, MPFR_RNDZ);
    char *s = mpz_get_str(NULL, 16, mi);
    printf("%d %ld %s %d\n", mpfr_sgn(y) < 0 ? 1 : 0, (long)ex - (long)(p + 64), s, sg < 0 ? -1 : 1);
    return 0;
}
'''


def frac(a):
    s = (0x9E3779B97F4A7C15 ^ (a * 1315423911)) & 0xFFFFFFFFFFFFFFFF
    out = []
    for _ in range(2):
        s ^= (s << 13) & 0xFFFFFFFFFFFFFFFF
        s ^= s >> 7
        s ^= (s << 17) & 0xFFFFFFFFFFFFFFFF
        out.append(s)
    return out[0], out[1]   # f1 (high), f0 (low)


def main():
    scratch = ROOT / 'build/scratch/gamma_refs'
    scratch.mkdir(parents=True, exist_ok=True)
    src, helper = scratch / 'helper.c', scratch / 'helper'
    src.write_text(HELPER)
    subprocess.run(['cc', '-O2', f'-I{GMP}/include', str(src), '-o', str(helper), '/usr/lib/x86_64-linux-gnu/libmpfr.a',
                    f'{GMP}/lib/libgmp.a', '-lm'], check=True)
    rows = []
    try:
        for p in PS:
            for neg in ([0, 1] if p in NEG_PS else [0]):
                for a in AS:
                    f1, f0 = frac(a)
                    for fn in range(4):
                        out = subprocess.run([str(helper), str(a), f'{f1:x}', f'{f0:x}', str(p), str(fn), str(neg)], check=True,
                                             capture_output=True, text=True).stdout.split()
                        if out[0] != 'Z':
                            rows.append((p, a, f1, f0, fn, int(out[0]), int(out[1]), out[2], neg, int(out[3])))
        for p in SPECIAL_PS:
            for neg in [0, 1]:
                for a, f1, f0 in SPECIAL:
                    if neg and not f1 and not f0:
                        continue   # a pole
                    for fn in range(4):
                        out = subprocess.run([str(helper), str(a), f'{f1:x}', f'{f0:x}', str(p), str(fn), str(neg)], check=True,
                                             capture_output=True, text=True).stdout.split()
                        if out[0] != 'Z':
                            rows.append((p, a, f1, f0, fn, int(out[0]), int(out[1]), out[2], neg, int(out[3])))
    finally:
        helper.unlink(missing_ok=True)
        src.unlink(missing_ok=True)
        scratch.rmdir()
    lines = [
        '// SPDX-License-Identifier: LGPL-3.0-or-later',
        '// The Gamma family\'s reference values: written by tools/refs/gamma_refs.py from MPFR 4.2 (mpfr_gamma, mpfr_lgamma,',
        '// 1 / mpfr_gamma, mpfr_digamma, correctly rounded at p + 96 bits), an independent implementation. x = a + (f1 2^64 + f0) /',
        '// 2^128; x negated when xneg; fn 0 Gamma, 1 1/Gamma, 2 log|Gamma|, 3 psi; the value ~ (-1)^neg m 2^exp with m the hex integer of',
        '// its top p + 64 bits; sign: the sign of Gamma(x) (mpfr_lgamma\'s).',
        '// Test data; regenerate with the tool.',
        '#pragma once',
        '#include <cstdint>',
        '',
        'namespace gamma_refs {',
        'struct ref {',
        '    int64_t p;',
        '    uint64_t a, f1, f0;',
        '    int fn, neg;',
        '    int64_t exp;',
        '    const char *m;',
        '    int xneg, sign;',
        '};',
        'inline constexpr ref refs[] = {',
    ]
    for p, a, f1, f0, fn, neg, ex, m, xneg, sg in rows:
        lines.append(f'    {{{p}, {a}u, 0x{f1:x}u, 0x{f0:x}u, {fn}, {neg}, {ex}, "{m}", {xneg}, {sg}}},')
    lines += ['};', '}  // namespace gamma_refs', '']
    OUT.write_text('\n'.join(lines))
    print(f'{OUT}: {len(rows)} references')


if __name__ == '__main__':
    main()
