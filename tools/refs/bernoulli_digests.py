#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bernoulli numbers' reference digests (docs/design/special-gamma.md 4.1): from FLINT 3.7's bernoulli_fmpq_vec_no_cache,
an independent implementation (its own zeta-series iteration and checks). Writes tests/support/bernoulli_digests.hpp (test
data, not a build generator; the gates never link FLINT).

Digests are FNV-1a 64 over the magnitudes' 64-bit limbs (low limb first): per even n to 400 the numerator's and the
denominator's, and over ranges [a, b] (every even n, numerator limbs then denominator limbs) for the gate's and the
extended layer's ranges.

Usage: python3 -B tools/refs/bernoulli_digests.py
(under the benchmark locks, on CPUs 2-5: it compiles and runs a helper in build/scratch and deletes it). FLINT and GMP:
the installs below (read only; linked, nothing of theirs is run).
"""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'tests/support/bernoulli_digests.hpp'
FLINT = Path('/home/dev/bigint/libsbn_v3/experiments/.work/flint37_gmpzen3_2026-10-07/install')
GMP = Path('/home/dev/bigint/libsbn_v3/experiments/.work/gmp630_zen3_2026-10-07/install')
TOP = 20000
SMALL = 400
RANGES = [(0, 4000), (36, 36), (1000, 1600), (2998, 3000), (0, 20000), (12000, 12000), (19000, 20000)]

HELPER = r'''
#include <gmp.h>
#include <flint/flint.h>
#include <flint/fmpz.h>
#include <flint/fmpq.h>
#include <flint/fmpq_vec.h>
#include <flint/bernoulli.h>
#include <stdio.h>
#include <stdlib.h>
static unsigned long long fnv(unsigned long long h, const fmpz_t x) {
    mpz_t z;
    mpz_init(z);
    fmpz_get_mpz(z, x);
    mpz_abs(z, z);
    size_t n = mpz_size(z);
    for (size_t i = 0; i < n; ++i) h = (h ^ (unsigned long long)mpz_getlimbn(z, (mp_size_t)i)) * 1099511628211ull;
    mpz_clear(z);
    return h;
}
int main(int argc, char **argv) {
    long top = atol(argv[1]), small = atol(argv[2]);
    flint_set_num_threads(4);
    fmpq *v = _fmpq_vec_init(top + 1);
    bernoulli_fmpq_vec_no_cache(v, 0, top + 1);
    for (long n = 0; n <= small; n += 2)
        printf("n %ld %016llx %016llx\n", n, fnv(1469598103934665603ull, fmpq_numref(v + n)), fnv(1469598103934665603ull, fmpq_denref(v + n)));
    for (int r = 3; r + 1 < argc; r += 2) {
        long a = atol(argv[r]), b = atol(argv[r + 1]);
        unsigned long long h = 1469598103934665603ull;
        for (long n = a; n <= b; n += 2) { h = fnv(h, fmpq_numref(v + n)); h = fnv(h, fmpq_denref(v + n)); }
        printf("r %ld %ld %016llx\n", a, b, h);
    }
    return 0;
}
'''


def main():
    scratch = ROOT / 'build/scratch/bernoulli_digests'
    scratch.mkdir(parents=True, exist_ok=True)
    src, helper = scratch / 'helper.c', scratch / 'helper'
    src.write_text(HELPER)
    subprocess.run(['cc', '-O2', f'-I{FLINT}/include', f'-I{GMP}/include', str(src), '-o', str(helper),
                    f'{FLINT}/lib/libflint.a', '-lmpfr', f'{GMP}/lib/libgmp.a', '-lpthread', '-lm'], check=True)
    try:
        args = [str(helper), str(TOP), str(SMALL)] + [str(x) for r in RANGES for x in r]
        out = subprocess.run(args, check=True, capture_output=True, text=True).stdout.split('\n')
    finally:
        helper.unlink(missing_ok=True)
        src.unlink(missing_ok=True)
        scratch.rmdir()
    small, ranges = [], []
    for l in out:
        f = l.split()
        if f and f[0] == 'n':
            small.append((int(f[1]), f[2], f[3]))
        elif f and f[0] == 'r':
            ranges.append((int(f[1]), int(f[2]), f[3]))
    lines = [
        '// SPDX-License-Identifier: LGPL-3.0-or-later',
        '// Bernoulli numbers\' reference digests: written by tools/refs/bernoulli_digests.py from FLINT 3.7',
        '// (bernoulli_fmpq_vec_no_cache), an independent implementation. FNV-1a 64 over the magnitudes\' limbs (low limb',
        '// first): per even n the numerator\'s and the denominator\'s; per range [a, b] every even n\'s numerator then',
        '// denominator. Test data; regenerate with the tool.',
        '#pragma once',
        '#include <cstdint>',
        '',
        'namespace bernoulli_refs {',
        'struct one {',
        '    uint64_t n, num, den;',
        '};',
        'struct range {',
        '    uint64_t a, b, h;',
        '};',
        'inline constexpr one small[] = {',
    ]
    for n, a, b in small:
        lines.append(f'    {{{n}u, 0x{a}u, 0x{b}u}},')
    lines += ['};', 'inline constexpr range ranges[] = {']
    for a, b, h in ranges:
        lines.append(f'    {{{a}u, {b}u, 0x{h}u}},')
    lines += ['};', '}  // namespace bernoulli_refs', '']
    OUT.write_text('\n'.join(lines))
    print(f'{OUT}: {len(small)} values, {len(ranges)} ranges')


if __name__ == '__main__':
    main()
