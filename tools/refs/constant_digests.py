#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Contract 04 "常数": reference digests of the constants' decimal digits from an independent implementation, MPFR
(system libmpfr, correctly rounded constants). Writes tests/support/constant_digests.hpp (test data, not a build
generator: the run takes minutes; the gate compares the library's digits with these).

Each entry: the constant, D, and SHA-256 of the text "<integer part>.<the first D fraction digits>" (truncated, no
newline), plus the last 20 of those digits (diagnostics). MPFR computes the constant to (D + 40) decimal digits plus 64
bits, prints D + 30 significant digits rounded toward zero beyond the integer part, and the first D fraction digits are
the true truncation unless the 30 digits after them are all 0 or all 9 (then the tool refuses).

Usage: python3 -B tools/refs/constant_digests.py [--digits 100000,1000000] [--jobs 4]
(under the benchmark locks, on CPUs 2-5: it compiles and runs a helper in build/scratch and deletes it).
"""
import argparse
import concurrent.futures
import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'tests/support/constant_digests.hpp'

HELPER = r'''
#include <mpfr.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
    const char *kind = argv[1];
    const unsigned long digits = strtoul(argv[2], 0, 10), arg = argc > 3 ? strtoul(argv[3], 0, 10) : 0;
    const mpfr_prec_t prec = (mpfr_prec_t)((digits + 40) * 3.3219280948873623) + 64;
    mpfr_t x;
    mpfr_init2(x, prec);
    if (!strcmp(kind, "pi")) mpfr_const_pi(x, MPFR_RNDN);
    else if (!strcmp(kind, "e")) { mpfr_set_ui(x, 1, MPFR_RNDN); mpfr_exp(x, x, MPFR_RNDN); }
    else if (!strcmp(kind, "log2")) mpfr_const_log2(x, MPFR_RNDN);
    else if (!strcmp(kind, "zeta3")) mpfr_zeta_ui(x, 3, MPFR_RNDN);
    else if (!strcmp(kind, "catalan")) mpfr_const_catalan(x, MPFR_RNDN);
    else if (!strcmp(kind, "gamma")) mpfr_const_euler(x, MPFR_RNDN);
    else if (!strcmp(kind, "log")) mpfr_log_ui(x, arg, MPFR_RNDN);
    else return 2;
    mpfr_exp_t e10;
    /* the integer digits (x >= 1: about log10 x + 1) and D + 30 more */
    char *s = mpfr_get_str(NULL, &e10, 10, 0, x, MPFR_RNDZ);   /* sized by the precision: enough digits */
    printf("%ld %s\n", (long)e10, s);
    mpfr_free_str(s);
    mpfr_clear(x);
    return 0;
}
'''

# (name in the header, MPFR kind, argument, the library's constant: an id or log n)
CONSTANTS = [
    ('pi', 'pi', 0, 'id:pi'),
    ('e', 'e', 0, 'id:e'),
    ('log2', 'log2', 0, 'id:log2'),
    ('zeta3', 'zeta3', 0, 'id:zeta3'),
    ('catalan', 'catalan', 0, 'id:catalan'),
    ('gamma', 'gamma', 0, 'id:gamma'),
    ('log3', 'log', 3, 'log:3'),
    ('log10', 'log', 10, 'log:10'),
    ('log1009', 'log', 1009, 'log:1009'),
    ('log_m61', 'log', 2305843009213693951, 'log:2305843009213693951'),
]


def run(helper, kind, arg, digits):
    args = [str(helper), kind, str(digits)] + ([str(arg)] if arg else [])
    out = subprocess.run(args, check=True, capture_output=True, text=True).stdout.split()
    e10, s = int(out[0]), out[1]
    if e10 > 0:
        integer, frac = s[:e10], s[e10:]
    else:
        integer, frac = '0', '0' * (-e10) + s
    if len(frac) < digits + 30:
        raise SystemExit(f'{kind} {arg}: {len(frac)} fraction digits, {digits + 30} wanted')
    guard = frac[digits:digits + 30]
    if guard == '0' * 30 or guard == '9' * 30:
        raise SystemExit(f'{kind} {arg} at {digits}: the digits after the cut do not decide it')
    text = integer + '.' + frac[:digits]
    return hashlib.sha256(text.encode()).hexdigest(), frac[digits - 20:digits], integer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--digits', default='100000,1000000')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--prefixes', type=int, default=0,
                    help='instead: the first N fraction digits of the ball layer\'s constants (tests/support/constant_prefixes.hpp)')
    a = ap.parse_args()
    sizes = [int(x) for x in a.digits.split(',')]
    scratch = ROOT / 'build/scratch/constant_digests'
    scratch.mkdir(parents=True, exist_ok=True)
    src, helper = scratch / 'helper.c', scratch / 'helper'
    src.write_text(HELPER)
    subprocess.run(['cc', '-O2', str(src), '-o', str(helper), '-lmpfr', '-lgmp'], check=True)
    version = subprocess.run(['sh', '-c', 'grep -m1 "define MPFR_VERSION_STRING" /usr/include/mpfr.h'], capture_output=True,
                             text=True).stdout.split('"')[1]
    if a.prefixes:
        try:
            rows = []
            for c in CONSTANTS[:6]:
                args = [str(helper), c[1], str(a.prefixes)]
                out = subprocess.run(args, check=True, capture_output=True, text=True).stdout.split()
                e10, digits = int(out[0]), out[1]
                integer, frac = (digits[:e10], digits[e10:]) if e10 > 0 else ('0', '0' * (-e10) + digits)
                guard = frac[a.prefixes:a.prefixes + 30]
                if guard in ('0' * 30, '9' * 30):
                    raise SystemExit(f'{c[0]}: the digits after the cut do not decide it')
                rows.append((c[0], integer, frac[:a.prefixes]))
        finally:
            helper.unlink(missing_ok=True)
            src.unlink(missing_ok=True)
            scratch.rmdir()
        out = ROOT / 'tests/support/constant_prefixes.hpp'
        lines = ['// SPDX-License-Identifier: LGPL-3.0-or-later',
                 f'// The ball layer\'s constants to {a.prefixes} fraction digits (truncated) from MPFR {version}, an independent',
                 '// implementation (contract 04 "ball 包含性"): written by tools/refs/constant_digests.py --prefixes. Test data.',
                 '#pragma once', '', 'namespace constant_refs {', 'struct prefix {', '    const char *name, *integer, *fraction;', '};',
                 'inline constexpr prefix prefixes[] = {']
        for name, integer, frac in rows:
            lines.append(f'    {{"{name}", "{integer}",')
            for i in range(0, len(frac), 100):
                lines.append(f'     "{frac[i:i + 100]}"' + ('},' if i + 100 >= len(frac) else ''))
        lines += ['};', '}  // namespace constant_refs', '']
        out.write_text('\n'.join(lines))
        print(f'{out.relative_to(ROOT)}: {len(rows)} constants to {a.prefixes} digits (MPFR {version})')
        return
    try:
        jobs = [(c, d) for d in sizes for c in CONSTANTS]
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
            res = list(pool.map(lambda j: run(helper, j[0][1], j[0][2], j[1]), jobs))
    finally:
        helper.unlink(missing_ok=True)
        src.unlink(missing_ok=True)
        scratch.rmdir()
    lines = [
        '// SPDX-License-Identifier: LGPL-3.0-or-later',
        '// Reference digests of the constants (contract 04 "常数"): written by tools/refs/constant_digests.py from MPFR '
        + version + ',',
        '// an independent implementation (correctly rounded constants). Each: SHA-256 of "<integer>.<the first D fraction',
        '// digits>" (truncated, no newline) and the last 20 of those digits. Test data; regenerate with the tool.',
        '#pragma once',
        '#include <cstdint>',
        '',
        'namespace constant_refs {',
        'struct digest {',
        '    const char *name;      // the constant',
        '    const char *source;    // the library\'s: "id:<constant_id>" or "log:<n>"',
        '    const char *integer;   // the integer part',
        '    uint64_t digits;       // D',
        '    const char *sha256;    // of "<integer>.<D fraction digits>"',
        '    const char *tail;      // fraction digits D - 19 .. D',
        '};',
        'inline constexpr digest digests[] = {',
    ]
    for (c, d), (h, tail, integer) in zip(jobs, res):
        lines.append(f'    {{"{c[0]}", "{c[3]}", "{integer}", {d}, "{h}", "{tail}"}},')
    lines += ['};', '}  // namespace constant_refs', '']
    OUT.write_text('\n'.join(lines))
    print(f'{OUT.relative_to(ROOT)}: {len(jobs)} digests (MPFR {version})')


if __name__ == '__main__':
    sys.exit(main())
