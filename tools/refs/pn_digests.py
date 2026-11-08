#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""p(n)'s reference digests (docs/design/partitions.md item 4; owner 2026-11-07 "用 FLINT 生成摘要"): from FLINT 3.7's
partitions_fmpz_fmpz, an independent implementation (its own HRR series, ball arithmetic and checks). Writes
tests/support/pn_digests.hpp (test data, not a build generator; the gates never link FLINT).

Each entry: n, p(n)'s decimal digit count, SHA-256 of its decimal digits (no sign, no newline), its first and last 20
digits (diagnostics). The header also carries published values: Fungrim's table of p(10^k) to 50 significant digits
(https://fungrim.org/entry/9933df/, MIT license) for the leading digits and digit counts of the large k.

Usage: python3 -B tools/refs/pn_digests.py [--jobs 4]
(under the benchmark locks, on CPUs 2-5: it compiles and runs a helper in build/scratch and deletes it). FLINT and GMP:
the installs below (read only; linked, nothing of theirs is run).
"""
import argparse
import concurrent.futures
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'tests/support/pn_digests.hpp'
FLINT = Path('/home/dev/bigint/libsbn_v3/experiments/.work/flint37_gmpzen3_2026-10-07/install')
GMP = Path('/home/dev/bigint/libsbn_v3/experiments/.work/gmp630_zen3_2026-10-07/install')

HELPER = r'''
#include <flint/fmpz.h>
#include <flint/partitions.h>
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    fmpz_t n, p;
    fmpz_init(n);
    fmpz_init(p);
    fmpz_set_str(n, argv[1], 10);
    partitions_fmpz_fmpz(p, n, 0);
    char *s = fmpz_get_str(NULL, 10, p);
    puts(s);
    flint_free(s);
    fmpz_clear(p);
    fmpz_clear(n);
    return 0;
}
'''

# The gate's (pn_gate: under a second together) and the extended layer's (pn_extended)
GATE_N = [1001, 4096, 12345, 65537, 1000003, 3141592, 10000019, 123456789]
EXTENDED_N = [1000000007, 10000000000, 31415926535, 100000000003, 1000000000000, 2199023255551, 10000000000000]

# Fungrim (https://fungrim.org/entry/9933df/, MIT): p(10^k) = <50 significant digits> x 10^(digits - 1)
FUNGRIM = [
    (0, '1', 1), (1, '42', 2), (2, '190569292', 9), (3, '24061467864032622473692149727991', 32),
    (4, '36167251325636293988820471890953695495016030339316', 107),
    (5, '27493510569775696512677516320986352688173429315980', 347),
    (6, '14716849863582233986310047606098959434840304844391', 1108),
    (7, '92027175502604546685596278166825605430729405281024', 3515),
    (8, '17605170459462491413603738946791352040098537975109', 11132),
    (9, '16045350842809668832728039026391874671468439447108', 35219),
    (10, '10523943461106485297281294178237273482933553642403', 111391),
    (11, '41604280503811938572793734321866528100080985902856', 352269),
    (12, '61290009628366844179973253747618396500221302871150', 1113996),
    (13, '57144146870758614917950406422638086360770375255550', 3522791),
    (14, '27509605970815655120620992887934278296645559629575', 11140072),
    (15, '13655377298964220782966300424326842827176530525453', 35228031),
    (16, '91291313906814503700935608040674225211147823841734', 111400846),
    (17, '82913007910135095775713801190603101231989771169282', 352280442),
    (18, '14787003107715742179708592460012268624667759844895', 1114008610),
    (19, '56469284039962075996762611156427010823552403269436', 3522804578),
    (20, '18381765083448826436460575151963949703661288601871', 11140086260),
    (21, '12125743672403400786494500161173864623062685147724', 35228045954),
]


def round50(s):
    # the decimal string s to 50 significant digits, rounded to nearest (all of it when shorter)
    if len(s) <= 50:
        return s
    r = str(int(s[:50]) + (1 if s[50] >= '5' else 0))
    return r[:50]


def run(helper, n):
    s = subprocess.run([str(helper), str(n)], check=True, capture_output=True, text=True).stdout.strip()
    if not s.isdigit():
        raise SystemExit(f'p({n}): not a decimal integer')
    return len(s), hashlib.sha256(s.encode()).hexdigest(), s[:20], s[-20:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    # the small k of the table (fewer than 50 digits) are exact: check them against FLINT as well
    scratch = ROOT / 'build/scratch/pn_digests'
    scratch.mkdir(parents=True, exist_ok=True)
    src, helper = scratch / 'helper.c', scratch / 'helper'
    src.write_text(HELPER)
    subprocess.run(['cc', '-O2', f'-I{FLINT}/include', f'-I{GMP}/include', str(src), '-o', str(helper),
                    f'{FLINT}/lib/libflint.a', '-lmpfr', f'{GMP}/lib/libgmp.a', '-lpthread', '-lm'], check=True)
    version = subprocess.run(['sh', '-c', f'grep -m1 "define __FLINT_VERSION_STRING\\|define FLINT_VERSION " {FLINT}/include/flint/flint.h'],
                             capture_output=True, text=True).stdout.strip().split('"')
    version = version[1] if len(version) > 1 else '3.7'
    try:
        ns = GATE_N + EXTENDED_N
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
            res = list(pool.map(lambda n: run(helper, n), ns))
        # the transcribed table against FLINT where FLINT is quick (k <= 13): the digit count, and the value itself
        # (fewer than 50 digits) or its first 50 rounded to nearest (Fungrim's "nearest 50D")
        for k, lead, digits in FUNGRIM[:14]:
            s = subprocess.run([str(helper), str(10 ** k)], check=True, capture_output=True, text=True).stdout.strip()
            if len(s) != digits or round50(s) != lead:
                raise SystemExit(f'Fungrim\'s p(10^{k}) as transcribed and FLINT\'s differ')
    finally:
        helper.unlink(missing_ok=True)
        src.unlink(missing_ok=True)
        scratch.rmdir()
    lines = [
        '// SPDX-License-Identifier: LGPL-3.0-or-later',
        f'// p(n)\'s reference digests: written by tools/refs/pn_digests.py from FLINT {version} (partitions_fmpz_fmpz), an',
        '// independent implementation. Each: n, the decimal digit count, SHA-256 of the decimal digits (no newline), the first',
        '// and last 20 digits. Published values: Fungrim\'s table of p(10^k) to 50 significant digits',
        '// (https://fungrim.org/entry/9933df/, MIT license). Test data; regenerate with the tool.',
        '#pragma once',
        '#include <cstdint>',
        '',
        'namespace pn_refs {',
        'struct digest {',
        '    uint64_t n;',
        '    uint64_t digits;       // the decimal digit count',
        '    const char *sha256;    // of the decimal digits',
        '    const char *first, *last;   // 20 digits each',
        '    bool extended;         // the extended layer\'s (pn_extended), else the gate\'s',
        '};',
        'inline constexpr digest digests[] = {',
    ]
    for n, (d, h, first, last) in zip(ns, res):
        lines.append(f'    {{{n}u, {d}, "{h}", "{first}", "{last}", {"true" if n in EXTENDED_N else "false"}}},')
    lines += [
        '};',
        '// p(10^k): its leading digits (up to 50, the last of 50 rounded to nearest) and its digit count',
        'struct power {',
        '    unsigned k;',
        '    const char *leading;',
        '    uint64_t digits;',
        '};',
        'inline constexpr power fungrim[] = {',
    ]
    for k, lead, digits in FUNGRIM:
        lines.append(f'    {{{k}, "{lead}", {digits}}},')
    lines += ['};', '}  // namespace pn_refs', '']
    OUT.write_text('\n'.join(lines))
    print(f'{OUT.relative_to(ROOT)}: {len(ns)} digests (FLINT {version}), {len(FUNGRIM)} published leading digits')


if __name__ == '__main__':
    sys.exit(main())
