#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The fp trigonometric functions' read-only tables (docs/design/functions.md 4.4, docs/proofs/fp-trig.md) into
src/core/fp/gen/trig_tables.hpp (the small ones, constexpr; atan2i declared) and src/core/fp/gen/trig_tables.cpp
(atan2i's data, 1.33 MB: FLINT's table size at 480..560 limbs, as log(1 + 2^-i); atanlev's, 393 KB):
  pi4      floor(pi / 4 B^PI_LIMBS), B = 2^64, the fraction limbs (low limb first): the reduction mod pi / 2 (2 pi4)
  twopi    floor(2 / pi B^PI_LIMBS): the quotient's estimate (Payne-Hanek's window for larger x)
  atan2i   floor(atan(2^-i) B^ATAN_LIMBS) for i = 1 .. ATAN_COUNT (the bitwise rotation and vectoring)
  atanlev  floor(atan(d / 2^(8 (l + 1))) B^ATANLEV_LIMBS), l = 0 .. ATANLEV - 1, d = 0 .. 255 (atan's table levels), in
           groups of 4 limbs from the top, each group the 256 digits' contiguous: atanlev[l][g][d][p] = limb 4 (G - 1 -
           g) + p (G = ATANLEV_LIMBS / 4), so a prefix of W limbs reads ceil(W / 4) dense 8 KB blocks per level (rows of
           256 bytes put the random digits' prefixes into a quarter of the cache sets: measured 2026-11-05, atan k = 1
           and 8 up to 1.9 times slower in some processes)
  tanc     floor(T_j B^TANC_LIMBS), tan r = sum_j T_j r^(2j+1), j = 1 .. TANC_COUNT (T_j = t_(2j+1) / (2j+1)!, the tangent
           numbers by the zigzag (Seidel) recurrence, exact; the fixed kernels' Horner)
Each entry is an exact floor, so its top W limbs are floor(c B^W) for any W up to its length (the kernels read
prefixes). Computed in Python integers at G guard bits by series of their own with every truncation counted:
  pi / 4          4 atan(1/5) - atan(1/239) (Machin)
  2 / pi          2^(2P) / (2 (pi / 4) 2^P), the quotient's error from pi / 4's
  atan(2^-i)      sum_k (-1)^k 2^-i(2k+1) / (2k+1)
  atan(d / 2^s)   the alternating series by binary splitting (exact), its tail below an ulp
the floor taken only where the guard bits lie farther than the error bound from a boundary (else the script fails).

--check: fail if the files are stale.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'src/core/fp/gen/trig_tables.hpp'
OUT_CPP = ROOT / 'src/core/fp/gen/trig_tables.cpp'
PI_LIMBS = 1040     # x.e <= 512 limbs and W <= 520 within (the S tier's reduction)
ATAN_LIMBS = 520    # the kernels' W <= k + 2 (k <= 512)
ATAN_COUNT = 320    # the depth R <= 320 (FLINT's r at 480..559 limbs)
ATANLEV = 6
ATANLEV_LIMBS = 32   # (a multiple of 4: the groups)
TANC_LIMBS = 32     # the fixed kernels' W <= 32
TANC_COUNT = 40
G = 128


def atan_inv(m, P):
    """atan(1/m) 2^P (m >= 2) and its error bound in ulps: t_j = floor(2^P / m^(2j+1)) (one floor each), each term
    floor(t_j / (2j+1)) (one more), signs alternating; the omitted tail below the last term (< 1 ulp)"""
    t = (1 << P) // m
    m2 = m * m
    s, j = 0, 0
    while t:
        q = t // (2 * j + 1)
        s += -q if j & 1 else q
        t //= m2
        j += 1
    return s, 2 * j + 2


def atan_frac(a, b, P):
    """atan(a / b) 2^P (0 < a < b) floored, and its error bound in ulps: sum_k (-1)^k (a/b)^(2k+1) / (2k+1) to N terms by
    binary splitting (exact rationals: S = T / (B Q)), the alternating tail below the first omitted term < 2^-P / 4,
    then one floor"""
    import math
    rate = 2 * math.log2(b / a)
    N = int((P + 8) / rate) + 4

    def bs(lo, hi):
        if hi - lo <= 32:
            p, q = (-a * a, b * b) if lo else (a, b)
            P1, Q1, B1, T1 = p, q, 2 * lo + 1, p
            a2, b2 = -a * a, b * b
            for k in range(lo + 1, hi):
                bk = 2 * k + 1
                T1 = bk * b2 * T1 + B1 * P1 * a2
                P1, Q1, B1 = P1 * a2, Q1 * b2, B1 * bk
            return P1, Q1, B1, T1
        m = (lo + hi) // 2
        P1, Q1, B1, T1 = bs(lo, m)
        P2, Q2, B2, T2 = bs(m, hi)
        return P1 * P2, Q1 * Q2, B1 * B2, B2 * Q2 * T1 + B1 * P1 * T2
    _, Q, B, T = bs(0, N)
    if rate * N < P + 3:
        raise SystemExit('atan_frac: too few terms')
    return (T << P) // (B * Q), 2


def tangent_coeffs(count):
    """T_j = t_(2j+1) / (2j+1)! for j = 0 .. count (exact Fractions; t: the tangent numbers 1, 2, 16, 272, ...), from the
    Euler zigzag numbers by the boustrophedon (Seidel-Entringer) triangle"""
    from fractions import Fraction
    from math import factorial
    n = 2 * count + 2
    row, zig = [1], [1]
    for m in range(1, n + 1):
        new = [0]
        for x in reversed(row):
            new.append(new[-1] + x)
        row = new
        zig.append(row[-1])
    return [Fraction(zig[2 * j + 1], factorial(2 * j + 1)) for j in range(count + 1)]


def floor_limbs(name, v, err, limbs):
    low = v & ((1 << G) - 1)
    if err >= (1 << 100) or low < err or low > (1 << G) - err:
        raise SystemExit(f'{name}: the floor is not certain (error bound {err} ulps)')
    f = v >> G
    if f >> (64 * limbs):
        raise SystemExit(f'{name}: not below 1')
    return [(f >> (64 * i)) & ((1 << 64) - 1) for i in range(limbs)]


def generate():
    P = 64 * PI_LIMBS + G
    a5, e5 = atan_frac(1, 5, P)
    a239, e239 = atan_frac(1, 239, P)
    pi4_v, pi4_e = 4 * a5 - a239, 4 * e5 + e239
    pi4 = floor_limbs('pi / 4', pi4_v, pi4_e, PI_LIMBS)
    # 2 / pi 2^P = 2^(2P) / (2 pi4_v) within: the floor (1) and pi4's error, relative pi4_e / pi4_v: (2/pi 2^P) pi4_e /
    # pi4_v < 2^P pi4_e / (pi4_v (pi / 4) ...) < 2 pi4_e ulps (2/pi < 1, pi4_v > 2^(P-1)): bound 2 pi4_e + 2
    tp_v = (1 << (2 * P)) // (2 * pi4_v)
    twopi = floor_limbs('2 / pi', tp_v, 2 * pi4_e + 2, PI_LIMBS)
    P = 64 * ATAN_LIMBS + G
    atan2i = [floor_limbs(f'atan(2^-{i})', *atan_inv(1 << i, P), ATAN_LIMBS) for i in range(1, ATAN_COUNT + 1)]
    PL = 64 * ATANLEV_LIMBS + G
    atanlev = [[floor_limbs(f'atan({d}/2^{8 * (l + 1)})', *atan_frac(d, 1 << (8 * (l + 1)), PL), ATANLEV_LIMBS)
                if d else [0] * ATANLEV_LIMBS for d in range(256)] for l in range(ATANLEV)]

    T = tangent_coeffs(TANC_COUNT)
    if T[0] != 1 or T[1] * 3 != 1 or T[2] * 15 != 2 or T[3] * 315 != 17:
        raise SystemExit('tan: the coefficients 1, 1/3, 2/15, 17/315 expected')
    tanc = []
    for j in range(1, TANC_COUNT + 1):
        f = (T[j].numerator << (64 * TANC_LIMBS)) // T[j].denominator   # exact floor
        tanc.append([(f >> (64 * i)) & ((1 << 64) - 1) for i in range(TANC_LIMBS)])
    # cross-checks between the tables (both exact floors of the same value): atan(1/2), atan(1/4), atan(2^-16), atan(2^-24)
    for l, d, i in [(0, 128, 1), (0, 64, 2), (1, 1, 16), (2, 1, 24)]:
        if atanlev[l][d] != atan2i[i - 1][ATAN_LIMBS - ATANLEV_LIMBS:]:
            raise SystemExit(f'atanlev[{l}][{d}] differs from atan2i[{i - 1}]\'s top limbs')
    if pi4[-1] != 0xc90fdaa22168c234 or twopi[-1] != 0xa2f9836e4e441529:
        raise SystemExit('pi / 4 or 2 / pi: the top limb is not the known one')

    def rows(name, vals, n, ind='    '):
        o = []
        for i in range(0, n, 4):
            o.append(ind + ', '.join('0x%016x' % w for w in vals[i:i + 4]) + ',')
        return o
    out = [
        '// SPDX-License-Identifier: LGPL-3.0-or-later',
        '// Generated by tools/gen_fp_trig_tables.py (do not edit): the fp trigonometric functions\' read-only tables',
        '// (docs/design/functions.md 4.4). Fractions as limbs, low limb first, each an exact floor: pi4 = floor(pi / 4 B^n),',
        '// twopi = floor(2 / pi B^n), atan2i[i - 1] = floor(atan(2^-i) B^n), atanlev: floor(atan(d / 2^(8 (l + 1))) B^n) in',
        '// groups of 4 limbs; the top W limbs of an entry are floor(c B^W) for every W <= n.',
        '#pragma once',
        '#include <cstdint>',
        '',
        'namespace sbn4::core::fp::gen {',
        '',
        f'inline constexpr int pi_limbs = {PI_LIMBS};',
        f'inline constexpr int atan2i_limbs = {ATAN_LIMBS}, atan2i_count = {ATAN_COUNT};',
        f'inline constexpr int atanlev_count = {ATANLEV}, atanlev_limbs = {ATANLEV_LIMBS};',
        f'inline constexpr int tanc_count = {TANC_COUNT}, tanc_limbs = {TANC_LIMBS};',
        '',
        'alignas(64) inline constexpr uint64_t pi4[pi_limbs] = {',
    ] + rows('pi4', pi4, PI_LIMBS) + ['};', '', 'alignas(64) inline constexpr uint64_t twopi[pi_limbs] = {'] + \
        rows('twopi', twopi, PI_LIMBS) + ['};', '', '// atan2i[i - 1] = floor(atan(2^-i) B^n) (data in trig_tables.cpp)',
                                         'alignas(64) extern const uint64_t atan2i[atan2i_count][atan2i_limbs];', '',
                                         '// atanlev[l][g][d][p] = limb 4 (n / 4 - 1 - g) + p of floor(atan(d / 2^(8 (l + 1))) B^n): the',
                                         '// groups of 4 limbs from the top, each the 256 digits\' contiguous (data in trig_tables.cpp)',
                                         'alignas(64) extern const uint64_t atanlev[atanlev_count][atanlev_limbs / 4][256][4];']
    out += ['', '// tanc[j - 1] = floor(T_j B^n), tan r = sum_j T_j r^(2j+1) (T_1 = 1/3, T_2 = 2/15, ...)',
            'alignas(64) inline constexpr uint64_t tanc[tanc_count][tanc_limbs] = {']
    for j, limbs in enumerate(tanc, 1):
        out.append(f'    {{   // T_{j}')
        out += rows('', limbs, TANC_LIMBS, '        ')
        out.append('    },')
    out += ['};', '', '}  // namespace sbn4::core::fp::gen', '']
    cpp = [
        '// SPDX-License-Identifier: LGPL-3.0-or-later',
        '// Generated by tools/gen_fp_trig_tables.py (do not edit): atan2i[i - 1] = floor(atan(2^-i) B^n), low limb first,',
        '// each an exact floor (the top W limbs are floor(c B^W) for every W <= n); atanlev in groups of 4 limbs from the',
        '// top (trig_tables.hpp). Declared in trig_tables.hpp.',
        '#include "core/fp/gen/trig_tables.hpp"',
        '',
        'namespace sbn4::core::fp::gen {',
        '',
        'alignas(64) const uint64_t atan2i[atan2i_count][atan2i_limbs] = {',
    ]
    for i, limbs in enumerate(atan2i, 1):
        cpp.append(f'    {{   // atan(2^-{i})')
        cpp += rows('', limbs, ATAN_LIMBS, '        ')
        cpp.append('    },')
    NG = ATANLEV_LIMBS // 4
    cpp += ['};', '', 'alignas(64) const uint64_t atanlev[atanlev_count][atanlev_limbs / 4][256][4] = {']
    for l, rws in enumerate(atanlev):
        cpp.append(f'    {{   // level {l + 1}: d / 2^{8 * (l + 1)}')
        for g in range(NG):
            lo = 4 * (NG - 1 - g)
            cpp.append(f'        {{   // limbs {lo} .. {lo + 3}')
            for d, limbs in enumerate(rws):
                cpp.append('            {' + ', '.join('0x%016x' % w for w in limbs[lo:lo + 4]) + '},')
            cpp.append('        },')
        cpp.append('    },')
    cpp += ['};', '', '}  // namespace sbn4::core::fp::gen', '']
    return '\n'.join(out), '\n'.join(cpp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    files = list(zip((OUT, OUT_CPP), generate()))
    if a.check:
        bad = [p for p, text in files if not p.exists() or p.read_text() != text]
        for p in bad:
            print(f'{p.relative_to(ROOT)} is stale: run {Path(__file__).relative_to(ROOT)}', file=sys.stderr)
        if bad:
            return 1
        print('OK: ' + ', '.join(str(p.relative_to(ROOT)) for p, _ in files))
        return 0
    for p, text in files:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        print(f'wrote {p.relative_to(ROOT)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
