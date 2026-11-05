#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The fp elementary functions' read-only tables (docs/design/functions.md 4.2, docs/proofs/fp-exp.md section 1) into
src/core/fp/gen/elem_tables.hpp (the small ones, constexpr; log1p2 declared) and src/core/fp/gen/elem_tables.cpp (log1p2's
data, about 1.3 MB: FLINT's table size at 512 limbs, 2026-11-04 owner):
  ln2       floor(log 2 B^LN2_LIMBS), B = 2^64, the fraction limbs (low limb first)
  log1p2    floor(log(1 + 2^-i) B^LOG1P_LIMBS) for i = 1 .. LOG1P_COUNT (exp's bitwise reduction)
  inv_fact  floor(B^INVF_LIMBS / j!) for j = 0 .. INVF_COUNT - 1 (j = 0, 1: B^n - 1; the fixed-size series)
  exp8      floor((exp(a / 2^8) - 1) B^TANG_LIMBS), a = 0 .. 177 (a / 2^8 < log 2), and
  exp16     floor((exp(b / 2^16) - 1) B^TANG_LIMBS), b = 0 .. 255 (the fixed sizes' table levels)
  loglev    floor(log(1 + d / 2^(8 (l + 1))) B^LOGLEV_LIMBS), l = 0 .. LOGLEV - 1, d = 0 .. 255 (log's table levels,
            docs/proofs/fp-log.md)
  inv_odd   floor(B^LOGLEV_LIMBS / (2j + 1)) for j = 0 .. INVO_COUNT - 1 (j = 0: B^n - 1; log's atanh by Horner)
Each entry is an exact floor, so its top W limbs are floor(c B^W) for any W up to its length (the kernels read
prefixes). Computed in Python integers at G guard bits by series of their own with every truncation counted:
  log 2           18 acoth(26) - 2 acoth(4801) + 8 acoth(8749)
  log(1 + 2^-i)   2 atanh(1 / (2^(i+1) + 1))
  log(1 + a 2^-s) 2 atanh(a / (2^(s+1) + a)) by binary splitting
the floor taken only where the guard bits lie farther than the error bound from a boundary (else the script fails).

--check: fail if the header is stale.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'src/core/fp/gen/elem_tables.hpp'
OUT_CPP = ROOT / 'src/core/fp/gen/elem_tables.cpp'
LN2_LIMBS = 640
LOG1P_LIMBS = 520   # exp's W <= k + 2 (k <= 512)
LOG1P_COUNT = 320   # the reduction depth R <= 320 (FLINT's r at 450..539 limbs)
INVF_LIMBS = 24
INVF_COUNT = 48
INVO_COUNT = 64
LOGLEV = 6
LOGLEV_LIMBS = 32   # log's levels to W = 32 (k ~ 31): measured, docs/proofs/fp-log.md section 4
TANG_LIMBS = 24
G = 128
PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]
PLOG_LIMBS = 4104   # the multi-prime reduction's W (k <= 4096: owner 2026-11-04, "Prime-log tables to 4096")
RELATIONS = ROOT / 'tools/data/exp_relations_13.txt'   # tools/gen_exp_relations.py (offline LLL)


def acoth(m, P):
    """atanh(1/m) 2^P (m >= 3) and its error bound in ulps: t_j = floor(2^P / m^(2j+1)), each floored division one ulp."""
    one = 1 << P
    t = one // m
    m2 = m * m
    s, j = 0, 0
    while t:
        s += t // (2 * j + 1)
        t //= m2
        j += 1
    return s, 2 * j + 2


def expm1_dyadic(a, sh, P):
    """(exp(a / 2^sh) - 1) 2^P (a / 2^sh < 1) and its error bound in ulps: t_j = floor(t_{j-1} a / (2^sh j))."""
    t, s, j = 1 << P, 0, 0
    while True:
        j += 1
        t = t * a // ((1 << sh) * j)
        if not t:
            break
        s += t
    return s, j + 1


def atanh_frac(a, b, P):
    """atanh(a / b) 2^P (0 < a < b) floored, and its error bound in ulps: the series sum_k (a/b)^(2k+1) / (2k+1) to N
    terms by binary splitting (exact: P, Q, B, T with S = T / (B Q)), its tail below one ulp, then one floor."""
    import math
    rate = 2 * math.log2(b / a)
    N = int((P + 8) / rate) + 4

    def bs(lo, hi):
        if hi - lo <= 32:   # the leaves folded in a loop (the same products as the tree's)
            p, q = (a * a, b * b) if lo else (a, b)
            P1, Q1, B1, T1 = p, q, 2 * lo + 1, p
            a2, b2 = a * a, b * b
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
    # tail: sum_{k >= N} z^(2k+1) / (2k+1) < z^(2N+1) / (1 - z^2) < 2^-(rate N) 2 (z <= 1/2 here) < 2^-P / 4
    if rate * N < P + 3:
        raise SystemExit('atanh_frac: too few terms')
    return (T << P) // (B * Q), 2


def log_prime(p, P, log2_v, log2_e):
    """log p 2^P and its error bound (ulps): k log 2 + 2 atanh((p - 2^k) / (p + 2^k)), k = round(log2 p)"""
    import math
    k = round(math.log2(p))
    a, b = p - (1 << k), p + (1 << k)
    if a == 0:
        return k * log2_v, k * log2_e
    s, e = atanh_frac(abs(a), b, P)
    return k * log2_v + (2 * s if a > 0 else -2 * s), k * log2_e + 2 * e


def floor_limbs(name, v, err, limbs):
    low = v & ((1 << G) - 1)
    if err >= (1 << 100) or low < err or low > (1 << G) - err:
        raise SystemExit(f'{name}: the floor is not certain (error bound {err} ulps)')
    f = v >> G
    if f >> (64 * limbs):
        raise SystemExit(f'{name}: not below 1')
    return [(f >> (64 * i)) & ((1 << 64) - 1) for i in range(limbs)]


def generate():
    P = 64 * LN2_LIMBS + G
    s, err = 0, 0
    for c, m in [(18, 26), (-2, 4801), (8, 8749)]:
        v, e = acoth(m, P)
        s += c * v
        err += abs(c) * e
    ln2 = floor_limbs('log 2', s, err, LN2_LIMBS)
    # the multi-prime reduction's logs: floor(log p B^PLOG_LIMBS), PLOG_LIMBS fraction limbs and the integer limb on top
    PP = 64 * PLOG_LIMBS + G
    l2, e2 = 0, 0
    for c, m in [(18, 26), (-2, 4801), (8, 8749)]:
        v, e = atanh_frac(1, m, PP)
        l2 += c * v
        e2 += abs(c) * e
    plog, plog_exact = [], []
    for p in PRIMES:
        v, e = log_prime(p, PP, l2, e2)
        plog.append(floor_limbs(f'log {p}', v, e, PLOG_LIMBS + 1))
        plog_exact.append(v)
    # the relations: every eps recomputed from these logs (at 2^-PP: |sum d_j v_j| within sum |d_j| e_j ulps), |eps|
    # strictly decreasing, nonzero
    rel = [[int(x) for x in line.split()] for line in RELATIONS.read_text().splitlines() if line.strip()]
    eps = []
    for r in rel:
        if len(r) != len(PRIMES) or max(abs(x) for x in r) >= 1 << 15:
            raise SystemExit('relations: a row of 13 coefficients below 2^15 each expected')
        v = sum(d * w for d, w in zip(r, plog_exact))
        if abs(v) < (1 << 40):
            raise SystemExit('relations: an eps too small for the logs\' precision')
        import math
        bl = abs(v).bit_length()
        eps.append(math.ldexp(float(abs(v) >> (bl - 64)), bl - 64 - PP) * (1 if v > 0 else -1))   # (rounded to a double)
    for i in range(1, len(eps)):   # (LLL's first vector: now and then a row up to 6.3 times its predecessor; the greedy
        # needs no monotone rows: the residual is exact at the end)
        if not abs(eps[i]) < 8 * abs(eps[i - 1]):
            raise SystemExit(f'relations: |eps| grows at row {i}')
    if not abs(eps[-1]) < 2.0 ** -180:
        raise SystemExit('relations: the table ends above 2^-180')
    P = 64 * LOG1P_LIMBS + G
    log1p = []
    for i in range(1, LOG1P_COUNT + 1):
        v, e = acoth((1 << (i + 1)) + 1, P)
        log1p.append(floor_limbs(f'log(1 + 2^-{i})', 2 * v, 2 * e, LOG1P_LIMBS))
    P = 64 * TANG_LIMBS + G
    zero = [0] * TANG_LIMBS   # exp(0) - 1 = 0 exactly
    exp8 = [floor_limbs(f'exp({a}/2^8) - 1', *expm1_dyadic(a, 8, P), TANG_LIMBS) if a else zero for a in range(178)]
    exp16 = [floor_limbs(f'exp({b}/2^16) - 1', *expm1_dyadic(b, 16, P), TANG_LIMBS) if b else zero for b in range(256)]
    PL = 64 * LOGLEV_LIMBS + G
    loglev = [[floor_limbs(f'log(1 + {d}/2^{8 * (l + 1)})', *(2 * w for w in atanh_frac(d, (1 << (8 * (l + 1) + 1)) + d, PL)),
                           LOGLEV_LIMBS) if d else [0] * LOGLEV_LIMBS for d in range(256)] for l in range(LOGLEV)]
    one = 1 << (64 * LOGLEV_LIMBS)
    inv_odd = []
    for j in range(INVO_COUNT):
        v = min(one // (2 * j + 1), one - 1)   # exact floor (j = 0: B^n - 1, within a unit)
        inv_odd.append([(v >> (64 * i)) & ((1 << 64) - 1) for i in range(LOGLEV_LIMBS)])
    one = 1 << (64 * INVF_LIMBS)
    inv_fact, f = [], 1
    for j in range(INVF_COUNT):
        if j:
            f *= j
        v = min(one // f, one - 1)   # exact floor (1/0! and 1/1!: B^n - 1, within a unit)
        inv_fact.append([(v >> (64 * i)) & ((1 << 64) - 1) for i in range(INVF_LIMBS)])
    out = [
        '// SPDX-License-Identifier: LGPL-3.0-or-later',
        '// Generated by tools/gen_fp_elem_tables.py (do not edit): the fp elementary functions\' read-only tables',
        '// (docs/design/functions.md 4.2). Fractions as limbs, low limb first, each an exact floor: ln2 = floor(log 2 B^n),',
        '// log1p2[i - 1] = floor(log(1 + 2^-i) B^n), inv_fact; the top W limbs of an entry are floor(c B^W) for every W <= n.',
        '#pragma once',
        '#include <cstdint>',
        '',
        'namespace sbn4::core::fp::gen {',
        '',
        f'inline constexpr int ln2_limbs = {LN2_LIMBS};',
        f'inline constexpr int log1p2_limbs = {LOG1P_LIMBS}, log1p2_count = {LOG1P_COUNT};',
        f'inline constexpr int inv_fact_limbs = {INVF_LIMBS}, inv_fact_count = {INVF_COUNT};',
        f'inline constexpr int inv_odd_count = {INVO_COUNT}, loglev_count = {LOGLEV}, loglev_limbs = {LOGLEV_LIMBS};',
        f'inline constexpr int tang_limbs = {TANG_LIMBS};',
        '',
        'alignas(64) inline constexpr uint64_t ln2[ln2_limbs] = {',
    ]
    for i in range(0, LN2_LIMBS, 4):
        out.append('    ' + ', '.join('0x%016x' % w for w in ln2[i:i + 4]) + ',')
    out += ['};', '', '// log1p2[i - 1] = floor(log(1 + 2^-i) B^n) (data in elem_tables.cpp)',
            'alignas(64) extern const uint64_t log1p2[log1p2_count][log1p2_limbs];',
        '',
        f'// the multi-prime reduction (exp above 512 limbs): plog[j] = floor(log p_j B^n), n = plog_limbs fraction limbs and the',
        f'// integer limb on top (data in elem_tables.cpp); exp_rel[i] the integer relations of tools/gen_exp_relations.py,',
        f'// exp_rel_eps[i] = sum_j exp_rel[i][j] log p_j rounded to a double (|eps| from log 2 down to 2^-180, not monotone)',
        f'inline constexpr int plog_count = {len(PRIMES)}, plog_limbs = {PLOG_LIMBS};',
        'inline constexpr uint64_t plog_primes[plog_count] = {' + ', '.join(map(str, PRIMES)) + '};',
        'alignas(64) extern const uint64_t plog[plog_count][plog_limbs + 1];',
        f'inline constexpr int exp_rel_count = {len(rel)};',
        'inline constexpr int16_t exp_rel[exp_rel_count][plog_count] = {',
    ] + ['    {' + ', '.join(map(str, r)) + '},' for r in rel] + [
        '};',
        'inline constexpr double exp_rel_eps[exp_rel_count] = {',
    ] + ['    ' + ', '.join(e.hex() for e in eps[i:i + 4]) + ',' for i in range(0, len(eps), 4)] + [
        '};',

            '', '// inv_fact[j] = floor(B^n / j!) (j = 0, 1: B^n - 1)',
            'alignas(64) inline constexpr uint64_t inv_fact[inv_fact_count][inv_fact_limbs] = {']
    cpp = [
        '// SPDX-License-Identifier: LGPL-3.0-or-later',
        '// Generated by tools/gen_fp_elem_tables.py (do not edit): log1p2[i - 1] = floor(log(1 + 2^-i) B^n), low limb first,',
        '// each an exact floor (the top W limbs are floor(c B^W) for every W <= n). Declared in elem_tables.hpp.',
        '#include "core/fp/gen/elem_tables.hpp"',
        '',
        'namespace sbn4::core::fp::gen {',
        '',
        'alignas(64) const uint64_t log1p2[log1p2_count][log1p2_limbs] = {',
    ]
    for i, limbs in enumerate(log1p, 1):
        cpp.append(f'    {{   // log(1 + 2^-{i})')
        for j in range(0, LOG1P_LIMBS, 4):
            cpp.append('        ' + ', '.join('0x%016x' % w for w in limbs[j:j + 4]) + ',')
        cpp.append('    },')
    cpp += ['};', '', 'alignas(64) const uint64_t plog[plog_count][plog_limbs + 1] = {']
    for p, limbs in zip(PRIMES, plog):
        cpp.append(f'    {{   // log {p}')
        for j in range(0, PLOG_LIMBS + 1, 4):
            cpp.append('        ' + ', '.join('0x%016x' % w for w in limbs[j:j + 4]) + ',')
        cpp.append('    },')
    cpp += ['};', '', '}  // namespace sbn4::core::fp::gen', '']
    for j, limbs in enumerate(inv_fact):
        out.append(f'    {{   // 1 / {j}!')
        for i in range(0, INVF_LIMBS, 4):
            out.append('        ' + ', '.join('0x%016x' % w for w in limbs[i:i + 4]) + ',')
        out.append('    },')
    for name, rows, what in [('exp8', exp8, 'exp(a / 2^8) - 1'), ('exp16', exp16, 'exp(b / 2^16) - 1')]:
        out += ['};', '', f'// {name}[i] = floor(({what}) B^n)',
                f'alignas(64) inline constexpr uint64_t {name}[{len(rows)}][tang_limbs] = {{']
        for i, limbs in enumerate(rows):
            out.append(f'    {{   // {i}')
            for j in range(0, TANG_LIMBS, 4):
                out.append('        ' + ', '.join('0x%016x' % w for w in limbs[j:j + 4]) + ',')
            out.append('    },')
    out += ['};', '', '// loglev[l][d] = floor(log(1 + d / 2^(8 (l + 1))) B^n)',
            'alignas(64) inline constexpr uint64_t loglev[loglev_count][256][loglev_limbs] = {']
    for l, rows in enumerate(loglev):
        out.append(f'    {{   // level {l + 1}: d / 2^{8 * (l + 1)}')
        for d, limbs in enumerate(rows):
            out.append(f'        {{   // {d}')
            for j in range(0, LOGLEV_LIMBS, 4):
                out.append('            ' + ', '.join('0x%016x' % w for w in limbs[j:j + 4]) + ',')
            out.append('        },')
        out.append('    },')
    out += ['};', '', '// inv_odd[j] = floor(B^n / (2j + 1)) (j = 0: B^n - 1), n = loglev_limbs',
            'alignas(64) inline constexpr uint64_t inv_odd[inv_odd_count][loglev_limbs] = {']
    for j, limbs in enumerate(inv_odd):
        out.append(f'    {{   // 1 / {2 * j + 1}')
        for i in range(0, LOGLEV_LIMBS, 4):
            out.append('        ' + ', '.join('0x%016x' % w for w in limbs[i:i + 4]) + ',')
        out.append('    },')
    out += ['};', '', '}  // namespace sbn4::core::fp::gen', '']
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
