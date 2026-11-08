#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The catalog constants' tables (docs/design/bsplit.md 9.3): floor(c 2^(64 L)) for pi, e, log 2, zeta(3), Catalan's
constant and Euler's constant, L = 128 fraction limbs (8192 bits), the units limb apart, into
src/series/gen/constant_tables.hpp. series/constant.cpp reads them for precisions within the table instead of the
series (series_switches::tables); tests/gate/series_constant_gate.cpp checks every entry against the library's own
series (other formulas than these, on the bsplit engine).

Each value is computed here in Python integers at P = 64 L + 128 bits, by formulas of its own:
  pi        16 atan(1/5) - 4 atan(1/239) (Machin)
  e         sum 1 / k!
  log 2     18 acoth(26) - 2 acoth(4801) + 8 acoth(8749)
  zeta(3)   (1/64) sum (-1)^k (205 k^2 + 250 k + 77) (k!)^10 / ((2k + 1)!)^5 (Amdeberhan and Zeilberger)
  Catalan   (3/8) sum 1 / ((2k + 1)^2 binom(2k, k)) + (pi / 8) log(2 + sqrt 3), log(2 + sqrt 3) = 2 atanh(1 / sqrt 3)
            (Ramanujan)
  gamma     A / B - log n, A = sum (n^k / k!)^2 H_k, B = sum (n^k / k!)^2, n = 2048: within pi e^(-4n) < 2^-11800
            (Brent and McMillan's B1)
with every truncation counted: the floor at 64 L bits is taken only where the 128 guard bits lie farther than the
error bound from a boundary (else the script fails).

--check: fail if the header is stale.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'src/series/gen/constant_tables.hpp'
L = 128            # fraction limbs
G = 128            # guard bits
P = 64 * L + G     # working precision (fraction bits)
ONE = 1 << P


def atan_inv(m, alternating=True):
    """atan(1/m) (alternating) or acoth(m) = atanh(1/m) times 2^P, and its error bound (ulps)."""
    t = ONE // m
    m2 = m * m
    s, k = 0, 0
    while t:
        q = t // (2 * k + 1)
        s += -q if alternating and k % 2 else q
        t //= m2
        k += 1
    return s, 2 * k + 2


def pi_fixed():
    a, ea = atan_inv(5)
    b, eb = atan_inv(239)
    return 16 * a - 4 * b, 16 * ea + 4 * eb


def e_fixed():
    t, s, k = ONE, 0, 0
    while t:
        s += t
        k += 1
        t //= k
    return s, k + 1


def log2_fixed():
    parts = [(18, 26), (-2, 4801), (8, 8749)]
    s, err = 0, 0
    for c, m in parts:
        v, e = atan_inv(m, alternating=False)
        s += c * v
        err += abs(c) * e
    return s, err


def zeta3_fixed():
    # t_k = (k!)^10 / ((2k + 1)!)^5 times 2^P (t_0 = 1); t_{k+1} = t_k (k + 1)^10 / ((2k + 2)(2k + 3))^5
    t, s, k, err = ONE, 0, 0, 0
    while t:
        term = t * (205 * k * k + 250 * k + 77)
        s += -term if k % 2 else term
        err += (k + 1) * (205 * k * k + 250 * k + 77)   # t's truncations so far, times the polynomial
        t = t * (k + 1) ** 10 // ((2 * k + 2) * (2 * k + 3)) ** 5
        k += 1
    return s // 64, err // 64 + 2


def isqrt(n):
    x = 1 << ((n.bit_length() + 1) // 2)
    while True:
        y = (x + n // x) // 2
        if y >= x:
            return x
        x = y


def catalan_fixed(pi_v, pi_err):
    # (3/8) sum u_k / (2k + 1)^2, u_k = 1 / binom(2k, k): u_{k+1} = u_k (k + 1) / (2 (2k + 1))
    u, s, k = ONE, 0, 0
    while u:
        s += u // ((2 * k + 1) ** 2)
        u = u * (k + 1) // (2 * (2 * k + 1))
        k += 1
    s_err = 2 * k + 2
    # log(2 + sqrt 3) = (2 / sqrt 3) sum 3^-j / (2j + 1); r = 1 / sqrt 3 (within 1 ulp)
    r = isqrt((ONE * ONE) // 3)
    t, a, j = ONE, 0, 0
    while t:
        a += t // (2 * j + 1)
        t //= 3
        j += 1
    lg = 2 * r * a >> P                      # (2 / sqrt 3) times the sum
    lg_err = 2 * (2 * j + 2) + 4            # the sum's truncations times 2 r < 2, r's ulp times 2a < 4, the shift
    v = (3 * s) // 8 + (pi_v * lg >> P) // 8
    err = s_err + (pi_err * 2 + 4 * lg_err + 2) // 8 + 2   # (pi < 4, log(2 + sqrt 3) < 2)
    return v, err


def gamma_fixed(log2_v, log2_err):
    n = 2048                                 # pi e^(-4n) < 2^-11800, far below 2^-P
    a, h, U, V, k = ONE, 0, 0, ONE, 0
    n2 = n * n
    while True:
        k += 1
        a = a * n2 // (k * k)
        if not a and k > 2 * n:
            break
        h += ONE // k
        U += a * h
        V += a
    # U / V: each a_j's truncation is a relative 1 / a_j of it, kept by the later steps; the terms past the peak small
    # enough to matter that way weigh nothing against V (above 2^(P + 5900)): U / V within a relative k 2^-P (some
    # 9 k ulps of its value, ln n + gamma < 9), H's truncations k ulps, the division 1, the tail and B1's bound below 1;
    # log n = 11 log 2
    v = U // V - 11 * log2_v
    return v, 12 * k + 4 + 11 * log2_err


def floor_limbs(name, v, err):
    """floor(c 2^(64 L)) from v ~ c 2^P within err ulps: the guard bits must not decide it."""
    low = v & ((1 << G) - 1)
    if err >= (1 << 100) or low < err or low > (1 << G) - err:
        raise SystemExit(f'{name}: the floor at {64 * L} bits is not certain (error bound {err} ulps)')
    f = v >> G
    units = f >> (64 * L)
    frac = f & ((1 << (64 * L)) - 1)
    return units, [(frac >> (64 * i)) & ((1 << 64) - 1) for i in range(L)]


def generate():
    pi_v, pi_e = pi_fixed()
    e_v, e_e = e_fixed()
    l2_v, l2_e = log2_fixed()
    z3_v, z3_e = zeta3_fixed()
    ca_v, ca_e = catalan_fixed(pi_v, pi_e)
    ga_v, ga_e = gamma_fixed(l2_v, l2_e)
    rows = [('pi', pi_v, pi_e), ('e', e_v, e_e), ('log2', l2_v, l2_e), ('zeta3', z3_v, z3_e),
            ('catalan', ca_v, ca_e), ('gamma', ga_v, ga_e)]
    out = [
        '// SPDX-License-Identifier: LGPL-3.0-or-later',
        '// Generated by tools/series/gen_constant_tables.py (do not edit): the catalog constants to 8192 fraction bits',
        '// (docs/design/bsplit.md 9.3). frac = floor(c 2^(64 constant_table_limbs)) mod 2^(64 constant_table_limbs), low',
        '// limb first, units = floor(c): the value c lies in [units + frac 2^-8192, units + (frac + 1) 2^-8192). Computed',
        '// in Python integers by other formulas than the library\'s (the script\'s docstring); the constant gate checks',
        '// every entry against the series.',
        '#pragma once',
        '#include <cstdint>',
        '',
        'namespace sbn4::series::gen {',
        '',
        f'inline constexpr unsigned constant_table_limbs = {L};',
        'struct constant_table {',
        '    uint64_t units;',
        '    uint64_t frac[constant_table_limbs];',
        '};',
        '',
    ]
    for name, v, err in rows:
        units, limbs = floor_limbs(name, v, err)
        out.append(f'inline constexpr constant_table table_{name} = {{{units}, {{')
        for i in range(0, L, 4):
            out.append('    ' + ', '.join('0x%016x' % w for w in limbs[i:i + 4]) + ',')
        out.append('}};')
        out.append('')
    out += ['}  // namespace sbn4::series::gen', '']
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    text = generate()
    if a.check:
        if not OUT.exists() or OUT.read_text() != text:
            print(f'{OUT.relative_to(ROOT)} is stale: run {Path(__file__).relative_to(ROOT)}', file=sys.stderr)
            return 1
        print(f'OK: {OUT.relative_to(ROOT)}')
        return 0
    OUT.write_text(text)
    print(f'wrote {OUT.relative_to(ROOT)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
