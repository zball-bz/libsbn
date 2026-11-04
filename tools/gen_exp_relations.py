#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Integer relations among the logarithms of the first 13 primes (2 .. 41) for exp's multi-prime reduction
(docs/design/functions.md 4.2; the method of arb's _arb_log_precompute_reductions, Johansson 2022, written anew here).

Row i (i = 1, 2, ...): the first vector of an LLL-reduced basis of the lattice spanned by the rows (e_j, floor(C^i
log(p_j) / 2)), j < 13, with C = 4: a short integer vector d with sum_j d_j log p_j = eps small (about C^-i). Rows equal
to the previous one are skipped; the search stops at the first row with a coefficient of 16 bits or more. The rows go
to tools/data/exp_relations_13.txt (one row per line, 13 integers); tools/gen_fp_elem_tables.py reads them, recomputes
every eps from its own logarithms and checks that they decrease. Offline (about three minutes, exact rational LLL, no
dependency beyond mpmath for the logarithms' first 1600 bits); its output is committed.
"""
import sys
from fractions import Fraction
from pathlib import Path
import mpmath

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'tools/data/exp_relations_13.txt'
PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]
C = 4


def lll(B, delta=Fraction(3, 4)):
    """An LLL-reduced basis of the integer rows B (exact: rational Gram-Schmidt)."""
    B = [list(b) for b in B]
    m = len(B)

    def dot(u, v):
        return sum(a * b for a, b in zip(u, v))
    Bs = [None] * m
    mu = [[Fraction(0)] * m for _ in range(m)]
    Bn = [Fraction(0)] * m

    def gs(k):
        v = [Fraction(x) for x in B[k]]
        for j in range(k):
            mu[k][j] = Fraction(dot(B[k], Bs[j])) / Bn[j] if Bn[j] else Fraction(0)
            v = [a - mu[k][j] * b for a, b in zip(v, Bs[j])]
        Bs[k] = v
        Bn[k] = sum(a * a for a in v)
    for k in range(m):
        gs(k)
    k = 1
    while k < m:
        for j in range(k - 1, -1, -1):
            q = round(mu[k][j])
            if q:
                B[k] = [a - q * b for a, b in zip(B[k], B[j])]
                for l in range(j + 1):
                    mu[k][l] -= q * (mu[j][l] if l < j else 1)
        if Bn[k] >= (delta - mu[k][k - 1] ** 2) * Bn[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            gs(k - 1)
            gs(k)
            for i in range(k + 1, m):
                gs(i)
            k = max(k - 1, 1)
    return B


def main():
    mpmath.mp.prec = 1600
    n = len(PRIMES)
    logs = [mpmath.log(p) for p in PRIMES]
    rows, prev = [], None
    for i in range(1, 700):
        scale = mpmath.mpf(C) ** i / 2
        M = [[1 if r == c else 0 for c in range(n)] + [int(mpmath.floor(logs[r] * scale))] for r in range(n)]
        v = lll(M)[0][:n]
        j = next(k for k in range(n) if v[k])
        if v[0] < 0 or (v[0] == 0 and v[j] < 0):
            v = [-x for x in v]
        if v == prev:
            continue
        if max(abs(x) for x in v).bit_length() >= 16:
            break
        rows.append(v)
        prev = v
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(''.join(' '.join(map(str, r)) + '\n' for r in rows))
    print(f'wrote {OUT.relative_to(ROOT)}: {len(rows)} rows')
    return 0


if __name__ == '__main__':
    sys.exit(main())
