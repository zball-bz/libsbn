#!/usr/bin/env python3
# log2 lcm(a .. b-1) against log2 prod(a .. b-1) (twos removed from both) for nodes of the 10^7-digit tree (n = 2^22,
# K = 17373905): exact, from a sieve (every prime p < b and the largest e with a multiple of p^e in [a, b)), and the
# estimate log2 lcm ~ 1.44 L (1 + ln(b / L)), L = b - a (docs/design/gamma.md 3)
import math
import numpy as np
K = 17373905
N = K + 1
s = np.ones(N, dtype=bool); s[:2] = False
for p in range(2, int(N ** 0.5) + 1):
    if s[p]: s[p * p::p] = False
primes = np.nonzero(s)[0].astype(np.int64)
lp = np.log2(primes.astype(np.float64))
def log2_lcm(a, b):   # odd part
    tot = 0.0
    q = primes.copy(); e = np.zeros_like(q)
    pe = primes.copy()
    alive = np.ones_like(q, dtype=bool)
    while alive.any():
        has = alive & (((b - 1) // pe) * pe >= a)   # a multiple of p^e in [a, b)
        e[has] += 1
        alive = has & (pe <= (b - 1) // primes)
        pe = np.where(alive, pe * primes, pe)
    odd = primes != 2
    return float((lp * e)[odd].sum())
def log2_prod_odd(a, b):
    tot = (math.lgamma(b) - math.lgamma(a)) / math.log(2)
    # twos of prod: sum of v2(j)
    v2 = lambda x: x - bin(x).count('1')   # v2(x!) = x - popcount
    return tot - (v2(b - 1) - v2(a - 1))
print('| node | L | log2 prod (odd) | log2 lcm (odd) | lcm / prod | estimate 1.44 L (1 + ln(b/L)) |')
for lev in (0, 1, 2, 4, 8, 12):
    L = K // (1 << lev)
    for i in sorted({0, (1 << lev) // 2, (1 << lev) - 1}):
        a, b = 1 + i * L, 1 + (i + 1) * L
        P, Lc = log2_prod_odd(a, b), log2_lcm(a, b)
        est = 1.44 * L * (1 + math.log(b / L))
        print('| level %d [%d, %d) | %d | %.4g | %.4g | %.3f | %.4g |' % (lev, a, b, L, P, Lc, Lc / P, est))
