#!/usr/bin/env python3
# The harmonic binary splitting of Brent-McMillan's A and B (docs/design/gamma.md 2): the node values
#   U = prod u(j), D = prod j, T = sum_k [prod_{a..k} u][prod_{k+1..b-1} j^2], C = D sum_j 1/j,
#   E = D sum_k [prod_{a..k} u][prod_{k+1..b-1} j^2] H(a, k),        u(j) = n^2, j in [a, b),
# the leaf (n^2, k, n^2, 1, n^2) and the merge
#   U = U_L U_R, D = D_L D_R, T = T_L D_R^2 + U_L T_R, C = C_L D_R + D_L C_R,
#   E = E_L D_R^3 + U_L (C_L D_R T_R + D_L E_R),
# checked exactly against the direct sums for random split trees; the root: B = 1 + T / D^2, A = E / D^3.
import random
from fractions import Fraction as F
from math import prod

def leaf(n, k):
    return (n * n, k, n * n, 1, n * n)

def merge(L, R):
    UL, DL, TL, CL, EL = L
    UR, DR, TR, CR, ER = R
    return (UL * UR, DL * DR, TL * DR * DR + UL * TR, CL * DR + DL * CR, EL * DR ** 3 + UL * (CL * DR * TR + DL * ER))

def tree(n, a, b, rng):
    if b - a == 1:
        return leaf(n, a)
    m = rng.randint(a + 1, b - 1)   # any cut
    return merge(tree(n, a, m, rng), tree(n, m, b, rng))

def direct(n, K):
    t, H, A, B = F(1), F(0), F(0), F(1)   # k = 0: t 1, H 0
    for k in range(1, K):
        t *= F(n * n, k * k)
        H += F(1, k)
        A += t * H
        B += t
    return A, B

rng = random.Random(20261104)
checked = 0
for n in (1, 2, 3, 5, 8, 12):
    for K in (2, 3, 7, 20, 41):
        for rep in range(3):
            U, D, T, C, E = tree(n, 1, K, rng)
            A, B = direct(n, K)
            assert U == n ** (2 * (K - 1)) and D == prod(range(1, K)) and C == D * sum(F(1, j) for j in range(1, K))
            assert 1 + F(T, D * D) == B, (n, K)
            assert F(E, D ** 3) == A, (n, K)
            checked += 1
print('recursion: %d random trees, every node exact (B = 1 + T/D^2, A = E/D^3)' % checked)
