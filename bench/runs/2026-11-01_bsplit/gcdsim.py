# GCD factorization on Chudnovsky's binary splitting: sizes only (log2 bits), no big-integer arithmetic (2026-11-01).
# usage: gcdsim.py N L0 TH DC [PMAX]
#   N terms; L0: no removal above this depth (0: at every level); TH: remove only when the common factor is at least
#   this share of the left numerator's and right denominator's bits; DC: an exact division's cost in units of a
#   product of its dividend's size; PMAX: only primes up to this bound tracked.
# leaf b (1 <= b < N): denominator p(b) = b^3 C^3/24, numerator g(b) = (6b-5)(2b-1)(6b-1), sum q(b) = +-g(b)(A + B b)
# (gmp-chudnovsky.c's names). Merge: p = p1 p2, g = g1 g2, q = q1 p2 + q2 g1; GCD factorization removes
# gcd(g1, p2) (the left numerator's and the right denominator's common prime powers) by exact division of both.
# Cost proxy of a product of a and b bits: (a + b) log2(a + b); a removal: DC (M(p2) + M(g1)) + the common factor's
# expansion M(g). exact: the whole tree exact (gmp-chudnovsky); hybrid: a node [a, b) whose sizes exceed
# prec(a) = (N - a) 47.11 + 128 bits becomes a mantissa of prec(a) bits (y-cruncher's and v3's precision-limited
# merges) and nothing above it is removed. Prints the root T size, the products' cost and products + removals, each
# with removal over without.
import math, sys
N = int(sys.argv[1]); L0 = int(sys.argv[2]); TH = float(sys.argv[3]); DC = float(sys.argv[4]); PMAX = float(sys.argv[5]) if len(sys.argv) > 5 else 1e30
LV = {}
LOG = math.log2
M = 6 * N + 10
spf = list(range(M))
for i in range(2, int(M ** 0.5) + 1):
    if spf[i] == i:
        for j in range(i * i, M, i):
            if spf[j] == j: spf[j] = i
def fac(n, e, d):
    while n > 1:
        p = spf[n]; c = 0
        while n % p == 0: n //= p; c += 1
        d[p] = d.get(p, 0) + c * e
def bits(d): return sum(e * LOG(p) for p, e in d.items())
CF = {2: 15, 3: 2, 5: 3, 23: 3, 29: 3}; assert 2**15 * 3**2 * 5**3 * 23**3 * 29**3 == 640320**3 // 24
def cost(a, b): s = a + b; return s * LOG(s) if s > 1 else 0
STAT = {'mul': 0.0, 'div': 0.0, 'gbits': 0.0}
def leaf(b):
    P = {}; fac(b, 3, P)
    for p, e in CF.items(): P[p] = P.get(p, 0) + e
    G = {}
    for v in (6 * b - 5, 2 * b - 1, 6 * b - 1): fac(v, 1, G)
    pb, gb = bits(P), bits(G)
    return P, G, pb, gb, gb + LOG(13591409 + 545140134 * b)
def bs(a, b, level, gcd_on, hybrid):
    """returns (P, G, pbits, gbits, qbits, exact)"""
    if b - a == 1:
        P, G, pb, gb, qb = leaf(b)
        return P, G, pb, gb, qb, True
    m = (a + b) // 2
    P1, G1, p1, g1, q1, e1 = bs(a, m, level + 1, gcd_on, hybrid)
    P2, G2, p2, g2, q2, e2 = bs(m, b, level + 1, gcd_on, hybrid)
    exact = e1 and e2
    if gcd_on and exact and level >= L0:
        small, large = (G1, P2) if len(G1) < len(P2) else (P2, G1)
        common = [(p, min(e, large[p])) for p, e in small.items() if p <= PMAX and large.get(p)]
        gb = sum(c * LOG(p) for p, c in common)
        if not hybrid:
            lv = LV.setdefault(level, [0.0, 0.0]); lv[0] += p2 + g1; lv[1] += 2 * gb
        if gb > 0 and 2 * gb >= TH * (p2 + g1):
            for p, c in common: G1[p] -= c; P2[p] -= c
            STAT['div'] += DC * (p2 * LOG(max(p2, 2)) + g1 * LOG(max(g1, 2))) + gb * LOG(max(gb, 2))
            STAT['gbits'] += gb
            p2 -= gb; g1 -= gb
    STAT['mul'] += cost(p1, p2) + cost(q1, p2) + cost(q2, g1) + cost(g1, g2)
    pb, gbb, qb = p1 + p2, g1 + g2, max(q1 + p2, q2 + g1) + 1
    if exact:
        for p, e in P2.items(): P1[p] = P1.get(p, 0) + e
        for p, e in G2.items(): G1[p] = G1.get(p, 0) + e
        P, G = P1, G1
    else:
        P = G = {}
    if hybrid:
        prec = (N - a) * 47.11 + 128
        if max(pb, gbb, qb) > prec:
            exact = False; P = G = {}
            pb, gbb, qb = min(pb, prec), min(gbb, prec), min(qb, prec)
    return P, G, pb, gbb, qb, exact
sys.setrecursionlimit(10000)
res = {}
for hybrid in (False, True):
    for gcd_on in (False, True):
        for k in STAT: STAT[k] = 0.0
        P, G, pb, gb, qb, ex = bs(1, N, 0, gcd_on, hybrid)
        res[(hybrid, gcd_on)] = (STAT['mul'], STAT['div'], qb, pb, STAT['gbits'])
for hybrid in (False, True):
    m0, d0, q0, p0, _ = res[(hybrid, False)]
    m1, d1, q1, p1, gbits = res[(hybrid, True)]
    print(f"N {N} L0 {L0} {'hybrid' if hybrid else 'exact '}: root T bits {q0:.3g} -> {q1:.3g} ({q1/q0:.3f}), "
          f"products {m1/m0:.3f}, + divisions {(m1+d1)/m0:.3f} (removed {gbits:.3g} bits)")

if L0 == 0 and TH == 0 and DC == 1:
    print('level: removed share of (left num + right den) bits, exact tree')
    print(' '.join(f'{l}:{v[1]/v[0]:.2f}' for l, v in sorted(LV.items()) if v[0] > 0))
