# (README.md 1) pair selection for a basis of the first n primes (matroid greedy by cost), det / adj sizes;
# usage: from the repository root
import sys, re, math
from fractions import Fraction
sys.path.insert(0, 'tools/series')
import gen_log_relations as G

PR = G.PRIMES  # to 97
H = open('src/series/gen/log_relations.hpp').read()
pool = {}
def add(u, v):
    if (u, v) in pool: return
    vec = G.vector(u, v)
    if vec is None: return
    c, k = G.pair_cost(u, v)
    pool[(u, v)] = (c, vec)
# compiled pools: base pairs and log_rel
for m in re.finditer(r'\{\{(\d+)u, (\d+)u, [0-9.]+f, \d\}, \{', H): add(int(m.group(1)), int(m.group(2)))
blk = H[H.index('log_rel[936]'):H.index('log_base_pair_count')]
for m in re.finditer(r'\{(\d+)u, (\d+)u, [0-9.]+f, 0x[0-9a-f]+\}', blk): add(int(m.group(1)), int(m.group(2)))
add(2, 1)
compiled = dict(pool)
full = dict(pool)
for line in open('tools/series/log_smooth97.txt'):
    x = int(line)
    if x < 3: continue
    g = 2 if x % 2 else 1
    u, v = (x + 1) // g, (x - 1) // g
    if (u, v) in full: continue
    vec = G.vector(u, v)
    if vec is None: continue
    c, k = G.pair_cost(u, v)
    full[(u, v)] = (c, vec)

P61 = (1 << 61) - 1
def rank_mod(rows):
    m = [r[:] for r in rows]; rk = 0; n = len(m[0]) if m else 0
    for c in range(n):
        piv = next((i for i in range(rk, len(m)) if m[i][c] % P61), None)
        if piv is None: continue
        m[rk], m[piv] = m[piv], m[rk]
        inv = pow(m[rk][c], P61 - 2, P61)
        for i in range(len(m)):
            if i != rk and m[i][c] % P61:
                f = m[i][c] * inv % P61
                m[i] = [(a - f * b) % P61 for a, b in zip(m[i], m[rk])]
        rk += 1
    return rk

def pick(n, src):
    ps = PR[:n]
    cand = sorted(((c, uv, vec) for uv, (c, vec) in src.items() if all(p in ps for p in vec)), key=lambda t: t[0])
    rows, chosen = [], []
    for c, uv, vec in cand:
        r = [vec.get(p, 0) for p in ps]
        if rank_mod(rows + [r]) == len(rows) + 1:
            rows.append(r); chosen.append((uv, c))
            if len(rows) == n: break
    return rows, chosen

def inv_stats(rows):
    n = len(rows)
    M = [[Fraction(x) for x in r] for r in rows]
    # exact inverse
    A = [M[i] + [Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    for c in range(n):
        piv = next(i for i in range(c, n) if A[i][c] != 0)
        A[c], A[piv] = A[piv], A[c]
        pv = A[c][c]
        A[c] = [x / pv for x in A[c]]
        for i in range(n):
            if i != c and A[i][c] != 0:
                f = A[i][c]
                A[i] = [a - f * b for a, b in zip(A[i], A[c])]
    inv = [r[n:] for r in A]
    den = 1
    for r in inv:
        for x in r: den = den * x.denominator // math.gcd(den, x.denominator)
    adj = [[int(x * den) for x in r] for r in inv]
    # log p_j = sum_i inv[j][i] A_i  (inv = E^-1: E rows = pairs, columns primes; A = E logp -> logp = E^-1 A)
    amp = max(sum(abs(x) for x in r) for r in inv)
    return den, max(abs(x) for r in adj for x in r), float(amp)

for name, src in (('compiled', compiled), ('full', full)):
    print('pool', name, len(src))
    for n in list(range(1, 26)):
        rows, ch = pick(n, src)
        if len(rows) < n: print(n, 'rank', len(rows)); continue
        den, mx, amp = inv_stats(rows)
        tot = sum(c for _, c in ch)
        print('n %2d cost %7.2f (%.2f/pair) den %d adjmax 2^%.1f amp 2^%.1f  worst pair %s' % (
            n, tot, tot / n, den, math.log2(mx) if mx else 0, math.log2(amp), max(ch, key=lambda t: t[1])))
