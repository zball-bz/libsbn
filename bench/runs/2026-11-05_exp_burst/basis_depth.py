# (README.md 9) how deep the greedy multi-prime reduction goes with k primes under a weight limit W (bits of P Q):
# relations by gen_exp_relations.py's LLL (C = 4, coefficients to 2^18), then the library's greedy on 200 random t
import sys, random, math
sys.path.insert(0, 'tools')
import mpmath
from gen_exp_relations import lll
mpmath.mp.prec = 1400
PR = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]
def relations(k, cap_bits=18, C=4):
    P = PR[:k]; logs = [mpmath.log(p) for p in P]; rows = []; prev = None
    for i in range(1, 400):
        scale = mpmath.mpf(C) ** i / 2
        M = [[1 if r == c else 0 for c in range(k)] + [int(mpmath.floor(logs[r] * scale))] for r in range(k)]
        v = lll(M)[0][:k]
        j = next(t for t in range(k) if v[t])
        if v[0] < 0 or (v[0] == 0 and v[j] < 0): v = [-x for x in v]
        if v == prev: continue
        if max(abs(x) for x in v).bit_length() >= cap_bits: break
        rows.append(v); prev = v
    return rows
def greedy(t, rows, logs, lg2, W):
    c = [0] * len(logs); r = t
    for d in rows:
        e = sum(a * l for a, l in zip(d, logs))
        q = int(mpmath.nint(r / e))
        if q:
            nc = [a + q * b for a, b in zip(c, d)]
            w = sum(abs(x) * l2 for x, l2 in list(zip(nc, lg2))[1:])
            if w > W: break
            c = nc; r = t - sum(a * l for a, l in zip(c, logs))
    return r
random.seed(1)
ts = [mpmath.mpf(random.random()) * mpmath.log(2) for _ in range(200)]
Ws = [2 ** 15, 2 ** 16, 2 ** 17, 2 ** 18, 2 ** 19, 2 ** 20]
for k in [int(a) for a in sys.argv[1:]]:
    if k == 13:
        rows = [list(map(int, l.split())) for l in open('tools/data/exp_relations_13.txt')]
    else:
        rows = relations(k)
    logs = [mpmath.log(p) for p in PR[:k]]; lg2 = [math.log2(p) for p in PR[:k]]
    last = abs(sum(a * l for a, l in zip(rows[-1], logs)))
    out = []
    for W in Ws:
        bits = sorted(float(-mpmath.log(abs(greedy(t, rows, logs, lg2, W)), 2)) for t in ts)
        out.append(f'W 2^{int(math.log2(W))}: median 2^-{bits[100]:.0f} worst 2^-{bits[0]:.0f}')
    print(f'k {k:2d} (primes to {PR[k-1]}), {len(rows)} rows, last eps 2^{float(mpmath.log(last, 2)):.0f}: ' + '; '.join(out), flush=True)
