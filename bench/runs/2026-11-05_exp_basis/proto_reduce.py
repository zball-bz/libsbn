# (README.md 1) reduction depth by n primes and weight W: greedy over per-scale first vectors (incremental LLL) vs Babai;
# usage (from the repository root): proto_reduce.py N,N,... [w|u|w0]
import sys, math, random
import numpy as np
import mpmath
mpmath.mp.prec = 2000
PR = [p for p in range(2, 400) if all(p % d for d in range(2, int(p ** 0.5) + 1))]

def gs(B, m):
    M = np.array([[float(x) for x in b[:m]] for b in B])
    n = len(B)
    Bs = np.zeros_like(M); mu = np.zeros((n, n)); Bn = np.zeros(n)
    for i in range(n):
        v = M[i].copy()
        for j in range(i):
            mu[i, j] = (M[i] @ Bs[j]) / Bn[j] if Bn[j] else 0.0
            v -= mu[i, j] * Bs[j]
        Bs[i] = v; Bn[i] = v @ v
    return mu, Bn, Bs

def lll(B, m, delta=0.99):
    """rows B (python ints); GS on the first m columns; row ops on whole rows"""
    n = len(B)
    mu, Bn, _ = gs(B, m)
    k = 1; it = 0
    while k < n:
        it += 1
        if it > 100000: break
        for j in range(k - 1, -1, -1):
            q = int(round(mu[k, j]))
            if q:
                B[k] = [a - q * b for a, b in zip(B[k], B[j])]
                mu[k, j] -= q
                for l in range(j): mu[k, l] -= q * mu[j, l]
        if Bn[k] >= (delta - mu[k, k - 1] ** 2) * Bn[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            mu, Bn, _ = gs(B, m)
            k = max(k - 1, 1)
    return B

class Basis:
    def __init__(self, n, om, step=2, smax=400):
        self.n = n
        self.logs = [mpmath.log(p) for p in PR[:n]]
        self.om = om
        U = [[int(i == j) for j in range(n)] for i in range(n)]
        self.levels = []   # (sigma, U rows)
        self.rows = []     # greedy rows (first vectors), eps
        prev = None
        for sig in range(step, smax, step):
            a = [int(mpmath.floor(l * mpmath.mpf(2) ** sig)) for l in self.logs]
            B = [[om[j] * c[j] for j in range(n)] + [sum(x * y for x, y in zip(c, a))] + c for c in U]
            B = lll(B, n + 1)
            U = [b[n + 1:] for b in B]
            self.levels.append((sig, [u[:] for u in U], a))
            v = U[0][:]
            j = next(t for t in range(n) if v[t])
            if v[j] < 0: v = [-x for x in v]
            if v != prev:
                self.rows.append((sig, v, eps_of(v, self.logs)))
                prev = v
            if max(abs(x) for x in v) > 1 << 24: break

def eps_of(c, logs):
    return sum(ci * l for ci, l in zip(c, logs))

def weight(c):
    return sum(abs(x) * math.log2(p) for x, p in list(zip(c, PR))[1:])

def greedy(t, bas, W, c=None, from_sig=0):
    n = bas.n
    c = c[:] if c else [0] * n
    r = t - eps_of(c, bas.logs)
    for sig, d, e in bas.rows:
        if sig <= from_sig: continue
        q = int(mpmath.nint(r / e))
        if q:
            nc = [a + q * b for a, b in zip(c, d)]
            if weight(nc) > W: break
            c = nc; r = t - eps_of(c, bas.logs)
    return c, r

def gs_mp(B):
    n = len(B)
    M = [[mpmath.mpf(x) for x in b] for b in B]
    Bs = []; Bn = []
    for i in range(n):
        v = M[i][:]
        for j in range(i):
            m = sum(a * b for a, b in zip(M[i], Bs[j])) / Bn[j]
            v = [a - m * b for a, b in zip(v, Bs[j])]
        Bs.append(v); Bn.append(sum(a * a for a in v))
    return Bs, Bn

def babai(t, bas, lev, W):
    sig, U, a = lev
    n = bas.n
    om = bas.om
    B = [[om[j] * u[j] for j in range(n)] + [sum(x * y for x, y in zip(u, a))] for u in U]
    if not hasattr(bas, 'gsc'): bas.gsc = {}
    if sig not in bas.gsc: bas.gsc[sig] = gs_mp(B)
    Bs, Bn = bas.gsc[sig]
    c = [0] * n
    s = mpmath.mpf(2) ** sig
    for i in range(n - 1, -1, -1):
        r = t - eps_of(c, bas.logs)
        tau = [-mpmath.mpf(om[j] * c[j]) for j in range(n)] + [t * s - sum(x * y for x, y in zip(c, a))]
        m = int(mpmath.nint(sum(x * y for x, y in zip(tau, Bs[i])) / Bn[i]))
        if m:
            c = [x + m * y for x, y in zip(c, U[i])]
    return c, t - eps_of(c, bas.logs)

def depth(r):
    return -float(mpmath.log(abs(r), 2)) if r else 999

if __name__ == '__main__':
    random.seed(1)
    ts = [mpmath.mpf(random.random()) * mpmath.log(2) for _ in range(60)]
    Ws = [2 ** 16, 2 ** 17, 2 ** 18, 2 ** 19, 2 ** 20, 2 ** 22]
    ns = [int(a) for a in sys.argv[1].split(',')]
    mode = sys.argv[2] if len(sys.argv) > 2 else 'w'
    for n in ns:
        if mode == 'u':
            om = [1] * n            # unweighted (the current table's lattice)
        elif mode == 'w0':
            om = [0] + [round(16 * math.log2(p)) for p in PR[1:n]]
        else:
            om = [8] + [round(16 * math.log2(p)) for p in PR[1:n]]
        bas = Basis(n, om)
        out = []
        for W in Ws:
            g = sorted(depth(greedy(t, bas, W)[1]) for t in ts)
            # babai at each level within W: the deepest whose result fits, then greedy on
            bb, bg = [], []
            for t in ts:
                best = None
                for lev in bas.levels:
                    c, r = babai(t, bas, lev, W)
                    if weight(c) <= W:
                        best = (c, r, lev[0])
                if best is None:
                    bb.append(0); bg.append(0); continue
                bb.append(depth(best[1]))
                c2, r2 = greedy(t, bas, W, best[0], best[2])
                bg.append(depth(r2))
            bb.sort(); bg.sort()
            med = lambda v: v[len(v) // 2]
            out.append('W2^%d g %5.1f/%5.1f b %5.1f/%5.1f bg %5.1f/%5.1f' % (
                int(math.log2(W)), med(g), g[0], med(bb), bb[0], med(bg), bg[0]))
        print('n %2d %s rows %d:  ' % (n, mode, len(bas.rows)) + ' | '.join(out), flush=True)
