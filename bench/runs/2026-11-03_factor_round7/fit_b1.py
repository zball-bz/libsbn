#!/usr/bin/env python3
"""Per-bit B1 from the sweeps (tune_b1.jsonl, tune_b1_low.jsonl): each bit length's optimum by a parabola in log B1
through the best candidate and its neighbours, then one smooth curve (least squares, cubic in the bit length) through
the optima of 33-40 and 45-104 (41-44: flat, their first round takes the 40-bit B1). Prints the optima, the fit and the
C++ table (b1_fit.txt)."""
import json, math
from pathlib import Path
D = Path(__file__).resolve().parent
rows = {}
for name in ('tune_b1.jsonl', 'tune_b1_low.jsonl'):
    for l in open(D / name):
        d = json.loads(l)
        c = rows.setdefault(d['bits'], {})
        # normalise to each run's default candidate (the two sweeps share it)
        base = [x['ns'] for x in d['candidates'] if x['b1'] == d['b1_default']][0]
        for x in d['candidates']:
            c[x['b1']] = x['ns'] / base
opt = {}
for b, c in sorted(rows.items()):
    xs = sorted(c)
    i = min(range(len(xs)), key=lambda k: c[xs[k]])
    if 0 < i < len(xs) - 1:
        x0, x1, x2 = (math.log(xs[i - 1]), math.log(xs[i]), math.log(xs[i + 1]))
        y0, y1, y2 = c[xs[i - 1]], c[xs[i]], c[xs[i + 1]]
        den = (x0 - x1) * (x0 - x2) * (x1 - x2)
        a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
        bb = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den
        x = -bb / (2 * a) if a > 0 else x1
        x = min(max(x, x0), x2)
    else:
        x = math.log(xs[i])
    opt[b] = x
use = [b for b in opt if 33 <= b <= 40 or 45 <= b <= 104]
# least squares cubic in t = (b - 68) / 36
import itertools
def solve(A, y):
    n = len(A[0])
    M = [[sum(A[k][i] * A[k][j] for k in range(len(A))) for j in range(n)] for i in range(n)]
    v = [sum(A[k][i] * y[k] for k in range(len(A))) for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[p], v[i], v[p] = M[p], M[i], v[p], v[i]
        for r in range(n):
            if r != i:
                f = M[r][i] / M[i][i]
                M[r] = [M[r][j] - f * M[i][j] for j in range(n)]
                v[r] -= f * v[i]
    return [v[i] / M[i][i] for i in range(n)]
t = lambda b: (b - 68) / 36
coef = solve([[1, t(b), t(b) ** 2, t(b) ** 3] for b in use], [opt[b] for b in use])
fit = lambda b: math.exp(sum(c * t(b) ** k for k, c in enumerate(coef)))
out = []
for b in range(33, 105):
    o = math.exp(opt[b]) if b in opt else float('nan')
    out.append('%3d  optimum %7.1f  fit %7.1f%s' % (b, o, fit(b), '' if b in use else '  (not fitted)'))
table = [0] * 105
for b in range(105):
    table[b] = max(8, round(fit(max(b, 33))))
out.append('coefficients ' + ' '.join('%.5f' % c for c in coef))
out.append('table ' + ','.join(str(table[b]) for b in range(105)))
(D / 'b1_fit.txt').write_text('\n'.join(out) + '\n')
print('\n'.join(out))
