# Square probe analysis: per (arm, n) the median over processes of each process's median ns,
# converted to cycles with the median measured clock; ratios to GMP and to the current kernels.
import sys, json, glob, os, statistics, collections
run = sys.argv[1]
d = collections.defaultdict(list); clk = []
for f in sorted(glob.glob(os.path.join(run, 'p*.ndjson'))):
    for line in open(f):
        if not line.startswith('{'): continue
        r = json.loads(line)
        if r.get('t') != 'm': continue
        if r['a']['op'] == 'clock': clk.append(r['ns']); continue
        d[(r['a']['ver'], r['x'][0])].append(r['ns'])
g = statistics.median(clk)
print(f'clock {g:.3f} GHz (processes: {", ".join("%.3f" % c for c in clk)})')
ns = {k: statistics.median(v) for k, v in d.items()}
arms = ['gmp', 'cur', 'u52', 'R', 'G', 'D', 'C', 'CS3', 'L8']
def table(title, f, fmt):
    print(f'\n{title}')
    print('  n ' + ''.join(f'{a:>7}' for a in arms))
    for n in range(1, 17):
        cells = []
        for a in arms:
            v = f(a, n)
            cells.append(fmt % v if v is not None else '      -')
        print(f'{n:3d} ' + ''.join(cells))
table('cycles per call', lambda a, n: ns[(a, n)] * g if (a, n) in ns else None, '%7.1f')
table('ns per call', lambda a, n: ns.get((a, n)), '%7.2f')
table('/ gmp', lambda a, n: ns[(a, n)] / ns[('gmp', n)] if (a, n) in ns else None, '%7.2f')
table('/ cur', lambda a, n: ns[(a, n)] / ns[('cur', n)] if (a, n) in ns else None, '%7.2f')
# process spread: max/min of the per-process medians, worst over n, per arm
print('\nspread (max/min over processes), worst n per arm:')
for a in arms:
    w = max((max(v) / min(v), n) for (b, n), v in d.items() if b == a)
    print(f'  {a:4s} {w[0]:.3f} at n={w[1]}')

# Fit over n = lo..hi: cycles = per call + per row * n + per product * n(n+1)/2 (the MULX count of a
# square: n(n-1)/2 cross products and n squares).
import numpy as np
print('\nfit cycles = call + row*n + product*n(n+1)/2, n = 4..12 (n = 6..12 for CS3 and C, 4..8 for L8):')
for a, lo, hi in (('gmp', 4, 12), ('cur', 4, 12), ('R', 4, 12), ('C', 6, 12), ('CS3', 6, 12), ('L8', 4, 8)):
    X = [[1, n, n * (n + 1) / 2] for n in range(lo, hi + 1)]
    y = [ns[(a, n)] * g for n in range(lo, hi + 1)]
    co, *_ = np.linalg.lstsq(np.array(X), np.array(y), rcond=None)
    err = max(abs(p - t) / t for p, t in zip(np.array(X) @ co, y))
    print(f'  {a:4s} call {co[0]:6.1f}  row {co[1]:5.2f}  product {co[2]:5.3f}   (max rel err {err:.3f})')
