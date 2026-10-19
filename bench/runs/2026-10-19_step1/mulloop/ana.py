import sys, json, glob, os, statistics, collections
import numpy as np
run = sys.argv[1]
d = collections.defaultdict(list); clk = []
for f in sorted(glob.glob(os.path.join(run, 'p*.ndjson'))):
    for line in open(f):
        if not line.startswith('{'): continue
        r = json.loads(line)
        if r.get('t') != 'm': continue
        if r['a']['op'] == 'clock': clk.append(r['ns']); continue
        d[(r['a']['ver'], r['x'][0], r['x'][1])].append(r['ns'])
g = statistics.median(clk)
print(f'clock {g:.3f} GHz (processes: {", ".join("%.3f" % c for c in clk)})')
cyc = {k: statistics.median(v) * g for k, v in d.items()}
arms = sorted({k[0] for k in cyc})
for arm in arms:
    print(f'\n{arm}: cycles per call (rows an, columns bn)')
    for an in range(1, 17):
        row = [cyc.get((arm, an, bn)) for bn in range(1, an + 1)]
        if row[0] is None: continue
        print(f'{an:3d} ' + ' '.join(f'{c:6.1f}' for c in row))
# Fits: cycles = F + R*bn + P*an*bn over an >= lo
def fit(arm, lo, hi):
    X, y = [], []
    for (a, an, bn), c in cyc.items():
        if a == arm and lo <= an <= hi:
            X.append([1, bn, an * bn]); y.append(c)
    if not X: return
    co, res, *_ = np.linalg.lstsq(np.array(X, float), np.array(y), rcond=None)
    pred = np.array(X, float) @ co
    err = np.max(np.abs(pred - np.array(y)) / np.array(y))
    print(f'{arm:5s} an {lo}..{hi}: per call {co[0]:6.1f}  per row {co[1]:5.2f}  per product {co[2]:5.3f}  (max rel err {err:.2f}, {len(y)} shapes)')
print()
for arm in arms:
    fit(arm, 3, 8)
fit('gmp', 3, 16)
fit('cur', 9, 16)
# per-row increment by an (mean over bn >= 2 of cyc(an,bn) - cyc(an,bn-1)) minus an (the products' mulx)
print('\nper-row increment (cycles) by an: mean over bn of t(an,bn)-t(an,bn-1)')
for arm in arms:
    s = []
    for an in range(2, 17):
        inc = [cyc[(arm, an, bn)] - cyc[(arm, an, bn - 1)] for bn in range(2, an + 1) if (arm, an, bn) in cyc]
        if inc: s.append(f'{an}:{statistics.mean(inc):5.1f}')
    print(f'{arm:5s} ' + ' '.join(s))
