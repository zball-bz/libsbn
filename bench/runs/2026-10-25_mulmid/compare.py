#!/usr/bin/env python3
"""The reference pass's per-point table (2026-10-25): from the bh run files of each width, the median over processes of
v4.mulmid and v4.mulmid.full and the middle product's algorithm, against mul's reference (bh v4-1024u, n x n, the
cost the middle product approaches: `bh cmp mul:libsbn:v4-1024u --modes M --json` saved as MUL_DIR/mul_M.json).
compare.py MUL_DIR RUN_DIR... (one run directory per width, in the order fresh, fresh-w2, -w4, -w8, -w16)."""
import json
import math
import statistics
import sys
from pathlib import Path

mul_dir, runs = Path(sys.argv[1]), sys.argv[2:]
modes = ['fresh', 'fresh-w2', 'fresh-w4', 'fresh-w8', 'fresh-w16']
bands = [(1, 8), (9, 64), (65, 512), (513, 4096), (4097, 32768), (32769, 262144), (262145, 4194304)]
for mode, run in zip(modes, runs):
    pts = {}
    for f in sorted(Path(run).glob('p*.ndjson')):
        for line in f.open():
            r = json.loads(line)
            if r.get('t') != 'm':
                continue
            x = r['x'][0]
            p = pts.setdefault(x, {'mid': [], 'full': [], 'alg': None})
            if r['s'] == 'v4.mulmid':
                p['mid'].append(r['ns'])
                p['alg'] = (r.get('facts') or {}).get('algorithm'), (r.get('facts') or {}).get('workers')
            else:
                p['full'].append(r['ns'])
    m = json.load(open(mul_dir / f'mul_{mode}.json'))['lines'][0]
    mul = dict(zip(m['x'], m['y']))
    print(f'== {mode}: {len(pts)} points')
    print('band               mid/full  mid/mul(n x n)')
    for lo, hi in bands:
        a = [math.log(statistics.median(p['mid']) / statistics.median(p['full'])) for x, p in pts.items()
             if lo <= x <= hi and p['mid'] and p['full']]
        b = [math.log(statistics.median(p['mid']) / mul[x]) for x, p in pts.items() if lo <= x <= hi and p['mid'] and x in mul]
        if a:
            print(f'{lo:>8}..{hi:<8} {math.exp(sum(a) / len(a)):8.3f}  {math.exp(sum(b) / len(b)) if b else float("nan"):8.3f}')
    runs_of = []
    for x in sorted(pts):
        alg = pts[x]['alg']
        if not runs_of or runs_of[-1][1] != alg:
            runs_of.append([x, alg, x])
        runs_of[-1][2] = x
    print('algorithms:', '; '.join(f'{a[0]}..{a[2]} {a[1][0]} (w{a[1][1]})' for a in runs_of if a[1]))
    if '--points' in sys.argv[1:2]:
        continue
