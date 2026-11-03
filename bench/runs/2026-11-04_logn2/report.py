#!/usr/bin/env python3
# The comparison's table (README section 5): per size and n, v2 / v1 (ours, the same library), v2 / y-cruncher's
# Machin-type formula, v2 / its Zuniga (2025) Custom Formula where one exists, and the series of each.
import json, sys
from pathlib import Path
R = Path(__file__).resolve().parent
v4 = [json.loads(l) for l in open(R / 'cmp_v4.jsonl')]
yc = [json.loads(l) for l in open(R / 'cmp_yc.jsonl')]
def key(r): return (int(r['digits']), int(r['threads']), int(r['n']))
ours = {}
for r in v4:
    assert r['value_ok'], r
    ours.setdefault(key(r), {})[r['gen']] = r
ycm, ycz = {}, {}
for r in yc:
    (ycz if 'Zuniga (2025)' in r['formula'] else ycm)[key(r)] = r
sizes = sorted({(k[0], k[1]) for k in ours})
for d, w in sizes:
    print(f'\n10^{len(str(d)) - 1} digits, W{w}')
    print('| n | v2 s | v2 series | v2/v1 | v1 series | v2/YC Machin | YC series | v2/YC Zuniga 2025 |')
    print('|---|---|---|---|---|---|---|---|')
    for n in sorted({k[2] for k in ours if k[:2] == (d, w)}):
        o = ours[(d, w, n)]
        a, b = o['v2'], o.get('v1')
        m, z = ycm.get((d, w, n)), ycz.get((d, w, n))
        row = [str(n), '%.4f' % a['execute_s'], str(a['series']),
               '%.3f' % (a['execute_s'] / b['execute_s']) if b else '', str(b['series']) if b else '',
               '%.3f' % (a['execute_s'] / m['compute_s']) if m else '', str(m['series']) if m else '',
               '%.3f' % (a['execute_s'] / z['compute_s']) if z else '']
        print('| ' + ' | '.join(row) + ' |')
