#!/usr/bin/env python3
"""Team-rule candidates after the W8-band changes (2026-10-24): the base candidates file with its Flat entries (npKf)
replaced by this campaign's (mul; Bailey and the serial tier are unchanged code), plus the handover data: per
operation, width and x, the service's PQ16 route ('pq16', only where routes.txt says the call at that width routes
PQ16) and the Flat candidates of the same runs. Means over processes of each case's median ns (bh `m` records),
excluding processes listed with --skip RUN8:PROC.

    extract.py OUT.json BASE.json ROUTES.txt RUN [RUN ...] [--skip RUN8:PROC ...] [--what TEXT]

ROUTES.txt: lines "THREADS mul|sqr X TIER" (probe/routes.cpp output at the campaign's library).
"""
import argparse
import collections
import glob
import json
import lzma
import os
import re

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('base')
ap.add_argument('routes')
ap.add_argument('runs', nargs='+')
ap.add_argument('--skip', nargs='*', default=[])
ap.add_argument('--what', default='')
a = ap.parse_args()
pq16 = set()
for line in open(a.routes):
    t, op, x, tier = line.split()[:4]
    if tier in ('pq16', 'pq16_fold'):
        pq16.add((int(t), op, int(x)))
arch = os.path.expanduser('~/.local/share/bh/archive')
skip = set(a.skip)
acc = collections.defaultdict(list)   # (op, width, name, x) -> [ns]
codes, runs = set(), []
for run in a.runs:
    path = (glob.glob(f'{arch}/{run}*.ndjson.xz') + glob.glob(f'{arch}/{run}*.ndjson'))[0]
    opener = lzma.open if path.endswith('.xz') else open
    proc = 0
    with opener(path, 'rt') as f:
        for line in f:
            line = line.strip()
            if not line.startswith('{'):
                continue
            r = json.loads(line)
            if r.get('t') == 'hdr':
                proc = r.get('proc', proc)
                runs.append(r['run'])
            if r.get('t') != 'm' or f'{run[:8]}:{proc}' in skip:
                continue
            w = int(re.match(r'fresh-w(\d+)$', r['mode']).group(1))
            op, x, s = r['a']['op'], r['x'][0], r['s']
            mm = re.match(r'v4\.ntt48\.np(\d+)\.flat\.w(\d+)$', s)
            if mm:
                name = f'np{mm.group(1)}f'
            elif s == f'v4.service.plan_team.w{w}':
                if (w, op, x) not in pq16:
                    continue
                name = 'pq16'
            else:
                continue
            codes.add(r['a']['code'])
            acc[(op, w, name, x)].append(r['ns'])
out = json.load(open(a.base))
for w, pts in out['widths'].items():
    for x in pts:
        pts[x] = {n: v for n, v in pts[x].items() if not n.endswith('f')}
out['handover'] = {'mul': {}, 'sqr': {}}
for (op, w, name, x), v in sorted(acc.items()):
    ns = sum(v) / len(v)
    out['handover'][op].setdefault(str(w), {}).setdefault(str(x), {})[name] = ns
    if op == 'mul' and name != 'pq16':
        out['widths'].setdefault(str(w), {}).setdefault(str(x), {})[name] = ns
for w in list(out['widths']):
    out['widths'][w] = {x: p for x, p in out['widths'][w].items() if p}
out['what'] = a.what + ' | base: ' + out['what']
out['bh_run'] = ', '.join(sorted(set(r[:8] for r in runs))) + '; base ' + out['bh_run']
out['library_code'] = ', '.join(sorted(codes)) + '; base ' + out['library_code']
out['skipped_processes'] = sorted(skip) + out.get('skipped_processes', [])
json.dump(out, open(a.out, 'w'), indent=1, sort_keys=True)
print(a.out, {w: len(p) for w, p in out['widths'].items()},
      {op: {w: len(p) for w, p in d.items()} for op, d in out['handover'].items()})
