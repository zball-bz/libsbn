#!/usr/bin/env python3
"""The team-rule candidates with this campaign's Flat entries (2026-10-24, consolidation): the base file's npKf entries
replaced by the Flat runs' (mean over processes of each case's median ns, bh `m` records; processes listed with
--skip RUN8:PROC left out); Bailey, the serial tier and the handover unchanged.

    flatmerge.py BASE.json OUT.json RUN [RUN ...] [--skip RUN8:PROC ...]
"""
import argparse
import collections
import glob
import json
import lzma
import os
import re

ap = argparse.ArgumentParser()
ap.add_argument('base')
ap.add_argument('out')
ap.add_argument('runs', nargs='+')
ap.add_argument('--skip', nargs='*', default=[])
a = ap.parse_args()
arch = os.path.expanduser('~/.local/share/bh/archive')
acc = collections.defaultdict(list)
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
            if r.get('t') != 'm' or 'ns' not in r or f'{run[:8]}:{proc}' in a.skip:
                continue
            m = re.match(r'v4\.ntt48\.np(\d+)\.flat\.w(\d+)$', r['s'])
            if m:
                codes.add(r['a']['code'])
                acc[(int(m[2]), f'np{m[1]}f', r['x'][0])].append(r['ns'])
out = json.load(open(a.base))
fresh = {w for w, _, _ in acc}
for w, pts in out['widths'].items():
    if int(w) in fresh:
        for x in pts:
            pts[x] = {n: v for n, v in pts[x].items() if not n.endswith('f')}
for (w, name, x), v in sorted(acc.items()):
    out['widths'].setdefault(str(w), {}).setdefault(str(x), {})[name] = sum(v) / len(v)
for w in list(out['widths']):
    out['widths'][w] = {x: p for x, p in out['widths'][w].items() if p}
out['what'] = (f'Flat entries re-measured after the emit gather/store change (library {", ".join(sorted(codes))}, '
               f'bench/runs/2026-10-24_rule2) | ' + out['what'])
out['bh_run'] = ', '.join(sorted(set(r[:8] for r in runs))) + '; ' + out['bh_run']
out['skipped_processes'] = sorted(a.skip) + out.get('skipped_processes', [])
json.dump(out, open(a.out, 'w'), indent=1, sort_keys=True)
print(a.out, collections.Counter(w for w, _, _ in acc))
