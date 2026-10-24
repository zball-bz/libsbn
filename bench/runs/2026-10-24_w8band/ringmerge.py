#!/usr/bin/env python3
"""Adds the fold-back ring candidates on a team (2026-10-24, D) to a team-rule candidates file: 'npKr' per width and
x (v4.ntt48.fold.np<k>.w<W> of the ring runs: the mean over processes of each case's median ns), excluding processes
listed with --skip RUN8:PROC.

    ringmerge.py IN.json OUT.json RUN [RUN ...] [--skip RUN8:PROC ...]
"""
import argparse
import collections
import glob
import json
import lzma
import os
import re

ap = argparse.ArgumentParser()
ap.add_argument('src')
ap.add_argument('dst')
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
            m = re.match(r'v4\.ntt48\.fold\.np(\d+)\.w(\d+)$', r['s'])
            if not m:
                continue
            codes.add(r['a']['code'])
            acc[(int(m[2]), f'np{m[1]}r', r['x'][0])].append(r['ns'])
out = json.load(open(a.src))
for (w, name, x), v in sorted(acc.items()):
    out['widths'].setdefault(str(w), {}).setdefault(str(x), {})[name] = sum(v) / len(v)
out['what'] += (' | rings (npKr): fold-back on W ranks with the mullo and fold on the team, '
                f'library {", ".join(sorted(codes))} (bench/runs/2026-10-24_w8band/ringmerge.py)')
out['bh_run'] += '; rings ' + ', '.join(sorted(set(r[:8] for r in runs)))
out['skipped_processes'] = sorted(a.skip) + out.get('skipped_processes', [])
json.dump(out, open(a.dst, 'w'), indent=1, sort_keys=True)
print(a.dst, collections.Counter(w for w, _, _ in acc))
