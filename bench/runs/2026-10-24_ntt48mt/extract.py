#!/usr/bin/env python3
"""Team-rule candidate times from bh archives (2026-10-24): per width and balanced size x, the mean over processes
of each candidate's median ns (bh `m` records), excluding processes listed with --skip RUN:PROC (hygiene). Writes
bench/rules/ntt48-team-candidates-DATE.json for tools/gen_ntt48_team_rule.py.

    extract.py OUT.json RUN [RUN ...] [--skip RUN8:PROC ...] [--what TEXT]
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
ap.add_argument('runs', nargs='+')
ap.add_argument('--skip', nargs='*', default=[])
ap.add_argument('--what', default='')
a = ap.parse_args()
arch = os.path.expanduser('~/.local/share/bh/archive')
skip = set(a.skip)
acc = collections.defaultdict(list)   # (width, name, x) -> [ns]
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
            m = re.match(r'fresh-w(\d+)$', r['mode'])
            w = int(m.group(1)) if m else 1
            s = r['s']
            mm = re.match(r'v4\.ntt48\.np(\d+)\.(bailey|flat)\.w(\d+)$', s)
            if mm:
                key = (int(mm.group(3)), f'np{mm.group(1)}' + ('f' if mm.group(2) == 'flat' else ''))
            elif s == 'v4.ntt48':
                key = (1, 'serial')
            else:
                continue
            codes.add(r['a']['code'])
            acc[(key[0], key[1], r['x'][0])].append(r['ns'])
out = {'schema': 1, 'what': a.what, 'bh_run': ', '.join(sorted(set(r[:8] for r in runs))),
       'library_code': ', '.join(sorted(codes)), 'skipped_processes': sorted(skip), 'widths': {}}
for (w, name, x), v in sorted(acc.items()):
    out['widths'].setdefault(str(w), {}).setdefault(str(x), {})[name] = sum(v) / len(v)
json.dump(out, open(a.out, 'w'), indent=1, sort_keys=True)
print(a.out, {w: len(p) for w, p in out['widths'].items()})
