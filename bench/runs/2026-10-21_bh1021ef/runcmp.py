#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Band ratios between whole bh perfrun runs, from their raw archives (README §3).

usage: runcmp.py REF NAME=ARCHIVE [NAME=ARCHIVE ...]
  ARCHIVE: a run's raw NDJSON (bh archive <uuid>.ndjson[.xz]); REF: one of the NAMEs.
Per run, the value of (op, x) is the median over its repeats; a band is the geomean of run / REF over the x both have."""
import collections
import json
import lzma
import math
import statistics
import sys

BANDS = [(1, 128), (129, 512), (513, 2048), (2049, 8192), (8193, 32768), (32769, 131072)]


def load(path):
    d = collections.defaultdict(list)
    with (lzma.open(path, 'rt') if path.endswith('.xz') else open(path)) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get('t') == 'm' and 'ns' in r:
                d[(r['a']['op'], r['x'][0])].append(r['ns'])
    return {k: statistics.median(v) for k, v in d.items()}


def main():
    ref = sys.argv[1]
    runs = dict(a.split('=', 1) for a in sys.argv[2:])
    data = {k: load(v) for k, v in runs.items()}
    print('bands: ' + ' '.join('%d-%d' % b for b in BANDS))
    for op in ('mul', 'sqr'):
        print(f'{op} (run / {ref})')
        for k, a in data.items():
            out = []
            for lo, hi in BANDS:
                r = [a[x] / data[ref][x] for x in a if x in data[ref] and x[0] == op and lo <= x[1] <= hi]
                out.append('%.3f' % math.exp(sum(map(math.log, r)) / len(r)) if r else '  -  ')
            print('  %-6s %s' % (k, ' '.join(out)))


if __name__ == '__main__':
    main()
