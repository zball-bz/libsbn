#!/usr/bin/env python3
"""ballbench v4-ballbench-4's summary (contract 04: 04-4 radius tightness, 04-8 the trim's gain): per operation and k band,
the median and the largest tight (the radius over the true error) on each radius slice, and the exact slice's time over the
wide slice's (the midpoint trimmed to about 64 bits where the radius dominates). usage: summarize.py FILE_OR_RUN_DIR ..."""
import glob, json, os, statistics, sys, collections
files = []
for src in sys.argv[1:]:
    files += glob.glob(src + '/p*.ndjson') if os.path.isdir(src) else [src]
tight, cyc = collections.defaultdict(list), collections.defaultdict(list)
for f in files:
    for line in open(f):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get('t') != 'm' or 'cyc' not in r or r['a'].get('lib') != 'libsbn':
            continue
        op, (k, rad) = r['a']['op'], r['x']
        cyc[(op, rad, k)].append(r['cyc'])
        if r.get('facts') and 'tight' in r['facts']:
            tight[(op, rad, k)].append(r['facts']['tight'])
bands = [(1, 8), (9, 64), (65, 512)]
ops = sorted({k[0] for k in cyc})
print('op       band     tight exact (med max)   tight rel (med max)   tight wide (med max)   exact/wide time (med)')
for op in ops:
    for lo, hi in bands:
        cols = []
        for rad in (0, 8, -32):
            v = [statistics.median(tight[(op, rad, k)]) for k in range(lo, hi + 1) if (op, rad, k) in tight]
            cols.append('%7.2f %8.2f' % (statistics.median(v), max(v)) if v else '%16s' % '-')
        g = [statistics.median(cyc[(op, 0, k)]) / statistics.median(cyc[(op, -32, k)]) for k in range(lo, hi + 1)
             if (op, 0, k) in cyc and (op, -32, k) in cyc]
        print('%-8s %3d..%-4d %s   %s   %s   %6.2f' % (op, lo, hi, cols[0], cols[1], cols[2], statistics.median(g) if g else 0))
