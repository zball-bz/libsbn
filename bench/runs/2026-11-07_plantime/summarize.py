#!/usr/bin/env python3
"""The plantime run's summary (contracts 01-2, 02-2, 05-6, 05-9, 05-11): per operation and octave band, the query's
share of the one call (median over the band's points of query / fresh, each the median over the run's processes), and the
quote's tightness (quote / peak, quote / touched; facts, the same in every process).
usage: summarize.py RUN_DIR"""
import glob, json, math, statistics, sys, collections
d = sys.argv[1]
t = collections.defaultdict(list)   # (op, mode, n) -> cycles over processes
facts = {}
for f in glob.glob(d + '/p*.ndjson'):
    for line in open(f):
        r = json.loads(line)
        if r.get('t') != 'm' or 'cyc' not in r:
            continue
        op, mode, n = r['a']['op'], r['mode'], r['x'][0]
        t[(op, mode, n)].append(r['cyc'])
        facts[(op, n)] = r['facts']
ops = sorted({k[0] for k in t})
bands = [(16, 255), (256, 4095), (4096, 65535), (65536, 1 << 20)]
print('operation        band            query/fresh (median, max)   quote/peak (median, max)   quote/touched (max)')
for op in ops:
    for lo, hi in bands:
        ns = sorted({k[2] for k in t if k[0] == op and lo <= k[2] <= hi})
        if not ns:
            continue
        share, qp, qt = [], [], []
        for n in ns:
            q, fr = t.get((op, 'query', n)), t.get((op, 'fresh', n))
            if q and fr:
                share.append(statistics.median(q) / statistics.median(fr))
            fa = facts[(op, n)]
            if fa['peak']:
                qp.append(fa['quote'] / fa['peak'])
            if fa['touched']:
                qt.append(fa['quote'] / fa['touched'])
        s = lambda v, f: (f % (statistics.median(v), max(v))) if v else '-'
        print('%-16s %6d..%-8d %-27s %-26s %s' % (op, lo, hi, s(share, '%.4f %.4f'), s(qp, '%.3f %.3f'),
                                                  ('%.3f' % max(qt)) if qt else '-'))
