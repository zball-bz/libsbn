#!/usr/bin/env python3
"""THP off / on (thp.py) per size band for v4.service: per point the median over paired rounds of the log
ratio, per band the geomean over points; points beyond +-3 % listed with their t over rounds.
usage: thpband.py DIR"""
import glob
import math
import statistics
import sys

sys.dont_write_bytecode = True
from pair import load, tstat  # noqa: E402

BANDS = [(128, 263), (264, 512), (513, 1024), (1025, 2048), (2049, 4096), (4097, 8192), (8193, 16384),
         (16385, 32768), (32769, 74368), (74369, 131072)]


def main():
    d = sys.argv[1]
    req = {}
    for line in open(d + '/requests.tsv'):
        p = line.split()
        req[p[0]] = (p[1], int(p[2]))
    on = {f[-6:-4]: load(f) for f in glob.glob(d + '/on_*.out')}
    off = {f[-6:-4]: load(f) for f in glob.glob(d + '/off_*.out')}
    rounds = sorted(set(on) & set(off))
    print('%d paired rounds; off/on = 4 KiB pages / THP, v4.service' % len(rounds))
    for op in ('mul', 'sqr'):
        pts = {}
        for cid, (o, n) in req.items():
            if o != op:
                continue
            lr = [math.log(off[r][(cid, 'v4.service')] / on[r][(cid, 'v4.service')]) for r in rounds
                  if (cid, 'v4.service') in on[r] and (cid, 'v4.service') in off[r]]
            if lr:
                pts[n] = (statistics.median(lr), tstat(lr))
        allv = [v for v, _ in pts.values()]
        print('%s: all %.3f (%d points)' % (op, math.exp(statistics.mean(allv)), len(allv)))
        for lo, hi in BANDS:
            v = [m for n, (m, _) in pts.items() if lo <= n <= hi]
            if v:
                print('   %6d-%-6d %.3f  (%d)' % (lo, hi, math.exp(statistics.mean(v)), len(v)))
        big = sorted((n, m, t) for n, (m, t) in pts.items() if abs(m) > math.log(1.03))
        print('   beyond 3 %: ' + ' '.join('%d:%.3f(t%.1f)' % (n, math.exp(m), t) for n, m, t in big))


if __name__ == '__main__':
    main()
