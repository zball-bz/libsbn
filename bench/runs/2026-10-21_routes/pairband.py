#!/usr/bin/env python3
"""Per size band, the compiled default table over the alt table (v4.service / v4.service.alt, the inverse of
pair.py's ratio): per point the median over processes, per band the geomean; points beyond +-1.5 % listed.
usage: pairband.py RUN_DIR"""
import math
import statistics
import sys

sys.dont_write_bytecode = True
from pair import per_case, tstat  # noqa: E402
from thpband import BANDS  # noqa: E402


def main():
    run = sys.argv[1]
    req = {}
    for line in open(run + '/requests.tsv'):
        p = line.split()
        req[p[0]] = (p[1], int(p[2]))
    lr = per_case(run)[0]
    print('default / alt (median over processes per point, geomean per band)')
    for op in ('mul', 'sqr'):
        pts = {n: [-x for x in lr[c]] for c, (o, n) in req.items() if o == op and c in lr}
        med = {n: statistics.median(v) for n, v in pts.items()}
        print('%s: all %.4f (%d points)' % (op, math.exp(statistics.mean(med.values())), len(med)))
        for lo, hi in BANDS:
            v = [m for n, m in med.items() if lo <= n <= hi]
            if v:
                print('   %6d-%-6d %.4f  (%d)' % (lo, hi, math.exp(statistics.mean(v)), len(v)))
        big = sorted((n, m) for n, m in med.items() if abs(m) > math.log(1.015))
        print('   beyond 1.5 %: ' + ' '.join('%d:%.3f(t%.1f)' % (n, math.exp(m), tstat(pts[n])) for n, m in big))


if __name__ == '__main__':
    main()
