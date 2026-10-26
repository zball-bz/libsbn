"""The dense probe's tables (pqblk.cpp output, gzip'd TSV): per ratio band, the route by the default tables (D), the
blocked kernel against the route by the total (W), and the thresholds a dense tolerance rule gives.
usage: analyze_probe.py walk_small.tsv.gz [group]   (group: short sides per quarter-octave row, 4 for the small set)
       analyze_probe.py --model nc_small.tsv.gz      (per-m kernels: the cost model's pick of m against the fastest m)"""
import collections
import gzip
import math
import sys


def load(path):
    rows = []
    for line in gzip.open(path, 'rt'):
        if line.startswith('an'):
            continue
        v = [float(x) for x in line.split('\t')]
        rows.append(dict(an=int(v[0]), bn=int(v[1]), W=v[2], D=v[3], B={m: v[4 + i] for i, m in enumerate((1, 2, 4, 8))},
                         q={m: int(v[12 + 3 * i]) for i, m in enumerate((1, 2, 4, 8))},
                         nc={m: v[24 + i] for i, m in enumerate((1, 2, 4, 8))}))
    return rows


def gm(x):
    return math.exp(sum(map(math.log, x)) / len(x))


def band(a):
    r = a['an'] / a['bn']
    return next('%02d-%d' % (lo, hi) for lo, hi in ((2, 4), (4, 8), (8, 16), (16, 33)) if lo <= r < hi)


def report(out):
    for k in sorted(out):
        print('%-12s gm %.3f max %.3f n>1.05 %d' % (k, gm(out[k]), max(out[k]), sum(x > 1.05 for x in out[k])))


def thresholds(rows, group, tol=0.015):
    """Per row of `group` short sides: the lowest ratio from which the kernel (B8: the model's m among 2, 4, 8) stays
    within tol of W at every larger ratio and wins at it, the largest over the row's short sides."""
    byb = collections.defaultdict(list)
    for a in rows:
        byb[a['bn']].append(a)
    bns = sorted(byb)

    def one(rs):
        t = None
        for a in sorted(rs, key=lambda a: -a['an']):
            b = a['B'][8]
            if b <= 0 or b > a['W'] * (1 + tol):
                break
            if b < a['W']:
                t = 16 * a['an'] // a['bn']
        return t if t is not None else 10 ** 9

    T = {}
    for i in range(0, len(bns), group):
        g = bns[i:i + group]
        t = max(one(byb[b]) for b in g)
        for b in g:
            T[b] = t
    return T


def main():
    if sys.argv[1] == '--model':
        rows = load(sys.argv[2])
        out = collections.defaultdict(list)
        for a in rows:
            ms = [m for m in (2, 4, 8) if a['B'][m] > 0 and a['nc'][m] > 0]
            if len(ms) < 2:
                continue
            pick = min(ms, key=lambda m: a['nc'][m] * (5 * a['q'][m] + 2))
            out['model/best ' + band(a)].append(a['B'][pick] / min(a['B'][m] for m in ms))
        report(out)
        return
    rows = load(sys.argv[1])
    T = thresholds(rows, int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    out = collections.defaultdict(list)
    for a in rows:
        c = a['B'][8] if a['B'][8] > 0 and a['an'] * 16 >= T[a['bn']] * a['bn'] else a['W']
        out['dense ' + band(a)].append(c / a['W'])
        out['D ' + band(a)].append(a['D'] / a['W'])
    report(out)
    print(' '.join('%d:%.1f' % (b, T[b] / 16) for b in sorted(T)))


main()
