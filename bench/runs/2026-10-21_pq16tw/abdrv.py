#!/usr/bin/env python3
"""Production-driver A/B from directly alternated runs (README §8): per x the median over rounds, then the
geomean of new/base per band, the extreme points, and the points beyond +-3 % in every round.
usage: abdrv.py DIR BASE_PREFIX NEW_PREFIX REQUESTS.tsv   (files DIR/<prefix>_NN.out; driver --run output)"""
import glob
import json
import math
import statistics
import sys


def load(f):
    d = {}
    for line in open(f):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get('kind') == 'sample' and r.get('status') == 'ok':
            d.setdefault(r['case_id'], []).append(r['ns_per_call'])
    return {k: statistics.median(v) for k, v in d.items()}


def main():
    d, pa, pb, reqf = sys.argv[1:5]
    req = {}
    for line in open(reqf):
        p = line.split()
        req[p[0]] = (p[1], int(p[2]))
    A = [load(f) for f in sorted(glob.glob('%s/%s_*.out' % (d, pa)))]
    B = [load(f) for f in sorted(glob.glob('%s/%s_*.out' % (d, pb)))]
    g = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float('nan')
    bands = [(128, 263), (264, 512), (513, 1024), (1025, 2048), (2049, 4096), (4097, 8192), (8193, 16384),
             (16385, 32768), (32769, 74368), (74369, 131072)]
    rows = []
    for cid, (op, n) in req.items():
        va = [r[cid] for r in A if cid in r]
        vb = [r[cid] for r in B if cid in r]
        if not va or not vb:
            continue
        pr = sorted(y / x for x, y in zip(va, vb))
        rows.append((op, n, statistics.median(vb) / statistics.median(va), pr))
    print('%s / %s, %d + %d rounds, %d points' % (pb, pa, len(B), len(A), len(rows)))
    for op in ('mul', 'sqr'):
        sel = [r for r in rows if r[0] == op]
        print('%s all %.3f' % (op, g([r[2] for r in sel])))
        for lo, hi in bands:
            v = [r[2] for r in sel if lo <= r[1] <= hi]
            if v:
                print('  %6d-%-6d %.3f  (%d pts, %.3f..%.3f)' % (lo, hi, g(v), len(v), min(v), max(v)))
        s = sorted(sel, key=lambda r: r[2])
        print('  lowest ', ' '.join('%d:%.3f' % (r[1], r[2]) for r in s[:6]))
        print('  highest', ' '.join('%d:%.3f' % (r[1], r[2]) for r in s[-6:]))
        print('  faster by >3%% in every round: %d points; slower by >3%% in every round: %s' % (
            sum(1 for r in sel if r[3][-1] < 0.97), [r[1] for r in sel if r[3][0] > 1.03]))


if __name__ == '__main__':
    main()
