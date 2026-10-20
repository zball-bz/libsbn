#!/usr/bin/env python3
"""v4 ÷ y-cruncher per x and per v4 route class.

usage: classify.py ROUTES ABS_MUL ABS_SQR
  ROUTES: `tune show bench/rules/tuning-2026-10-20g.bin` (the default table; intervals by total limbs 2n);
  ABS_*: bh /api/view JSON with the curves op:libsbn:v4-1021a and op:yc:0.8.7.9547-zn5 (fresh, latest).
Below the table's first total (256) the route is the S tier (basecase / u52). Prints per-x rows, the geomean
ratio per route class (whole range and 129..8192) and per band, then sqr/mul of each library per band and per
v4 sqr route class in 129..8192, then the steps of every curve (x >= 64, time growth / size growth > 1.12)."""
import json
import math
import re
import sys
from collections import defaultdict


def load_routes(path):
    routes, op = {'mul': [], 'sqr': []}, None
    for line in open(path):
        m = re.match(r'(mul|sqr):', line)
        if m:
            op = m.group(1)
            continue
        m = re.match(r'\s+(\d+) \.\.\s+(\d*)\s+(.*)', line)
        if m and op:
            routes[op].append((int(m.group(1)), int(m.group(2)) if m.group(2) else 1 << 62, m.group(3).strip()))
    return routes


def route(routes, op, x):
    t = 2 * x
    for lo, hi, r in routes[op]:
        if lo <= t <= hi:
            return r
    return 'S tier (basecase/u52)' if t < routes[op][0][0] else '?'


def cls(r):
    if r.startswith('fold'):
        m = re.search(r'(ct|pfa)-(\d+[ub])-M(\d)', r)
        return 'PQ16 fold ' + m.group(2)
    m = re.search(r'(ct|pfa)-(\d+[ub])-M(\d)', r)
    if m:
        return 'PQ16 ' + m.group(2)
    if r.startswith('pq16'):
        return 'PQ16 classic'
    return r.split()[0] if r.split()[0] in ('u52', 'ntt48', 'basecase') else r


def main():
    routes = load_routes(sys.argv[1])
    bands = [(1, 8), (9, 32), (33, 128), (129, 512), (513, 2048), (2049, 8192), (8193, 32768), (32769, 131072)]
    for op, path in (('mul', sys.argv[2]), ('sqr', sys.argv[3])):
        lines = {l['k'].split(':')[1]: dict(zip(l['x'], l['y'])) for l in json.load(open(path))['lines']}
        v4, yc = lines['libsbn'], lines['yc']
        xs = sorted(set(v4) & set(yc))
        by_cls, by_mid, by_band = defaultdict(list), defaultdict(list), defaultdict(list)
        print('%s: %d points' % (op, len(xs)))
        for x in xs:
            r = route(routes, op, int(x))
            q = v4[x] / yc[x]
            by_cls[cls(r)].append(q)
            if 129 <= x <= 8192:
                by_mid[cls(r)].append(q)
            for b in bands:
                if b[0] <= x <= b[1]:
                    by_band[b].append(q)
            print('  %7d  v4 %12.1f ns  yc %12.1f ns  ratio %.3f  %s' % (x, v4[x], yc[x], q, r))
        g = lambda v: math.exp(sum(map(math.log, v)) / len(v))
        print('%s by v4 route class (geomean v4/yc, points, min..max):' % op)
        for c, v in sorted(by_cls.items(), key=lambda kv: -len(kv[1])):
            print('  %-24s %.3f  %3d  %.3f..%.3f' % (c, g(v), len(v), min(v), max(v)))
        print('%s by v4 route class in 129..8192:' % op)
        for c, v in sorted(by_mid.items(), key=lambda kv: -len(kv[1])):
            print('  %-24s %.3f  %3d  %.3f..%.3f' % (c, g(v), len(v), min(v), max(v)))
        worst = max(xs, key=lambda x: v4[x] / yc[x])
        print('%s worst point: %d ratio %.3f' % (op, worst, v4[worst] / yc[worst]))
        print('%s by band:' % op)
        for b in bands:
            v = by_band[b]
            print('  %6d..%-6d %.3f  %3d  %.3f..%.3f  worse than yc at %d' % (b[0], b[1], g(v), len(v), min(v), max(v),
                                                                           sum(q > 1 for q in v)))
    sqr_over_mul(routes, sys.argv[2], sys.argv[3])
    steps(sys.argv[2], sys.argv[3])


def sqr_over_mul(routes, mpath, spath):
    load = lambda p: {l['k'].split(':')[1]: dict(zip(l['x'], l['y'])) for l in json.load(open(p))['lines']}
    m, s = load(mpath), load(spath)
    g = lambda v: math.exp(sum(map(math.log, v)) / len(v))
    print('sqr/mul per band (geomean): v4, yc')
    for lo, hi in [(1, 128), (129, 512), (513, 2048), (2049, 8192), (8193, 32768), (32769, 131072)]:
        xs = [x for x in m['libsbn'] if lo <= x <= hi and x in m['yc'] and x in s['libsbn'] and x in s['yc']]
        print('  %6d..%-6d %.3f  %.3f' % (lo, hi, g([s['libsbn'][x] / m['libsbn'][x] for x in xs]),
                                       g([s['yc'][x] / m['yc'][x] for x in xs])))
    d = defaultdict(lambda: ([], []))
    for x in m['libsbn']:
        if 129 <= x <= 8192:
            c = cls(route(routes, 'sqr', int(x)))
            d[c][0].append(s['libsbn'][x] / m['libsbn'][x])
            d[c][1].append(s['yc'][x] / m['yc'][x])
    print('sqr/mul in 129..8192 by v4 sqr route class: v4, yc, points')
    for c, (a, b) in sorted(d.items(), key=lambda kv: -len(kv[1][0])):
        print('  %-24s %.3f  %.3f  %d' % (c, g(a), g(b), len(a)))


def steps(mpath, spath):
    for op, p in (('mul', mpath), ('sqr', spath)):
        lines = {l['k'].split(':')[1]: dict(zip(l['x'], l['y'])) for l in json.load(open(p))['lines']}
        for lib in ('yc', 'libsbn'):
            d = lines[lib]
            xs = sorted(d)
            out = ['%d->%d x%.2f' % (a, b, d[b] / d[a] / (b / a)) for a, b in zip(xs, xs[1:])
                   if a >= 64 and d[b] / d[a] / (b / a) > 1.12]
            print('%s %s steps: %s' % (op, lib, ', '.join(out) or 'none'))


if __name__ == '__main__':
    main()
