#!/usr/bin/env python3
"""Production-driver A/B by route class (alternated driver runs, README): changed = the wide-codec
CT routes (bits > 16 or balanced 16-bit, including folds onto them), unchanged = everything else at
total >= 256. Per round the geomean new/base per class, then the median over rounds, raw and relative
to the unchanged class of the same round; per family the same relative median.
usage: iocls.py DIR NEW_PREFIX BASE_PREFIX ROUTES.txt REQUESTS.tsv"""
import glob
import json
import math
import re
import statistics
import sys


def routes_of(path):
    routes = {'mul': [], 'sqr': []}
    op = None
    for line in open(path):
        m = re.match(r'(mul|sqr):', line)
        if m:
            op = m.group(1)
            continue
        m = re.match(r'\s+(\d+) \.\.\s+(\d*)\s+(.*)', line)
        if m and op:
            routes[op].append((int(m.group(1)), int(m.group(2)) if m.group(2) else 1 << 62, m.group(3)))
    return routes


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


def family_wide(r):
    m = re.search(r'ct-(\d+)([ub])-M(\d)', r)
    if not m or not (int(m.group(1)) > 16 or m.group(2) == 'b'):
        return None
    return ('fold ' if 'fold' in r else '') + m.group(0)


def family(r):
    import re as _re
    m = _re.search(r'(pfa|ct)-\d+[ub]-M\d', r)
    return (('fold ' if 'fold' in r else '') + m.group(0)) if m else None


def main():
    d, a, b, routes_path, req_path = sys.argv[1:6]
    routes = routes_of(routes_path)
    route = lambda op, x: next((r for lo, hi, r in routes[op] if lo <= 2 * x <= hi), '?')
    req = {}
    for line in open(req_path):
        p = line.split()
        req[p[0]] = (p[1], int(p[2]))
    key = lambda s: int(re.search(r'_(\d+)\.out$', s).group(1))
    A = [load(f) for f in sorted(glob.glob('%s/%s_*.out' % (d, a)), key=key)]
    B = [load(f) for f in sorted(glob.glob('%s/%s_*.out' % (d, b)), key=key)]
    g = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float('nan')
    print('%s / %s: %d rounds' % (a, b, len(A)))
    for op in ('mul', 'sqr'):
        cases = [(cid, n, route(op, n)) for cid, (o, n) in req.items() if o == op]
        ch = [c for c in cases if family(c[2])]
        un = [c for c in cases if not family(c[2]) and 2 * c[1] >= 256]
        per = [(g([ra[c[0]] / rb[c[0]] for c in ch]), g([ra[c[0]] / rb[c[0]] for c in un])) for ra, rb in zip(A, B)]
        print('%s: changed %d points, unchanged %d points' % (op, len(ch), len(un)))
        print('   per round changed/unchanged: ' + ' '.join('%.3f/%.3f' % r for r in per))
        print('   median over rounds: changed %.3f, unchanged %.3f, changed relative to unchanged %.3f' % (
            statistics.median([r[0] for r in per]), statistics.median([r[1] for r in per]),
            statistics.median([x / y for x, y in per])))
        fam = {}
        for cid, n, r in ch:
            fam.setdefault(family(r), []).append((cid, n))
        for k, ids in sorted(fam.items()):
            vals = [g([ra[c] / rb[c] for c, _ in ids]) / u for (ra, rb), (_, u) in zip(zip(A, B), per)]
            print('      %-18s %3d points (n %6d..%6d): relative median %.3f' % (k, len(ids), min(n for _, n in ids),
                                                                              max(n for _, n in ids), statistics.median(vals)))


main()
