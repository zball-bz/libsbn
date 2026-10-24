#!/usr/bin/env python3
"""Two tuning tables in the same processes (README §8): v4.service (the compiled default) and v4.service.alt
(SBN4_ALT_TUNING) per case; per point the median over processes of alt/default (each the ratio of medians over the
process's repeats), per band geomeans; the A/A files estimate the alt path's own bias. With --vs-base, also the
estimate alt/base = (alt/default) x (default/base) from the alternated driver A/B (abdrv.py files).
usage: pairtab.py DIR PAIR_PREFIX AA_PREFIX REQUESTS [BASE_PREFIX NEW_PREFIX]"""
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
            d.setdefault((r['case_id'], r['implementation']), []).append(r['ns_per_call'])
    return {k: statistics.median(v) for k, v in d.items()}


def ratios(files):
    per = {}
    for f in files:
        d = load(f)
        for (cid, impl), v in d.items():
            if impl == 'v4.service.alt' and (cid, 'v4.service') in d:
                per.setdefault(cid, []).append(v / d[(cid, 'v4.service')])
    return {k: statistics.median(v) for k, v in per.items()}


def single(f_glob):
    per = {}
    for f in sorted(glob.glob(f_glob)):
        for (cid, impl), v in load(f).items():
            per.setdefault(cid, []).append(v)
    return {k: statistics.median(v) for k, v in per.items()}


def main():
    d, pp, ap, reqf = sys.argv[1:5]
    req = {}
    for line in open(reqf):
        p = line.split()
        req[p[0]] = (p[1], int(p[2]))
    pr = ratios(sorted(glob.glob('%s/%s_*.out' % (d, pp))))
    aa = ratios(sorted(glob.glob('%s/%s_*.out' % (d, ap))))
    vs = None
    if len(sys.argv) > 6:
        b, n = single('%s/%s_*.out' % (d, sys.argv[5])), single('%s/%s_*.out' % (d, sys.argv[6]))
        vs = {k: n[k] / b[k] for k in b if k in n}
    g = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float('nan')
    bands = [(128, 263), (264, 512), (513, 1024), (1025, 2048), (2049, 4096), (4097, 8192), (8193, 16384),
             (16385, 32768), (32769, 74368), (74369, 131072)]
    print('alt/default over %d processes; A/A %d processes' % (len(glob.glob('%s/%s_*.out' % (d, pp))),
                                                               len(glob.glob('%s/%s_*.out' % (d, ap)))))
    for op in ('mul', 'sqr'):
        ids = [c for c, (o, n) in req.items() if o == op and c in pr]
        print('%s: alt/default %.3f (A/A %.3f)%s' % (op, g([pr[c] for c in ids]), g([aa[c] for c in ids if c in aa]),
              '; default/base %.3f, alt/base %.3f' % (g([vs[c] for c in ids]), g([vs[c] * pr[c] for c in ids]))
              if vs else ''))
        for lo, hi in bands:
            sel = [c for c in ids if lo <= req[c][1] <= hi]
            if sel:
                extra = '   default/base %.3f  alt/base %.3f' % (g([vs[c] for c in sel]), g([vs[c] * pr[c] for c in sel])) if vs else ''
                print('  %6d-%-6d alt/default %.3f (A/A %.3f)%s' % (lo, hi, g([pr[c] for c in sel]),
                                                                    g([aa[c] for c in sel if c in aa]), extra))
        worse = sorted((pr[c], req[c][1]) for c in ids if pr[c] > 1.03)
        better = sorted((pr[c], req[c][1]) for c in ids if pr[c] < 0.97)
        print('  alt slower > 3 %%: %s' % ' '.join('%d:%.3f' % (n, r) for r, n in worse[::-1][:12]))
        print('  alt faster > 3 %%: %s' % ' '.join('%d:%.3f' % (n, r) for r, n in better[:12]))
        if vs:
            reg = sorted(((vs[c] * pr[c], vs[c]), req[c][1]) for c in ids if vs[c] * pr[c] > 1.03)
            print('  alt/base > 1.03: %s' % ' '.join('%d:%.3f(default %.3f)' % (n, a, b) for (a, b), n in reg[::-1]))


if __name__ == '__main__':
    main()
