#!/usr/bin/env python3
"""Same-process table pairing (README): every process times v4.service (the compiled default table) and
v4.service.alt (SBN4_ALT_TUNING) alternately on each case. Per case: per process alt/default (ratio of the
medians over the process's repeats), then the median and the t statistic of the log ratios over processes;
with an A/A directory, the per-point A/A median as well and the corrected ratio alt / A/A.
usage: pair.py RUN_DIR [AA_DIR] [--routes DEFAULT ALT]   (routes: alttab.py show outputs)"""
import glob
import json
import math
import re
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


def per_case(run):
    out, ns = {}, {}
    for f in sorted(glob.glob(run + '/[ab]_*.out')):
        d = load(f)
        for (cid, impl), v in d.items():
            if impl == 'v4.service.alt' and (cid, 'v4.service') in d:
                out.setdefault(cid, []).append(math.log(v / d[(cid, 'v4.service')]))
                ns.setdefault(cid, []).append(d[(cid, 'v4.service')])
    return out, ns


def tstat(xs):
    if len(xs) < 2:
        return float('nan')
    s = statistics.stdev(xs)
    return statistics.mean(xs) / (s / math.sqrt(len(xs))) if s > 0 else float('inf')


def routes(path):
    tab, op = {}, None
    for line in open(path):
        m = re.match(r'(mul|sqr): from', line)
        if m:
            op = m.group(1)
            continue
        m = re.match(r'\s+(\d+) \.\.\s+(\d*) (.*)', line)
        if m:
            tab.setdefault(op, []).append((int(m.group(1)), int(m.group(2)) if m.group(2) else 2 ** 40, m.group(3)))
    return lambda o, t: next(r for a, b, r in tab[o] if a <= t <= b)


def main():
    args = sys.argv[1:]
    rt = None
    if '--routes' in args:
        i = args.index('--routes')
        rt = (routes(args[i + 1]), routes(args[i + 2]))
        args = args[:i] + args[i + 3:]
    run = args[0]
    aa = per_case(args[1])[0] if len(args) > 1 else {}
    req = {}
    for line in open(run + '/requests.tsv'):
        p = line.split()
        req[p[0]] = (p[1], int(p[2]), int(p[3]))
    lr, ns = per_case(run)
    nproc = len(glob.glob(run + '/[ab]_*.out'))
    print('alt/default, median over %d processes (t: log ratios over processes)%s' %
          (nproc, '; A/A from ' + args[1] if aa else ''))
    for op in ('mul', 'sqr'):
        print(op)
        for cid, (o, an, bn) in sorted(req.items(), key=lambda kv: (kv[1][0], kv[1][1])):
            if o != op or cid not in lr:
                continue
            m = math.exp(statistics.median(lr[cid]))
            line = '  n %6d  t %6d  %8.1f us  alt/def %.3f  t %6.1f' % (an, an + bn, statistics.median(ns[cid]) / 1e3,
                                                                        m, tstat(lr[cid]))
            if cid in aa:
                a = math.exp(statistics.median(aa[cid]))
                line += '  A/A %.3f  corr %.3f' % (a, m / a)
            if rt:
                d, x = rt[0](op, an + bn), rt[1](op, an + bn)
                line += '  ' + (d if d == x else '%s -> %s' % (d, x))
            print(line)


if __name__ == '__main__':
    main()
