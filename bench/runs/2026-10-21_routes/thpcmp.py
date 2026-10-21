#!/usr/bin/env python3
"""THP off / on per case and implementation, paired by round (thp.py); median over rounds, t of the log ratios.
Also the fold-vs-default ratio (v4.service.alt / v4.service) under each page mode.
usage: thpcmp.py DIR [--routes DEFAULT ALT]"""
import glob
import math
import statistics
import sys

sys.dont_write_bytecode = True
from pair import load, routes, tstat  # noqa: E402


def main():
    args = sys.argv[1:]
    rt = None
    if '--routes' in args:
        i = args.index('--routes')
        rt = (routes(args[i + 1]), routes(args[i + 2]))
        args = args[:i] + args[i + 3:]
    d = args[0]
    req = {}
    for line in open(d + '/requests.tsv'):
        p = line.split()
        req[p[0]] = (p[1], int(p[2]), int(p[3]))
    on = {f[-6:-4]: load(f) for f in glob.glob(d + '/on_*.out')}
    off = {f[-7:-4]: load(f) for f in glob.glob(d + '/off_*.out')}
    off = {k[-2:]: v for k, v in off.items()}
    rounds = sorted(set(on) & set(off))
    print('%d paired rounds; off/on = 4 KiB pages / THP; alt/def under on and off' % len(rounds))
    for op in ('mul', 'sqr'):
        print(op)
        for cid, (o, an, bn) in sorted(req.items(), key=lambda kv: (kv[1][0], kv[1][1])):
            if o != op:
                continue
            row = '  n %6d t %6d' % (an, an + bn)
            for impl in ('v4.service', 'v4.service.alt'):
                lr = [math.log(off[r][(cid, impl)] / on[r][(cid, impl)]) for r in rounds
                      if (cid, impl) in on[r] and (cid, impl) in off[r]]
                if lr:
                    row += '  %s off/on %.3f (t %5.1f)' % ('def' if impl == 'v4.service' else 'alt',
                                                          math.exp(statistics.median(lr)), tstat(lr))
            for name, m in (('on', on), ('off', off)):
                xs = [math.log(m[r][(cid, 'v4.service.alt')] / m[r][(cid, 'v4.service')]) for r in rounds
                      if (cid, 'v4.service.alt') in m[r]]
                if xs:
                    row += '  alt/def %s %.3f' % (name, math.exp(statistics.median(xs)))
            if rt:
                a, b = rt[0](op, an + bn), rt[1](op, an + bn)
                row += '  ' + (a if a == b else '%s | %s' % (a, b))
            print(row)


if __name__ == '__main__':
    main()
