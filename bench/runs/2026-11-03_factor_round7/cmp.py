#!/usr/bin/env python3
"""new / old v4 time per half-bit point and band geomeans: cmp.py NEW.jsonl [OLD.jsonl ...] (old: the half-bit run, its
re-timed points merged by the minimum), plus libsbn / EPR and / FLINT for the new times"""
import json, math, sys
from pathlib import Path
H = Path(__file__).resolve().parent.parent / '2026-11-03_factor_halfbit'
def load(p):
    return {(d['s'], d['input']): d for d in map(json.loads, open(p))}
base = load(H / 'time.jsonl')
for k, d in load(H / 'time_again.jsonl').items():
    for a in ('v4', 'epr', 'flint'):
        if a in d:
            base[k][a] = min(base[k][a], d[a])
new = load(sys.argv[1])
old = load(sys.argv[2]) if len(sys.argv) > 2 else base
bands = [(16, 21.5), (22, 27.5), (28, 31.5), (32, 35.5), (36, 43.5), (44, 49.5), (50, 51.5), (52, 57.5), (58, 63.5),
         (64, 75.5), (76, 89.5), (90, 101.5)]
g = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float('nan')
for inp in ('random', 'semiprime'):
    print(inp)
    print('  band        new/old (min..max)        new/EPR  new/FLINT')
    for lo, hi in bands:
        ks = [k for k in new if k[1] == inp and lo <= k[0] <= hi and k in old]
        if not ks:
            continue
        r = [new[k]['v4'] / old[k]['v4'] for k in ks]
        e = [new[k]['v4'] / base[k]['epr'] for k in ks]
        f = [new[k]['v4'] / base[k]['flint'] for k in ks if 'flint' in base[k]]
        print('  %5.1f-%5.1f  %.3f (%.3f..%.3f)   %.3f   %s' % (lo, hi, g(r), min(r), max(r), g(e),
                                                             '%.3f' % g(f) if f else '-'))
