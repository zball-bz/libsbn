"""A candidate's kladder-v2 W1 run against the star v4-1024u, v4-1027d, v4-1027i and v4-1027l (per point: bh's median over its
processes). usage: analyze_k2.py RUN_UUID VER"""
import math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../2026-10-27_small'))
from load import load, T as STAR
D27 = load('abdd0961-6201-4ac7-b5b5-f59d5037b243')
I27 = load('28707443-d4bb-424c-979f-23f7291b067c')
L27 = load('cb7eeb3c-7ad0-4590-8e49-9021ae90e9b1')
run, ver = sys.argv[1:3]
N = load(run)
geo = lambda v: math.exp(sum(map(math.log, v)) / len(v)) if v else float('nan')
def region(x):
    a, b = x
    k = a / b
    if k < 2: return 'k<2'
    if b <= 75: return 'k>=2, bn<=75'
    if k < 4: return 'k 2-4, bn>=76'
    if k < 8: return 'k 4-8, bn>=76'
    if k < 16: return 'k 8-16, bn>=76'
    return 'k>=16, bn>=76'
for name, ref in (('v4-1027l', L27), ('v4-1027i', I27), ('v4-1027d', D27), ('star v4-1024u', STAR)):
    com = [x for x in N if x in ref]
    r = {x: N[x][0] / ref[x][0] for x in com}
    print('== %s / %s: %d points, geomean %.3f, min %.3f, max %.3f, >1.05: %d, >1.10: %d' % (ver, name, len(r), geo(list(r.values())),
          min(r.values()), max(r.values()), sum(v > 1.05 for v in r.values()), sum(v > 1.10 for v in r.values())))
    regs = {}
    for x, v in r.items(): regs.setdefault(region(x), []).append(v)
    for k, v in sorted(regs.items()): print('   %-18s n %4d geo %.3f max %.3f >1.05 %d' % (k, len(v), geo(v), max(v), sum(t > 1.05 for t in v)))
    for v, x in sorted(((v, x) for x, v in r.items()), reverse=True)[:12]:
        print('   %.3f %s %s -> %s' % (v, x, ref[x][1], N[x][1]))
