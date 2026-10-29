"""A candidate's kladder-v2 W1 run against v4-1027r, v4-1027l, v4-1027i, v4-1027d and the star v4-1024u (per point: bh's median over its
processes). usage: analyze_k2.py RUN_UUID VER"""
import math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../2026-10-27_small'))
from load import load, T as STAR
D27 = load('abdd0961-6201-4ac7-b5b5-f59d5037b243')
I27 = load('28707443-d4bb-424c-979f-23f7291b067c')
L27 = load('cb7eeb3c-7ad0-4590-8e49-9021ae90e9b1')
R27 = load('7da0c897-febd-4042-9fdc-06818253bd5a')
A28 = load('0184ce79-3dab-41b8-b7c0-e9e796a77eac')
run, ver = sys.argv[1:3]
N = load(run)
geo = lambda v: math.exp(sum(map(math.log, v)) / len(v)) if v else float('nan')
def region(x):
    a, b = x
    k = a / b
    if k < 2: return 'k<2'
    if b <= 75: return 'k>=2, bn<=75'
    w = 'bn 76-55108' if b <= 55108 else 'bn>=55109'
    return '%s k %s' % (w, '2-4' if k < 4 else '4-8' if k < 8 else '8-16' if k < 16 else '>=16')
for name, ref in (('v4-1028a', A28), ('v4-1027r', R27), ('v4-1027l', L27), ('v4-1027i', I27), ('v4-1027d', D27), ('star v4-1024u', STAR)):
    com = [x for x in N if x in ref]
    r = {x: N[x][0] / ref[x][0] for x in com}
    print('== %s / %s: %d points, geomean %.3f, min %.3f, max %.3f, >1.05: %d, >1.10: %d' % (ver, name, len(r), geo(list(r.values())),
          min(r.values()), max(r.values()), sum(v > 1.05 for v in r.values()), sum(v > 1.10 for v in r.values())))
    regs = {}
    for x, v in r.items(): regs.setdefault(region(x), []).append(v)
    for k, v in sorted(regs.items()): print('   %-18s n %4d geo %.3f max %.3f >1.05 %d' % (k, len(v), geo(v), max(v), sum(t > 1.05 for t in v)))
    for v, x in sorted(((v, x) for x, v in r.items()), reverse=True)[:12]:
        print('   %.3f %s %s -> %s' % (v, x, ref[x][1], N[x][1]))
