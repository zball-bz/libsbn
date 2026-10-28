"""A paired kladder-v2 run (two impls in one driver: v4.mul on the default tables, v4.service.alt on SBN4_ALT_TUNING):
per point bh's median over its processes for each, their ratio by region. usage: pair.py RUN_UUID"""
import math, os, sys, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../2026-10-27_small'))
from load import load2
run = sys.argv[1]
d = load2(run)
vers = sorted(d)
alt = [v for v in vers if v.startswith('alt')][0]
new = [v for v in vers if v != alt][0]
geo = lambda v: math.exp(sum(map(math.log, v)) / len(v)) if v else float('nan')
def region(x):
    a, b = x
    k = a / b
    if k < 2: return 'k<2'
    if b <= 75: return 'k>=2, bn<=75'
    w = 'bn 76-55108' if b <= 55108 else 'bn>=55109'
    return '%s k %s' % (w, '2-4' if k < 4 else '4-8' if k < 8 else '8-16' if k < 16 else '>=16')
r = {x: d[new][x] / d[alt][x] for x in d[new] if x in d[alt]}
print('%s / %s: %d points, geomean %.4f, min %.3f, max %.3f, >1.05 %d, <0.95 %d' % (new, alt, len(r), geo(list(r.values())),
      min(r.values()), max(r.values()), sum(v > 1.05 for v in r.values()), sum(v < 0.95 for v in r.values())))
regs = collections.defaultdict(list)
for x, v in r.items(): regs[region(x)].append(v)
for k, v in sorted(regs.items()):
    print('   %-22s n %4d geo %.4f min %.3f max %.3f >1.05 %d <0.95 %d' % (k, len(v), geo(v), min(v), max(v), sum(t > 1.05 for t in v), sum(t < 0.95 for t in v)))
for v, x in sorted(((v, x) for x, v in r.items()), reverse=True)[:8]: print('   worst %.3f %s' % (v, x))
for v, x in sorted((v, x) for x, v in r.items())[:5]: print('   best  %.3f %s' % (v, x))
