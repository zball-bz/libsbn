"""usage: analyze_1027.py K2_RUN P1A_RUN P1B_RUN P3_RUN VER (route-VER[3:] on the probes)"""
import math, sys
from load import load, load2, T as STAR, C as R1026
k2, p1a, p1b, p3, VER = sys.argv[1:6]
RV = 'route-' + VER[3:]
geo = lambda v: math.exp(sum(map(math.log, v)) / len(v)) if v else float('nan')
N = load(k2)
def region(x):
    a, b = x
    if a <= 64: return 'an<=64'
    if a <= 2048 and b <= 16: return 'an 65-2048, bn<=16'
    if a <= 2048 and b < 300: return 'an 65-2048, bn 17-299'
    if a // b >= 16: return 'k>=16'
    return 'other'
for name, ref in (('v4-1026r', R1026), ('star v4-1024u', STAR)):
    com = [x for x in N if x in ref]
    r = {x: N[x][0] / ref[x][0] for x in com}
    print('== ' + VER + ' / %s: %d points, geomean %.3f, min %.3f, max %.3f, >1.05: %d' % (name, len(r), geo(list(r.values())),
          min(r.values()), max(r.values()), sum(v > 1.05 for v in r.values())))
    regs = {}
    for x, v in r.items(): regs.setdefault(region(x), []).append(v)
    for k, v in sorted(regs.items()): print('   %-24s n %4d geo %.3f max %.3f' % (k, len(v), geo(v), max(v)))
    for v, x in sorted(((v, x) for x, v in r.items()), reverse=True)[:12]:
        print('   %.3f %s %s -> %s' % (v, x, ref[x][1], N[x][1]))
B, U = {}, {}
for u in ('96ed9719-cb79-4cc4-97b5-3f8c2ed427a6', '5309e134-f972-4b98-ac9d-43ade44f67ab'):
    D = load2(u); B.update(D['basecase-1026r']); U.update(D['u52-1026r'])
for run in (p1a, p1b):
    D = load2(run); Rn = D[RV]
    r = {x: Rn[x] / min(B[x], U[x]) for x in Rn if x in B}
    print('== ' + RV + ' / min(basecase, u52) %s: %d points geo %.3f max %.3f >1.05: %d' % (run[:8], len(r), geo(list(r.values())),
          max(r.values()), sum(v > 1.05 for v in r.values())))
    for v, x in sorted(((v, x) for x, v in r.items()), reverse=True)[:6]: print('   %.3f %s' % (v, x))
D0 = load2('bd0aa997-6db1-4c82-a19e-24b915210eff'); D = load2(p3)
U0, T0, R0 = D0['u52-1026r'], D0['bytotal-1026r'], D0['route-1026r']; Rn = D[RV]; Un = load2('c2cb73e3-e78f-47e5-be1e-5c14e2dd2156')['u52-1027a']
r = {x: Rn[x] / R0[x] for x in Rn if x in R0}
best = {x: Rn[x] / min(Un[x], T0[x]) for x in Rn if x in T0}
print('== P3 ' + RV + ' / route-1026r: geo %.3f min %.3f max %.3f; / min(u52-1027a, bytotal): geo %.3f max %.3f >1.05: %d' % (
    geo(list(r.values())), min(r.values()), max(r.values()), geo(list(best.values())), max(best.values()), sum(v > 1.05 for v in best.values())))
for v, x in sorted(((v, x) for x, v in best.items()), reverse=True)[:10]: print('   %.3f %s (vs 1026r route %.3f)' % (v, x, r[x]))
ru = {x: Un[x] / U0[x] for x in Un if x in U0}
print('== P3 u52-1027a / u52-1026r: geo %.3f min %.3f max %.3f' % (geo(list(ru.values())), min(ru.values()), max(ru.values())))
