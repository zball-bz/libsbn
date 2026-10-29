import sys, math, collections
tests = collections.OrderedDict(); rows = collections.defaultdict(list)
for f in sys.argv[1:]:
    for l in open(f):
        if l.startswith('# '):
            k = l.split(':')[0][2:].replace(' x ', ':'); lib = float(l.split('library ')[1].split(' ns')[0]); tw = float(l.split('by the total ')[1].split(' ns')[0])
            tests[k] = (lib, tw)
        elif not l.startswith('an'):
            v = l.split('\t'); rows['%s:%s' % (v[0], v[1])].append(dict(L=int(v[2]), q=int(v[3]), T=float(v[5]), P=float(v[6]), Ac=float(v[8]), Af=float(v[9]), F=float(v[10])))
errs = []; print('%-14s %8s %8s | %8s %6s | pred %8s %6s | loss  best/lib best/W  pick/lib' % ('shape', 'lib', 'W', 'bestT', 'L', 'pickT', 'L'))
for k, (lib, tw) in tests.items():
    r = rows[k]
    if not r: print(k, 'no shapes'); continue
    errs += [x['P'] / x['T'] for x in r]
    b = min(r, key=lambda x: x['T']); p = min(r, key=lambda x: x['P'])
    # the planner's pick: predicted blocked vs W (W taken as measured here)
    pick = min(p['T'], tw) if p['P'] < tw else tw
    print('%-14s %8.0f %8.0f | %8.0f %6d | %8.0f %6d | %.3f %.3f %.3f %.3f' % (k, lib, tw, b['T'], b['L'], p['T'], p['L'], p['T'] / b['T'], b['T'] / lib, b['T'] / tw, (p['T'] if p['P'] < tw else tw) / lib))
errs.sort(); n = len(errs)
print('P/T over %d shape runs: median %.4f, p5 %.4f, p95 %.4f, min %.4f, max %.4f' % (n, errs[n // 2], errs[n // 20], errs[n * 19 // 20], errs[0], errs[-1]))
af = [x['Af'] / x['Ac'] for k in rows for x in rows[k] if x['Af'] > 0]; af.sort()
print('A(full)/A(c): median %.4f p5 %.4f p95 %.4f' % (af[len(af) // 2], af[len(af) // 20], af[len(af) * 19 // 20]))
