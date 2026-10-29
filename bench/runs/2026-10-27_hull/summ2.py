"""Per test: the library, the route by the total, the best direct blocked shape, the prediction's pick (from the test's
own parts: P; from per-shape reference costs at bn = L/6: Pref = Fref + q Aref), each pick's measured time."""
import sys, math, collections
tests = collections.OrderedDict(); rows = collections.defaultdict(list)
for f in sys.argv[1:]:
    for l in open(f):
        if l.startswith('# '):
            k = l.split(':')[0][2:].replace(' x ', ':'); lib = float(l.split('library ')[1].split(' ns')[0]); tw = float(l.split('by the total ')[1].split(' ns')[0])
            tests[k] = (lib, tw)
        elif not l.startswith('an'):
            v = l.split('\t')
            d = dict(L=int(v[2]), q=int(v[3]), T=float(v[5]), P=float(v[6]), Ac=float(v[8]), Af=float(v[9]), F=float(v[10]))
            if len(v) > 15 and float(v[14]) > 0: d['Pref'] = float(v[15]) + d['q'] * float(v[14])
            rows['%s:%s' % (v[0], v[1])].append(d)
gm = lambda v: math.exp(sum(map(math.log, v)) / len(v))
e1, e2, out = [], [], collections.defaultdict(list)
for k, (lib, tw) in tests.items():
    r = [x for x in rows[k] if 'Pref' in x]
    an, bn = map(int, k.split(':'))
    if not r:
        out['pick/lib'].append(tw / lib); out['best/lib'].append(tw / lib); continue
    e1 += [x['P'] / x['T'] for x in r]; e2 += [x['Pref'] / x['T'] for x in r]
    b = min(r, key=lambda x: x['T']); p = min(r, key=lambda x: x['Pref'])
    best = min(b['T'], tw)
    pick = p['T'] if p['Pref'] < tw else tw      # (W as measured: the by-total table's cost is the next check)
    out['pick/lib'].append(pick / lib); out['best/lib'].append(best / lib); out['pick/best'].append(pick / best)
    if pick / lib > 1.03 or pick / best > 1.03:
        print('  %-14s ratio %5.1f lib %8.0f W %8.0f best %8.0f (L %d q %d) pick %8.0f (L %d q %d, Pref %.0f)' % (
            k, an / bn, lib, tw, b['T'], b['L'], b['q'], pick, p['L'], p['q'], p['Pref']))
for name, v in (('P/T (own parts)', e1), ('Pref/T (reference costs)', e2)):
    v = sorted(v); n = len(v)
    print('%-26s n %d median %.4f p5 %.4f p95 %.4f' % (name, n, v[n // 2], v[n // 20], v[n * 19 // 20]))
for k in ('pick/lib', 'best/lib', 'pick/best'):
    v = out[k]; print('%-10s n %d geo %.3f max %.3f min %.3f >1.03 %d' % (k, len(v), gm(v), max(v), min(v), sum(x > 1.03 for x in v)))
