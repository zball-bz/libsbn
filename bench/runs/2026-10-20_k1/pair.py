# Same-run pairs from one perfrun archive: per x, alt impl / default impl, band geomeans.
import json, lzma, math, os, sys
A = os.path.expanduser('~/.local/share/bh/archive/')
f = [p for p in os.listdir(A) if p.startswith(sys.argv[1])][0]
d = {}
for line in lzma.open(A + f, 'rt'):
    if not line.strip(): continue
    r = json.loads(line)
    if r.get('t') == 'm' and r.get('mode') == 'fresh': d[(r['s'], r['a']['op'], r['x'][0])] = r['ns']
g = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float('nan')
bands = [(128, 263), (264, 512), (513, 1024), (1025, 2048), (2049, 4096), (4097, 8192), (8193, 16384), (16385, 32768), (32769, 65536), (65537, 131072)]
for op in ('mul', 'sqr'):
    xs = sorted(x for (s, o, x) in d if s == 'v4.service' and o == op and ('v4.service.alt', op, x) in d)
    r = {x: d[('v4.service.alt', op, x)] / d[('v4.service', op, x)] for x in xs}
    print(op, ' '.join('%d-%d %.3f' % (lo, hi, g([r[x] for x in xs if lo <= x <= hi])) for lo, hi in bands))
    print('   all %.4f; worst %s; best %s' % (g(list(r.values())), ' '.join('%d:%.3f' % (x, r[x]) for x in sorted(r, key=r.get)[-5:]), ' '.join('%d:%.3f' % (x, r[x]) for x in sorted(r, key=r.get)[:5])))
