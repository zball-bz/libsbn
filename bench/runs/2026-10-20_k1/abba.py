# Run-level ABBA of two library builds timed in separate perfrun runs (L1, M1, M2, L2):
# per x, r = sqrt((M1/L1) * (M2/L2)) cancels drift linear in time; L2/L1 and M2/M1 show the drift.
import json, lzma, math, os, sys
A = os.path.expanduser('~/.local/share/bh/archive/')
SKIP = {('9c46db91', 6)}   # hygiene: server CPU 6 busy 33 % (sqr 125515, 131072)
def load(run):
    f = [p for p in os.listdir(A) if p.startswith(run)][0]
    d = {}
    proc = None
    for line in lzma.open(A + f, 'rt'):
        if not line.strip(): continue
        r = json.loads(line)
        if r.get('t') == 'hdr': proc = r.get('proc')
        if r.get('t') == 'm' and r.get('mode') == 'fresh' and (run[:8], proc) not in SKIP: d[(r['a']['op'], r['x'][0])] = r['ns']
    return d
L1, M1, M2, L2 = (load(r) for r in sys.argv[1:5])
g = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float('nan')
bands = [(128, 263), (264, 512), (513, 1024), (1025, 2048), (2049, 4096), (4097, 8192), (8193, 16384), (16385, 32768), (32769, 65536), (65537, 131072)]
for op in ('mul', 'sqr'):
    print(op, '%-13s %6s %7s %7s %7s %7s' % ('band', 'n', 'abba', 'M1/L1', 'M2/L2', 'drift'))
    for lo, hi in bands:
        xs = [x for (o, x) in L1 if o == op and lo <= x <= hi and (o, x) in M1 and (o, x) in M2 and (o, x) in L2]
        k = lambda d, e: [d[(op, x)] / e[(op, x)] for x in xs]
        ab = [math.sqrt(a * b) for a, b in zip(k(M1, L1), k(M2, L2))]
        print('    %6d-%-6d %6d %7.3f %7.3f %7.3f %7.3f' % (lo, hi, len(xs), g(ab), g(k(M1, L1)), g(k(M2, L2)), g([math.sqrt(a * b) for a, b in zip(k(L2, L1), k(M2, M1))])))
    if len(sys.argv) > 5:
        for x in sorted(x for (o, x) in L1 if o == op and x <= int(sys.argv[5])):
            a, b = M1[(op, x)] / L1[(op, x)], M2[(op, x)] / L2[(op, x)]
            print('      x %6d  L %8.0f M %8.0f  abba %.3f (%.3f %.3f)' % (x, L1[(op, x)], M1[(op, x)], math.sqrt(a * b), a, b))
