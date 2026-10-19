import sys, json, glob, lzma, collections, statistics, os
d = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(sys.argv[1], '*'))):
    op = lzma.open if f.endswith('.xz') else open
    try:
        for line in op(f, 'rt'):
            line = line.strip()
            if not line.startswith('{'): continue
            r = json.loads(line)
            if r.get('t') == 'm': d[(r['a']['op'], r['a']['lib'], r['a']['ver'], r['x'][0])].append(r['ns'])
    except Exception as e: pass
for op in ('mul', 'sqr'):
    print(f'{op}: n | v4 call kernel call-kernel | gmp call kernel call-kernel | v4call/gmpcall')
    xs = sorted({k[3] for k in d if k[0] == op})
    for x in xs:
        g = lambda l, v: statistics.median(d[(op, l, v, x)]) if d.get((op, l, v, x)) else float('nan')
        vc, vk, gc, gk = g('libsbn', 'call'), g('libsbn', 'kernel'), g('gmp', 'call'), g('gmp', 'kernel')
        print(f'{x:4d} | {vc:7.2f} {vk:7.2f} {vc-vk:6.2f} | {gc:7.2f} {gk:7.2f} {gc-gk:6.2f} | {vc/gc:5.2f}')
