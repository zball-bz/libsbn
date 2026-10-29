import json, lzma, math, sys
A = '/home/dev/.local/share/bh/archive/'
def med(v):
    v = sorted(v); n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2
def load(uuid):   # per point: the median over its processes (bh's point value), the algorithm, every process's ns
    d = {}
    for line in lzma.open(A + uuid + '.ndjson.xz', 'rt'):
        if not line.strip(): continue
        r = json.loads(line)
        if r.get('t') == 'm' and r.get('ns'):
            e = d.setdefault(tuple(r['x']), [[], r.get('facts', {}).get('algorithm')])
            e[0].append(r['ns'])
    return {x: (med(v), alg, v) for x, (v, alg) in d.items()}
T = load('a8f53b49-fb14-4110-ba03-d8386eb4a3ee'); C = load('fab86f7a-a4bb-4a61-89e3-4bc1fdc6957b')
def load2(uuid):
    d = {}
    for line in lzma.open(A + uuid + '.ndjson.xz', 'rt'):
        if not line.strip(): continue
        r = json.loads(line)
        if r.get('t') == 'm' and r.get('ns'):
            d.setdefault(r['a']['ver'], {}).setdefault(tuple(r['x']), []).append(r['ns'])
    return {v: {x: med(t) for x, t in pts.items()} for v, pts in d.items()}
