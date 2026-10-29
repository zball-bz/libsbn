import json, lzma, sys, math
A = '/home/dev/.local/share/bh/archive/'
def med(v):
    v = sorted(v); n = len(v); return v[n//2] if n % 2 else (v[n//2-1]+v[n//2])/2
def load(u):
    d = {}
    for line in lzma.open(A + u + '.ndjson.xz', 'rt'):
        if not line.strip(): continue
        r = json.loads(line)
        if r.get('t') == 'm' and r.get('ns'):
            d.setdefault(tuple(r['x']), [[], r.get('facts', {})])[0].append(r['ns'])
    return {x: (med(v), f, v) for x, (v, f) in d.items()}
if __name__ == "__main__":
    runs = sys.argv[1].split(',')
    lo, hi, blo, bhi = map(float, sys.argv[2:6])
    D = [load(u) for u in runs]
    diag = [{x[0]: v[0] for x, v in d.items() if x[0] == x[1]} for d in D]
    xs = sorted(set(x for x in D[0] if lo <= x[0] <= hi and blo <= x[1] <= bhi), key=lambda x: (x[1], x[0]))
    for x in xs:
        row = []
        for d, g in zip(D, diag):
            if x not in d or x[0] not in g: row.append('   -    '); continue
            t = d[x][0]; v = (t / (x[0] + x[1])) / (g[x[0]] / (2 * x[0]))
            row.append('%7.0f %4.2f' % (t, v))
        print('%6d %4d ' % x, '  '.join(row), D[0][x][1].get('algorithm', ''))
    