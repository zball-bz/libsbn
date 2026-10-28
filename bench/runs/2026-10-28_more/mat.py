import sys; sys.path.insert(0, '.')
from box import load
D = load(sys.argv[1]); lo, hi, blo, bhi = map(int, sys.argv[2:6])
diag = {x[0]: v[0] for x, v in D.items() if x[0] == x[1]}
ns = sorted(set(x[0] for x in D if lo <= x[0] <= hi)); bs = sorted(set(x[1] for x in D if blo <= x[1] <= bhi), reverse=True)
print('bn\\n ' + ' '.join('%6d' % n for n in ns))
for b in bs:
    row = []
    for n in ns:
        x = (n, b)
        if x not in D or n not in diag: row.append('     .'); continue
        v = (D[x][0] / (n + b)) / (diag[n] / (2 * n)); f = D[x][1]
        a = f.get('algorithm', '?'); tag = {'3': 's', '4': 'u', '5': 'P', 'blocked u52': 'U', 'blocked PQ16': 'B', 'PQ16 FFT fold': 'F'}.get(a, a[:1])
        row.append('%4.2f%s%s' % (v, tag, '%x' % min(f.get('workers', 1), 15)))
    print('%5d ' % b + ' '.join(row))
