import sys
rows = {}
for l in open(sys.argv[1]):
    p = l.strip().split(',')
    if len(p) < 4 or not p[0][:1].isdigit() or p[1].startswith('<'): continue
    rows.setdefault(float(p[0]), {})[p[3]] = float(p[1])
g = [r['cycles'] / r['task-clock'] / 1e6 for t, r in sorted(rows.items()) if 'cycles' in r and r.get('task-clock', 0) > 10]
print('%-34s first %.2f, at 0.1 s %.2f, 0.5 s %.2f, last %.2f GHz (%d x 20 ms)' % (sys.argv[2], g[0], g[min(4, len(g)-1)], g[min(24, len(g)-1)], g[-1], len(g)))
