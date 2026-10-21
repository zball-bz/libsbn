import sys
rows = {}
for l in open(sys.argv[1]):
    p = l.strip().split(',')
    if len(p) < 4 or not p[0][:1].isdigit() or p[1].startswith('<'): continue
    rows.setdefault(float(p[0]), {})[p[3]] = float(p[1])
g = [r['cycles'] / r['task-clock'] / 1e6 for t, r in sorted(rows.items()) if 'cycles' in r and r.get('task-clock', 0) > 10]
print('%-30s' % sys.argv[2], ' '.join('%.2f' % x for x in g))
