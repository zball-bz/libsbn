#!/usr/bin/env python3
"""Summary of ab.sh output: per (x, op) new/old (min over rounds of the medians), hash equality, geomeans."""
import collections, math, re, sys
d = collections.defaultdict(list); h = collections.defaultdict(set)
for line in open(sys.argv[1]):
    m = re.match(r'arm (\w+) round \d+ w (\d+) hash ([0-9a-f]+) n (\d+) (mul|sqr) .*?: ([\d.]+) ms', line)
    if m:
        d[(int(m[4]), m[5], m[1])].append(float(m[6])); h[(int(m[4]), m[5])].add(m[3])
g = collections.defaultdict(list)
for (x, op) in sorted({(k[0], k[1]) for k in d}):
    o, n = min(d[(x, op, 'old')]), min(d[(x, op, 'new')])
    g[op].append(math.log(n / o))
    print(f'{x:8d} {op} new/old {n / o:.3f}  ({o * 1e3:.0f} -> {n * 1e3:.0f} us) {"same" if len(h[(x, op)]) == 1 else "HASH DIFFERS"}')
print('geomean', {k: round(math.exp(sum(v) / len(v)), 3) for k, v in g.items()})
