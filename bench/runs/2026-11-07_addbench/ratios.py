#!/usr/bin/env python3
"""addbench's v4 / GMP ratios per n (the median over processes of each side's median batch). usage: ratios.py RUN_DIR"""
import glob, json, statistics, sys, collections
t = collections.defaultdict(list)
for f in glob.glob(sys.argv[1] + '/p*.ndjson'):
    for line in open(f):
        r = json.loads(line)
        if r.get('t') == 'm' and 'cyc' in r:
            t[(r['a']['op'], r['s'], r['x'][0])].append(r['cyc'])
for op in ['add_n', 'sub_n', 'mul', 'sqr']:
    ns = sorted({k[2] for k in t if k[0] == op})
    rat = ['%d:%.2f' % (n, statistics.median(t[(op, 'v4', n)]) / statistics.median(t[(op, 'gmp', n)])) for n in ns
           if (op, 'v4', n) in t and (op, 'gmp', n) in t]
    print('%-6s %s' % (op, ' '.join(rat)))
