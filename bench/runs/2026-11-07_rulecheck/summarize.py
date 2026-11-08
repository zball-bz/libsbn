#!/usr/bin/env python3
"""rulecheck's summary (contract 05: 05-7 the rule's quality, 05-8 its thresholds). Per operation and octave band: the rule's
fresh time over the best candidate's (each the median over the run's processes): median, largest, the points above 1.03.
Every switch of the rule's method between neighbouring grid points: the chosen candidate over the other one on both
sides (the method-level candidates: the rule's residue). usage: summarize.py RUN_DIR"""
import glob, json, statistics, sys, collections
t = collections.defaultdict(list)          # (op, candidate, n) -> cycles over processes ('' the rule)
route = {}                                 # (op, n) -> the rule's method
for f in glob.glob(sys.argv[1] + '/p*.ndjson'):
    for line in open(f):
        r = json.loads(line)
        if r.get('t') != 'm' or 'cyc' not in r:
            continue
        op, n = r['a']['op'], r['x'][0]
        cand = '' if r['a']['lib'] == 'libsbn' else r['a']['ver'].split('.', 1)[1]
        t[(op, cand, n)].append(r['cyc'])
        if not cand:
            route[(op, n)] = r['facts']['route']
med = {k: statistics.median(v) for k, v in t.items()}
ops = sorted({k[0] for k in med})
print('== the rule over the best candidate (05-7)')
print('operation      band             median   largest  points > 1.03 / points')
for op in ops:
    ns = sorted({k[2] for k in med if k[0] == op})
    for lo, hi in [(16, 255), (256, 4095), (4096, 1 << 20)]:
        rat = []
        for n in ns:
            if not lo <= n <= hi or (op, '', n) not in med:
                continue
            best = min(v for k, v in med.items() if k[0] == op and k[2] == n)
            rat.append((med[(op, '', n)] / best, n))
        if rat:
            over = [n for r, n in rat if r > 1.03]
            print('%-14s %6d..%-8d %7.3f %8.3f  %d / %d %s' % (op, lo, hi, statistics.median(r for r, _ in rat),
                                                             max(r for r, _ in rat), len(over), len(rat),
                                                             ('at ' + ','.join(map(str, over[:8]))) if over else ''))
print('== the switches (05-8): chosen / other on both sides')
for op in ops:
    ns = sorted(n for (o, n) in route if o == op)
    for a, b in zip(ns, ns[1:]):
        ra, rb = route[(op, a)], route[(op, b)]
        if ra == rb:
            continue
        left = med.get((op, ra, a)), med.get((op, rb, a))
        right = med.get((op, rb, b)), med.get((op, ra, b))
        f = lambda p: ('%.3f' % (p[0] / p[1])) if p[0] and p[1] else '-'
        print('%-12s %s -> %s between %d and %d: chosen/other %s at %d, %s at %d' % (op, ra, rb, a, b, f(left), a, f(right), b))
